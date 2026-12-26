#pragma once
#include "../memory/stream_budget.hpp"
#include "../weights/projection_cache.hpp"
#include "tensors.hpp"
#include "execution_planner.hpp"
#ifdef BHRAMA_USE_CUDA
#include "../weights/flash_weight_cuda.hpp"
#endif
#include <array>
#include <atomic>
#include <future>
#include <list>
#include <unordered_set>

namespace bhrama::native {
using weights::WeightMode;
struct StreamOptions {
    Placement placement=Placement::Fixed;
    WeightMode mode = WeightMode::Sync;
    weights::ResourceLimit limit;
    double margin = .25;
    bool measure = false;
    bool pinned() const { return vram && mode != WeightMode::Sync && mode != WeightMode::Async; }
    bool dynamic() const { return mode >= WeightMode::Residency; }
    bool predictive() const { return mode >= WeightMode::Predict; }
    size_t staging = 4 << 20, ram = 128 << 20, vram = 0;
    bool predict = true, profile = false, adaptive_host = true;
    bool fused_moe_gate_up = false;
    bool prompt_residency = false;
    bool group_decode = false;
    bool mapped_decode = false;
    std::shared_ptr<StreamBudget> budget;
};

// One inference owner. Only the lookahead worker accesses caches during attention.
// A prediction is a transfer hint, never a substitute for the actual router.
class Hybrid {
    struct Matrix {
        size_t offset, rows, cols, stride;
        GGMLType type;
        size_t bytes() const { return rows * stride; }
    };
    using Expert = std::array<Matrix, 3>;
    Weights &w;
    StreamOptions opt;
    ExecutionPlanner planner;
    bool mapped=false;
    weights::BhramaWeightPredictor predictor;
#ifdef BHRAMA_USE_CUDA
    weights::PinnedPool pool;
#endif
    weights::WeightStream reader;
    weights::ProjectionCache cache;
    std::unordered_map<int, std::vector<int>> history;
    std::future<void> worker;
    std::thread loader;
    std::mutex mutex;
    std::condition_variable event;
    std::packaged_task<void()> job;
    bool stopping = false;
    std::atomic<bool> demand_ready{false};
    size_t skipped_projections = 0;
    size_t gpu_rows = 0, gpu_batches = 0, max_gpu_batch = 0, fused_gate_up_calls = 0;
    struct Counters {
        size_t hits = 0, misses = 0, evictions = 0, uploaded = 0, launches = 0, rows = 0, batches = 0;
    } prompt;
    std::vector<Counters> steps;
    size_t projection_h2d = 0, projection_d2h = 0, projection_launches = 0;
    V routed_outputs;
    size_t grouped_rows=0, grouped_calls=0;
    size_t mapped_bytes=0, mapped_serial=0;
    double mapped_copy=0;
    void service() {
        std::unique_lock lock(mutex);
        for (;;) {
            event.wait(lock, [this] { return stopping || job.valid(); });
            if (stopping)
                return;
            auto task = std::move(job);
            lock.unlock();
            task();
            lock.lock();
        }
    }
    std::vector<int> issued;
    size_t predicted = 0, matched = 0, uploads = 0, gpu_hits = 0, kernels = 0, used = 0, high = 0,
           speculative_bytes = 0;
    weights::LatencyHistogram expert_latency, expert_load;
    bool in_expert=false, dense=false;
    size_t host_trials=0,host_bypass=0;
#ifdef BHRAMA_USE_CUDA
    bhrama_cuda::Profile baseline{};
    size_t misses = 0, evictions = 0, transfers = 0;
    double upload_wall = 0;
    struct Free {
        void operator()(void *p) const { bhrama_cuda::free_device(p); }
    };
    using Buffer = std::unique_ptr<void, Free>;
    struct Entry {
        size_t offset, bytes;
        Buffer ptr;
        size_t epoch = 0;
    };
    std::list<Entry> resident;
    std::unordered_map<size_t,std::list<Entry>::iterator> index;
    std::unordered_set<size_t> preferred;
    size_t recycled=0;
    Buffer tile, alternate, x, y, z;
    std::unique_ptr<weights::WeightPipeline> pipeline;
    weights::MatrixHistory reuse;
    size_t prefix_key = 0;
    size_t epoch = 1, bypassed = 0, protected_hits = 0, deferrals = 0, prefix_rows = 0;
    double layer_ms = 0, start_layer = 0;
    size_t scratch = 0, serial = 0;
    size_t available() const { return opt.vram - scratch; }
    static Buffer allocate(size_t n) {
        Buffer p(bhrama_cuda::alloc_weight_tile(n));
        check(bool(p), "CUDA allocation failed");
        return p;
    }
    void require_allocation_fallback() {
        auto status = cudaGetLastError();
        check(status == cudaSuccess || status == cudaErrorMemoryAllocation, "CUDA weight cache failure");
    }
    // A blocking result download closes an expert epoch. Entries used in this
    // epoch cannot be reclaimed, even if a new projection would score higher.
    bool admit(const Matrix &m, Buffer &reuse_buffer) {
        if (m.bytes() > available())
            return false;
        if (opt.prompt_residency && w.timing.collecting_prefill && !preferred.contains(m.offset))
            return false;
        if (used + m.bytes() <= available())
            return true;
        if (dense)
            return false;
        const auto incoming = reuse.score(m.offset, m.bytes(), available());
        // Only consider old entries. A completed result download fences every
        // earlier epoch. A miss never recycles a live projection.
        const double margin=1.+3.*double(m.bytes())/available();
        auto victim=resident.end();
        double lowest=101;
        size_t examined=0;
        for(auto it=resident.rbegin();it!=resident.rend() && examined<32;++it,++examined) {
            if(it->epoch==epoch || it->bytes!=m.bytes())continue;
            if(opt.prompt_residency && preferred.contains(it->offset))continue;
            double score=reuse.score(it->offset,it->bytes,available());
            if(score<lowest && margin*score<=incoming) {
                lowest=score;
                victim=std::prev(it.base());
                if(score==0)break;
            }
        }
        if(victim==resident.end()) {
            ++protected_hits;
            return false;
        }
        reuse_buffer=std::move(victim->ptr);
        used-=victim->bytes;
        index.erase(victim->offset);
        resident.erase(victim);
        ++evictions;
        ++recycled;
        return true;
    }
    void *find(const Matrix &m) {
        auto i=index.find(m.offset);
        if(i==index.end() || i->second->bytes!=m.bytes())return nullptr;
        resident.splice(resident.begin(),resident,i->second);
        return resident.front().ptr.get();
    }
    void upload(void *dst, const void *src, size_t n, int slot = -1) {
        if (pipeline) {
            auto start = weights::clock_ms();
            pipeline->copy(dst, src, n, reader.slot_of(src), slot,
                           dense && opt.dynamic()); // Fixed RAM cache outlives pipeline.
            upload_wall += weights::clock_ms() - start;
            ++transfers;
            uploads += n;
            return;
        }
        auto start = weights::clock_ms();
        if (opt.profile)
            bhrama_cuda::profile(&baseline);
        bool ok = bhrama_cuda::upload_weight_tile(dst, src, n);
        if (opt.profile)
            bhrama_cuda::profile(nullptr);
        upload_wall += weights::clock_ms() - start;
        ++transfers;
        check(ok && !baseline.failed, "expert upload failed");
        uploads += n;
    }
#endif
    Expert bind(int layer, int id) const {
        const S p = "blk." + std::to_string(layer) + ".ffn_";
        const bool numbered = id >= 0 && w.has(p + "gate.0.weight");
        const bool packed = id >= 0 && !numbered;
        const S suffix = id < 0 ? "" : numbered ? "." + std::to_string(id) : "_exps";
        auto matrix = [&](S name) {
            auto key = p + name + suffix;
            auto &t = w.get(key + ".weight");
            check(!w.has(key + ".bias") && t.n_dims == (packed ? 3 : 2) &&
                      (!packed || (t.dims[2] == w.number("expert_count") && id < t.dims[2])) &&
                      t.ne0() <= 1048576 && t.ne1() <= 1048576 && t.row_bytes() <= reader.tile_bytes(),
                  "unsupported streamed projection " + key);
            size_t offset = t.data - w.file.raw_base();
            if (packed)
                offset += size_t(id) * t.ne1() * t.row_bytes();
            return Matrix{offset, size_t(t.ne1()), size_t(t.ne0()), t.row_bytes(), t.type};
        };
        Expert e{matrix("gate"), matrix("up"), matrix("down")};
        check(e[0].rows == e[1].rows && e[0].cols == e[1].cols && e[2].rows == e[0].cols &&
                  e[2].cols == e[0].rows,
              "invalid expert dimensions");
        for (auto &a : e)
            for (auto &b : e)
                check(&a == &b || a.offset > b.offset || b.offset - a.offset >= a.bytes(),
                      "overlapping projections");
        return e;
    }
    // GPU-resident experts already have a second cache. When host admission
    // repeatedly misses, stream directly into the staging slots. Sample one in
    // 64 requests so a changed route can restore host caching.
    template<class Consume>
    void gpu_source(const Matrix &m, Consume consume) {
#ifdef BHRAMA_USE_CUDA
        // Only on demand, after the last prefill read has retired. Reuse the
        // same two pinned leases. A slot must finish DMA before CPU reuse.
        if (opt.mapped_decode && !w.timing.collecting_prefill && pipeline && pool.data()) {
            reader.discard_hint();
            const size_t cap=reader.tile_bytes()/m.stride;
            check(cap && m.offset<=reader.file_size() && m.rows<=(reader.file_size()-m.offset)/m.stride,
                  "invalid mapped expert extent");
            for (size_t first=0;first<m.rows;first+=cap) {
                const auto n=std::min(cap,m.rows-first);
                size_t slot=mapped_serial++%2;
                pipeline->release_host(slot);
                auto dst=pool.data()+slot*reader.tile_bytes();
                auto tick=w.timing.decode_detail ? weights::clock_ms() : 0;
                std::memcpy(dst,w.file.raw_base()+m.offset+first*m.stride,n*m.stride);
                w.timing.stop(mapped_copy,tick);
                mapped_bytes+=n*m.stride;
                consume(first,n,static_cast<const uint8_t*>(dst));
            }
            return;
        }
#endif
        if (opt.adaptive_host && !dense && opt.dynamic()) {
            ++host_trials;
            if (host_trials>64 && cache.hits()*32 < host_trials && host_trials%64) {
                ++host_bypass;
                reader.rows(m.offset,m.stride,m.rows,consume);
                return;
            }
        }
        cache.project(reader,m.offset,m.stride,m.rows,consume);
    }
    // Cache full projections only when they fit. Remaining weights use bounded row tiles.
    void *prepare(const Matrix &m, bool hint) {
#ifdef BHRAMA_USE_CUDA
        if (opt.vram) {
            if (opt.dynamic() && !dense && !hint)
                reuse.demand(m.offset);
            auto tick=w.timing.start();
            auto found=find(m);
            w.timing.stop(w.timing.lookup,tick);
            if (auto ptr = found) {
                resident.front().epoch = epoch;
                if (!hint)
                    ++gpu_hits;
                return ptr;
            }
            if (!hint)
                ++misses;
            tick=w.timing.start();
            Buffer ptr;
            bool accepted=!opt.dynamic() || admit(m,ptr);
            w.timing.stop(w.timing.admission,tick);
            if (!accepted) {
                ++bypassed;
                return nullptr;
            }
            if (m.bytes() <= available()) {
                while (used + m.bytes() > available()) {
                    if (pipeline)
                        pipeline->drain();
                    used -= resident.back().bytes;
                    ++evictions;
                    index.erase(resident.back().offset);
                    resident.pop_back();
                }
                tick=w.timing.start();
                if(!ptr)ptr.reset(bhrama_cuda::alloc_weight_tile(m.bytes()));
                w.timing.stop(w.timing.allocation,tick);
                if (!ptr) {
                    require_allocation_fallback();
                    return nullptr;
                }
                auto fill = [&](size_t first, size_t n, const auto *data) {
                    upload(static_cast<uint8_t *>(ptr.get()) + first * m.stride, data, n * m.stride);
                };
                if (opt.dynamic() && dense)
                    reader.rows(m.offset, m.stride, m.rows, fill);
                else
                    gpu_source(m, fill);
                resident.push_front({m.offset, m.bytes(), std::move(ptr), epoch});
                index[m.offset]=resident.begin();
                used += m.bytes();
                high = std::max(high, used);
                return resident.front().ptr.get();
            }
        }
#endif
        if (hint && m.bytes() <= opt.ram)
            cache.project(reader, m.offset, m.stride, m.rows, [](auto, auto, auto) {});
        return nullptr;
    }
#ifdef BHRAMA_USE_CUDA
    void hint(const Matrix &m, int layer, int proj, int expert, int distance) {
        if (opt.mapped_decode && !w.timing.collecting_prefill && pipeline && pool.data()) return;
        if (!opt.predictive() || !pipeline || cache.contains(m.offset))
            return;
        if(index.contains(m.offset))return;
        weights::TilePlan plan{m.offset, m.stride, m.rows, m.cols, 0, layer, proj, expert};
        plan.confidence = 1; // Expert hints are issued only after routing.
        auto now = weights::clock_ms();
        plan = predictor.plan(plan, now, distance);
        // Only issue deterministic ranges. Never acquire a busy DMA slot for a hint.
        if (proj == 0 && layer_ms > 0 && expert < 0)
            plan.due = now + layer_ms;
        if (!pipeline->host_ready(0) || (opt.budget && opt.budget->kv.load()) ||
            (proj == 0 && expert < 0 && layer_ms > 0 && plan.slack() < now + predictor.margin)) {
            ++deferrals;
            return;
        }
        reader.predict(plan);
    }
    void gpu_project(Matrix m, const Buffer &src, const Buffer &dst, int layer, int batch = 1) {
        auto layer_start=w.timing.start();
        auto start=opt.measure && in_expert ? weights::clock_ms() : 0;
        auto prior_misses=misses;
        struct LoadObservation {
            weights::LatencyHistogram &hist;
            size_t &misses, prior;
            double start;
            ~LoadObservation(){if(start && misses>prior) hist.add(weights::clock_ms()-start);}
        } observation{expert_load,misses,prior_misses,start};
        size_t base = 0;
        auto launch = [&](void *ptr, size_t first, size_t n) {
            // CUDA's output row stride equals n. Only full matrices can be batched.
            if (batch > 1 && (base || first || n != m.rows))
                throw std::runtime_error("split batched projection");
            if (opt.profile)
                bhrama_cuda::profile(&baseline);
            auto submit = w.timing.decode_detail ? weights::clock_ms() : 0;
            bool ok = bhrama_cuda::matmul_vec_device(ptr, int(m.type), n, m.cols, m.stride,
                                                     static_cast<float *>(src.get()),
                                                     static_cast<float *>(dst.get()) + base + first, batch);
            if (submit) w.timing.stop(w.timing.per_layer[layer].expert_launch,submit);
            if (opt.profile)
                bhrama_cuda::profile(nullptr);
            check(ok && !baseline.failed, "expert CUDA GEMV");
            ++kernels;
        };
        auto run = [&](void *ptr, size_t first, size_t rows, int slot = -1) {
            auto f = [&] { launch(ptr, first, rows); };
            if (pipeline)
                pipeline->gemv(f, slot);
            else
                f();
        };
        // Fill the tail of the dense partition once, on a whole-row boundary.
        if (dense && opt.mode == WeightMode::Full && !prefix_rows && !resident.empty() &&
            m.bytes() > available() - used && available() - used >= m.stride && !find(m)) {
            auto prefix = m;
            prefix.rows = (available() - used) / m.stride;
            if (prepare(prefix, false)) {
                prefix_key = m.offset;
                prefix_rows = prefix.rows;
                --misses; // count this matrix once via its streamed suffix
            }
        }
        if (prefix_rows && m.offset == prefix_key) {
            auto prefix = m;
            prefix.rows = prefix_rows;
            auto ptr = find(prefix);
            check(ptr && prefix_rows < m.rows, "invalid resident prefix");
            run(ptr, 0, prefix_rows);
            base = prefix_rows;
            m.offset += prefix.bytes();
            m.rows -= base;
        }
        if (auto ptr = prepare(m, false))
            run(ptr, 0, m.rows);
        else
            gpu_source(m, [&](size_t first, size_t n, const auto *data) {
                size_t cap = reader.tile_bytes() / m.stride;
                for (size_t i = 0; i < n; i += cap) {
                    size_t rows = std::min(cap, n - i);
                    int slot = alternate ? int(serial++ % 2) : 0;
                    auto ptr = slot ? alternate.get() : tile.get();
                    upload(ptr, data + i * m.stride, rows * m.stride, slot);
                    run(ptr, first + i, rows, slot);
                }
            });
        w.timing.stop_layer(layer,Weights::Timings::LayerField::expert_projection_wall,layer_start);
        if(layer_start && layer>=0 && size_t(layer)<w.timing.per_layer.size())
            ++w.timing.per_layer[size_t(layer)].expert_projection_calls;
    }
#endif
    V project(const Matrix &m, const V &input) {
        check(input.size() == m.cols, "bad streamed projection input");
        V out(m.rows);
        auto compute=[&](size_t first, size_t n, const auto *data) {
            w.pool.parallel_for(n, [&](int64_t i, int64_t end) {
                for (; i < end; ++i)
                    out[first + i] = dot(data + i * m.stride, m.type, input.data(), m.cols);
            });
        };
        if(mapped) {
            planner.mapped_bytes+=m.bytes();
            compute(0,m.rows,w.file.raw_base()+m.offset);
        } else if(opt.mode==WeightMode::Full && opt.adaptive_host && in_expert &&
                  cache.evictions()>128 && cache.hits()*2<cache.misses() &&
                  !cache.contains(m.offset) && (++host_trials%32)) {
            ++host_bypass;
            reader.rows(m.offset,m.stride,m.rows,compute);
        } else cache.project(reader,m.offset,m.stride,m.rows,compute);
        return out;
    }

  public:
    Hybrid(Weights &a, const S &path, StreamOptions options)
        : w(a), opt(options),
#ifdef BHRAMA_USE_CUDA
          pool(opt.staging, opt.pinned()),
          reader(path, opt.staging, opt.measure || opt.profile || opt.predictive(), pool.data()),
#else
          reader(path, opt.staging, opt.measure || opt.profile || opt.predictive()),
#endif
          cache(opt.ram, opt.dynamic() && !w.has("blk.0.ffn_gate_inp.weight")
                             ? weights::ProjectionCache::Policy::Fixed
                             : weights::ProjectionCache::Policy::Lru) {
        predictor.margin = opt.margin;
        if (opt.predictive())
            reader.coordinate({}, &predictor);
        check(w.shards.empty() && w.file.file_size() == reader.file_size(), "streaming requires one GGUF");
        check(w.arch == "llama" || w.arch == "mixtral" || w.arch == "qwen3moe" || w.arch == "mistral",
              "hybrid mode requires a supported SwiGLU model");
        auto free=ExecutionPlanner::free_host();
        mapped=opt.placement==Placement::Mapped || (opt.placement==Placement::Auto &&
            ExecutionPlanner::allow_mapping(w.arch=="qwen3moe"?reader.file_size()/2:reader.file_size(),free,opt.limit.host));
        if(opt.placement!=Placement::Fixed)
            std::cerr<<"planner arch="<<w.arch<<" layers="<<w.number("block_count")
                     <<" experts="<<w.number("expert_count")<<" active="<<w.number("expert_used_count")
                     <<" width="<<w.number("embedding_length")<<" heads="<<w.number("attention.head_count")
                     <<" logical_threads="<<std::thread::hardware_concurrency()<<" avx2_fma="<<supports_avx2_fma()
                     <<" avx512_mask="<<avx512_features()<<" file_bytes="<<reader.file_size()<<" free_host="<<free<<" mapped="<<mapped
                     <<" gpu_budget="<<opt.vram<<" policy=measured_chain_latency\n";
        if (!opt.vram)
            return;
#ifdef BHRAMA_USE_CUDA
        check(opt.vram >= reader.tile_bytes() && bhrama_cuda::init(nullptr, nullptr, nullptr, 0),
              "invalid CUDA budget or device");
        dense = !w.has("blk.0.ffn_gate_inp.weight");
        scratch = reader.tile_bytes();
        tile = allocate(scratch);
        if (opt.mode == WeightMode::Full && opt.vram >= 2 * scratch) {
            alternate.reset(bhrama_cuda::alloc_weight_tile(scratch));
            if (alternate)
                scratch *= 2;
            else
                require_allocation_fallback();
        }
        if ((opt.measure || opt.mode >= WeightMode::Async) && !opt.profile) {
            try {
                pipeline = std::make_unique<weights::WeightPipeline>(predictor, opt.mode >= WeightMode::Async,
                                                                     opt.budget.get());
            } catch (const std::runtime_error &) {
                cudaGetLastError();
                std::cerr << "Weight event setup unavailable, using synchronous uploads\n";
            }
            if (pipeline)
                reader.coordinate([this](size_t i) { pipeline->release_host(i); },
                                  opt.predictive() ? &predictor : nullptr);
        }
        x = allocate(1048576 * sizeof(float));
        y = allocate(1048576 * sizeof(float));
        z = allocate(1048576 * sizeof(float));
#else
        throw std::runtime_error("CUDA requested on CPU-only build");
#endif
    }
    ~Hybrid() {
        if (worker.valid())
            worker.wait();
        if (loader.joinable()) {
            {
                std::lock_guard lock(mutex);
                stopping = true;
            }
            event.notify_one();
            loader.join();
        }
    }
    void predict(int layer) {
        finish();
        issued.clear();
        if(mapped && !opt.vram)return;
#ifdef BHRAMA_USE_CUDA
        if (opt.dynamic() && pipeline) {
            start_layer = weights::clock_ms();
            if (!dense) {
                // Protect recent experts without letting a wrong route hold the reader.
                if (opt.predict && history.contains(layer)) {
                    for (int id : history.at(layer)) {
                        issued.push_back(id);
                        ++predicted;
                        for (auto &m : bind(layer, id))
                            reuse.anticipate(m.offset, 3 * history.at(layer).size());
                    }
                }
                return;
            }
        }
        if (dense && opt.predictive() && pipeline) {
            auto e = bind(layer, -1);
            hint(e[0], layer, 0, -1, 1);
            return;
        }
#endif
        if (!opt.predict || !history.contains(layer))
            return;
        if (!loader.joinable())
            loader = std::thread([this] { service(); });
        std::lock_guard lock(mutex);
        demand_ready = false;
        job = std::packaged_task<void()>([this, layer] {
            auto before = reader.delivered_bytes();
            size_t budget = opt.ram;
#ifdef BHRAMA_USE_CUDA
            if (opt.vram)
                budget = available();
#endif
            for (int id : history.at(layer)) {
                auto e = bind(layer, id);
                size_t bytes = e[0].bytes() + e[1].bytes() + e[2].bytes();
                if (bytes > budget)
                    continue;
                budget -= bytes;
                bool started = false;
                for (auto &m : e) {
                    // A submitted projection owns its buffers through completion.
                    // Never make the router wait for the remaining unstarted hints.
                    if (opt.predictive() && demand_ready.load()) {
                        ++skipped_projections;
                        continue;
                    }
                    if (!started) {
                        issued.push_back(id);
                        ++predicted;
                        started = true;
                    }
                    prepare(m, true);
                }
            }
#ifdef BHRAMA_USE_CUDA
            if (pipeline)
                pipeline->drain();
#endif
            speculative_bytes += reader.delivered_bytes() - before;
        });
        worker = job.get_future();
        event.notify_one();
    }
    void finish() {
        if (worker.valid())
            worker.get();
    }
    void observe(int layer, const std::vector<int> &actual) {
        demand_ready = true;
        finish();
        if (!opt.predict)
            return;
        auto &old = history[layer];
        for (int id : issued)
            if (std::find(actual.begin(), actual.end(), id) != actual.end())
                ++matched;
#ifdef BHRAMA_USE_CUDA
        if (opt.dynamic() && pipeline && !dense) {
            for (int id : issued)
                if (std::find(actual.begin(), actual.end(), id) == actual.end()) {
                    for (auto &m : bind(layer, id))
                        reuse.cancel(m.offset);
                    skipped_projections += 3;
                }
            for (int id : actual)
                for (auto &m : bind(layer, id))
                    reuse.anticipate(m.offset, 3 * actual.size());
            if (!actual.empty() && opt.placement==Placement::Fixed)
                hint(bind(layer, actual.front())[0], layer, 0, actual.front(), 1);
        }
#endif
        old = actual;
    }
    // Limit retained prompt experts to a fair share of the usable cache per
    // layer. Unselected weights still execute through the bounded tile path.
    void plan_residency(int layer, std::span<const size_t> offsets) {
#ifdef BHRAMA_USE_CUDA
        if (!opt.prompt_residency) return;
        size_t remaining = available() / w.number("block_count");
        std::vector<int> ids;
        for (size_t i=0; i+1<offsets.size(); ++i)
            if (offsets[i+1] > offsets[i]) ids.push_back(int(i));
        auto count = [&](int id) { return offsets[id+1]-offsets[id]; };
        std::stable_sort(ids.begin(), ids.end(), [&](int a,int b) { return count(a)>count(b); });
        for (int id : ids) {
            auto matrices = bind(layer,id);
            size_t bytes = matrices[0].bytes()+matrices[1].bytes()+matrices[2].bytes();
            if (bytes > remaining) continue;
            remaining -= bytes;
            for (const auto &m : matrices) preferred.insert(m.offset);
        }
#endif
    }
    // Borrow x/y between completed expert groups. A single bounded weight buffer
    // holds the current attention matrix, never an entire layer.
    static constexpr size_t projection_budget = 16ull << 20;
    V prompt_projection(const S &name, const V &inputs, size_t rows, size_t cols, size_t outputs) {
#ifdef BHRAMA_USE_CUDA
        const auto &m = w.get(name + ".weight");
        check(opt.vram && rows && cols && outputs && inputs.size() == rows*cols &&
              m.n_dims == 2 && m.ne0() == cols && m.ne1() == outputs &&
              !w.has(name + ".bias") && m.row_bytes() <= projection_budget / outputs &&
              bhrama_cuda::supports_ggml_type(int(m.type)), "unsupported CUDA prompt projection " + name);
        const size_t capacity = 1048576 / std::max(cols, outputs);
        check(capacity && rows <= 67108864 / outputs, "invalid projection size");
        const size_t bytes = m.row_bytes() * outputs;
        Buffer matrix(bhrama_cuda::alloc_and_upload(m.data, bytes));
        check(bool(matrix), "CUDA prompt projection allocation or upload failed");
        V result(rows * outputs);
        for (size_t i = 0; i < rows; i += capacity) {
            size_t count = std::min(capacity, rows - i);
            check(bhrama_cuda::upload(x.get(), inputs.data() + i*cols, count*cols) &&
                  bhrama_cuda::matmul_vec_device(matrix.get(), int(m.type), outputs, cols, m.row_bytes(),
                      static_cast<float *>(x.get()), static_cast<float *>(y.get()), int(count)) &&
                  bhrama_cuda::download(result.data() + i*outputs, y.get(), count*outputs),
                  "CUDA prompt projection failed");
            ++projection_launches;
        }
        projection_h2d += bytes + inputs.size()*sizeof(float);
        projection_d2h += result.size()*sizeof(float);
        return result;
#else
        throw std::runtime_error("CUDA prompt projections require a CUDA build");
#endif
    }
    // Keep the existing x/y/z allocations and the one-row fallback for split matrices.
    size_t expert_batch_limit(int layer, int id) const {
        if (!opt.vram || opt.placement != Placement::Fixed || opt.fused_moe_gate_up)
            return 1;
        auto matrices = bind(layer, id);
        size_t limit = 1048576;
        for (const auto &m : matrices) {
            if (m.bytes() > reader.tile_bytes()) return 1;
            limit = std::min(limit, size_t(1048576) / std::max(m.rows, m.cols));
        }
        return limit;
    }
    void mark_prefilled(int count) {
#ifdef BHRAMA_USE_CUDA
        if (!opt.vram) return;
        prompt = {gpu_hits, misses, evictions, uploads, kernels, gpu_rows, gpu_batches};
        steps.reserve(count);
#endif
    }
    void record_decode_step() {
#ifdef BHRAMA_USE_CUDA
        if (opt.vram)
            steps.push_back({gpu_hits, misses, evictions, uploads, kernels, gpu_rows, gpu_batches});
#endif
    }
    // Retire event pairs only after the existing blocking result download.
    // The default stream can have other work between expert GEMVs.
    void record_boundary(int layer, int sign) {
#ifdef BHRAMA_USE_CUDA
        if (!w.timing.decode_detail || !pipeline || dense || opt.placement!=Placement::Fixed) return;
        finish();
        pipeline->drain();
        auto &s = pipeline->stats;
        auto &r = w.timing.per_layer[layer];
        r.lookup += sign * w.timing.lookup;
        r.gemv += sign * s.compute;
        r.fence += sign * s.fence;
        r.gap += sign * s.gap;
        r.weight_copy += sign * s.copy;
        r.read_wait += sign * reader.stats().wait_ms;
        r.read_service += sign * reader.stats().read_ms;
        r.read_queue += sign * reader.stats().queue_ms;
        r.mapped_copy += sign * mapped_copy;
        r.hits += sign * gpu_hits;
        r.misses += sign * misses;
        r.evicted += sign * evictions;
        r.uploaded += sign * uploads;
        r.launches += sign * kernels;
#endif
    }
    // Return a compact set of fully resident routes. No cache admission is
    // allowed between gathering these addresses and the result download.
    bool grouped_decode_enabled() const { return opt.group_decode && !w.timing.collecting_prefill; }
    template<class Slots, class Indices>
    void run_resident(int layer, const V &input, const Slots &slots, const Indices &ids,
                      std::array<int,8> &offsets) {
        offsets.fill(-1);
#ifdef BHRAMA_USE_CUDA
        if (!grouped_decode_enabled() || slots.size()>8 || !pipeline) return;
        std::array<Expert,8> group{};
        std::array<size_t,8> order{};
        size_t n=0;
        for (size_t j=0;j<slots.size();++j) {
            auto e=bind(layer,int(ids[slots[j]]));
            if (e[0].cols!=input.size() || e[0].cols>1048576/slots.size() ||
                e[0].rows>1048576/slots.size()) return;
            bool ready=true;
            for (int p=0;p<3;++p) {
                const auto &m=e[p];
                auto it=index.find(m.offset);
                if (it==index.end() || it->second->bytes!=m.bytes()) { ready=false;break; }
                if (n && (m.rows!=group[0][p].rows || m.cols!=group[0][p].cols ||
                          m.stride!=group[0][p].stride || m.type!=group[0][p].type)) return;
            }
            if (ready) { order[n]=j; group[n++]=e; }
        }
        if (n<2) return;
        in_expert=true;
        routed_outputs.resize(n*input.size());
        bhrama_cuda::ExpertMatrices matrices[3]{};
        for (size_t i=0;i<n;++i) {
            offsets[order[i]]=int(i);
            for (int p=0;p<3;++p) {
                auto ptr=prepare(group[i][p],false);
                check(ptr!=nullptr,"resident decode projection disappeared");
                matrices[p].weights[i]=ptr;
            }
        }
        auto *dx=static_cast<float*>(x.get()), *dy=static_cast<float*>(y.get()), *dz=static_cast<float*>(z.get());
        auto *detail=w.timing.decode_detail ? &w.timing.per_layer[layer] : nullptr;
        auto tick=detail ? weights::clock_ms() : 0;
        check(bhrama_cuda::upload(dx,input.data(),input.size()),"routed activation upload");
        if (detail) w.timing.stop(detail->input_upload,tick);
        auto project_group=[&](int p,const float *src,float *dst) {
            auto start=w.timing.start();
            const auto &m=group[0][p];
            pipeline->gemv([&] {
                auto launch=detail ? weights::clock_ms() : 0;
                check(bhrama_cuda::routed_gemv_device(matrices[p],int(n),int(m.type),int(m.rows),int(m.cols),
                                                       m.stride,src,dst,p!=2),"routed GEMV failed");
                if (detail) w.timing.stop(detail->expert_launch,launch);
            });
            w.timing.stop_layer(layer,Weights::Timings::LayerField::expert_projection_wall,start);
            if (start) ++w.timing.per_layer[layer].expert_projection_calls;
        };
        project_group(0,dx,dy);
        project_group(1,dx,dz);
        tick=detail ? weights::clock_ms() : 0;
        check(bhrama_cuda::silu_mul_device(dy,dz,n*group[0][0].rows),"routed SwiGLU failed");
        if (detail) w.timing.stop(detail->expert_launch,tick);
        project_group(2,dy,dx);
        tick=w.timing.start();
        check(bhrama_cuda::download(routed_outputs.data(),dx,routed_outputs.size()),"routed output download");
        w.timing.stop(w.timing.download,tick);
        w.timing.stop_layer(layer,Weights::Timings::LayerField::expert_output_download,tick);
        ++epoch;
        planner.gpu+=n;
        kernels+=4;
        if (opt.measure) {
            gpu_rows+=n;
            ++gpu_batches;
            grouped_rows+=n;
            ++grouped_calls;
        }
#endif
    }
    const float *routed_row(size_t row, size_t width) const {
        return routed_outputs.data()+row*width;
    }
    V execute(int layer, int id, const V &input, int batch = 1) {
        in_expert=id>=0;
        auto expert_start = opt.measure && id>=0 ? weights::clock_ms() : 0;
        struct Observe {
            weights::LatencyHistogram &hist;
            double start;
            ~Observe(){if(start) hist.add(weights::clock_ms()-start);}
        } observe{expert_latency,expert_start};
        finish();
        auto e = bind(layer, id);
        check(batch > 0 && input.size() == size_t(batch) * e[0].cols &&
              (batch == 1 || size_t(batch) <= expert_batch_limit(layer, id)), "bad streamed input shape");
        ChainCosts* costs=nullptr;
        unsigned missing=0;
        double decision_start=0;
#ifdef BHRAMA_USE_CUDA
        bool gpu=opt.vram!=0;
        if(opt.placement==Placement::Auto && gpu && id>=0) {
            for(auto &m:e)missing+=!index.contains(m.offset);
            costs=&planner.costs[{e[0].rows,e[0].cols,size_t(e[0].type),size_t(e[1].type),
                                  size_t(e[2].type),e[0].bytes(),e[2].bytes()}];
            bool supported=std::all_of(e.begin(),e.end(),[](const Matrix &m) {
                return bhrama_cuda::supports_ggml_type(int(m.type));
            });
            gpu=costs->select(missing,supported);
            decision_start=weights::clock_ms();
        }
        if (gpu) {
            ++planner.gpu;
            if (opt.measure) {
                gpu_rows += batch;
                ++gpu_batches;
                max_gpu_batch = std::max(max_gpu_batch, size_t(batch));
            }
            auto activation_start = w.timing.decode_detail ? weights::clock_ms() : 0;
            check(bhrama_cuda::upload(x.get(), input.data(), input.size()), "expert input upload");
            if (activation_start) w.timing.stop(w.timing.per_layer[layer].input_upload,activation_start);
            if (start_layer > 0) {
                weights::BhramaWeightPredictor::sample(layer_ms, weights::clock_ms() - start_layer);
                start_layer = 0;
            }
            bool fused = opt.fused_moe_gate_up &&
                         bhrama_cuda::supports_ggml_type(int(e[0].type)) &&
                         bhrama_cuda::supports_ggml_type(int(e[1].type));
            void *gate = nullptr, *up = nullptr;
            if (fused) {
                auto projection_start = w.timing.start();
                gate = prepare(e[0], false);
                hint(e[1], layer, 1, id, 1);
                up = prepare(e[1], false);
                fused = gate && up;
                if (fused) {
                    hint(e[2], layer, 2, id, 1);
                    auto launch = [&] {
                        check(bhrama_cuda::moe_gate_up_silu_device(
                                  gate, int(e[0].type), up, int(e[1].type),
                                  int64_t(e[0].rows), int64_t(e[0].cols), e[0].stride, e[1].stride,
                                  static_cast<const float *>(x.get()), nullptr, 1,
                                  static_cast<float *>(y.get())),
                              "CUDA fused expert gate/up failed");
                    };
                    if (pipeline)
                        pipeline->gemv(launch);
                    else
                        launch();
                    ++kernels;
                    ++fused_gate_up_calls;
                    w.timing.stop_layer(layer, Weights::Timings::LayerField::expert_projection_wall,
                                        projection_start);
                    if (projection_start && layer >= 0 && size_t(layer) < w.timing.per_layer.size())
                        w.timing.per_layer[size_t(layer)].expert_projection_calls += 2;
                }
            }
            if (!fused) {
                gpu_project(e[0], x, y, layer, batch);
                hint(e[1], layer, 1, id, 1);
                gpu_project(e[1], x, z, layer, batch);
                hint(e[2], layer, 2, id, 1);
                auto submit = w.timing.decode_detail ? weights::clock_ms() : 0;
                check(bhrama_cuda::silu_mul_device(static_cast<float *>(y.get()), static_cast<float *>(z.get()),
                                                   e[0].rows * batch),
                      "CUDA SwiGLU failed");
                if (submit) w.timing.stop(w.timing.per_layer[layer].expert_launch,submit);
                ++kernels;
            }
            gpu_project(e[2], y, x, layer, batch);
            if (dense && opt.predictive() && layer + 1 < w.number("block_count") && predictor.horizon(2) > 1)
                hint(bind(layer + 1, -1)[0], layer + 1, 0, -1, 2);
            V output(e[2].rows * batch);
            auto tick=w.timing.start();
            check(bhrama_cuda::download(output.data(), x.get(), output.size()), "expert result download");
            w.timing.stop(w.timing.download,tick);
            w.timing.stop_layer(layer,Weights::Timings::LayerField::expert_output_download,tick);
            ++epoch;
            if(costs)costs->gpu[missing].add(weights::clock_ms()-decision_start);
            return output;
        }
#endif
        V gate = project(e[0], input), up = project(e[1], input);
        for (size_t i = 0; i < gate.size(); ++i)
            gate[i] = silu(gate[i]) * up[i];
        auto result=project(e[2], gate);
        ++planner.cpu;
        if(costs)costs->cpu.add(weights::clock_ms()-decision_start);
        return result;
    }
    void report() {
        finish();
        reader.discard_hint();
#ifdef BHRAMA_USE_CUDA
        if (pipeline)
            pipeline->drain();
        if (opt.measure) {
            std::cerr << "projection h2d=" << projection_h2d << " d2h=" << projection_d2h
                      << " kernels=" << projection_launches << "\n";
            auto previous = prompt;
            for (size_t i = 0; i < steps.size(); ++i) {
                auto current = steps[i];
                std::cerr << "expert_step index=" << i+1 << " hits=" << current.hits-previous.hits
                          << " misses=" << current.misses-previous.misses
                          << " evictions=" << current.evictions-previous.evictions
                          << " h2d=" << current.uploaded-previous.uploaded
                          << " kernels=" << current.launches-previous.launches << "\n";
                previous = current;
            }
            std::cerr << "expert_prefill rows=" << prompt.rows << " batches=" << prompt.batches
                      << " preferred=" << preferred.size()
                      << " max_batch=" << max_gpu_batch << " hits=" << prompt.hits
                      << " misses=" << prompt.misses << " evictions=" << prompt.evictions
                      << " h2d=" << prompt.uploaded << " kernels=" << prompt.launches << "\n"
                      << "expert_decode rows=" << gpu_rows-prompt.rows << " batches=" << gpu_batches-prompt.batches
                      << " grouped_rows=" << grouped_rows << " grouped_calls=" << grouped_calls
                      << " mapped_bytes=" << mapped_bytes
                      << " hits=" << gpu_hits-prompt.hits << " misses=" << misses-prompt.misses
                      << " evictions=" << evictions-prompt.evictions << " h2d=" << uploads-prompt.uploaded
                      << " kernels=" << kernels-prompt.launches << "\n";
        }
        auto t = pipeline ? pipeline->stats : weights::TransferStats{};
        std::cerr << "pipeline pinned=" << pool.bytes() << " pageable=" << opt.staging - pool.bytes()
                  << " bypassed=" << bypassed << " protected_bypass=" << protected_hits
                  << " deferred=" << deferrals << " prefix_rows=" << prefix_rows << " layer_ms=" << layer_ms
                  << " pinned_alloc_ms=" << pool.elapsed() << " scratch=" << scratch << " copy_ms=" << t.copy
                  << " gemv_ms=" << t.compute << " overlap_ms=" << t.overlap << " fence_ms=" << t.fence
                  << " weight_gap_ms=" << t.blocked << " completion_ms=" << t.completion
                  << " stalls=" << t.stalls << " copy_peak=" << t.peak << " event_path=" << bool(pipeline)
                  << "\n";
#endif
        if(opt.placement!=Placement::Fixed) {
            std::cerr<<"placement cpu_chains="<<planner.cpu<<" gpu_chains="<<planner.gpu
                     <<" mapped_weight_bytes="<<planner.mapped_bytes<<"\n";
            for(auto &[shape,c]:planner.costs)
                std::cerr<<"cost rows="<<shape[0]<<" cols="<<shape[1]<<" type="<<shape[2]
                         <<" cpu_ms="<<c.cpu.ms<<" resident_ms="<<c.gpu[0].ms<<" cold_ms="<<c.gpu[3].ms<<"\n";
        }
        auto &p = predictor;
        std::cerr << "forecast expert_skipped=" << skipped_projections << " weight_attempts=" << p.attempts
                  << " weight_accepted=" << p.accepted << " weight_useful=" << p.useful
                  << " weight_late=" << p.late << " weight_cancelled=" << p.cancelled
                  << " weight_unused=" << p.discarded + p.cancelled
                  << " duplicates_suppressed=" << p.duplicates << " predicted_tiles=" << p.tiles
                  << " tiles_late=" << p.tile_late << " weight_missed=" << p.missed
                  << " weight_accuracy=" << (p.accepted ? double(p.useful) / p.accepted : 0) << "\n";
        auto r = reader.stats();
        auto print_hist=[](const char *name,const weights::LatencyHistogram &hist){
            std::cerr << " " << name << "_count=" << hist.count()
                      << " " << name << "_p50_ms=" << hist.percentile(.50)
                      << " " << name << "_p95_ms=" << hist.percentile(.95);
        };
        std::cerr << "io_metrics";
        print_hist("file_read",reader.read_latency());
        print_hist("queue",reader.queue_latency());
        print_hist("read_wait",reader.demand_wait());
        print_hist("staging_wait",reader.staging_wait());
        print_hist("expert_service",expert_latency);
        print_hist("expert_projection_load_submit",expert_load);
        std::cerr << " host_hits=" << cache.hits() << " host_misses=" << cache.misses()
                  << " host_evictions=" << cache.evictions() << " host_admission_bypass=" << host_bypass
                  << " physical_bytes_available=0 physical_read_bytes=unavailable\n";
        std::cerr << "weight requested=" << r.requested << " read_ops=" << reader.reads()
                  << " repeated=" << r.repeat
                  << " service_MBps=" << (r.read_ms ? reader.delivered_bytes() / r.read_ms / 1000 : 0)
                  << " io_ms=" << r.read_ms << " io_wait_ms=" << r.wait_ms << " io_queue_ms=" << r.queue_ms
                  << " alloc_ms=" << r.allocation_ms << " staging_peak=" << r.peak
                  << " slot_reuse=" << r.reused << " callback_overlap_ms=" << r.callback_overlap_ms
                  << " host_cached=" << cache.used()
#ifdef BHRAMA_USE_CUDA
                  << " gpu_hit_ratio=" << (gpu_hits + misses ? double(gpu_hits) / (gpu_hits + misses) : 0)
                  << " recycled=" << recycled << " gpu_misses=" << misses << " evicted=" << evictions << " copies=" << transfers
                  << " upload_wall_ms=" << upload_wall << " profile_copy_ms=" << baseline.upload_ms
                  << " profile_sync_ms=" << baseline.wait_ms << " profile_gemv_ms=" << baseline.kernel_ms
#endif
                  << "\n";
        std::cerr << "stream bytes=" << reader.delivered_bytes() << " ram_hits=" << cache.hits()
                  << " predicted=" << predicted << " matched=" << matched
                  << " prefetch_bytes=" << speculative_bytes << " gpu_hits=" << gpu_hits
                  << " gpu_upload=" << uploads << " gpu_peak_cached=" << high << " cuda_kernels=" << kernels
                  << " fused_gate_up=" << fused_gate_up_calls
                  << "\n";
    }
};
} // namespace bhrama::native
