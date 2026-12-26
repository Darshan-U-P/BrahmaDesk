#include "flash_kv.hpp"
#ifdef BHRAMA_USE_CUDA
#include "pipeline.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>

namespace bhrama::flash_kv {

FlashKVCacheStorage::FlashKVCacheStorage(BhramaFlashKVConfig cfg) : cfg_(std::move(cfg)) {
    if (!cfg_.vram_budget_bytes) cfg_.vram_budget_bytes = 256ull << 20;
    if (cfg_.block_size_tokens <= 0) cfg_.block_size_tokens = 16;
    if (cfg_.cache_directory.empty()) {
        cfg_.cache_directory = std::filesystem::temp_directory_path() / "bhrama_flash_kv_default";
    }
}

FlashKVCacheStorage::~FlashKVCacheStorage() {
    reset();
}

bool FlashKVCacheStorage::valid_pos(int layer, int pos) const noexcept {
    return initialized_ && layer >= 0 && layer < n_layer_ && pos >= 0 && pos < max_seq_;
}

int32_t FlashKVCacheStorage::block_start_for(int pos) const noexcept {
    return (pos / cfg_.block_size_tokens) * cfg_.block_size_tokens;
}

bool FlashKVCacheStorage::initialize(int n_layer, int max_seq_len, int kv_dim) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (cfg_.enable_prefetch && (cfg_.prefetch_inflight <= 0 || cfg_.prediction.minimum > cfg_.prediction.maximum))
        return false;
    if (n_layer <= 0 || max_seq_len <= 0 || kv_dim <= 0) return false;

    // Clean up any previous state
    if (initialized_) {
        stop_predictions();
        eviction_mgr_.reset();
#ifdef BHRAMA_USE_CUDA
        if (attention_tx_) attention_tx_->shutdown();
        attention_tx_.reset();
        attention_n_heads_ = attention_n_kv_heads_ = attention_head_dim_ = 0;
        if (cuda_tx_) cuda_tx_->shutdown();
        device_blocks_.clear();
        cuda_tx_.reset();
#endif
        if (block_mgr_) block_mgr_->clear();
        if (ssd_) ssd_->shutdown();
        block_mgr_.reset();
        tier_mgr_.reset();
        ssd_.reset();
        initialized_ = false;
    }

    n_layer_ = n_layer;
    max_seq_ = max_seq_len;
    kv_dim_  = kv_dim;

    KVBlockConfig bcfg{};
    bcfg.block_tokens = cfg_.block_size_tokens;
    bcfg.kv_dim       = kv_dim_;
    bcfg.elem_bytes   = sizeof(float);
    block_mgr_ = std::make_unique<KVBlockManager>(bcfg);

    MemoryTierConfig tcfg{};
    tcfg.vram_budget_bytes        = cfg_.vram_budget_bytes;
    tcfg.ram_budget_bytes         = cfg_.ram_budget_bytes;
    tcfg.ssd_budget_bytes         = cfg_.ssd_budget_bytes;
    tcfg.enable_automatic_tiering = true;
    tcfg.enable_lru_eviction      = cfg_.enable_lru_eviction;
    tier_mgr_ = std::make_unique<MemoryTierManager>(tcfg);

#ifdef BHRAMA_USE_CUDA
    counters_ = {};
    ranking_.clear();
    if(cfg_.selection!=Selection::Exact) ranking_.resize(n_layer_);
    // CUDA is optional for FlashKV. Keep RAM/SSD operational if initialization fails.
    if (cfg_.allow_cuda) {
        cuda_tx_ = std::make_unique<CUDATransferEngine>();
        CUDATransferConfig xcfg{};
        xcfg.vram_budget_bytes = cfg_.vram_budget_bytes;
        if (!cuda_tx_->initialize(xcfg)) cuda_tx_.reset();
    }
#endif

    extra_ = {};
    scheduler_ = {};
    history_ = {};
    gpu_ms_ = previous_h2d_ = 0;
    previous_bytes_ = 0;
    ssd_ = std::make_unique<SSDStorageBackend>();
    if (!ssd_->initialize(cfg_.cache_directory)) {
#ifdef BHRAMA_USE_CUDA
        cuda_tx_.reset();
#endif
        block_mgr_.reset();
        tier_mgr_.reset();
        ssd_.reset();
        return false;
    }

    eviction_mgr_ = std::make_unique<EvictionManager>(*block_mgr_, *tier_mgr_, *ssd_);
    if (cfg_.enable_prefetch) {
        io_ = std::make_unique<AsyncIOScheduler>(*ssd_);
        if (io_->initialize()) {
            CUDATransferEngine* tx = nullptr;
#ifdef BHRAMA_USE_CUDA
            tx = cuda_tx_.get();
#endif
            pending_.reserve(cfg_.prefetch_inflight);
            candidates_.reserve(cfg_.prefetch_inflight);
            history_.layers.resize(n_layer_);
            pf_ = std::make_unique<PrefetchEngine>(*block_mgr_, *tier_mgr_, *eviction_mgr_, *io_, tx);
            PrefetchConfig options;
            options.budget = cfg_.budget;
            options.max_pending_requests = cfg_.prefetch_inflight;
            options.max_prefetched_bytes = cfg_.prefetch_ram;
            options.managed = true;
            options.stage_to_vram = tx != nullptr;
            pf_->configure(options);
#ifdef BHRAMA_USE_CUDA
            if(tx && cfg_.lookahead.enabled && cfg_.lookahead.mode!=kv::PredictionConfig::Mode::Legacy){
                pipeline_=std::make_unique<Pipeline>(*io_,cfg_,block_mgr_->bytes_per_block());
                if(!pipeline_->init())pipeline_.reset();
            }
#endif
            eviction_mgr_->on_spill = [this](uint64_t id) { discard(id); };
        }
    }
    initialized_ = true;
    return true;
}

void FlashKVCacheStorage::pipeline_report(std::ostream& out,int generated) const {
    std::lock_guard lock(mtx_);
#ifdef BHRAMA_USE_CUDA
    auto primary=cuda_tx_ ? cuda_tx_->get_statistics().h2d_bytes_transferred : 0;
    if(pipeline_)pipeline_->report(out,generated,primary);
    else out<<"pipeline disabled=1 kv_h2d="<<primary<<"\n";
#else
    out<<"pipeline disabled=1 kv_h2d=0\n";
#endif
    if(ssd_){
        const auto io=ssd_->reads();
        out<<"ssd_file logical_reads="<<io.count<<" logical_bytes="<<io.bytes
           <<" failed="<<io.failed<<" file_read_ms="<<io.ms
           <<" peak_concurrent_reads="<<io.peak_concurrent<<"\n";
    }
}

void FlashKVCacheStorage::stop_predictions() {
#ifdef BHRAMA_USE_CUDA
    pipeline_.reset();
#endif
    if (pf_) {
        pf_->cancel_all();
        while (!pending_.empty()) finish_prediction(pending_.back(), true);
        pf_.reset();
    }
    io_.reset();
}

PrefetchStats FlashKVCacheStorage::prefetch_statistics() const {
    std::lock_guard lock(mtx_);
    auto st = pf_ ? pf_->get_statistics() : PrefetchStats{};
#ifdef BHRAMA_USE_CUDA
    if (cuda_tx_) st.transfer_ms = cuda_tx_->get_statistics().h2d_latency_ms;
#endif
    st.rejected += extra_.rejected;
    st.demand += extra_.demand;
    st.late += extra_.late;
    st.resident += extra_.resident;
    st.attempted += extra_.resident + extra_.rejected;
    if (io_) st.read_ms = io_->get_statistics().avg_read_latency_ms * st.reads;
    if (ssd_)
        st.logical = ssd_->reads();
    if (io_)
        st.queue = io_->get_statistics();
    if (tier_mgr_)
        st.evictions = tier_mgr_->stats().total_evictions;
    st.demand_ms = extra_.demand_ms;
    st.observed_misses = extra_.observed_misses;
    st.timed = extra_.timed;
    st.horizon_max = extra_.horizon_max;
    st.horizon_sum = extra_.horizon_sum;
    st.horizon_count = extra_.horizon_count;
    st.pressure += extra_.pressure;
    return st;
}

bool FlashKVCacheStorage::restore_demand(uint64_t id) {
    const double begin = now_ms();
    bool ok = eviction_mgr_->restore_to_ram(id);
    double elapsed = now_ms() - begin;
    extra_.demand_ms += elapsed;
    if (ok)
        smooth(history_.restore, elapsed);
    return ok;
}

bool FlashKVCacheStorage::can_stage() const {
    auto bytes = block_mgr_->bytes_per_block();
    return (pending_.size()+1)*bytes <= cfg_.prefetch_vram &&
           tier_mgr_->can_fit(MemoryTier::VRAM,(pending_.size()+2)*bytes);
}

void FlashKVCacheStorage::discard(uint64_t id) {
    if (!pf_) return;
    auto state = pf_->get_state(id);
    if (state == PrefetchState::AVAILABLE_IN_RAM || state == PrefetchState::AVAILABLE_IN_VRAM)
        pf_->notify_evicted(id);
}

void FlashKVCacheStorage::finish_prediction(uint64_t id, bool wait) {
    auto it = std::find(pending_.begin(), pending_.end(), id);
    if (it == pending_.end()) return;
    const auto hint = pf_->forecast(id);
    const double begin = now_ms();
    auto state = pf_->poll(id, false);
    if (wait && (state == PrefetchState::QUEUED || state == PrefetchState::READING_FROM_SSD ||
                 state == PrefetchState::TRANSFERRING_TO_VRAM)) {
        ++extra_.late;
        if (cfg_.prediction.mode == Policy::Full) {
            auto m = block_mgr_->get_metadata(id);
            if (m)
                ++history_.observe(id, int(m->tier)).late;
        }
        state = pf_->poll(id,true);
        if(cfg_.lookahead.enabled)scheduler_.waited(id,now_ms()-begin);
    }
    if (state == PrefetchState::QUEUED || state == PrefetchState::READING_FROM_SSD ||
        state == PrefetchState::TRANSFERRING_TO_VRAM) return;
    if (wait)
        extra_.demand_ms += now_ms() - begin;
    if (hint.deadline > 0 &&
        (state == PrefetchState::AVAILABLE_IN_RAM || state == PrefetchState::AVAILABLE_IN_VRAM)) {
        ++extra_.timed;
        extra_.observed_misses += now_ms() > hint.deadline;
    }
    pending_.erase(it);
#ifdef BHRAMA_USE_CUDA
    if (state == PrefetchState::AVAILABLE_IN_VRAM) {
        auto allocation = pf_->take_device(id);
        auto meta = block_mgr_->get_metadata(id);
        auto ptr = cuda_tx_->get_device_ptr(allocation);
        if (ptr && meta && meta->tier == MemoryTier::RAM && !meta->ref_count &&
            tier_mgr_->move_block(id,MemoryTier::VRAM)) {
            block_mgr_->release_host_buffer(id);
            block_mgr_->set_device_ptr(id,ptr);
            block_mgr_->set_tier_and_state(id,MemoryTier::VRAM,BlockState::ALLOCATED);
            device_blocks_.emplace(id,DeviceBlock{allocation});
        } else {
            cuda_tx_->release_device_block(allocation);
            pf_->notify_evicted(id);
        }
    }
#endif
    if (state == PrefetchState::FAILED || state == PrefetchState::CANCELLED) pf_->notify_evicted(id);
}

void FlashKVCacheStorage::consumed(uint64_t id) {
    if (!pf_)
        return;
    bool hit = pf_->consume_block(id);
    if(cfg_.lookahead.enabled)scheduler_.consume(id,hit);
    if (cfg_.prediction.mode == Policy::Full) {
        auto m = block_mgr_->get_metadata(id);
        if (m)
            history_.touch(id, m->layer_id, int(m->tier), hit);
    }
    if (hit)
        pf_->notify_evicted(id);
}

void FlashKVCacheStorage::schedule(int layer, int pos, int gpu_layers, bool decode, std::span<const float> residual,const kv::IndexBranch* adapter) {
    std::lock_guard lock(mtx_);
    if (!pf_ || !valid_pos(layer,pos)) return;
    if (cfg_.lookahead.enabled) {
        // The ordinary demand path still pins/checks all blocks. Never derive
        // sparse attention from a hint or prefetch the current write block.
        if (cfg_.selection != Selection::Exact) return;
        for (size_t i=pending_.size();i;--i) finish_prediction(pending_[i-1],false);
        const auto bytes=block_mgr_->bytes_per_block();
#ifdef BHRAMA_USE_CUDA
        const bool device_pipeline=pipeline_ && layer+2<gpu_layers;
        const double occupancy=device_pipeline ? double(tier_mgr_->stats().vram_used_bytes)/cfg_.vram_budget_bytes : 0;
        if(device_pipeline)pipeline_->begin(layer+2,pos);
#endif
        scheduler_.plan(cfg_.lookahead,layer,n_layer_,pos,pos/cfg_.block_size_tokens,residual,adapter,
            [&](int next,int ordinal){return block_mgr_->find_block_id(next,ordinal*cfg_.block_size_tokens);},
            [&](uint64_t id,int next){
                using kv::Admission;
                auto m=block_mgr_->get_metadata(id);
                if(!m || m->ref_count)return Admission::Rejected;
#ifdef BHRAMA_USE_CUDA
                if(device_pipeline)return pipeline_->offer(*m,pos,occupancy);
#endif
                bool gpu=next<gpu_layers;
                if(m->tier==MemoryTier::VRAM || (!gpu && m->tier==MemoryTier::RAM))
                    return Admission::Resident;
                if(pending_.size()>=size_t(cfg_.prefetch_inflight) ||
                   pf_->get_state(id)!=PrefetchState::NOT_REQUESTED)return Admission::Rejected;
                if(m->tier==MemoryTier::SSD && cfg_.ram_budget_bytes &&
                   (pending_.size()+2)*bytes>cfg_.ram_budget_bytes)return Admission::Rejected;
                bool promote=gpu && can_stage();
#ifdef BHRAMA_USE_CUDA
                // Permit one exchange at capacity. A borrowed slot must not
                // belong to the active layer or either in-flight target.
                if(gpu && !promote && cuda_tx_ && m->tier==MemoryTier::RAM &&
                   cfg_.enable_lru_eviction && pending_.empty() && cfg_.prefetch_vram>=bytes &&
                   !tier_mgr_->can_fit(MemoryTier::VRAM,bytes) &&
                   tier_mgr_->can_fit(MemoryTier::RAM,2*bytes) &&
                   cfg_.vram_budget_bytes/bytes>2*(uint64_t(pos/cfg_.block_size_tokens)+1)){
                    uint64_t victim=0, oldest=UINT64_MAX;
                    for(const auto& block:block_mgr_->snapshot_all()){
                        if(block.tier!=MemoryTier::VRAM || block.ref_count ||
                           block.state!=BlockState::ALLOCATED ||
                           (block.layer_id>=layer && block.layer_id<=next))continue;
                        if(block.last_access_tick<oldest){
                            oldest=block.last_access_tick;
                            victim=block.block_id;
                        }
                    }
                    if(victim)promote=transfer_block_to_ram_locked(victim);
                }
#endif
                if(m->tier==MemoryTier::RAM && !promote)return Admission::Rejected;
                if(!pf_->prefetch_block(id,IOPriority::HIGH,promote))return Admission::Rejected;
                pending_.push_back(id);
                return Admission::Submitted;
            },[&](int target,int ordinal){
#ifdef BHRAMA_USE_CUDA
                if(device_pipeline){
                    auto id=block_mgr_->find_block_id(target,ordinal*cfg_.block_size_tokens);
                    if(id)if(auto m=block_mgr_->get_metadata(*id))return pipeline_->priority(*m,occupancy);
                }
#endif
                return 0.;
            });
#ifdef BHRAMA_USE_CUDA
        if(pipeline_)pipeline_->pump();
#endif
        return;
    }
    // A new prompt invalidates outstanding lookahead from an earlier generation.
    if(!decode && !layer && cfg_.selection!=Selection::Exact && !pending_.empty()) {
        pf_->cancel_all();
        while(!pending_.empty()) finish_prediction(pending_.back(),true);
    }
    const auto &policy = cfg_.prediction;
    const bool advanced = policy.mode != Policy::Fixed;
    const double now = now_ms();
    const double layer_ms = advanced ? history_.sample(layer, pos, now) : 0;
    for (size_t i = pending_.size(); i; --i) {
        auto id = pending_[i - 1];
        if (policy.mode == Policy::Full) {
            auto h = pf_->forecast(id);
            if (h.pos != pos || h.layer < layer)
                pf_->cancel(id, true);
        }
        finish_prediction(id, false);
    }
    const auto bytes = block_mgr_->bytes_per_block();
    const auto tiers = tier_mgr_->stats();
    const int fixed = cfg_.prefetch_lookahead_layers;
    int depth = std::min(n_layer_ - 1 - layer, fixed);
    double read = 0, stage = 0;
    size_t limit = size_t(cfg_.prefetch_inflight);
    candidates_.clear();
    if (advanced) {
        auto q = io_->get_statistics();
        auto p = pf_->get_statistics();
        read = q.read_ema;
        stage = p.restore_ema;
#ifdef BHRAMA_USE_CUDA
        if (cuda_tx_ && layer + 1 < gpu_layers) {
            auto tx = cuda_tx_->get_statistics();
            if (tx.h2d_bytes_transferred > previous_bytes_) {
                smooth(gpu_ms_,
                       (tx.h2d_latency_ms - previous_h2d_) * bytes / (tx.h2d_bytes_transferred - previous_bytes_));
                previous_h2d_ = tx.h2d_latency_ms;
                previous_bytes_ = tx.h2d_bytes_transferred;
            }
        }
#endif
        if (cfg_.prefetch_ram)
            limit = std::min<size_t>(limit, cfg_.prefetch_ram / bytes);
        if (cfg_.ram_budget_bytes)
            limit = std::min<size_t>(limit, cfg_.ram_budget_bytes / bytes ? cfg_.ram_budget_bytes / bytes - 1 : 0);
        if (q.queue_depth + q.active_workers >= limit)
            limit = 0;
        else if (q.queue_depth || !tier_mgr_->can_fit(MemoryTier::RAM, bytes))
            limit = std::min<size_t>(limit, 2);
        double load = (tiers.ssd_blocks ? (read ? read + stage : history_.restore) : 0) +
                      (layer + 1 < gpu_layers ? gpu_ms_ : 0);
        depth = AdaptiveHistory::horizon(policy, fixed, n_layer_ - 1 - layer, pos, cfg_.block_size_tokens,
                                         layer_ms, load, limit);
        if (policy.mode == Policy::Full && limit) {
            for (size_t i = pending_.size(); i; --i) {
                auto id = pending_[i - 1];
                if (pf_->forecast(id).layer > layer + depth && pf_->cancel(id, true))
                    finish_prediction(id, false);
            }
        }
        if (layer + 1 < n_layer_ && pos >= cfg_.block_size_tokens && limit <= pending_.size()) {
            ++extra_.pressure;
            ++extra_.rejected;
            return;
        }
    }
    if (depth > 0 && pos >= cfg_.block_size_tokens) {
        ++extra_.horizon_count;
        extra_.horizon_sum += depth;
        extra_.horizon_max = std::max<uint64_t>(extra_.horizon_max, depth);
    }
    if (!tiers.ssd_blocks && (!gpu_layers || !tiers.ram_blocks)) {
        if (gpu_layers == n_layer_)
            extra_.resident += uint64_t(block_start_for(pos) / cfg_.block_size_tokens) * depth;
        return;
    }
    for (int next = layer + 1; next < n_layer_ && next - layer <= depth; ++next) {
        const int history=block_start_for(pos)/cfg_.block_size_tokens;
        int count=history;
#ifdef BHRAMA_USE_CUDA
        selected_.clear();
        if (decode && next<gpu_layers && !ranking_.empty()) select_blocks(next,pos+1);
        if (!selected_.empty()) count=int(selected_.size())-1; // Current block is written on demand.
#endif
        for (int i=0;i<count;++i) {
            int t=i*cfg_.block_size_tokens;
#ifdef BHRAMA_USE_CUDA
            if(!selected_.empty()) t=selected_[i]*cfg_.block_size_tokens;
#endif
            if (pending_.size() >= size_t(cfg_.prefetch_inflight)) return;
            auto id = block_mgr_->find_block_id(next,t);
            if (!id) continue;
            auto meta = block_mgr_->get_metadata(*id);
            if (!meta) continue;
            if (meta->tier == MemoryTier::VRAM || (meta->tier == MemoryTier::RAM && next>=gpu_layers)) {
                ++extra_.resident;
                continue;
            }
#ifdef BHRAMA_USE_CUDA
            // At saturation exchange one cold block for a near-term RAM request.
            // Never preempt this layer, a pinned block or another lookahead target.
            // With SSD backlog, reserve RAM for the rest of this layer's history.
            if (candidates_.empty() &&
                (!advanced || !tiers.ssd_blocks ||
                 tier_mgr_->can_fit(MemoryTier::RAM, (uint64_t(history) + 1) * bytes)) &&
                meta->tier == MemoryTier::RAM && pending_.empty() && next == layer + 1 && cuda_tx_ &&
                cfg_.enable_lru_eviction && cfg_.prefetch_vram >= bytes &&
                !tier_mgr_->can_fit(MemoryTier::VRAM, bytes) && tier_mgr_->can_fit(MemoryTier::RAM, 2 * bytes) &&
                cfg_.vram_budget_bytes / bytes > 2 * (uint64_t(pos / cfg_.block_size_tokens) + 1)) {
                uint64_t victim=0, oldest=UINT64_MAX;
                for (const auto& m : block_mgr_->snapshot_all()) {
                    if (m.tier != MemoryTier::VRAM || m.ref_count || m.state != BlockState::ALLOCATED ||
                        (m.layer_id >= layer && m.layer_id <= layer + depth))
                        continue;
                    if (m.last_access_tick < oldest) { victim=m.block_id; oldest=m.last_access_tick; }
                }
                Forecast hint{};
                if (advanced) {
                    if (meta->ref_count || pf_->get_state(*id) != PrefetchState::NOT_REQUESTED) {
                        ++extra_.rejected;
                        continue;
                    }
                    double confidence =
                        policy.mode == Policy::Full ? history_.score(policy, *id, next, 1, int(meta->tier)) : 1;
                    hint = {next, pos, layer_ms > 0 ? now + layer_ms : 0, gpu_ms_, confidence, policy.deadlines()};
                }
                if (victim && transfer_block_to_ram_locked(victim) &&
                    pf_->prefetch_block(*id, IOPriority::HIGH, false, hint))
                    pending_.push_back(*id);
                return;
            }
#endif
            if (meta->tier == MemoryTier::RAM && !can_stage()) {
                ++extra_.pressure;
                ++extra_.rejected;
                if (!tiers.ssd_blocks && !advanced)
                    return;
                continue;
            }
            if (meta->tier == MemoryTier::SSD && cfg_.ram_budget_bytes &&
                (pending_.size()+2)*bytes > cfg_.ram_budget_bytes) {
                ++extra_.rejected;
                continue;
            }
            if (advanced) {
                if (meta->ref_count || pf_->get_state(*id) != PrefetchState::NOT_REQUESTED) {
                    ++extra_.rejected;
                    continue;
                }
                int distance = next - layer;
                double confidence = policy.mode == Policy::Full
                                        ? history_.score(policy, *id, next, distance, int(meta->tier))
                                        : 1. / distance;
                double cost = (meta->tier == MemoryTier::SSD ? (read ? read + stage : history_.restore) : 0) +
                              (next < gpu_layers ? gpu_ms_ : 0);
                Forecast h{next, pos,        layer_ms > 0 ? now + distance * layer_ms : 0,
                           cost, confidence, policy.deadlines()};
                Candidate c{*id, h, next < gpu_layers};
                auto better = [](const Candidate &a, const Candidate &b) {
                    return a.hint.ordered ? earlier(a.hint, a.id, b.hint, b.id) : a.hint.layer < b.hint.layer;
                };
                if (candidates_.size() == limit - pending_.size()) {
                    ++extra_.rejected;
                    ++extra_.pressure;
                    if (!better(c, candidates_.back()))
                        continue;
                    candidates_.pop_back();
                }
                candidates_.insert(std::upper_bound(candidates_.begin(), candidates_.end(), c, better), c);
                continue;
            }
            if (pf_->prefetch_block(*id,next==layer+1 ? IOPriority::HIGH : IOPriority::LOW,next<gpu_layers && can_stage()))
                pending_.push_back(*id);
        }
    }
    for (const auto &c : candidates_) {
        auto m = block_mgr_->get_metadata(c.id);
        if (!m || (m->tier == MemoryTier::RAM && !can_stage())) {
            ++extra_.rejected;
            ++extra_.pressure;
            continue;
        }
        if (pf_->prefetch_block(c.id, c.hint.layer == layer + 1 ? IOPriority::HIGH : IOPriority::LOW,
                                c.promote && can_stage(), c.hint))
            pending_.push_back(c.id);
    }
}

uint64_t FlashKVCacheStorage::ensure_block_in_ram(int layer, int32_t token_start, bool create_if_missing) {
    auto existing = block_mgr_->find_block_id(layer, token_start);
    const uint64_t blk_bytes = block_mgr_->bytes_per_block();

    if (existing.has_value()) {
        const uint64_t id = *existing;
#ifdef BHRAMA_USE_CUDA
        if(create_if_missing && pipeline_)pipeline_->invalidate(id);
#endif
        if (pf_) finish_prediction(id, true);
        auto meta = block_mgr_->get_metadata(id);
        if (!meta.has_value()) return 0;
        if (meta->tier == MemoryTier::SSD) {
            ++extra_.demand;
            if (!eviction_mgr_->ensure_ram_capacity(blk_bytes)) return 0;
            if (!restore_demand(id))
                return 0;
        }
#ifdef BHRAMA_USE_CUDA
        else if (meta->tier == MemoryTier::VRAM) {
            if (!eviction_mgr_->ensure_ram_capacity(blk_bytes)) return 0;
            if (!transfer_block_to_ram_locked(id)) return 0;
        }
#endif
        eviction_mgr_->touch(id);
        return id;
    }

    if (!create_if_missing) return 0;

#ifdef BHRAMA_USE_CUDA
    // Under RAM pressure, stage the least-recently-used eligible block to VRAM first.
    // If CUDA is unavailable, allocation fails, or VRAM is full, the existing SSD
    // eviction path below remains the fallback.
    if (cuda_tx_ && !tier_mgr_->can_fit(MemoryTier::RAM, blk_bytes)) {
        auto candidates = block_mgr_->snapshot_all();
        std::sort(candidates.begin(), candidates.end(), [this](const auto& a, const auto& b) {
            const uint64_t a_seq = eviction_mgr_->last_access_seq(a.block_id);
            const uint64_t b_seq = eviction_mgr_->last_access_seq(b.block_id);
            const uint64_t a_age = a_seq ? a_seq : a.last_access_tick;
            const uint64_t b_age = b_seq ? b_seq : b.last_access_tick;
            return a_age < b_age;
        });
        for (const auto& candidate : candidates) {
            if (candidate.tier != MemoryTier::RAM || candidate.ref_count != 0 ||
                candidate.state == BlockState::PINNED || candidate.state == BlockState::EVICTING ||
                candidate.state == BlockState::LOADING || candidate.state == BlockState::ON_SSD) continue;
            if (transfer_block_to_vram_locked(candidate.block_id) && tier_mgr_->can_fit(MemoryTier::RAM, blk_bytes)) break;
        }
    }
#endif
    if (!eviction_mgr_->ensure_ram_capacity(blk_bytes)) return 0;

    const int32_t valid_tokens = std::min(cfg_.block_size_tokens, max_seq_ - token_start);
    const uint64_t id = block_mgr_->allocate_block(layer, token_start, valid_tokens, MemoryTier::RAM);
    if (id == 0) return 0;

    if (!tier_mgr_->register_block(id, MemoryTier::RAM, blk_bytes)) {
        block_mgr_->free_block(id);
        return 0;
    }
    eviction_mgr_->touch(id);
    return id;
}

float* FlashKVCacheStorage::k_ptr_for_write(int layer, int pos) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!valid_pos(layer, pos)) return nullptr;
    const int32_t t_start = block_start_for(pos);
    const uint64_t id = ensure_block_in_ram(layer, t_start, true);
    if (id == 0) return nullptr;
    auto meta = block_mgr_->get_metadata(id);
    if (!meta.has_value() || !meta->host_ptr) return nullptr;
    const size_t offset = static_cast<size_t>(pos - t_start) * static_cast<size_t>(kv_dim_);
    return static_cast<float*>(meta->host_ptr) + offset;
}

float* FlashKVCacheStorage::v_ptr_for_write(int layer, int pos) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!valid_pos(layer, pos)) return nullptr;
    const int32_t t_start = block_start_for(pos);
    const uint64_t id = ensure_block_in_ram(layer, t_start, true);
    if (id == 0) return nullptr;
    auto meta = block_mgr_->get_metadata(id);
    if (!meta.has_value() || !meta->host_ptr) return nullptr;
    const size_t k_elems = static_cast<size_t>(cfg_.block_size_tokens) * static_cast<size_t>(kv_dim_);
    const size_t offset = k_elems + static_cast<size_t>(pos - t_start) * static_cast<size_t>(kv_dim_);
    return static_cast<float*>(meta->host_ptr) + offset;
}

const float* FlashKVCacheStorage::k_ptr_for_read(int layer, int pos) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!valid_pos(layer, pos)) return nullptr;
    const int32_t t_start = block_start_for(pos);
    const uint64_t id = ensure_block_in_ram(layer, t_start, false);
    if (id == 0) return nullptr;
    auto meta = block_mgr_->get_metadata(id);
    if (!meta.has_value() || !meta->host_ptr) return nullptr;
    const size_t offset = static_cast<size_t>(pos - t_start) * static_cast<size_t>(kv_dim_);
    if (pf_ && (cfg_.lookahead.enabled || meta->ref_count || cfg_.prediction.mode != Policy::Fixed))
        consumed(id);
    return static_cast<const float*>(meta->host_ptr) + offset;
}

const float* FlashKVCacheStorage::v_ptr_for_read(int layer, int pos) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!valid_pos(layer, pos)) return nullptr;
    const int32_t t_start = block_start_for(pos);
    const uint64_t id = ensure_block_in_ram(layer, t_start, false);
    if (id == 0) return nullptr;
    auto meta = block_mgr_->get_metadata(id);
    if (!meta.has_value() || !meta->host_ptr) return nullptr;
    const size_t k_elems = static_cast<size_t>(cfg_.block_size_tokens) * static_cast<size_t>(kv_dim_);
    const size_t offset = k_elems + static_cast<size_t>(pos - t_start) * static_cast<size_t>(kv_dim_);
    if (pf_ && (cfg_.lookahead.enabled || meta->ref_count || cfg_.prediction.mode != Policy::Fixed))
        consumed(id);
    return static_cast<const float*>(meta->host_ptr) + offset;
}

bool FlashKVCacheStorage::acquire_block(int layer, int token_start) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!valid_pos(layer, token_start)) return false;
    const int32_t aligned_start = block_start_for(token_start);
    const uint64_t id = ensure_block_in_ram(layer, aligned_start, false);
    if (id == 0) return false;
    return block_mgr_->acquire_block(id);
}

void FlashKVCacheStorage::release_block(int layer, int token_start) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_ || layer < 0 || layer >= n_layer_ || token_start < 0 || token_start >= max_seq_) return;
    const int32_t aligned_start = block_start_for(token_start);
    auto id = block_mgr_->find_block_id(layer, aligned_start);
    if (id.has_value()) {
        block_mgr_->release_ref(*id);
    }
}

bool FlashKVCacheStorage::archive(const std::filesystem::path& directory,int positions) {
    std::lock_guard lock(mtx_);
    if(!initialized_ || positions<=0 || positions>max_seq_ || directory.empty())return false;
    std::error_code ec;
    if(!std::filesystem::create_directory(directory,ec))return false;
    SSDStorageBackend copy;
    if(!copy.initialize(directory))return false;
    while(!pending_.empty())finish_prediction(pending_.back(),true);
    const int step=cfg_.block_size_tokens;
    std::vector<float> packed;
    for(int l=0;l<n_layer_;++l)for(int start=0;start<positions;start+=step){
        auto id=ensure_block_in_ram(l,start,false);
        if(!id)return false;
        auto m=block_mgr_->get_metadata(id);
        if(!m || !m->host_ptr || m->layer_id!=l || m->token_start!=start)return false;
        m->token_count=std::min(step,positions-start);
        size_t n=size_t(m->token_count)*kv_dim_;
        packed.resize(2*n);
        auto src=static_cast<const float*>(m->host_ptr);
        std::copy_n(src,n,packed.data());
        std::copy_n(src+size_t(step)*kv_dim_,n,packed.data()+n);
        m->block_bytes=packed.size()*sizeof(float);
        if(!copy.write_block(*m,packed.data(),m->block_bytes))return false;
    }
    copy.flush();
    std::ofstream manifest(directory/"history.tmp");
    manifest<<"BFKV1 "<<n_layer_<<" "<<positions<<" "<<kv_dim_<<" "<<step<<"\n";
    manifest.close();
    if(!manifest)return false;
    std::filesystem::rename(directory/"history.tmp",directory/"history.complete",ec);
    return !ec;
}

void FlashKVCacheStorage::flush() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (ssd_) ssd_->flush();
}

void FlashKVCacheStorage::reset() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_) return;
    stop_predictions();
    eviction_mgr_.reset();
#ifdef BHRAMA_USE_CUDA
    if (attention_tx_) attention_tx_->shutdown();
    attention_tx_.reset();
    attention_n_heads_ = attention_n_kv_heads_ = attention_head_dim_ = 0;
    if (cuda_tx_) cuda_tx_->shutdown();
    device_blocks_.clear();
    cuda_tx_.reset();
#endif
    if (block_mgr_) block_mgr_->clear();
    if (ssd_) ssd_->shutdown();
    block_mgr_.reset();
    tier_mgr_.reset();
    ssd_.reset();
    n_layer_ = max_seq_ = kv_dim_ = 0;
    initialized_ = false;
}

bool FlashKVCacheStorage::cuda_transfer_available() const noexcept {
#ifdef BHRAMA_USE_CUDA
    return cuda_tx_ && cuda_tx_->is_initialized();
#else
    return false;
#endif
}

bool FlashKVCacheStorage::transfer_block_to_vram(int layer, int token_start) {
    std::lock_guard<std::mutex> lock(mtx_);
#ifdef BHRAMA_USE_CUDA
    if (!initialized_ || !cuda_tx_ || layer < 0 || layer >= n_layer_ || token_start < 0 || token_start >= max_seq_) return false;
    auto id = block_mgr_->find_block_id(layer, block_start_for(token_start));
    return id && transfer_block_to_vram_locked(*id);
#else
    (void)layer; (void)token_start;
    return false;
#endif
}

bool FlashKVCacheStorage::transfer_block_to_ram(int layer, int token_start) {
    std::lock_guard<std::mutex> lock(mtx_);
#ifdef BHRAMA_USE_CUDA
    if (!initialized_ || !cuda_tx_ || layer < 0 || layer >= n_layer_ || token_start < 0 || token_start >= max_seq_) return false;
    auto id = block_mgr_->find_block_id(layer, block_start_for(token_start));
    return id && transfer_block_to_ram_locked(*id);
#else
    (void)layer; (void)token_start;
    return false;
#endif
}

#ifdef BHRAMA_USE_CUDA
void FlashKVCacheStorage::select_blocks(int layer,int end) {
    auto begin=std::chrono::steady_clock::now();
    const int total=1+(end-1)/cfg_.block_size_tokens;
    const int budget=cfg_.selection_percent ? int((int64_t(total)*cfg_.selection_percent+99)/100) : cfg_.selection_budget;
    ranking_[layer].choose(cfg_.selection,end,cfg_.block_size_tokens,budget,
                           cfg_.recent_window,selected_);
    counters_.selection_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
}

bool FlashKVCacheStorage::run_cuda_attention(
    int layer,
    const float* query,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int context_len,
    float* output,
    bhrama::cuda_attention::AttentionTiming* timing, const float* device_key, const float* device_value, int batch, bool decode, bool summarize
) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_ || !cuda_tx_ || !cuda_tx_->is_initialized() || !query || !output ||
        layer < 0 || layer >= n_layer_ || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || n_heads % n_kv_heads != 0 ||
        n_kv_heads * head_dim != kv_dim_ || context_len <= 0 || context_len > max_seq_) return false;

    if (!attention_tx_ || !attention_tx_->is_initialized() || attention_n_heads_ != n_heads ||
        attention_n_kv_heads_ != n_kv_heads || attention_head_dim_ != head_dim) {
        if (attention_tx_) attention_tx_->shutdown();
        attention_tx_ = std::make_unique<bhrama::cuda_attention::CUDAAttentionEngine>();
        if (!attention_tx_->initialize(n_heads, n_kv_heads, head_dim, max_seq_, cfg_.block_size_tokens)) return false;
        attention_n_heads_ = n_heads;
        attention_n_kv_heads_ = n_kv_heads;
        attention_head_dim_ = head_dim;
    }

    const size_t total = static_cast<size_t>((context_len + cfg_.block_size_tokens - 1) / cfg_.block_size_tokens);
    if (batch < 1 || batch > context_len) return false;
    if ((device_key == nullptr) != (device_value == nullptr)) return false;
    BlockRanking* summary=nullptr;
    if (summarize && device_key && (cfg_.selection==Selection::Importance || cfg_.selection==Selection::Hybrid)) {
        ranking_[layer].length=0;
        if(total<=size_t(n_heads)*head_dim) {
            summary=&ranking_[layer];
            summary->peaks.resize(total);
        }
    }
    selected_.clear();
    if (decode && batch==1 && device_key && !ranking_.empty()) select_blocks(layer,context_len);
    const size_t block_count=selected_.empty() ? total : selected_.size();
    const int visible=context_len-int(total-block_count)*cfg_.block_size_tokens;
    if (cfg_.vram_budget_bytes && block_count > cfg_.vram_budget_bytes / block_mgr_->bytes_per_block()) return false;
    auto start = std::chrono::steady_clock::now();
    device_ptrs.clear();
    pinned_ids.clear();
    if(pipeline_){
        pipeline_->dependencies.clear();
        pipeline_->pump();
    }
    device_ptrs.reserve(block_count);
    pinned_ids.reserve(block_count);

    struct Pins {
        KVBlockManager& manager;
        std::vector<uint64_t>& ids;
        ~Pins() { for (auto id : ids) manager.release_ref(id); ids.clear(); }
    } pins{*block_mgr_, pinned_ids};

    for (size_t i = 0; i < block_count; ++i) {
        const int32_t token_start = int32_t(selected_.empty() ? i : selected_[i])*cfg_.block_size_tokens;
        auto id = block_mgr_->find_block_id(layer, token_start);
        ++counters_.lookups;
        if(id && pipeline_){
            if(token_start+cfg_.block_size_tokens<=context_len-batch){
                if(auto replica=pipeline_->demand(*id,layer,context_len-1,scheduler_)){
                    device_ptrs.push_back(replica);
                    continue;
                }
            }else if(device_key)pipeline_->invalidate(*id);
        }
        if (id && device_blocks_.count(*id) && (!pf_ || pf_->get_state(*id)==PrefetchState::NOT_REQUESTED))
            ++counters_.hits;
        if (pf_ && id) finish_prediction(*id, true);
        if (!id && device_key && token_start >= context_len-batch) {
            auto created = create_device_block(layer, token_start);
            if (created) id = created;
        }
        if (!id) return false;
        auto meta = block_mgr_->get_metadata(*id);
        if (!meta) { return false; }
        if (device_key && token_start+cfg_.block_size_tokens > context_len-batch && meta->ref_count) return false;
        // A completed SSD read can still be late for CUDA if only RAM is ready.
        const bool device_miss=cfg_.lookahead.enabled && meta->tier!=MemoryTier::VRAM;
        const double demand_start=device_miss ? now_ms() : 0;
        if (meta->tier != MemoryTier::VRAM) {
            ++extra_.demand;
            if (!make_device_room()) return false;
            // Demoting a victim can spill the target itself to SSD.
            meta = block_mgr_->get_metadata(*id);
            if (!meta) return false;
        }
        if (meta->tier == MemoryTier::SSD) {
            if (!eviction_mgr_->ensure_ram_capacity(meta->block_bytes) || !restore_demand(*id)) {
                return false;
            }
            meta = block_mgr_->get_metadata(*id);
            if (!meta) { return false; }
        }
        if (meta->tier == MemoryTier::RAM && !transfer_block_to_vram_locked(*id)) {
            return false;
        }
        meta = block_mgr_->get_metadata(*id);
        if (!meta || meta->tier != MemoryTier::VRAM || !meta->device_ptr || !block_mgr_->acquire_block(*id)) {
            return false;
        }
        if(device_miss)scheduler_.waited(*id,now_ms()-demand_start);
        pinned_ids.push_back(*id);
        device_ptrs.push_back(static_cast<const float*>(meta->device_ptr));
    }
    auto ready = std::chrono::steady_clock::now();
    counters_.staging_ms += std::chrono::duration<double,std::milli>(ready-start).count();
    if (timing && timing->detail)
        timing->staging_ms = std::chrono::duration<double,std::milli>(ready-start).count();
    const bool ok = attention_tx_->run(query, device_ptrs.data(), device_ptrs.size(), visible, output, timing, device_key, device_value, batch,
                                       summary ? summary->peaks.data() : nullptr,
                                       pipeline_ ? pipeline_->dependencies.data() : nullptr,
                                       pipeline_ ? pipeline_->dependencies.size() : 0, cfg_.shared_softmax);
    if(pipeline_)pipeline_->complete(layer,context_len-1,ok,scheduler_);
    if (ok) {
        if (pf_) for (auto id : pinned_ids) consumed(id);
        if (summary) {
            auto begin=std::chrono::steady_clock::now();
            summary->update(context_len);
            counters_.selection_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            counters_.d2h+=total*sizeof(float);
        }
        counters_.accessed+=block_count;
        counters_.skipped+=total-block_count;
        counters_.direct += device_key ? batch : 0;
        const size_t host_bytes = device_key ? 0 : size_t(batch)*n_heads*head_dim*sizeof(float);
        counters_.h2d += device_ptrs.size()*sizeof(float*) + host_bytes;
        counters_.d2h += host_bytes;
        counters_.attention_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-ready).count();
    }
    // run() synchronizes its completion event before returning, so these references
    // remain pinned for every kernel read and can now safely be released.
    return ok;
}
#endif

#ifdef BHRAMA_USE_CUDA
bool FlashKVCacheStorage::make_device_room() {
    const auto bytes = block_mgr_->bytes_per_block();
    if (pf_ && !pending_.empty() && !can_stage() && pf_->get_statistics().inflight) {
        // Give demand first claim on the cache budget. Cancel farthest queued work first.
        for (size_t i = pending_.size(); i; --i) {
            auto id = pending_[i-1];
            if (pf_->cancel(id) || pf_->get_state(id) == PrefetchState::TRANSFERRING_TO_VRAM)
                finish_prediction(id,true);
        }
    }
    if (tier_mgr_->can_fit(MemoryTier::VRAM, bytes)) return true;
    if (!cfg_.enable_lru_eviction) return false;
    uint64_t victim = 0, oldest = UINT64_MAX;
    for (const auto& m : block_mgr_->snapshot_all()) {
        if (m.tier == MemoryTier::VRAM && !m.ref_count && m.state == BlockState::ALLOCATED &&
            m.last_access_tick < oldest) {
            oldest = m.last_access_tick;
            victim = m.block_id;
        }
    }
    return victim && eviction_mgr_->ensure_ram_capacity(bytes) && transfer_block_to_ram_locked(victim);
}

uint64_t FlashKVCacheStorage::create_device_block(int layer, int start) {
    if (!make_device_room()) return 0;
    const auto bytes = block_mgr_->bytes_per_block();
    auto allocation = cuda_tx_->allocate_device_block(bytes);
    if (!allocation) return 0;
    auto id = block_mgr_->allocate_block(layer, start, std::min(cfg_.block_size_tokens, max_seq_-start), MemoryTier::VRAM);
    if (!id || !tier_mgr_->register_block(id, MemoryTier::VRAM, bytes)) {
        if (id) block_mgr_->free_block(id);
        cuda_tx_->release_device_block(allocation);
        return 0;
    }
    block_mgr_->set_device_ptr(id, cuda_tx_->get_device_ptr(allocation));
    device_blocks_.emplace(id, DeviceBlock{allocation});
    return id;
}

bool FlashKVCacheStorage::transfer_block_to_vram_locked(uint64_t block_id) {
    if (!cuda_tx_ || device_blocks_.find(block_id) != device_blocks_.end()) return false;
    auto meta = block_mgr_->get_metadata(block_id);
    if (!meta || meta->tier != MemoryTier::RAM || !meta->host_ptr || meta->ref_count != 0 ||
        !tier_mgr_->can_fit(MemoryTier::VRAM, meta->block_bytes)) return false;

    const auto pinned_id = cuda_tx_->allocate_pinned_host_block(meta->block_bytes);
    if (!pinned_id) return false;
    const auto device_id = cuda_tx_->allocate_device_block(meta->block_bytes);
    if (!device_id) { cuda_tx_->release_pinned_host_block(pinned_id); return false; }
    void* pinned = cuda_tx_->get_pinned_ptr(pinned_id);
    if (!pinned || !block_mgr_->acquire_block(block_id)) {
        cuda_tx_->release_device_block(device_id);
        cuda_tx_->release_pinned_host_block(pinned_id);
        return false;
    }

    std::memcpy(pinned, meta->host_ptr, meta->block_bytes);
    StreamBudget::Transfer transfer_scope(cfg_.budget.get());
    const auto transfer = cuda_tx_->copy_host_to_device_async(pinned_id, device_id, meta->block_bytes);
    const bool copied = transfer && cuda_tx_->wait_for_transfer(transfer, true);
    block_mgr_->release_ref(block_id);
    cuda_tx_->release_pinned_host_block(pinned_id);
    if (!copied) {
        cuda_tx_->release_device_block(device_id);
        return false;
    }
    if (!tier_mgr_->move_block(block_id, MemoryTier::VRAM)) {
        cuda_tx_->release_device_block(device_id);
        return false;
    }
    if (!block_mgr_->set_tier_and_state(block_id, MemoryTier::VRAM, BlockState::ALLOCATED)) {
        tier_mgr_->move_block(block_id, MemoryTier::RAM);
        cuda_tx_->release_device_block(device_id);
        return false;
    }

    // The block has one primary tier: after H2D completion free the RAM copy.
    if (!block_mgr_->release_host_buffer(block_id)) {
        tier_mgr_->move_block(block_id, MemoryTier::RAM);
        block_mgr_->set_tier_and_state(block_id, MemoryTier::RAM, BlockState::ALLOCATED);
        cuda_tx_->release_device_block(device_id);
        return false;
    }
    block_mgr_->set_device_ptr(block_id, cuda_tx_->get_device_ptr(device_id));
    device_blocks_.emplace(block_id, DeviceBlock{device_id});
    return true;
}

bool FlashKVCacheStorage::transfer_block_to_ram_locked(uint64_t block_id) {
    if (!cuda_tx_) return false;
    auto alloc = device_blocks_.find(block_id);
    auto meta = block_mgr_->get_metadata(block_id);
    if (alloc == device_blocks_.end() || !meta || meta->tier != MemoryTier::VRAM || !meta->device_ptr || meta->ref_count != 0 ||
        !tier_mgr_->can_fit(MemoryTier::RAM, meta->block_bytes)) return false;

    void* host = KVAllocator::alloc_aligned(meta->block_bytes);
    if (!host) return false;
    const auto pinned_id = cuda_tx_->allocate_pinned_host_block(meta->block_bytes);
    if (!pinned_id) { KVAllocator::free_aligned(host); return false; }
    void* pinned = cuda_tx_->get_pinned_ptr(pinned_id);
    if (!pinned || !block_mgr_->acquire_block(block_id)) {
        cuda_tx_->release_pinned_host_block(pinned_id);
        KVAllocator::free_aligned(host);
        return false;
    }
    StreamBudget::Transfer transfer_scope(cfg_.budget.get());
    const auto transfer = cuda_tx_->copy_device_to_host_async(alloc->second.allocation_id, pinned_id, meta->block_bytes);
    const bool copied = transfer && cuda_tx_->wait_for_transfer(transfer, true);
    if (copied) std::memcpy(host, pinned, meta->block_bytes);
    block_mgr_->release_ref(block_id);
    cuda_tx_->release_pinned_host_block(pinned_id);
    if (!copied) {
        KVAllocator::free_aligned(host);
        return false;
    }
    if (!block_mgr_->attach_host_buffer(block_id, host)) {
        KVAllocator::free_aligned(host);
        return false;
    }
    if (!tier_mgr_->move_block(block_id, MemoryTier::RAM)) {
        block_mgr_->release_host_buffer(block_id);
        return false;
    }
    if (!block_mgr_->set_tier_and_state(block_id, MemoryTier::RAM, BlockState::ALLOCATED)) {
        tier_mgr_->move_block(block_id, MemoryTier::VRAM);
        block_mgr_->release_host_buffer(block_id);
        return false;
    }
    block_mgr_->set_device_ptr(block_id, nullptr);
    cuda_tx_->release_device_block(alloc->second.allocation_id);
    discard(block_id);
    device_blocks_.erase(alloc);
    return true;
}
#endif

KVCacheStorageStats FlashKVCacheStorage::get_statistics() const {
    std::lock_guard<std::mutex> lock(mtx_);
    KVCacheStorageStats s{};
    if (!initialized_ || !tier_mgr_) return s;
#ifdef BHRAMA_USE_CUDA
    s = counters_;
    if(pipeline_)s.h2d+=pipeline_->uploaded_bytes();
    if (cuda_tx_) {
        auto t = cuda_tx_->get_statistics();
        s.h2d += t.h2d_bytes_transferred;
        s.d2h += t.d2h_bytes_transferred;
    }
#endif
    const auto ts = tier_mgr_->stats();
    s.ram_used_bytes = ts.ram_used_bytes;
    s.vram_used_bytes = ts.vram_used_bytes;
    s.ssd_used_bytes = ts.ssd_used_bytes;
    s.evictions      = ts.total_evictions;
    s.restorations   = ts.successful_restorations;
    return s;
}

} // namespace bhrama::flash_kv
