#ifdef NDEBUG
#undef NDEBUG
#endif
#include "core/weights/projection_cache.hpp"
#include <cassert>
#include "core/memory/stream_budget.hpp"
#include "core/native/execution_planner.hpp"
#include <filesystem>
#include <iostream>
#include <atomic>
#ifdef BHRAMA_USE_CUDA
#include <cuda_runtime_api.h>
// Faults exist only in this test translation unit. The record fault fires
// after the real DMA submission, testing the exceptional shutdown path.
static int fail_mark = 0;
static bool fail_copy = false;
static cudaError_t record_test(cudaEvent_t e, cudaStream_t s) {
    if (fail_mark && !--fail_mark)
        return cudaErrorInvalidResourceHandle;
    return cudaEventRecord(e, s);
}
static cudaError_t copy_test(void *d, const void *h, size_t n, cudaMemcpyKind k, cudaStream_t s) {
    if (fail_copy)
        return cudaErrorInvalidValue;
    return cudaMemcpyAsync(d, h, n, k, s);
}
#define cudaEventRecord record_test
#define cudaMemcpyAsync copy_test
#include "core/weights/flash_weight_cuda.hpp"
#undef cudaEventRecord
#undef cudaMemcpyAsync
#endif
using namespace bhrama::weights;

static void policy() {
    BhramaWeightPredictor p;
    assert(p.horizon(2) == 1);
    p.read = 2;
    p.copy = 3;
    p.compute = 1;
    assert(p.horizon(2) == 2 && p.horizon(0) == 0 && p.horizon(1) == 1);
    p.compute = 10;
    assert(p.horizon(2) == 1);
    auto a = p.plan({10, 4, 2, 4, 0, 3, 0, -1}, 100, 1);
    auto b = p.plan({20, 4, 2, 4, 1, 3, 1, -1}, 100, 2);
    assert(a.due == 110 && a.slack() == 105 && p.ahead(a, b));
    b.copy = 50;
    assert(p.ahead(b, a));
    assert(ResourceLimit::within(100, {60, 40}) && !ResourceLimit::within(100, {60, 41}));
    assert(!ResourceLimit::within(SIZE_MAX, {SIZE_MAX, 1}));
    try {
        parse_mode("invalid");
        assert(false);
    } catch (const std::invalid_argument &) {
    }
}
static void test_reader(const std::string &path) {
    BhramaWeightPredictor p;
    WeightStream r(path, 32, true);
    r.coordinate({}, &p);
    assert(!r.predict({255, 2, 1}));
    assert(!r.predict({UINT64_MAX, 1, 1}));
    assert(r.predict({0, 4, 11}));
    assert(!r.predict({0, 4, 11}));
    size_t delivered = 0;
    r.rows(0, 4, 11, [&](size_t f, size_t n, const uint8_t *d) {
        for (size_t j = 0; j < n * 4; ++j)
            assert(d[j] == f * 4 + j);
        delivered += n * 4;
    });
    assert(delivered == 44 && p.useful == 1 && p.tiles == 2 && p.duplicates == 1 && r.stats().peak <= 32);
    assert(r.predict({64, 4, 2}));
    r.rows(32, 4, 3, [](size_t, size_t, const uint8_t *d) { assert(*d == 32); });
    assert(p.discarded + p.cancelled == 1);
    for (auto policy : {ProjectionCache::Policy::Fixed, ProjectionCache::Policy::Lru}) {
        ProjectionCache c(32, policy);
        for (int start : {0, 16, 0, 32}) {
            c.project(r, start, 4, 4, [&](size_t, size_t, const uint8_t *d) {
                assert(d[0] == start && d[15] == start + 15);
            });
        }
        assert(c.hits() == 1 && c.used() == 32 && c.contains(0));
        assert(c.contains(32) == (policy == ProjectionCache::Policy::Lru));
        assert(c.evictions() == (policy == ProjectionCache::Policy::Lru ? 1 : 0));
    }
    std::atomic<bool> reading = false, release = false;
    std::thread demand([&] {
        r.rows(16, 2, 8, [&](auto, auto, const uint8_t *d) {
            reading = true;
            while (!release.load())
                std::this_thread::yield();
            assert(*d == 16);
        });
    });
    while (!reading.load())
        std::this_thread::yield();
    assert(!r.predict({128, 4, 4}));
    release = true;
    demand.join();
    assert(r.predict({0, 4, 11})); // teardown with pending work
}
#ifdef BHRAMA_USE_CUDA
static void test_cuda(const std::string &path) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) {
        std::cout << "CUDA unavailable\n";
        return;
    }
    PinnedPool fallback(32, true, true);
    assert(!fallback.data() && !fallback.bytes());
    WeightStream paged(path, 32, true, fallback.data());
    paged.rows(0, 1, 1, [](size_t, size_t, const uint8_t *d) { assert(*d == 0); });
    PinnedPool pool(32, true);
    assert(pool.bytes() == 32);
    uint8_t *dev = nullptr;
    require_cuda(cudaMalloc(reinterpret_cast<void **>(&dev), 256));
    BhramaWeightPredictor p;
    for (int trial = 0; trial < 3; ++trial) {
        WeightStream reader(path, 32, true, pool.data());
        WeightPipeline pipeline(p, true);
        reader.coordinate([&](size_t i) { pipeline.release_host(i); }, &p);
        reader.rows(0, 1, 251, [&](size_t f, size_t n, const uint8_t *d) {
            auto slot = reader.slot_of(d);
            assert(slot < 2);
            pipeline.copy(dev + f, d, n, slot, int(slot));
            pipeline.gemv([&] { require_cuda(cudaMemsetAsync(dev + f, 42, 1)); }, int(slot));
        });
        pipeline.drain();
        uint8_t copy[251]{};
        require_cuda(cudaMemcpy(copy, dev, sizeof(copy), cudaMemcpyDeviceToHost));
        for (int i = 0; i < 251; ++i)
            assert(copy[i] == (i % 16 ? i : 42));
        assert(pipeline.stats.peak == 2);
    }
    for (auto event_failure : {true, false}) {
        WeightPipeline pipeline(p, true);
        try {
            fail_mark = event_failure ? 2 : 0;
            fail_copy = !event_failure;
            pipeline.copy(dev, pool.data(), 16, 0);
            assert(false);
        } catch (const std::runtime_error &) {
        }
        fail_copy = false;
        try {
            pipeline.copy(dev, pool.data(), 16, 0);
            assert(false);
        } catch (const std::runtime_error &) {
        }
    }
    bhrama::StreamBudget budget;
    {
        WeightPipeline pending(p, true, &budget);
        pending.copy(dev, pool.data(), 16, 0);
    }
    assert(!budget.weights && budget.weight_peak == 1);
    require_cuda(cudaFree(dev));
}
#endif
int main() {
    using namespace bhrama::native;
    ChainCosts cost;
    for(int i=0;i<3;++i) {
        assert(!cost.select(3,true));
        cost.cpu.add(2);
    }
    for(int i=0;i<3;++i) {
        assert(cost.select(3,true));
        cost.gpu[3].add(4);
        cost.gpu[0].add(1);
    }
    assert(!cost.select(3,true) && cost.select(0,true));
    assert(!cost.select(0,false) && !cost.select(4,true));
    assert(!ExecutionPlanner::allow_mapping(1,0,0));
    assert(!ExecutionPlanner::allow_mapping(1,8ull<<30,1));
    assert(ExecutionPlanner::allow_mapping(1,8ull<<30,0));
    assert(!ExecutionPlanner::allow_mapping(7ull<<30,8ull<<30,0));
    auto path =
        (std::filesystem::temp_directory_path() /
         ("fw_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin"))
            .string();
    struct Cleanup {
        std::string path;
        ~Cleanup() { std::filesystem::remove(path); }
    } cleanup{path};
    {
        std::ofstream out(path, std::ios::binary);
        for (int i = 0; i < 256; ++i)
            out.put(char(i));
    }
    policy();
    LatencyHistogram latency;
    assert(latency.count()==0 && latency.percentile(.95)==0);
    for(int i=1;i<=100;++i) latency.add(i);
    latency.add(-1);
    assert(latency.count()==100 && latency.percentile(.50)>=50 && latency.percentile(.50)<53);
    assert(latency.percentile(.95)>=95 && latency.percentile(.95)<100);

    MatrixHistory ranking;
    ranking.demand(32);
    ranking.demand(32);
    ranking.demand(64);
    assert(ranking.score(32, 64, 128) > ranking.score(64, 64, 128));
    ranking.anticipate(64, 3);
    assert(ranking.score(64, 64, 128) > ranking.score(32, 64, 128));
    ranking.cancel(64);
    assert(ranking.score(64, 64, 128) < ranking.score(32, 64, 128));
    bhrama::StreamBudget budget(64, 32);
    {
        bhrama::StreamBudget::Lease cache(budget, {32, 16, 24});
        try {
            bhrama::StreamBudget::Lease bad(budget, {16, 1, 8});
            assert(false);
        } catch (const std::runtime_error &) {
        }
        try {
            bhrama::StreamBudget::Lease bad(budget, {0, 0, 9});
            assert(false);
        } catch (const std::runtime_error &) {
        }
        bhrama::StreamBudget::Lease staging(budget, {0, 16, 8});
        budget.begin(false);
        std::thread kv([&] { bhrama::StreamBudget::Transfer transfer(&budget); });
        kv.join();
        budget.end(false);
        assert(budget.contention == 1 && !budget.kv && !budget.weights);
    }
    assert(!budget.pageable && !budget.device && !budget.pinned);
    bhrama::StreamBudget::Lease recovered(budget, {64, 0, 32});
    for (int i = 0; i < 8; ++i)
        test_reader(path);
#ifdef BHRAMA_USE_CUDA
    test_cuda(path);
#endif
    // Truncate after the span check's file-size snapshot.
    WeightStream truncated(path, 32);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.put('a');
    }
    try {
        truncated.rows(0, 4, 2, [](auto, auto, auto) { assert(false); });
        assert(false);
    } catch (const std::runtime_error &) {
    }
    std::cout << "FlashWeight checks passed\n";
}
