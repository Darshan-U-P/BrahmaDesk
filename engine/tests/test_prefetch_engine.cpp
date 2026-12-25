#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../storage/bhrama_flash_kv/prefetch_engine.hpp"

#include "../storage/bhrama_flash_kv/flash_kv.hpp"
#include <cassert>
#include <fstream>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace bhrama::flash_kv;

namespace bhrama::flash_kv {
struct PredictionFixture {
    static auto gate(SSDStorageBackend &s) { return std::unique_lock(s.mtx_); }
    static uint64_t request(PrefetchEngine &p, uint64_t id) { return p.entries_.at(id).io_req_id; }
    static void fail_ram(PrefetchEngine &p) {
        p.allocate_ = [](size_t) noexcept -> void * { return nullptr; };
    }
};
} // namespace bhrama::flash_kv

static void policy_tests() {
    AdaptiveConfig c;
    auto depth = [&](double ms, double load, int rem = 12, int pos = 16, size_t slots = 6) {
        return AdaptiveHistory::horizon(c, 1, rem, pos, 16, ms, load, slots);
    };
    assert(depth(1, 12) == 1);
    c.mode = Policy::Full;
    c.margin = 1;
    assert(depth(2, 8) == 5 && depth(6, 1) == 1 && depth(.01, 50) == 6);
    assert(depth(2, 8, 2) == 2 && depth(2, 8, 0) == 0 && depth(2, 8, 3, 15) == 0);
    assert(depth(2, 8, 12, 16, 0) == 0 && depth(2, 8, 12, 16, 2) == 2);
    assert(depth(0, 8) == 1 && depth(NAN, 8) == 1 && depth(1, INFINITY) == 1);
    assert(!c.option("--kv-max", "0") && !c.option("--kv-recent", "nan"));
    AdaptiveHistory h;
    h.layers.resize(4);
    h.sample(0, 16, 100);
    assert(h.sample(1, 16, 102) == 2);
    h.sample(2, 17, 200);
    assert(h.average == 2 && h.layers[0].ms == 2 && !h.layers[1].ms);
    h.touch(1, 1, 0, true);
    assert(h.score(c, 1, 1, 1, 1) > h.score(c, 2, 1, 1, 1));
    assert(h.slots[1].moves == 1 && h.slots[1].hits == 1);
    h.touch(1025, 2, 1, false);
    assert(h.slots[1].uses == 1 && h.slots[1].hits == 0);
    Forecast a{1, 16, 100, 2, .9, true}, b{2, 16, 101, 6, .1, true};
    assert(earlier(b, 2, a, 1) && earlier(a, 1, a, 2) && !earlier(a, 2, a, 1));
    assert(earlier({}, 3, a, 1));
}

int main() {
    policy_tests();
    const auto temp_dir = std::filesystem::temp_directory_path() / "bhrama_flash_kv_prefetch_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);

    {
        KVBlockConfig bcfg;
        bcfg.block_tokens = 16;
        bcfg.kv_dim = 64; // 8192 bytes/block
        bcfg.elem_bytes = 4;
        KVBlockManager bmgr(bcfg);
        const size_t blk_bytes = bmgr.bytes_per_block();

        MemoryTierConfig tcfg;
        tcfg.vram_budget_bytes = blk_bytes * 4;
        tcfg.ram_budget_bytes  = blk_bytes * 4;
        tcfg.ssd_budget_bytes  = blk_bytes * 16;
        MemoryTierManager tmgr(tcfg);

        SSDStorageBackend ssd;
        assert(ssd.initialize(temp_dir));
        EvictionManager em(bmgr, tmgr, ssd);
        AsyncIOScheduler io(ssd);
        assert(io.initialize(AsyncIOConfig{2, 16}));

        bool has_cuda = false;
#ifdef BHRAMA_USE_CUDA
        CUDATransferEngine cuda_tx;
        has_cuda = cuda_tx.initialize(CUDATransferConfig{2, blk_bytes * 4, blk_bytes * 4});
#endif

        PrefetchEngine pf(bmgr, tmgr, em, io,
#ifdef BHRAMA_USE_CUDA
            has_cuda ? &cuda_tx : nullptr
#else
            nullptr
#endif
        );
        PrefetchConfig pcfg;
        pcfg.lookahead_layers = 2;
        pcfg.max_pending_requests = 8;
        pcfg.stage_to_vram = has_cuda;
        pf.configure(pcfg);

        // Allocate layer 1 & layer 2 blocks, populate & evict them to SSD
        uint64_t b_l1 = bmgr.allocate_block(1, 0, 16, MemoryTier::RAM);
        uint64_t b_l2 = bmgr.allocate_block(2, 0, 16, MemoryTier::RAM);
        assert(b_l1 && b_l2);
        assert(tmgr.register_block(b_l1, MemoryTier::RAM, blk_bytes));
        assert(tmgr.register_block(b_l2, MemoryTier::RAM, blk_bytes));
        std::memset(bmgr.get_metadata(b_l1)->host_ptr, 0x33, blk_bytes);
        std::memset(bmgr.get_metadata(b_l2)->host_ptr, 0x44, blk_bytes);
        assert(em.evict_lru_one(nullptr));
        assert(em.evict_lru_one(nullptr));
        assert(bmgr.get_metadata(b_l1)->tier == MemoryTier::SSD);
        assert(bmgr.get_metadata(b_l2)->tier == MemoryTier::SSD);

        // One blocked worker makes queued, running and completed states deterministic.
        {
            AsyncIOScheduler single(ssd);
            assert(single.initialize({1, 3}));
            PrefetchEngine managed(bmgr, tmgr, em, single);
            PrefetchConfig opts;
            opts.managed = true;
            opts.max_prefetched_bytes = 2 * blk_bytes;
            managed.configure(opts);
            auto gate = PredictionFixture::gate(ssd);
            assert(managed.prefetch_block(b_l1));
            auto req = PredictionFixture::request(managed, b_l1);
            auto until = PredictionClock::now() + std::chrono::seconds(5);
            while (single.get_request_status(req) != IORequestStatus::RUNNING) {
                assert(PredictionClock::now() < until);
                std::this_thread::yield();
            }
            assert(managed.prefetch_block(b_l2));
            assert(managed.cancel(b_l2, true));
            assert(managed.poll(b_l2) == PrefetchState::CANCELLED);
            Forecast spec{2, 16, 5, 1, .2, true};
            auto s1 = single.submit_read(b_l1, blk_bytes, IOPriority::HIGH, spec);
            spec.load = 4;
            auto s2 = single.submit_read(b_l2, blk_bytes, IOPriority::LOW, spec);
            assert(s1 && s2 && !single.submit_read(b_l1, blk_bytes, IOPriority::HIGH, spec));
            auto demand = single.submit_read(b_l2, blk_bytes, IOPriority::NORMAL);
            assert(demand && single.get_statistics().queue_depth == 3);
            assert(bmgr.acquire_block(b_l1));
            assert(!managed.cancel(b_l1, true));
            bmgr.release_ref(b_l1);
            assert(managed.cancel(b_l1, true));
            gate.unlock();
            assert(managed.poll(b_l1, true) == PrefetchState::CANCELLED);
            auto first = single.wait(demand, true), second = single.wait(s2, true), third = single.wait(s1, true);
            assert(first.dispatch_order < second.dispatch_order && second.dispatch_order < third.dispatch_order);
            for (auto result : {&first, &second, &third})
                assert(result->status == IORequestStatus::COMPLETED);
            assert(managed.prefetch_block(b_l1));
            auto done = PredictionFixture::request(managed, b_l1);
            assert(single.wait(done).status == IORequestStatus::COMPLETED);
            assert(managed.cancel(b_l1, true));
            assert(managed.poll(b_l1) == PrefetchState::CANCELLED);
            auto counters = managed.get_statistics();
            assert(counters.queued_cancel == 1 && counters.discarded == 2 && !counters.successful_prefetches);
            assert(counters.wasted_bytes == 2 * blk_bytes && bmgr.get_metadata(b_l1)->tier == MemoryTier::SSD);
            PredictionFixture::fail_ram(managed);
            assert(managed.prefetch_block(b_l2));
            assert(managed.poll(b_l2, true) == PrefetchState::FAILED);
            assert(managed.get_statistics().ram_failures == 1);
            assert(bmgr.get_metadata(b_l2)->tier == MemoryTier::SSD);
        }

        // 1 & 2. Deterministic next-layer prediction from layer 0 (lookahead=2 -> prefetches layer 1 & 2)
        size_t submitted = pf.predict_and_prefetch(0, 4, 0);
        assert(submitted == 2);

        // 3. Duplicate request suppression
        assert(!pf.prefetch_block(b_l1));
        assert(pf.get_statistics().duplicate_requests_avoided >= 1);

        // 4. Wait for SSD -> RAM prefetch completion
        assert(pf.poll(b_l1, true) == PrefetchState::AVAILABLE_IN_RAM);
        assert(pf.poll(b_l2, true) == PrefetchState::AVAILABLE_IN_RAM);
        assert(bmgr.get_metadata(b_l1)->tier == MemoryTier::RAM);
        const auto* p1 = static_cast<const uint8_t*>(bmgr.get_metadata(b_l1)->host_ptr);
        for (size_t i = 0; i < blk_bytes; ++i) assert(p1[i] == 0x33);

        // 15. Useful prefetch statistics (consume b_l1)
        assert(pf.consume_block(b_l1));
        assert(pf.get_statistics().useful_prefetches == 1);

        // 16. Wasted prefetch statistics (evict b_l2 without consuming)
        pf.notify_evicted(b_l2);
        assert(pf.get_statistics().wasted_prefetches == 1);

        // 5. Real CUDA RAM -> VRAM staging
        if (has_cuda) {
            uint64_t b_l3 = bmgr.allocate_block(3, 0, 16, MemoryTier::RAM);
            assert(b_l3 && tmgr.register_block(b_l3, MemoryTier::RAM, blk_bytes));
#ifdef BHRAMA_USE_CUDA
            {
                PrefetchEngine speculative(bmgr, tmgr, em, io, &cuda_tx);
                PrefetchConfig opts;
                opts.managed = true;
                speculative.configure(opts);
                auto reserve = cuda_tx.allocate_device_block(blk_bytes * 4);
                assert(reserve && !speculative.prefetch_block(b_l3));
                assert(speculative.get_statistics().device_failures == 1);
                cuda_tx.release_device_block(reserve);
                assert(speculative.prefetch_block(b_l3));
                assert(bmgr.get_metadata(b_l3)->ref_count == 1);
                assert(speculative.cancel(b_l3, true));
                assert(speculative.poll(b_l3, true) == PrefetchState::CANCELLED);
                assert(!bmgr.get_metadata(b_l3)->ref_count && !speculative.take_device(b_l3));
                assert(!cuda_tx.get_statistics().active_transfers);
            }
#endif
            assert(pf.prefetch_block(b_l3));
            assert(pf.poll(b_l3, true) == PrefetchState::AVAILABLE_IN_VRAM);
            assert(tmgr.stats().vram_blocks == 1);
            assert(pf.consume_block(b_l3));
        }

        auto st = pf.get_statistics();
        std::cout << "[PASS] test_prefetch_engine: useful=" << st.useful_prefetches
                  << ", wasted=" << st.wasted_prefetches
                  << ", dup_avoided=" << st.duplicate_requests_avoided
                  << ", ssd_bytes=" << st.ssd_bytes_loaded
                  << ", vram_bytes=" << st.vram_bytes_staged
                  << ", avg_ms=" << st.avg_prefetch_latency_ms << "\n";

        pf.shutdown();
#ifdef BHRAMA_USE_CUDA
        if (has_cuda) cuda_tx.shutdown();
#endif
        io.shutdown();
        ssd.shutdown();
    }

    BhramaFlashKVConfig cfg;
    cfg.enabled = cfg.enable_prefetch = true;
    cfg.cache_directory = temp_dir/"integration";
    cfg.vram_budget_bytes = 1;
    cfg.ram_budget_bytes = 2*8192;
    {
        FlashKVCacheStorage cache(cfg);
        for (int trial=0; trial<5; ++trial) {
            assert(cache.initialize(4,32,64));
            for (int l : {1,2,3}) {
                auto ptr = cache.k_ptr_for_write(l,0);
                assert(ptr);
                ptr[0] = 42.f+l;
            }
            assert(cache.get_statistics().ssd_used_bytes==8192);
            auto path = cfg.cache_directory/"blocks"/"block_000001.bfkv";
            if (trial==1) std::filesystem::remove(path);
            if (trial==2) {
                std::fstream file(path,std::ios::binary|std::ios::in|std::ios::out);
                file.seekp(-1,std::ios::end);
                file.put(1);
            }
            cache.schedule(0,16,0);
            assert(cache.prefetch_statistics().total_requests==1);
            if (trial==3) { cache.reset(); continue; }
            if (trial==4) break; // destruction with pending read
            cache.schedule(0,16,0);
            if (!trial) {
                assert(cache.acquire_block(1,0));
                assert(cache.prefetch_statistics().useful_prefetches==0);
                assert(cache.k_ptr_for_read(1,0)[0]==43.f);
                cache.release_block(1,0);
                assert(cache.prefetch_statistics().useful_prefetches==1);
            } else {
                assert(!cache.acquire_block(1,0));
                assert(cache.prefetch_statistics().failed_prefetches>=1);
            }
            cache.reset();
        }
    }
#ifdef BHRAMA_USE_CUDA
    cfg.vram_budget_bytes = 8*8192;
    FlashKVCacheStorage gpu(cfg);
    assert(gpu.initialize(3,32,64));
    if (gpu.cuda_transfer_available()) {
        gpu.k_ptr_for_write(1,0)[0]=77;
        gpu.schedule(0,16,3);
        assert(gpu.prefetch_statistics().transfers==1);
        assert(gpu.k_ptr_for_read(1,0)[0]==77);
        assert(gpu.prefetch_statistics().wasted_prefetches==1);
        gpu.schedule(0,16,3);
        gpu.reset();
    }
#endif
    // Exhausted RAM defers publication even when the worker has already finished.
    // A token change must invalidate the old request without losing the SSD copy.
    cfg.prediction.mode = Policy::Full;
    cfg.vram_budget_bytes = 1;
    cfg.cache_directory = temp_dir / "full";
    {
        FlashKVCacheStorage cache(cfg);
        assert(cache.initialize(4, 64, 64));
        for (int l : {1, 2, 3}) {
            auto p = cache.k_ptr_for_write(l, 0);
            assert(p);
            p[0] = 42.f + l;
        }
        cache.schedule(0, 15, 0);
        assert(!cache.prefetch_statistics().total_requests);
        cache.schedule(0, 16, 0);
        cache.schedule(0, 16, 0);
        assert(cache.prefetch_statistics().total_requests == 1);
        cache.schedule(2, 17, 0);
        auto reader = [&] {
            for (int i = 0; i < 32; ++i) {
                assert(cache.acquire_block(1, 0));
                auto ptr = cache.k_ptr_for_read(1, 0);
                assert(ptr && ptr[0] == 43.f);
                cache.release_block(1, 0);
            }
        };
        std::thread a(reader), b(reader);
        a.join();
        b.join();
        auto stats = cache.prefetch_statistics();
        assert(stats.cancelled_prefetches == 1 && !stats.successful_prefetches);
        assert(!stats.logical.failed && stats.stage_peak <= cfg.prefetch_ram);
        cache.reset();
    }
    std::filesystem::remove_all(temp_dir, ec);
    return 0;
}
