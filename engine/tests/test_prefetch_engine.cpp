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

int main() {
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
    std::filesystem::remove_all(temp_dir, ec);
    return 0;
}
