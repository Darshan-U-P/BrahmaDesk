#include "../storage/bhrama_flash_kv/eviction_manager.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

using namespace bhrama::flash_kv;

int main() {
    const auto temp_dir = std::filesystem::temp_directory_path() / "bhrama_flash_kv_eviction_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);

    {
        KVBlockConfig bcfg;
        bcfg.block_tokens = 16;
        bcfg.kv_dim = 64; // 2 * 16 * 64 * 4 = 8192 bytes per block
        bcfg.elem_bytes = 4;

        KVBlockManager bmgr(bcfg);
        const uint64_t blk_bytes = bmgr.bytes_per_block();
        assert(blk_bytes == 8192);

        MemoryTierConfig tcfg;
        tcfg.ram_budget_bytes = blk_bytes * 2; // Max 2 blocks in RAM
        tcfg.ssd_budget_bytes = blk_bytes * 10;
        MemoryTierManager tmgr(tcfg);

        SSDStorageBackend ssd;
        assert(ssd.initialize(temp_dir));

        EvictionManager em(bmgr, tmgr, ssd);

        // Allocate 2 blocks in RAM
        uint64_t b1 = bmgr.allocate_block(0, 0, 16, MemoryTier::RAM);
        uint64_t b2 = bmgr.allocate_block(0, 16, 16, MemoryTier::RAM);
        assert(b1 != 0 && b2 != 0);
        assert(tmgr.register_block(b1, MemoryTier::RAM, blk_bytes));
        assert(tmgr.register_block(b2, MemoryTier::RAM, blk_bytes));

        // Write distinct patterns into b1 and b2
        auto m1 = bmgr.get_metadata(b1);
        auto m2 = bmgr.get_metadata(b2);
        std::memset(m1->host_ptr, 0x11, blk_bytes);
        std::memset(m2->host_ptr, 0x22, blk_bytes);

        // 5. LRU ordering: touch b1 after b2, so b2 is LRU
        assert(em.touch(b2));
        assert(em.touch(b1));

        // 6 & 7. Pinned-block & active-reference protection: pin b2, so b1 must be evicted instead
        assert(bmgr.acquire_block(b2));
        uint64_t evicted_id = 0;
        assert(em.evict_lru_one(&evicted_id));
        assert(evicted_id == b1);
        assert(ssd.block_exists(b1));
        assert(bmgr.get_metadata(b1)->tier == MemoryTier::SSD);
        assert(bmgr.get_metadata(b1)->host_ptr == nullptr);
        assert(bmgr.get_metadata(b2)->tier == MemoryTier::RAM);
        assert(bmgr.release_ref(b2));

        // 9. Failed SSD write (shutdown SSD -> eviction must fail and preserve b2 in RAM)
        ssd.shutdown();
        assert(!em.evict_lru_one(&evicted_id));
        assert(bmgr.get_metadata(b2)->tier == MemoryTier::RAM);
        assert(bmgr.get_metadata(b2)->host_ptr != nullptr);
        assert(tmgr.stats().failed_evictions == 1);

        // Re-initialize SSD for restoration tests
        assert(ssd.initialize(temp_dir));

        // 10. Restoration from SSD (SSD -> RAM)
        assert(em.restore_to_ram(b1));
        auto m1_restored = bmgr.get_metadata(b1);
        assert(m1_restored.has_value() && m1_restored->tier == MemoryTier::RAM && m1_restored->host_ptr != nullptr);
        const auto* bytes1 = static_cast<const uint8_t*>(m1_restored->host_ptr);
        for (size_t i = 0; i < blk_bytes; ++i) assert(bytes1[i] == 0x11);

        // 11. Corrupted SSD restoration: evict b2, corrupt its .bfkv, verify restore fails & state stays SSD
        assert(em.touch(b2));
        assert(em.evict_lru_one(&evicted_id));
        assert(evicted_id == b2);
        {
            const auto p = ssd.block_path(b2);
            std::fstream fs(p, std::ios::binary | std::ios::in | std::ios::out);
            fs.seekp(sizeof(BFKVHeader) + 8);
            char bad = 0x7F;
            fs.write(&bad, 1);
        }
        assert(!em.restore_to_ram(b2));
        assert(bmgr.get_metadata(b2)->tier == MemoryTier::SSD);
        assert(bmgr.get_metadata(b2)->host_ptr == nullptr);
        assert(tmgr.stats().failed_restorations == 1);

        // 12 & 13. Concurrent access & concurrent eviction attempts
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&]() {
                em.touch(b1);
                em.evict_lru_one(nullptr);
            });
        }
        for (auto& w : workers) w.join();

        ssd.shutdown();
    }

    std::filesystem::remove_all(temp_dir, ec);
    std::cout << "[PASS] test_eviction_manager: all assertions passed.\n";
    return 0;
}
