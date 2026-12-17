#include "../core/kv_cache/kv_block_manager.hpp"

#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

using namespace bhrama::flash_kv;

int main() {
    KVBlockConfig cfg;
    cfg.block_tokens = 16;
    cfg.kv_dim = 256;
    cfg.elem_bytes = 4;
    cfg.max_ram_blocks = 8;

    KVBlockManager mgr(cfg);
    assert(mgr.bytes_per_block() == 2ULL * 16 * 256 * 4);

    // 1. Allocation & unique IDs
    uint64_t b1 = mgr.allocate_block(0, 0, 16, MemoryTier::RAM);
    uint64_t b2 = mgr.allocate_block(0, 16, 16, MemoryTier::RAM);
    assert(b1 != 0 && b2 != 0 && b1 != b2);
    assert(mgr.block_count() == 2);

    // Duplicate key rejected
    assert(mgr.allocate_block(0, 0, 16, MemoryTier::RAM) == 0);

    // 2. Indexing & lookup
    assert(mgr.find_block_id(0, 0) == b1);
    assert(mgr.find_block_id(0, 16) == b2);
    assert(!mgr.find_block_id(1, 0).has_value());

    // 3. Pinning / ref-count protection
    assert(mgr.acquire_block(b1));
    auto m1 = mgr.get_metadata(b1);
    assert(m1.has_value() && m1->ref_count == 1 && m1->state == BlockState::PINNED);
    assert(m1->host_ptr != nullptr);

    // Cannot evict or free while pinned
    assert(!mgr.set_tier_and_state(b1, MemoryTier::SSD, BlockState::ON_SSD));
    assert(!mgr.free_block(b1));

    // Unpin -> allow tier transition & free
    assert(mgr.release_ref(b1));
    m1 = mgr.get_metadata(b1);
    assert(m1.has_value() && m1->ref_count == 0 && m1->state == BlockState::ALLOCATED);
    assert(mgr.set_tier_and_state(b1, MemoryTier::SSD, BlockState::ON_SSD));
    assert(mgr.free_block(b1));
    assert(!mgr.find_block_id(0, 0).has_value());

    // 4. Block reuse after free
    uint64_t b1_reused = mgr.allocate_block(0, 0, 16, MemoryTier::RAM);
    assert(b1_reused != 0 && b1_reused != b1);
    assert(mgr.find_block_id(0, 0) == b1_reused);

    // 5. Concurrent lookups & allocations
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&mgr, t]() {
            uint64_t id = mgr.allocate_block(t + 1, 0, 16, MemoryTier::RAM);
            assert(id != 0);
            assert(mgr.find_block_id(t + 1, 0) == id);
            assert(mgr.acquire_block(id));
            assert(mgr.release_ref(id));
        });
    }
    for (auto& th : threads) th.join();
    assert(mgr.block_count() == 6);

    std::cout << "[PASS] test_kv_block_manager: all assertions passed.\n";
    return 0;
}
