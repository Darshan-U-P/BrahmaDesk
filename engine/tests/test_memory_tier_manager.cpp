#include "../core/memory/memory_tier_manager.hpp"

#include <cassert>
#include <iostream>

using namespace bhrama::flash_kv;

int main() {
    MemoryTierConfig cfg;
    cfg.vram_budget_bytes = 4096;
    cfg.ram_budget_bytes  = 8192;
    cfg.ssd_budget_bytes  = 16384;
    cfg.enable_automatic_tiering = true;
    cfg.enable_lru_eviction = true;

    MemoryTierManager tm(cfg);

    // 1 & 2. Tier registration & capacity accounting
    assert(tm.register_block(1, MemoryTier::VRAM, 2048));
    assert(tm.register_block(2, MemoryTier::RAM, 4096));
    assert(tm.register_block(3, MemoryTier::SSD, 4096));
    auto st = tm.stats();
    assert(st.vram_used_bytes == 2048 && st.vram_blocks == 1);
    assert(st.ram_used_bytes  == 4096 && st.ram_blocks  == 1);
    assert(st.ssd_used_bytes  == 4096 && st.ssd_blocks  == 1);

    // 3. Budget enforcement
    assert(!tm.can_fit(MemoryTier::VRAM, 4096));
    assert(!tm.register_block(4, MemoryTier::VRAM, 4096));
    assert(tm.register_block(4, MemoryTier::RAM, 4096));
    assert(!tm.can_fit(MemoryTier::RAM, 1));

    // 4. Block movement & budget rejection
    assert(!tm.move_block(2, MemoryTier::VRAM)); // 2048 + 4096 > 4096
    assert(tm.move_block(2, MemoryTier::SSD));   // fits in SSD
    st = tm.stats();
    assert(st.ram_used_bytes == 4096 && st.ram_blocks == 1);
    assert(st.ssd_used_bytes == 8192 && st.ssd_blocks == 2);

    // 5. Unregister & stats accuracy
    assert(tm.unregister_block(1));
    tm.set_pinned_count(2);
    tm.record_eviction(true);
    tm.record_eviction(false);
    tm.record_restoration(true);
    tm.record_restoration(false);
    st = tm.stats();
    assert(st.vram_used_bytes == 0 && st.vram_blocks == 0);
    assert(st.pinned_blocks == 2);
    assert(st.total_evictions == 1 && st.failed_evictions == 1);
    assert(st.successful_restorations == 1 && st.failed_restorations == 1);

    std::cout << "[PASS] test_memory_tier_manager: all assertions passed.\n";
    return 0;
}
