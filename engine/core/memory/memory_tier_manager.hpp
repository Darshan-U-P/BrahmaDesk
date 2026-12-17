#pragma once

#include "../kv_cache/kv_allocator.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace bhrama::flash_kv {

struct MemoryTierConfig {
    uint64_t vram_budget_bytes = 0; // 0 = no explicit cap
    uint64_t ram_budget_bytes  = 0;
    uint64_t ssd_budget_bytes  = 0;
    bool enable_automatic_tiering = true;
    bool enable_lru_eviction      = true;
};

struct MemoryTierStats {
    uint64_t vram_budget_bytes = 0;
    uint64_t vram_used_bytes   = 0;
    uint64_t ram_budget_bytes  = 0;
    uint64_t ram_used_bytes    = 0;
    uint64_t ssd_budget_bytes  = 0;
    uint64_t ssd_used_bytes    = 0;
    size_t   vram_blocks       = 0;
    size_t   ram_blocks        = 0;
    size_t   ssd_blocks        = 0;
    size_t   pinned_blocks     = 0;
    uint64_t total_evictions        = 0;
    uint64_t failed_evictions       = 0;
    uint64_t successful_restorations = 0;
    uint64_t failed_restorations     = 0;
};

class MemoryTierManager {
public:
    explicit MemoryTierManager(MemoryTierConfig cfg = {});

    bool register_block(uint64_t block_id, MemoryTier tier, uint64_t bytes);
    bool unregister_block(uint64_t block_id);
    bool move_block(uint64_t block_id, MemoryTier target_tier);
    bool can_fit(MemoryTier tier, uint64_t bytes) const;

    void set_pinned_count(size_t pinned_count);
    void record_eviction(bool success);
    void record_restoration(bool success);

    MemoryTierStats stats() const;
    const MemoryTierConfig& config() const noexcept { return cfg_; }

private:
    struct Entry {
        MemoryTier tier = MemoryTier::RAM;
        uint64_t   bytes = 0;
    };

    uint64_t budget_for(MemoryTier t) const noexcept;
    uint64_t& used_ref(MemoryTier t) noexcept;
    size_t& count_ref(MemoryTier t) noexcept;

    MemoryTierConfig cfg_;
    mutable std::mutex mtx_;
    std::unordered_map<uint64_t, Entry> entries_;
    MemoryTierStats stats_{};
};

} // namespace bhrama::flash_kv
