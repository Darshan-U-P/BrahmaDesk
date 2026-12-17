#pragma once

#include "../../core/kv_cache/kv_block_manager.hpp"
#include "../../core/memory/memory_tier_manager.hpp"
#include "ssd_backend.hpp"

#include <atomic>
#include <functional>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace bhrama::flash_kv {

class EvictionManager {
public:
    EvictionManager(
        KVBlockManager& block_mgr,
        MemoryTierManager& tier_mgr,
        SSDStorageBackend& ssd_backend
    );

    std::function<void(uint64_t)> on_spill;

    // Record a thread-safe access sequence update for LRU ordering.
    // Returns false if block is currently evicting or missing.
    bool touch(uint64_t block_id);

    // Transactional LRU eviction: RAM -> SSD.
    bool evict_lru_one(uint64_t* evicted_block_id = nullptr);

    // Ensure at least `needed_bytes` of free RAM budget by evicting LRU blocks.
    bool ensure_ram_capacity(uint64_t needed_bytes);

    // Restore an evicted block: SSD -> RAM.
    bool restore_to_ram(uint64_t block_id);

    uint64_t last_access_seq(uint64_t block_id) const;

private:
    KVBlockManager& block_mgr_;
    MemoryTierManager& tier_mgr_;
    SSDStorageBackend& ssd_;
    mutable std::mutex tx_mtx_;
    std::atomic<uint64_t> seq_{1};
    std::unordered_map<uint64_t, uint64_t> access_seq_;
};

} // namespace bhrama::flash_kv
