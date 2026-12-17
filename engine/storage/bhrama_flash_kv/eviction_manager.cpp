#include "eviction_manager.hpp"

#include <limits>

namespace bhrama::flash_kv {

EvictionManager::EvictionManager(
    KVBlockManager& block_mgr,
    MemoryTierManager& tier_mgr,
    SSDStorageBackend& ssd_backend
)
    : block_mgr_(block_mgr), tier_mgr_(tier_mgr), ssd_(ssd_backend) {}

bool EvictionManager::touch(uint64_t block_id) {
    auto meta = block_mgr_.get_metadata(block_id);
    if (!meta.has_value() || meta->state == BlockState::EVICTING) return false;
    std::lock_guard<std::mutex> lock(tx_mtx_);
    access_seq_[block_id] = seq_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

uint64_t EvictionManager::last_access_seq(uint64_t block_id) const {
    std::lock_guard<std::mutex> lock(tx_mtx_);
    auto it = access_seq_.find(block_id);
    return (it == access_seq_.end()) ? 0 : it->second;
}

bool EvictionManager::evict_lru_one(uint64_t* evicted_block_id) {
    std::lock_guard<std::mutex> lock(tx_mtx_);

    const auto all = block_mgr_.snapshot_all();
    uint64_t victim_id = 0;
    uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();

    for (const auto& m : all) {
        if (m.tier != MemoryTier::RAM) continue;
        if (m.ref_count > 0) continue;
        if (m.state == BlockState::PINNED || m.state == BlockState::EVICTING ||
            m.state == BlockState::LOADING || m.state == BlockState::ON_SSD) {
            continue;
        }
        auto it = access_seq_.find(m.block_id);
        const uint64_t s = (it != access_seq_.end()) ? it->second : m.last_access_tick;
        if (s < oldest_seq) {
            oldest_seq = s;
            victim_id = m.block_id;
        }
    }

    if (victim_id == 0) {
        tier_mgr_.record_eviction(false);
        return false;
    }

    auto victim = block_mgr_.get_metadata(victim_id);
    if (!victim.has_value() || !victim->host_ptr || victim->ref_count > 0) {
        tier_mgr_.record_eviction(false);
        return false;
    }

    if (!tier_mgr_.can_fit(MemoryTier::SSD, victim->block_bytes)) {
        tier_mgr_.record_eviction(false);
        return false;
    }

    // 1. Mark EVICTING
    if (!block_mgr_.set_tier_and_state(victim_id, MemoryTier::RAM, BlockState::EVICTING)) {
        tier_mgr_.record_eviction(false);
        return false;
    }

    // 2. Persist to SSD
    if (!ssd_.write_block(*victim, victim->host_ptr, victim->block_bytes, KVDataType::F32) ||
        !ssd_.block_exists(victim_id)) {
        block_mgr_.set_tier_and_state(victim_id, MemoryTier::RAM, BlockState::ALLOCATED);
        tier_mgr_.record_eviction(false);
        return false;
    }

    // 3. Update tier accounting
    if (!tier_mgr_.move_block(victim_id, MemoryTier::SSD)) {
        ssd_.delete_block(victim_id);
        block_mgr_.set_tier_and_state(victim_id, MemoryTier::RAM, BlockState::ALLOCATED);
        tier_mgr_.record_eviction(false);
        return false;
    }

    // 4. Commit metadata & release RAM buffer
    block_mgr_.set_tier_and_state(victim_id, MemoryTier::SSD, BlockState::ON_SSD);
    block_mgr_.release_host_buffer(victim_id);
    tier_mgr_.record_eviction(true);
    if (on_spill) on_spill(victim_id);
    if (evicted_block_id) *evicted_block_id = victim_id;
    return true;
}

bool EvictionManager::ensure_ram_capacity(uint64_t needed_bytes) {
    if (tier_mgr_.can_fit(MemoryTier::RAM, needed_bytes)) return true;
    if (!tier_mgr_.config().enable_lru_eviction) return false;

    while (!tier_mgr_.can_fit(MemoryTier::RAM, needed_bytes)) {
        if (!evict_lru_one(nullptr)) return false;
    }
    return true;
}

bool EvictionManager::restore_to_ram(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(tx_mtx_);

    auto meta = block_mgr_.get_metadata(block_id);
    if (!meta.has_value() || meta->tier != MemoryTier::SSD) {
        tier_mgr_.record_restoration(false);
        return false;
    }
    if (!ssd_.block_exists(block_id) || !tier_mgr_.can_fit(MemoryTier::RAM, meta->block_bytes)) {
        tier_mgr_.record_restoration(false);
        return false;
    }

    void* ram_buf = KVAllocator::alloc_aligned(meta->block_bytes);
    if (!ram_buf) {
        tier_mgr_.record_restoration(false);
        return false;
    }

    size_t read_bytes = 0;
    if (!ssd_.read_block(block_id, ram_buf, meta->block_bytes, &read_bytes) ||
        read_bytes != meta->block_bytes) {
        KVAllocator::free_aligned(ram_buf);
        tier_mgr_.record_restoration(false);
        return false;
    }

    if (!tier_mgr_.move_block(block_id, MemoryTier::RAM)) {
        KVAllocator::free_aligned(ram_buf);
        tier_mgr_.record_restoration(false);
        return false;
    }

    if (!block_mgr_.attach_host_buffer(block_id, ram_buf)) {
        tier_mgr_.move_block(block_id, MemoryTier::SSD);
        KVAllocator::free_aligned(ram_buf);
        tier_mgr_.record_restoration(false);
        return false;
    }

    block_mgr_.set_tier_and_state(block_id, MemoryTier::RAM, BlockState::ALLOCATED);
    access_seq_[block_id] = seq_.fetch_add(1, std::memory_order_relaxed);
    tier_mgr_.record_restoration(true);
    return true;
}

} // namespace bhrama::flash_kv
