#include "memory_tier_manager.hpp"

namespace bhrama::flash_kv {

MemoryTierManager::MemoryTierManager(MemoryTierConfig cfg) : cfg_(cfg) {
    stats_.vram_budget_bytes = cfg_.vram_budget_bytes;
    stats_.ram_budget_bytes  = cfg_.ram_budget_bytes;
    stats_.ssd_budget_bytes  = cfg_.ssd_budget_bytes;
}

uint64_t MemoryTierManager::budget_for(MemoryTier t) const noexcept {
    switch (t) {
        case MemoryTier::VRAM: return cfg_.vram_budget_bytes;
        case MemoryTier::RAM:  return cfg_.ram_budget_bytes;
        case MemoryTier::SSD:  return cfg_.ssd_budget_bytes;
    }
    return 0;
}

uint64_t& MemoryTierManager::used_ref(MemoryTier t) noexcept {
    switch (t) {
        case MemoryTier::VRAM: return stats_.vram_used_bytes;
        case MemoryTier::RAM:  return stats_.ram_used_bytes;
        case MemoryTier::SSD:  return stats_.ssd_used_bytes;
    }
    return stats_.ram_used_bytes;
}

size_t& MemoryTierManager::count_ref(MemoryTier t) noexcept {
    switch (t) {
        case MemoryTier::VRAM: return stats_.vram_blocks;
        case MemoryTier::RAM:  return stats_.ram_blocks;
        case MemoryTier::SSD:  return stats_.ssd_blocks;
    }
    return stats_.ram_blocks;
}

bool MemoryTierManager::can_fit(MemoryTier tier, uint64_t bytes) const {
    std::lock_guard<std::mutex> lock(mtx_);
    const uint64_t budget = budget_for(tier);
    if (budget == 0) return true;
    const uint64_t used = const_cast<MemoryTierManager*>(this)->used_ref(tier);
    return used + bytes <= budget;
}

bool MemoryTierManager::register_block(uint64_t block_id, MemoryTier tier, uint64_t bytes) {
    if (block_id == 0 || bytes == 0) return false;
    std::lock_guard<std::mutex> lock(mtx_);
    if (entries_.find(block_id) != entries_.end()) return false;

    const uint64_t budget = budget_for(tier);
    uint64_t& used = used_ref(tier);
    if (budget > 0 && used + bytes > budget) return false;

    used += bytes;
    count_ref(tier) += 1;
    entries_.emplace(block_id, Entry{tier, bytes});
    return true;
}

bool MemoryTierManager::unregister_block(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = entries_.find(block_id);
    if (it == entries_.end()) return false;

    uint64_t& used = used_ref(it->second.tier);
    size_t& cnt = count_ref(it->second.tier);
    used = (used >= it->second.bytes) ? (used - it->second.bytes) : 0;
    if (cnt > 0) cnt -= 1;
    entries_.erase(it);
    return true;
}

bool MemoryTierManager::move_block(uint64_t block_id, MemoryTier target_tier) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = entries_.find(block_id);
    if (it == entries_.end()) return false;
    if (it->second.tier == target_tier) return true;

    const uint64_t bytes = it->second.bytes;
    const uint64_t target_budget = budget_for(target_tier);
    uint64_t& target_used = used_ref(target_tier);
    if (target_budget > 0 && target_used + bytes > target_budget) {
        return false;
    }

    uint64_t& src_used = used_ref(it->second.tier);
    size_t& src_cnt = count_ref(it->second.tier);
    src_used = (src_used >= bytes) ? (src_used - bytes) : 0;
    if (src_cnt > 0) src_cnt -= 1;

    target_used += bytes;
    count_ref(target_tier) += 1;
    it->second.tier = target_tier;
    return true;
}

void MemoryTierManager::set_pinned_count(size_t pinned_count) {
    std::lock_guard<std::mutex> lock(mtx_);
    stats_.pinned_blocks = pinned_count;
}

void MemoryTierManager::record_eviction(bool success) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (success) stats_.total_evictions += 1;
    else stats_.failed_evictions += 1;
}

void MemoryTierManager::record_restoration(bool success) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (success) stats_.successful_restorations += 1;
    else stats_.failed_restorations += 1;
}

MemoryTierStats MemoryTierManager::stats() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return stats_;
}

} // namespace bhrama::flash_kv
