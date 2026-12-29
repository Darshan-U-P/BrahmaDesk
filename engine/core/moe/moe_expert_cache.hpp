#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <unordered_map>

namespace bhrama::moe {

struct VramExpertEntry {
    int layer = 0;
    int expert = 0;
    void* d_gate = nullptr;
    void* d_up = nullptr;
    void* d_down = nullptr;
    size_t bytes = 0;
    uint32_t access_count = 1;
    bool pending_async = false;
    bool prefetched = false;
    size_t gate_bytes = 0, up_bytes = 0; // down = total - gate - up
};

struct VramExpertCacheStats {
    size_t budget_bytes = 0;
    size_t used_bytes = 0;
    size_t resident_experts = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t h2d_bytes = 0;
    uint64_t prefetch_requests = 0;
    uint64_t prefetch_hits = 0, reused = 0;
};

// VRAM-aware LRU cache for MoE routed expert slices (gate, up, down).
class VramExpertCache {
public:
    using Overwrite = bool (*)(void*, const void*, size_t);
    void configure(size_t budget_bytes) {
        budget_bytes_ = budget_bytes;
    }

    size_t budget_bytes() const noexcept { return budget_bytes_; }
    size_t used_bytes() const noexcept { return used_bytes_; }

    VramExpertCacheStats stats() const noexcept {
        return {
            budget_bytes_,
            used_bytes_,
            map_.size(),
            hits_,
            misses_,
            evictions_,
            h2d_bytes_,
            prefetch_requests_,
            prefetch_hits_, reused_
        };
    }

    template <typename FreeFn>
    void clear(FreeFn&& free_fn) {
        for (auto& entry : lru_) {
            if (entry.d_gate) free_fn(entry.d_gate);
            if (entry.d_up)   free_fn(entry.d_up);
            if (entry.d_down) free_fn(entry.d_down);
        }
        lru_.clear();
        map_.clear();
        used_bytes_ = 0;
        hits_ = 0;
        misses_ = 0;
        evictions_ = 0;
        h2d_bytes_ = 0;
        prefetch_requests_ = 0;
        prefetch_hits_ = reused_ = 0;
    }

    bool contains(int layer, int expert) const noexcept {
        return map_.find(make_key(layer, expert)) != map_.end();
    }

    template <typename AllocAsyncFn, typename FreeFn>
    bool prefetch_async(
        int layer, int expert,
        const void* h_gate, size_t gate_bytes,
        const void* h_up,   size_t up_bytes,
        const void* h_down, size_t down_bytes,
        AllocAsyncFn&& alloc_async_fn,
        FreeFn&& free_fn
    ) {
        const uint64_t key = make_key(layer, expert);
        if (map_.find(key) != map_.end()) return true;
        const size_t total_bytes = gate_bytes + up_bytes + down_bytes;
        if (total_bytes == 0 || total_bytes > budget_bytes_) return false;
        // Only prefetch when free budget fits without evicting active experts.
        if (used_bytes_ + total_bytes > budget_bytes_) return false;
        void* d_g = alloc_async_fn(h_gate, gate_bytes);
        void* d_u = d_g ? alloc_async_fn(h_up, up_bytes) : nullptr;
        void* d_d = (d_g && d_u) ? alloc_async_fn(h_down, down_bytes) : nullptr;
        if (!d_g || !d_u || !d_d) {
            if (d_g) free_fn(d_g);
            if (d_u) free_fn(d_u);
            if (d_d) free_fn(d_d);
            return false;
        }
        ++prefetch_requests_;
        h2d_bytes_ += total_bytes;
        used_bytes_ += total_bytes;
        lru_.push_front(VramExpertEntry{layer, expert, d_g, d_u, d_d, total_bytes, 1, true, true, gate_bytes, up_bytes});
        map_[key] = lru_.begin();
        return true;
    }

    template <typename AllocUploadFn, typename FreeFn, typename SyncFn>
    const VramExpertEntry* get_or_upload_sync(
        int layer, int expert,
        const void* h_gate, size_t gate_bytes,
        const void* h_up,   size_t up_bytes,
        const void* h_down, size_t down_bytes,
        AllocUploadFn&& alloc_upload_fn,
        FreeFn&& free_fn,
        SyncFn&& sync_fn, Overwrite overwrite = nullptr
    ) {
        const uint64_t key = make_key(layer, expert);
        auto it = map_.find(key);
        if (it != map_.end()) {
            ++hits_;
            ++it->second->access_count;
            if (it->second->prefetched) {
                ++prefetch_hits_;
                it->second->prefetched = false;
            }
            if (it->second->pending_async) {
                sync_fn();
                it->second->pending_async = false;
            }
            lru_.splice(lru_.begin(), lru_, it->second);
            return &(*it->second);
        }
        return get_or_upload(layer, expert, h_gate, gate_bytes, h_up, up_bytes, h_down, down_bytes,
                             std::forward<AllocUploadFn>(alloc_upload_fn), std::forward<FreeFn>(free_fn), overwrite);
    }

    template <typename AllocUploadFn, typename FreeFn>
    const VramExpertEntry* get_or_upload(
        int layer, int expert,
        const void* h_gate, size_t gate_bytes,
        const void* h_up,   size_t up_bytes,
        const void* h_down, size_t down_bytes,
        AllocUploadFn&& alloc_upload_fn,
        FreeFn&& free_fn, Overwrite overwrite = nullptr
    ) {
        const uint64_t key = make_key(layer, expert);
        auto it = map_.find(key);
        if (it != map_.end()) {
            ++hits_;
            ++it->second->access_count;
            lru_.splice(lru_.begin(), lru_, it->second);
            return &(*it->second);
        }

        const size_t total_bytes = gate_bytes + up_bytes + down_bytes;
        if (total_bytes == 0 || total_bytes > budget_bytes_) {
            ++misses_;
            return nullptr;
        }

        while (used_bytes_ + total_bytes > budget_bytes_ && !lru_.empty()) {
            // Frequency-aware LRU: inspect up to 8 coldest tail entries, evict lowest access_count.
            auto victim = std::prev(lru_.end());
            auto scan = victim;
            for (int step = 0; step < 7 && scan != lru_.begin(); ++step) {
                --scan;
                if (scan->access_count < victim->access_count) {
                    victim = scan;
                }
            }
            const uint64_t evict_key = make_key(victim->layer, victim->expert);
            // The caller orders all overwrites after previous consumers.
            // Never overwrite an outstanding async upload or infer individual
            // allocation capacities from aggregate bytes alone.
            if (overwrite && !victim->pending_async && used_bytes_ <= budget_bytes_ &&
                victim->bytes == total_bytes && victim->gate_bytes == gate_bytes &&
                victim->up_bytes == up_bytes) {
                map_.erase(evict_key);
                ++evictions_;
                ++misses_;
                auto copy = [&](void* dst, const void* src, size_t bytes) {
                    if (!overwrite(dst, src, bytes)) return false;
                    h2d_bytes_ += bytes;
                    return true;
                };
                if (!copy(victim->d_gate, h_gate, gate_bytes) ||
                    !copy(victim->d_up, h_up, up_bytes) ||
                    !copy(victim->d_down, h_down, down_bytes)) {
                    // The old expert is no longer valid after a partial write.
                    free_fn(victim->d_gate);
                    free_fn(victim->d_up);
                    free_fn(victim->d_down);
                    used_bytes_ -= victim->bytes;
                    lru_.erase(victim);
                    return nullptr;
                }
                victim->layer = layer;
                victim->expert = expert;
                victim->access_count = 1;
                victim->prefetched = false;
                lru_.splice(lru_.begin(), lru_, victim);
                map_[key] = lru_.begin();
                ++reused_;
                return &lru_.front();
            }
            if (victim->d_gate) free_fn(victim->d_gate);
            if (victim->d_up)   free_fn(victim->d_up);
            if (victim->d_down) free_fn(victim->d_down);
            used_bytes_ -= victim->bytes;
            map_.erase(evict_key);
            lru_.erase(victim);
            ++evictions_;
        }

        if (used_bytes_ + total_bytes > budget_bytes_) {
            ++misses_;
            return nullptr;
        }

        void* d_g = alloc_upload_fn(h_gate, gate_bytes);
        void* d_u = d_g ? alloc_upload_fn(h_up, up_bytes) : nullptr;
        void* d_d = (d_g && d_u) ? alloc_upload_fn(h_down, down_bytes) : nullptr;
        if (!d_g || !d_u || !d_d) {
            if (d_g) free_fn(d_g);
            if (d_u) free_fn(d_u);
            if (d_d) free_fn(d_d);
            ++misses_;
            return nullptr;
        }

        ++misses_;
        h2d_bytes_ += total_bytes;
        used_bytes_ += total_bytes;
        lru_.push_front(VramExpertEntry{layer, expert, d_g, d_u, d_d, total_bytes, 1, false, false, gate_bytes, up_bytes});
        map_[key] = lru_.begin();
        return &lru_.front();
    }

private:
    static uint64_t make_key(int layer, int expert) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert));
    }

    size_t budget_bytes_ = 0;
    size_t used_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
    uint64_t h2d_bytes_ = 0;
    uint64_t prefetch_requests_ = 0;
    uint64_t prefetch_hits_ = 0, reused_ = 0;
    std::list<VramExpertEntry> lru_;
    std::unordered_map<uint64_t, std::list<VramExpertEntry>::iterator> map_;
};

} // namespace bhrama::moe
