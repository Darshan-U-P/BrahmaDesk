#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>

namespace bhrama::flash_kv {

struct KVBlockKey {
    int32_t layer_id = 0;
    int32_t token_start = 0;

    bool operator==(const KVBlockKey& other) const noexcept {
        return layer_id == other.layer_id && token_start == other.token_start;
    }
};

struct KVBlockKeyHash {
    size_t operator()(const KVBlockKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.layer_id)) << 32) |
                     static_cast<uint32_t>(k.token_start);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

// Thread-safe mapping: (layer_id, token_start) -> block_id.
class KVBlockIndex {
public:
    bool insert(const KVBlockKey& key, uint64_t block_id) {
        std::unique_lock<std::shared_mutex> lock(mtx_);
        auto [it, inserted] = map_.emplace(key, block_id);
        return inserted;
    }

    void upsert(const KVBlockKey& key, uint64_t block_id) {
        std::unique_lock<std::shared_mutex> lock(mtx_);
        map_[key] = block_id;
    }

    std::optional<uint64_t> lookup(const KVBlockKey& key) const {
        std::shared_lock<std::shared_mutex> lock(mtx_);
        auto it = map_.find(key);
        if (it == map_.end()) return std::nullopt;
        return it->second;
    }

    bool erase(const KVBlockKey& key) {
        std::unique_lock<std::shared_mutex> lock(mtx_);
        return map_.erase(key) > 0;
    }

    void clear() {
        std::unique_lock<std::shared_mutex> lock(mtx_);
        map_.clear();
    }

    size_t size() const {
        std::shared_lock<std::shared_mutex> lock(mtx_);
        return map_.size();
    }

private:
    mutable std::shared_mutex mtx_;
    std::unordered_map<KVBlockKey, uint64_t, KVBlockKeyHash> map_;
};

} // namespace bhrama::flash_kv
