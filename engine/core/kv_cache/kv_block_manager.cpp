#include "kv_block_manager.hpp"

#include <cstring>

namespace bhrama::flash_kv {

KVBlockManager::KVBlockManager(KVBlockConfig cfg) : cfg_(cfg) {
    if (cfg_.block_tokens > 0 && cfg_.kv_dim > 0 && cfg_.elem_bytes > 0) {
        // 2x for K and V tensors
        bytes_per_block_ = 2ULL * static_cast<size_t>(cfg_.block_tokens) *
                           static_cast<size_t>(cfg_.kv_dim) * cfg_.elem_bytes;
    }
}

KVBlockManager::~KVBlockManager() {
    clear();
}

uint64_t KVBlockManager::allocate_block(
    int32_t layer_id,
    int32_t token_start,
    int32_t token_count,
    MemoryTier initial_tier
) {
    if (bytes_per_block_ == 0 || token_count <= 0 || token_count > cfg_.block_tokens) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(mtx_);
    if (cfg_.max_ram_blocks > 0 && initial_tier == MemoryTier::RAM && blocks_.size() >= cfg_.max_ram_blocks) {
        return 0;
    }

    KVBlockKey key{layer_id, token_start};
    if (index_.lookup(key).has_value()) {
        return 0; // Already exists
    }

    void* host_buf = nullptr;
    if (initial_tier == MemoryTier::RAM) {
        host_buf = KVAllocator::alloc_aligned(bytes_per_block_);
        if (!host_buf) return 0;
        std::memset(host_buf, 0, bytes_per_block_);
    }

    const uint64_t id = next_id_.fetch_add(1, std::memory_order_relaxed);
    KVBlockMetadata meta{};
    meta.block_id = id;
    meta.layer_id = layer_id;
    meta.token_start = token_start;
    meta.token_count = token_count;
    meta.block_bytes = bytes_per_block_;
    meta.tier = initial_tier;
    meta.state = (initial_tier == MemoryTier::SSD) ? BlockState::ON_SSD : BlockState::ALLOCATED;
    meta.ref_count = 0;
    meta.last_access_tick = access_tick_.fetch_add(1, std::memory_order_relaxed);
    meta.host_ptr = host_buf;

    blocks_.emplace(id, meta);
    index_.insert(key, id);
    return id;
}

std::optional<uint64_t> KVBlockManager::find_block_id(int32_t layer_id, int32_t token_start) const {
    return index_.lookup(KVBlockKey{layer_id, token_start});
}

std::optional<KVBlockMetadata> KVBlockManager::get_metadata(uint64_t block_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) return std::nullopt;
    return it->second;
}

bool KVBlockManager::acquire_block(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) return false;
    it->second.ref_count += 1;
    it->second.state = BlockState::PINNED;
    it->second.last_access_tick = access_tick_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool KVBlockManager::release_ref(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end() || it->second.ref_count == 0) return false;
    it->second.ref_count -= 1;
    if (it->second.ref_count == 0 && it->second.state == BlockState::PINNED) {
        it->second.state = (it->second.tier == MemoryTier::SSD) ? BlockState::ON_SSD : BlockState::ALLOCATED;
    }
    return true;
}

bool KVBlockManager::set_tier_and_state(uint64_t block_id, MemoryTier tier, BlockState state) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) return false;
    if (it->second.ref_count > 0 && (tier == MemoryTier::SSD || state == BlockState::FREE || state == BlockState::EVICTING)) {
        return false; // Never move/evict a pinned block
    }
    it->second.tier = tier;
    it->second.state = state;
    return true;
}

bool KVBlockManager::release_host_buffer(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end() || it->second.ref_count > 0) return false;
    KVAllocator::free_aligned(it->second.host_ptr);
    it->second.host_ptr = nullptr;
    return true;
}

bool KVBlockManager::attach_host_buffer(uint64_t block_id, void* host_ptr) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end() || it->second.host_ptr != nullptr || !host_ptr) return false;
    it->second.host_ptr = host_ptr;
    return true;
}

bool KVBlockManager::set_device_ptr(uint64_t block_id, void* device_ptr) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) return false;
    it->second.device_ptr = device_ptr;
    return true;
}

std::vector<KVBlockMetadata> KVBlockManager::snapshot_all() const {
    std::lock_guard<std::mutex> lock(mtx_);
    std::vector<KVBlockMetadata> out;
    out.reserve(blocks_.size());
    for (const auto& [id, meta] : blocks_) out.push_back(meta);
    return out;
}

bool KVBlockManager::free_block(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = blocks_.find(block_id);
    if (it == blocks_.end()) return false;
    if (it->second.ref_count > 0) return false;

    index_.erase(KVBlockKey{it->second.layer_id, it->second.token_start});
    KVAllocator::free_aligned(it->second.host_ptr);
    blocks_.erase(it);
    return true;
}

void KVBlockManager::clear() {
    std::lock_guard<std::mutex> lock(mtx_);
    for (auto& [id, meta] : blocks_) {
        KVAllocator::free_aligned(meta.host_ptr);
        meta.host_ptr = nullptr;
    }
    blocks_.clear();
    index_.clear();
}

size_t KVBlockManager::block_count() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return blocks_.size();
}

} // namespace bhrama::flash_kv
