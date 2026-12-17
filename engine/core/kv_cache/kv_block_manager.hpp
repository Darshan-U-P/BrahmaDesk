#pragma once

#include "kv_allocator.hpp"
#include "kv_index.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace bhrama::flash_kv {

struct KVBlockConfig {
    int32_t block_tokens = 16;   // Tokens per KV block
    int32_t kv_dim = 0;          // n_head_kv * head_dim
    size_t  elem_bytes = 4;      // sizeof(float) = 4
    size_t  max_ram_blocks = 0;  // 0 = unbounded (Phase 3 enforces strict budgets)
};

struct KVBlockMetadata {
    uint64_t   block_id = 0;
    int32_t    layer_id = 0;
    int32_t    token_start = 0;
    int32_t    token_count = 0;
    size_t     block_bytes = 0;  // Total bytes for K + V (2 * block_tokens * kv_dim * elem_bytes)
    MemoryTier tier = MemoryTier::RAM;
    BlockState state = BlockState::FREE;
    uint32_t   ref_count = 0;
    uint64_t   last_access_tick = 0;
    void*      host_ptr = nullptr; // Aligned RAM buffer [K | V]
    void*      device_ptr = nullptr;
};

class KVBlockManager {
public:
    explicit KVBlockManager(KVBlockConfig cfg);
    ~KVBlockManager();

    KVBlockManager(const KVBlockManager&) = delete;
    KVBlockManager& operator=(const KVBlockManager&) = delete;

    // Allocate a new KV block for (layer_id, token_start). Returns block_id or 0 on failure.
    uint64_t allocate_block(
        int32_t layer_id,
        int32_t token_start,
        int32_t token_count,
        MemoryTier initial_tier = MemoryTier::RAM
    );

    // Lookup block_id by (layer_id, token_start).
    std::optional<uint64_t> find_block_id(int32_t layer_id, int32_t token_start) const;

    // Get a snapshot of block metadata.
    std::optional<KVBlockMetadata> get_metadata(uint64_t block_id) const;

    // Pin/unpin a block while attention/CUDA kernels are accessing it.
    bool acquire_block(uint64_t block_id);
    bool release_ref(uint64_t block_id);

    // Update tier/state. Fails if block is pinned (ref_count > 0) and moving to SSD/FREE.
    bool set_tier_and_state(uint64_t block_id, MemoryTier tier, BlockState state);

    // Release or attach host RAM buffer during SSD eviction/restoration.
    bool release_host_buffer(uint64_t block_id);
    bool attach_host_buffer(uint64_t block_id, void* host_ptr);
    bool set_device_ptr(uint64_t block_id, void* device_ptr);

    // Return a snapshot of all currently tracked blocks.
    std::vector<KVBlockMetadata> snapshot_all() const;

    // Release a block and free its host buffer. Fails if ref_count > 0.
    bool free_block(uint64_t block_id);

    // Free all blocks (for shutdown).
    void clear();

    size_t block_count() const;
    size_t bytes_per_block() const noexcept { return bytes_per_block_; }
    const KVBlockConfig& config() const noexcept { return cfg_; }

private:
    KVBlockConfig cfg_;
    size_t bytes_per_block_ = 0;
    mutable std::mutex mtx_;
    std::atomic<uint64_t> next_id_{1};
    std::atomic<uint64_t> access_tick_{1};
    KVBlockIndex index_;
    std::unordered_map<uint64_t, KVBlockMetadata> blocks_;
};

} // namespace bhrama::flash_kv
