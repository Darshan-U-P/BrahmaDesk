#pragma once

#include "../../core/memory/memory_tier_manager.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace bhrama::flash_kv {

enum class TransferDirection : uint8_t {
    H2D = 0,
    D2H = 1,
};

enum class TransferStatus : uint8_t {
    PENDING   = 0,
    COMPLETED = 1,
    FAILED    = 2,
};

struct CUDATransferConfig {
    size_t   num_streams             = 2;
    uint64_t vram_budget_bytes       = 256ULL * 1024 * 1024; // 256 MiB default cap
    uint64_t pinned_ram_budget_bytes = 256ULL * 1024 * 1024; // 256 MiB default cap
};

struct CUDATransferStats {
    uint64_t total_vram_allocated       = 0;
    uint64_t peak_vram_allocated        = 0;
    uint64_t total_pinned_ram_allocated = 0;
    size_t   active_transfers           = 0;
    uint64_t completed_transfers        = 0;
    uint64_t failed_transfers           = 0;
    uint64_t h2d_bytes_transferred      = 0;
    uint64_t d2h_bytes_transferred      = 0;
    double   avg_transfer_latency_ms    = 0.0;
    double   h2d_latency_ms             = 0.0;
    double   d2h_latency_ms             = 0.0;
    size_t   num_streams                = 0;
    size_t   transfer_queue_depth       = 0;
};

class CUDATransferEngine {
public:
    CUDATransferEngine() = default;
    ~CUDATransferEngine();

    CUDATransferEngine(const CUDATransferEngine&) = delete;
    CUDATransferEngine& operator=(const CUDATransferEngine&) = delete;

    bool initialize(const CUDATransferConfig& cfg = {});
    bool is_initialized() const noexcept { return initialized_; }

    // Returns allocation ID (> 0) or 0 on budget/CUDA failure.
    uint64_t allocate_device_block(size_t bytes);
    uint64_t allocate_pinned_host_block(size_t bytes);

    void* get_device_ptr(uint64_t dev_alloc_id) const;
    void* get_pinned_ptr(uint64_t pinned_alloc_id) const;

    // Fails if an active transfer is still referencing the buffer.
    bool release_device_block(uint64_t dev_alloc_id);
    bool release_pinned_host_block(uint64_t pinned_alloc_id);

    // Returns transfer_id (> 0) or 0 on failure.
    // If tier_mgr != nullptr and kv_block_id > 0, moves tier ONLY on successful completion.
    uint64_t copy_host_to_device_async(
        uint64_t pinned_alloc_id,
        uint64_t dev_alloc_id,
        size_t bytes,
        MemoryTierManager* tier_mgr = nullptr,
        uint64_t kv_block_id = 0
    );

    uint64_t copy_device_to_host_async(
        uint64_t dev_alloc_id,
        uint64_t pinned_alloc_id,
        size_t bytes,
        MemoryTierManager* tier_mgr = nullptr,
        uint64_t kv_block_id = 0
    );

    std::optional<TransferStatus> get_transfer_status(uint64_t transfer_id);
    bool wait_for_transfer(uint64_t transfer_id, bool consume = false);
    void synchronize();
    void shutdown();

    CUDATransferStats get_statistics();

private:
    struct AllocRecord {
        void*  ptr = nullptr;
        size_t bytes = 0;
        uint32_t active_refs = 0;
    };

    struct TransferRecord {
        uint64_t transfer_id = 0;
        TransferDirection dir = TransferDirection::H2D;
        TransferStatus status = TransferStatus::PENDING;
        uint64_t pinned_alloc_id = 0;
        uint64_t dev_alloc_id = 0;
        size_t bytes = 0;
        void* start_event = nullptr; // cudaEvent_t
        void* done_event  = nullptr; // cudaEvent_t
        MemoryTierManager* tier_mgr = nullptr;
        uint64_t kv_block_id = 0;
        bool finalized = false;
    };

    void finalize_transfer_locked(TransferRecord& tr, bool ok);

    mutable std::mutex mtx_;
    bool initialized_ = false;
    CUDATransferConfig cfg_{};
    std::vector<void*> streams_; // cudaStream_t
    size_t next_stream_idx_ = 0;

    std::atomic<uint64_t> next_alloc_id_{1};
    std::atomic<uint64_t> next_transfer_id_{1};

    std::unordered_map<uint64_t, AllocRecord> device_allocs_;
    std::unordered_map<uint64_t, AllocRecord> pinned_allocs_;
    std::unordered_map<uint64_t, TransferRecord> transfers_;

    CUDATransferStats stats_{};
    double total_latency_ms_ = 0.0;
};

} // namespace bhrama::flash_kv
