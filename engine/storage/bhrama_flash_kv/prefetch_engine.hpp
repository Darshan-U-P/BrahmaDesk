#pragma once
#include "../../core/memory/stream_budget.hpp"

#include "../../core/kv_cache/kv_block_manager.hpp"
#include "../../core/memory/memory_tier_manager.hpp"
#include "async_io.hpp"
#include "eviction_manager.hpp"

#ifdef BHRAMA_USE_CUDA
#include "../../backends/cuda/kv_transfer.cuh"
#else
namespace bhrama::flash_kv { class CUDATransferEngine; }
#endif

#include <chrono>
#include <ostream>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace bhrama::flash_kv {

enum class PrefetchState : uint8_t {
    NOT_REQUESTED       = 0,
    QUEUED              = 1,
    READING_FROM_SSD    = 2,
    AVAILABLE_IN_RAM    = 3,
    TRANSFERRING_TO_VRAM = 4,
    AVAILABLE_IN_VRAM   = 5,
    FAILED              = 6,
    CANCELLED           = 7,
};

struct PrefetchConfig {
    bool       enabled              = true;
    int32_t    lookahead_layers     = 1;
    size_t     max_pending_requests = 16;
    uint64_t   max_prefetched_bytes = 64ULL * 1024 * 1024;
    IOPriority priority             = IOPriority::NORMAL;
    bool       managed = false; // FlashKV publishes the allocation after event completion.
    bool       stage_to_vram        = true;
    std::shared_ptr<StreamBudget> budget;
};

struct PrefetchStats {
    LogicalReads logical{};
    AsyncIOStats queue{};
    uint64_t pressure = 0, queued_cancel = 0, discarded = 0, ram_failures = 0, device_failures = 0;
    uint64_t stage_peak = 0, wasted_bytes = 0, estimated_misses = 0, observed_misses = 0, timed = 0;
    uint64_t horizon_sum = 0, horizon_count = 0, horizon_max = 0, evictions = 0;
    double confidence_sum = 0, restore_ema = 0, demand_ms = 0;
    void report(std::ostream &out) const;
    uint64_t attempted=0, rejected=0, resident=0, reads=0, transfers=0, transfer_failures=0;
    uint64_t inflight=0, peak_inflight=0, late=0, demand=0;
    double read_ms=0, staging_ms=0, transfer_ms=0, blocked_ssd_ms=0, blocked_h2d_ms=0;
    uint64_t total_requests            = 0;
    uint64_t successful_prefetches     = 0;
    uint64_t failed_prefetches         = 0;
    uint64_t cancelled_prefetches      = 0;
    uint64_t duplicate_requests_avoided = 0;
    uint64_t ssd_bytes_loaded          = 0;
    uint64_t ram_bytes_staged          = 0;
    uint64_t vram_bytes_staged         = 0;
    uint64_t cache_hits                = 0;
    uint64_t cache_misses              = 0;
    uint64_t useful_prefetches         = 0;
    uint64_t wasted_prefetches         = 0;
    double   avg_prefetch_latency_ms   = 0.0;
};

class PrefetchEngine {
public:
    PrefetchEngine(
        KVBlockManager& block_mgr,
        MemoryTierManager& tier_mgr,
        EvictionManager& eviction_mgr,
        AsyncIOScheduler& io_scheduler,
        CUDATransferEngine* cuda_tx = nullptr
    );
    ~PrefetchEngine();

    PrefetchEngine(const PrefetchEngine&) = delete;
    PrefetchEngine& operator=(const PrefetchEngine&) = delete;

    void configure(const PrefetchConfig& cfg);
    void set_enabled(bool enabled);
    bool is_enabled() const;

    // Deterministic next-layer prediction: prefetches (current_layer + 1 .. +lookahead) at token_start.
    size_t predict_and_prefetch(int32_t current_layer, int32_t total_layers, int32_t token_start);

    // Submit a single block prefetch. Returns false if suppressed/rejected.
    bool prefetch_block(uint64_t block_id, IOPriority priority = IOPriority::NORMAL, bool promote = false,
                        Forecast hint = {});
    uint64_t take_device(uint64_t id);

    // Advance state machine (and optionally wait for completion).
    PrefetchState poll(uint64_t block_id, bool wait_for_completion = false);

    // Mark a block as consumed by attention (tracks useful prefetches & cache hits).
    bool consume_block(uint64_t block_id);

    // Notify that a block was evicted or cancelled before consumption.
    void notify_evicted(uint64_t block_id);

    bool cancel(uint64_t block_id, bool defer = false);
    Forecast forecast(uint64_t block_id) const;
    void cancel_all();
    void shutdown();

    PrefetchState get_state(uint64_t block_id) const;
    PrefetchStats get_statistics() const;

private:
  friend struct PredictionFixture;
  decltype(&KVAllocator::alloc_aligned) allocate_ = KVAllocator::alloc_aligned;
  struct PrefetchEntry {
      uint64_t block_id = 0;
      PrefetchState state = PrefetchState::NOT_REQUESTED;
      uint64_t io_req_id = 0;
      uint64_t cuda_tx_id = 0;
      uint64_t pinned_alloc_id = 0;
      uint64_t dev_alloc_id = 0;
      size_t bytes = 0;
      Forecast hint{};
      bool discard = false;
      bool promote = false;
      bool consumed = false;
      bool wasted_counted = false;
      std::chrono::steady_clock::time_point started_at;
    };

    size_t pending_count_locked() const;
    void record_latency_locked(const PrefetchEntry& e);

    KVBlockManager& block_mgr_;
    MemoryTierManager& tier_mgr_;
    EvictionManager& eviction_mgr_;
    AsyncIOScheduler& io_;
    CUDATransferEngine* cuda_tx_ = nullptr;

    // Promotion and eviction callbacks may re-enter on the storage thread.
    std::recursive_mutex transition_;
    mutable std::mutex mtx_;
    PrefetchConfig cfg_{};
    bool shutting_down_ = false;
    std::unordered_map<uint64_t, PrefetchEntry> entries_;
    PrefetchStats stats_{};
    uint64_t staged_bytes_ = 0;
    double total_latency_ms_ = 0.0;
};

} // namespace bhrama::flash_kv
