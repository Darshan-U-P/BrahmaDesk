#pragma once
#include "../../core/kv/predictive/kv_prefetch_scheduler.hpp"

#include "../../core/kv_cache/kv_block_manager.hpp"
#include "../../core/kv_cache/kv_cache_storage.hpp"
#include "../../core/memory/memory_tier_manager.hpp"
#include "eviction_manager.hpp"
#include "ssd_backend.hpp"
#include "prefetch_engine.hpp"

#ifdef BHRAMA_USE_CUDA
#include "../../backends/cuda/attention.cuh"
#include "../../backends/cuda/kv_transfer.cuh"
#include <unordered_map>
#endif

#include <cstdint>
#include <memory>
#include <mutex>

namespace bhrama::flash_kv {

class Pipeline;
class FlashKVCacheStorage final : public IKVCacheStorage {
public:
    explicit FlashKVCacheStorage(BhramaFlashKVConfig cfg = {});
    ~FlashKVCacheStorage() override;

    FlashKVCacheStorage(const FlashKVCacheStorage&) = delete;
    FlashKVCacheStorage& operator=(const FlashKVCacheStorage&) = delete;

    bool initialize(int n_layer, int max_seq_len, int kv_dim) override;
    float* k_ptr_for_write(int layer, int pos) override;
    float* v_ptr_for_write(int layer, int pos) override;
    const float* k_ptr_for_read(int layer, int pos) override;
    const float* v_ptr_for_read(int layer, int pos) override;
    bool acquire_block(int layer, int token_start) override;
    void release_block(int layer, int token_start) override;
    void schedule(int layer, int pos, int gpu_layers, bool decode=false,
                  std::span<const float> residual={},const kv::IndexBranch* adapter=nullptr);
    kv::PredictionMetrics lookahead_metrics() const {
        std::lock_guard lock(mtx_);
        return scheduler_.metrics;
    }
    PrefetchStats prefetch_statistics() const;
    // Publish only complete, explicitly requested snapshots into a fresh directory.
    bool archive(const std::filesystem::path& directory,int positions);
    void pipeline_report(std::ostream& out,int generated=0) const;
    void flush() override;
    void reset() override;
    KVCacheStorageStats get_statistics() const override;

    // Explicit managed residency operations. CPU attention continues to read host_ptr.
    bool transfer_block_to_vram(int layer, int token_start);
    bool transfer_block_to_ram(int layer, int token_start);
    bool cuda_transfer_available() const noexcept;
#ifdef BHRAMA_USE_CUDA
    bool run_cuda_attention(
        int layer,
        const float* query,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        int context_len,
        float* output,
        bhrama::cuda_attention::AttentionTiming* timing = nullptr,
        const float* device_key = nullptr, const float* device_value = nullptr, int batch = 1, bool decode=false, bool summarize=false
    );
#endif

    const BhramaFlashKVConfig& config() const noexcept { return cfg_; }

private:
    kv::PrefetchScheduler scheduler_;
    void stop_predictions();
    void finish_prediction(uint64_t id, bool wait);
    void consumed(uint64_t id);
    std::unique_ptr<AsyncIOScheduler> io_;
    std::unique_ptr<PrefetchEngine> pf_;
    std::vector<uint64_t> pending_;
    PrefetchStats extra_{};
    AdaptiveHistory history_{};
    double gpu_ms_ = 0, previous_h2d_ = 0;
    uint64_t previous_bytes_ = 0;
    bool restore_demand(uint64_t id);
    struct Candidate {
        uint64_t id;
        Forecast hint;
        bool promote;
    };
    std::vector<Candidate> candidates_;
    void discard(uint64_t id);
    bool can_stage() const;
    bool valid_pos(int layer, int pos) const noexcept;
    int32_t block_start_for(int pos) const noexcept;
    uint64_t ensure_block_in_ram(int layer, int32_t token_start, bool create_if_missing);
#ifdef BHRAMA_USE_CUDA
    std::unique_ptr<Pipeline> pipeline_;
    std::vector<BlockRanking> ranking_;
    std::vector<int> selected_;
    void select_blocks(int layer,int end);
    bool make_device_room();
    uint64_t create_device_block(int layer, int start);
    std::vector<const float*> device_ptrs;
    std::vector<uint64_t> pinned_ids;
    bool transfer_block_to_vram_locked(uint64_t block_id);
    bool transfer_block_to_ram_locked(uint64_t block_id);
#endif

    BhramaFlashKVConfig cfg_;
    int n_layer_ = 0;
    int max_seq_ = 0;
    int kv_dim_  = 0;
    bool initialized_ = false;
    mutable std::mutex mtx_;

    std::unique_ptr<KVBlockManager>    block_mgr_;
    std::unique_ptr<MemoryTierManager> tier_mgr_;
    std::unique_ptr<SSDStorageBackend> ssd_;
    std::unique_ptr<EvictionManager>   eviction_mgr_;
#ifdef BHRAMA_USE_CUDA
    KVCacheStorageStats counters_{};
    struct DeviceBlock {
        uint64_t allocation_id = 0;
    };
    std::unique_ptr<CUDATransferEngine> cuda_tx_;
    std::unique_ptr<bhrama::cuda_attention::CUDAAttentionEngine> attention_tx_;
    int attention_n_heads_ = 0;
    int attention_n_kv_heads_ = 0;
    int attention_head_dim_ = 0;
    std::unordered_map<uint64_t, DeviceBlock> device_blocks_;
#endif
};

} // namespace bhrama::flash_kv
