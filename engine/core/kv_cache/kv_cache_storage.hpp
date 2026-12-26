#pragma once
#include "../kv/predictive/kv_prediction_config.hpp"
#include "../memory/stream_budget.hpp"

#include "../../storage/bhrama_flash_kv/selection.hpp"
#include "../../storage/bhrama_flash_kv/adaptive.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace bhrama::flash_kv {

struct BhramaFlashKVConfig {
    bool     enabled                  = false; // Disabled by default
    int32_t  block_size_tokens        = 16;
    uint64_t vram_budget_bytes        = 0;
    uint64_t ram_budget_bytes         = 512ULL * 1024 * 1024;
    uint64_t ssd_budget_bytes         = 4ULL * 1024 * 1024 * 1024;
    std::filesystem::path cache_directory;
    bool     enable_async_io          = true;
    Selection selection = Selection::Exact;
    int selection_budget = 0, selection_percent=0, recent_window = 0;
    bool selection_stats = false;
    bool prefetch_stats = false;
    int prefetch_inflight = 4;
    uint64_t prefetch_ram = 8ull << 20, prefetch_vram = 8ull << 20;
    bool     enable_prefetch          = false;
    bool     enable_lru_eviction      = true;
    int32_t  prefetch_lookahead_layers = 1;
    AdaptiveConfig prediction{};
    std::shared_ptr<StreamBudget> budget;
    bool allow_cuda = true;
    bool shared_softmax = false;
    kv::PredictionConfig lookahead;
};

struct KVCacheStorageStats {
    uint64_t lookups = 0, hits = 0, direct = 0, h2d = 0, d2h = 0;
    uint64_t skipped=0, accessed=0;
    double selection_ms=0;
    double staging_ms = 0, attention_ms = 0;
    uint64_t ram_used_bytes = 0;
    uint64_t vram_used_bytes = 0;
    uint64_t ssd_used_bytes = 0;
    uint64_t evictions      = 0;
    uint64_t restorations   = 0;
};

// Abstract KV-cache storage interface between TransformerEngine and backing storage.
class IKVCacheStorage {
public:
    virtual ~IKVCacheStorage() = default;

    virtual bool initialize(int n_layer, int max_seq_len, int kv_dim) = 0;
    virtual float* k_ptr_for_write(int layer, int pos) = 0;
    virtual float* v_ptr_for_write(int layer, int pos) = 0;
    virtual const float* k_ptr_for_read(int layer, int pos) = 0;
    virtual const float* v_ptr_for_read(int layer, int pos) = 0;
    virtual bool acquire_block(int layer, int token_start) = 0;
    virtual void release_block(int layer, int token_start) = 0;
    virtual void flush() = 0;
    virtual void reset() = 0;
    virtual KVCacheStorageStats get_statistics() const = 0;
};

// Default contiguous F32 KV-cache implementation (preserves original behavior).
class ContiguousKVCacheStorage final : public IKVCacheStorage {
public:
    bool initialize(int n_layer, int max_seq_len, int kv_dim) override {
        n_layer_ = n_layer;
        max_seq_ = max_seq_len;
        kv_dim_ = kv_dim;
        const size_t need = static_cast<size_t>(n_layer_) * max_seq_ * kv_dim_;
        if (k_.size() != need) k_.assign(need, 0.0f);
        if (v_.size() != need) v_.assign(need, 0.0f);
        return true;
    }

    float* k_ptr_for_write(int layer, int pos) override {
        if (layer < 0 || layer >= n_layer_ || pos < 0 || pos >= max_seq_) return nullptr;
        return k_.data() + (static_cast<size_t>(layer) * max_seq_ + pos) * kv_dim_;
    }
    float* v_ptr_for_write(int layer, int pos) override {
        if (layer < 0 || layer >= n_layer_ || pos < 0 || pos >= max_seq_) return nullptr;
        return v_.data() + (static_cast<size_t>(layer) * max_seq_ + pos) * kv_dim_;
    }
    const float* k_ptr_for_read(int layer, int pos) override {
        if (layer < 0 || layer >= n_layer_ || pos < 0 || pos >= max_seq_) return nullptr;
        return k_.data() + (static_cast<size_t>(layer) * max_seq_ + pos) * kv_dim_;
    }
    const float* v_ptr_for_read(int layer, int pos) override {
        if (layer < 0 || layer >= n_layer_ || pos < 0 || pos >= max_seq_) return nullptr;
        return v_.data() + (static_cast<size_t>(layer) * max_seq_ + pos) * kv_dim_;
    }
    bool acquire_block(int, int) override { return true; }
    void release_block(int, int) override {}
    void flush() override {}
    void reset() override {
        k_.clear();
        v_.clear();
        n_layer_ = max_seq_ = kv_dim_ = 0;
    }
    KVCacheStorageStats get_statistics() const override {
        KVCacheStorageStats s{};
        s.ram_used_bytes = (k_.size() + v_.size()) * sizeof(float);
        return s;
    }

private:
    int n_layer_ = 0;
    int max_seq_ = 0;
    int kv_dim_  = 0;
    std::vector<float> k_;
    std::vector<float> v_;
};

} // namespace bhrama::flash_kv
