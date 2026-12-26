#pragma once

#include "../../core/kv_cache/kv_block_manager.hpp"
#include "flash_kv_format.hpp"

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <filesystem>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>

namespace bhrama::flash_kv {

struct SSDBlockInfo {
    uint64_t   block_id = 0;
    int32_t    layer_id = 0;
    int32_t    token_start = 0;
    int32_t    token_count = 0;
    uint64_t   element_count = 0;
    KVDataType data_type = KVDataType::F32;
    uint64_t   payload_size = 0;
    uint64_t   checksum = 0;
};

struct LogicalReads {
    uint64_t count = 0, bytes = 0, failed = 0;
    uint64_t peak_concurrent = 0;
    double ms = 0;
};
class SSDStorageBackend {
public:
    SSDStorageBackend() = default;
    ~SSDStorageBackend();

    SSDStorageBackend(const SSDStorageBackend&) = delete;
    SSDStorageBackend& operator=(const SSDStorageBackend&) = delete;

    bool initialize(const std::filesystem::path& storage_directory);
    bool write_block(const KVBlockMetadata& meta, const void* data, size_t size, KVDataType dtype = KVDataType::F32);
    LogicalReads reads() const {
        std::lock_guard lock(metrics_mtx_);
        auto copy=reads_;
        copy.peak_concurrent=peak_reads_.load(std::memory_order_relaxed);
        return copy;
    }
    bool read_block(uint64_t block_id, void* destination, size_t capacity, size_t* out_bytes = nullptr);
    bool delete_block(uint64_t block_id);
    bool block_exists(uint64_t block_id) const;
    std::optional<SSDBlockInfo> get_block_metadata(uint64_t block_id) const;
    uint64_t get_storage_usage() const;
    void flush();
    void shutdown();

    bool is_initialized() const noexcept { return initialized_; }
    std::filesystem::path block_path(uint64_t block_id) const;

private:
  friend struct PredictionFixture;
  LogicalReads reads_{};
  std::atomic<uint64_t> active_reads_{0},peak_reads_{0};
  mutable std::shared_mutex mtx_;
  mutable std::mutex metrics_mtx_;
  bool initialized_ = false;
  std::filesystem::path root_dir_;
  std::filesystem::path blocks_dir_;
  std::filesystem::path manifest_dir_;
  uint64_t storage_usage_bytes_ = 0;
  std::unordered_map<uint64_t, SSDBlockInfo> index_;
};

} // namespace bhrama::flash_kv
