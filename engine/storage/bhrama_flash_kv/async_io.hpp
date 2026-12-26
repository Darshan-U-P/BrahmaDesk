#pragma once

#include "ssd_backend.hpp"
#include "adaptive.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace bhrama::flash_kv {

enum class IORequestType : uint8_t {
    READ_BLOCK    = 0,
    WRITE_BLOCK   = 1,
    DELETE_BLOCK  = 2,
    FLUSH_STORAGE = 3,
};

enum class IOPriority : uint8_t {
    HIGH   = 0,
    NORMAL = 1,
    LOW    = 2,
};

enum class IORequestStatus : uint8_t {
    QUEUED    = 0,
    RUNNING   = 1,
    COMPLETED = 2,
    FAILED    = 3,
    CANCELLED = 4,
};

struct AsyncIOConfig {
    size_t worker_count   = 2;
    size_t max_queue_size = 64;
};

struct IOResult {
    uint64_t request_id = 0;
    IORequestStatus status = IORequestStatus::FAILED;
    std::vector<uint8_t> data;
    size_t bytes_transferred = 0;
    std::string error;
    uint64_t dispatch_order = 0;
    double queued_at=0, worker_start=0, read_start=0, read_end=0;
};

struct AsyncIOStats {
    double queue_ms = 0, speculative_ms = 0, read_ema = 0;
    uint64_t failed_reads = 0;
    uint64_t requests_submitted  = 0;
    uint64_t requests_completed  = 0;
    uint64_t failed_requests     = 0;
    uint64_t cancelled_requests  = 0;
    size_t   queue_depth         = 0;
    size_t   max_queue_depth     = 0;
    size_t   active_workers      = 0;
    uint64_t total_bytes_read    = 0;
    uint64_t total_bytes_written = 0;
    double   avg_read_latency_ms  = 0.0;
    double   avg_write_latency_ms = 0.0;
};

class AsyncIOScheduler {
public:
    explicit AsyncIOScheduler(SSDStorageBackend& ssd);
    ~AsyncIOScheduler();

    AsyncIOScheduler(const AsyncIOScheduler&) = delete;
    AsyncIOScheduler& operator=(const AsyncIOScheduler&) = delete;

    bool initialize(const AsyncIOConfig& cfg = {});

    // Returns request_id (> 0) or 0 if queue is full / scheduler not running / invalid args.
    uint64_t submit_read(uint64_t block_id, size_t capacity, IOPriority priority = IOPriority::HIGH,
                         Forecast hint = {});
    // destination remains owned by the caller until wait() completes. Optional
    // notification runs on the I/O worker after the verified read, before completion.
    uint64_t submit_read_into(uint64_t block_id,void* destination,size_t capacity,
                              IOPriority priority=IOPriority::HIGH,
                              std::function<void(bool,size_t,double,double)> completion={});
    uint64_t submit_write(
        const KVBlockMetadata& meta,
        const void* data,
        size_t size,
        IOPriority priority = IOPriority::NORMAL,
        KVDataType dtype = KVDataType::F32
    );
    uint64_t submit_delete(uint64_t block_id, IOPriority priority = IOPriority::LOW);
    uint64_t submit_flush(IOPriority priority = IOPriority::LOW);

    std::optional<IORequestStatus> get_request_status(uint64_t request_id) const;
    IOResult wait(uint64_t request_id, bool consume = false);
    bool cancel(uint64_t request_id);
    AsyncIOStats get_statistics() const;
    void shutdown();

private:
    struct RequestState {
        uint64_t request_id = 0;
        IORequestType type = IORequestType::READ_BLOCK;
        IOPriority priority = IOPriority::NORMAL;
        IORequestStatus status = IORequestStatus::QUEUED;
        uint64_t block_id = 0;
        KVBlockMetadata write_meta{};
        KVDataType dtype = KVDataType::F32;
        Forecast hint{};
        double queued_at = 0, worker_start=0, read_start=0, read_end=0;
        uint64_t dispatch_order = 0;
        size_t read_capacity = 0;
        void* read_destination=nullptr;
        std::function<void(bool,size_t,double,double)> read_completion;
        std::vector<uint8_t> payload;
        size_t bytes_transferred = 0;
        std::string error;
        std::mutex done_mtx;
        std::condition_variable done_cv;
        bool finished = false;
    };

    uint64_t enqueue(std::shared_ptr<RequestState> req);
    void worker_loop();
    void complete_request(const std::shared_ptr<RequestState>& req, IORequestStatus final_status, const std::string& err = "");

    SSDStorageBackend& ssd_;
    AsyncIOConfig cfg_{};
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    bool running_ = false;
    bool stopping_ = false;
    std::atomic<uint64_t> next_req_id_{1};

    std::deque<std::shared_ptr<RequestState>> queues_[3];
    std::unordered_map<uint64_t, std::shared_ptr<RequestState>> requests_;
    std::unordered_set<uint64_t> active_write_blocks_;
    std::vector<std::thread> workers_;

    AsyncIOStats stats_{};
    uint64_t dispatched_ = 0;
    uint64_t read_count_ = 0;
    uint64_t write_count_ = 0;
    double total_read_ms_ = 0.0;
    double total_write_ms_ = 0.0;
};

} // namespace bhrama::flash_kv
