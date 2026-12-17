#include "kv_transfer.cuh"

#include <cuda_runtime.h>

#include <algorithm>

namespace bhrama::flash_kv {

CUDATransferEngine::~CUDATransferEngine() {
    shutdown();
}

bool CUDATransferEngine::initialize(const CUDATransferConfig& cfg) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (initialized_) return true;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return false;
    if (cudaSetDevice(0) != cudaSuccess) return false;

    cfg_ = cfg;
    if (cfg_.num_streams == 0) cfg_.num_streams = 1;

    streams_.reserve(cfg_.num_streams);
    for (size_t i = 0; i < cfg_.num_streams; ++i) {
        cudaStream_t s = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            for (void* prev : streams_) cudaStreamDestroy(static_cast<cudaStream_t>(prev));
            streams_.clear();
            return false;
        }
        streams_.push_back(s);
    }

    stats_ = CUDATransferStats{};
    stats_.num_streams = streams_.size();
    total_latency_ms_ = 0.0;
    initialized_ = true;
    return true;
}

uint64_t CUDATransferEngine::allocate_device_block(size_t bytes) {
    if (bytes == 0) return 0;
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_) return 0;
    if (cfg_.vram_budget_bytes > 0 && stats_.total_vram_allocated + bytes > cfg_.vram_budget_bytes) {
        return 0;
    }

    void* d_ptr = nullptr;
    auto allocation = cudaMalloc(&d_ptr, bytes);
    if (allocation != cudaSuccess || !d_ptr) {
        if (allocation == cudaErrorMemoryAllocation) cudaGetLastError();
        return 0;
    }

    const uint64_t id = next_alloc_id_.fetch_add(1, std::memory_order_relaxed);
    device_allocs_.emplace(id, AllocRecord{d_ptr, bytes, 0});
    stats_.total_vram_allocated += bytes;
    stats_.peak_vram_allocated = std::max(stats_.peak_vram_allocated, stats_.total_vram_allocated);
    return id;
}

uint64_t CUDATransferEngine::allocate_pinned_host_block(size_t bytes) {
    if (bytes == 0) return 0;
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_) return 0;
    if (cfg_.pinned_ram_budget_bytes > 0 &&
        stats_.total_pinned_ram_allocated + bytes > cfg_.pinned_ram_budget_bytes) {
        return 0;
    }

    void* h_ptr = nullptr;
    auto allocation = cudaHostAlloc(&h_ptr, bytes, cudaHostAllocDefault);
    if (allocation != cudaSuccess || !h_ptr) {
        if (allocation == cudaErrorMemoryAllocation) cudaGetLastError();
        return 0;
    }

    const uint64_t id = next_alloc_id_.fetch_add(1, std::memory_order_relaxed);
    pinned_allocs_.emplace(id, AllocRecord{h_ptr, bytes, 0});
    stats_.total_pinned_ram_allocated += bytes;
    return id;
}

void* CUDATransferEngine::get_device_ptr(uint64_t dev_alloc_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = device_allocs_.find(dev_alloc_id);
    return it == device_allocs_.end() ? nullptr : it->second.ptr;
}

void* CUDATransferEngine::get_pinned_ptr(uint64_t pinned_alloc_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = pinned_allocs_.find(pinned_alloc_id);
    return it == pinned_allocs_.end() ? nullptr : it->second.ptr;
}

bool CUDATransferEngine::release_device_block(uint64_t dev_alloc_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = device_allocs_.find(dev_alloc_id);
    if (it == device_allocs_.end() || it->second.active_refs > 0) return false;

    cudaFree(it->second.ptr);
    stats_.total_vram_allocated = (stats_.total_vram_allocated >= it->second.bytes)
        ? (stats_.total_vram_allocated - it->second.bytes) : 0;
    device_allocs_.erase(it);
    return true;
}

bool CUDATransferEngine::release_pinned_host_block(uint64_t pinned_alloc_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = pinned_allocs_.find(pinned_alloc_id);
    if (it == pinned_allocs_.end() || it->second.active_refs > 0) return false;

    cudaFreeHost(it->second.ptr);
    stats_.total_pinned_ram_allocated = (stats_.total_pinned_ram_allocated >= it->second.bytes)
        ? (stats_.total_pinned_ram_allocated - it->second.bytes) : 0;
    pinned_allocs_.erase(it);
    return true;
}

uint64_t CUDATransferEngine::copy_host_to_device_async(
    uint64_t pinned_alloc_id,
    uint64_t dev_alloc_id,
    size_t bytes,
    MemoryTierManager* tier_mgr,
    uint64_t kv_block_id
) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_ || bytes == 0) return 0;

    auto pit = pinned_allocs_.find(pinned_alloc_id);
    auto dit = device_allocs_.find(dev_alloc_id);
    if (pit == pinned_allocs_.end() || dit == device_allocs_.end()) return 0;
    if (bytes > pit->second.bytes || bytes > dit->second.bytes) return 0;

    cudaEvent_t ev_start = nullptr, ev_done = nullptr;
    if (cudaEventCreate(&ev_start) != cudaSuccess) return 0;
    if (cudaEventCreate(&ev_done) != cudaSuccess) {
        cudaEventDestroy(ev_start);
        return 0;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(streams_[next_stream_idx_ % streams_.size()]);
    next_stream_idx_ += 1;

    if (cudaEventRecord(ev_start, stream) != cudaSuccess) {
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_done);
        stats_.failed_transfers += 1;
        return 0;
    }
    cudaError_t err = cudaMemcpyAsync(dit->second.ptr, pit->second.ptr, bytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_done);
        stats_.failed_transfers += 1;
        return 0;
    }
    if (cudaEventRecord(ev_done, stream) != cudaSuccess) {
        // The copy may already be queued. Drain the stream before exposing either buffer again.
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_done);
        stats_.failed_transfers += 1;
        (void)sync_err;
        return 0;
    }

    pit->second.active_refs += 1;
    dit->second.active_refs += 1;

    const uint64_t tid = next_transfer_id_.fetch_add(1, std::memory_order_relaxed);
    TransferRecord tr{};
    tr.transfer_id = tid;
    tr.dir = TransferDirection::H2D;
    tr.status = TransferStatus::PENDING;
    tr.pinned_alloc_id = pinned_alloc_id;
    tr.dev_alloc_id = dev_alloc_id;
    tr.bytes = bytes;
    tr.start_event = ev_start;
    tr.done_event = ev_done;
    tr.tier_mgr = tier_mgr;
    tr.kv_block_id = kv_block_id;
    tr.finalized = false;

    transfers_.emplace(tid, tr);
    stats_.active_transfers += 1;
    stats_.transfer_queue_depth = stats_.active_transfers;
    return tid;
}

uint64_t CUDATransferEngine::copy_device_to_host_async(
    uint64_t dev_alloc_id,
    uint64_t pinned_alloc_id,
    size_t bytes,
    MemoryTierManager* tier_mgr,
    uint64_t kv_block_id
) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_ || bytes == 0) return 0;

    auto pit = pinned_allocs_.find(pinned_alloc_id);
    auto dit = device_allocs_.find(dev_alloc_id);
    if (pit == pinned_allocs_.end() || dit == device_allocs_.end()) return 0;
    if (bytes > pit->second.bytes || bytes > dit->second.bytes) return 0;

    cudaEvent_t ev_start = nullptr, ev_done = nullptr;
    if (cudaEventCreate(&ev_start) != cudaSuccess) return 0;
    if (cudaEventCreate(&ev_done) != cudaSuccess) {
        cudaEventDestroy(ev_start);
        return 0;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(streams_[next_stream_idx_ % streams_.size()]);
    next_stream_idx_ += 1;

    if (cudaEventRecord(ev_start, stream) != cudaSuccess) {
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_done);
        stats_.failed_transfers += 1;
        return 0;
    }
    cudaError_t err = cudaMemcpyAsync(pit->second.ptr, dit->second.ptr, bytes, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) {
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_done);
        stats_.failed_transfers += 1;
        return 0;
    }
    if (cudaEventRecord(ev_done, stream) != cudaSuccess) {
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_done);
        stats_.failed_transfers += 1;
        (void)sync_err;
        return 0;
    }

    pit->second.active_refs += 1;
    dit->second.active_refs += 1;

    const uint64_t tid = next_transfer_id_.fetch_add(1, std::memory_order_relaxed);
    TransferRecord tr{};
    tr.transfer_id = tid;
    tr.dir = TransferDirection::D2H;
    tr.status = TransferStatus::PENDING;
    tr.pinned_alloc_id = pinned_alloc_id;
    tr.dev_alloc_id = dev_alloc_id;
    tr.bytes = bytes;
    tr.start_event = ev_start;
    tr.done_event = ev_done;
    tr.tier_mgr = tier_mgr;
    tr.kv_block_id = kv_block_id;
    tr.finalized = false;

    transfers_.emplace(tid, tr);
    stats_.active_transfers += 1;
    stats_.transfer_queue_depth = stats_.active_transfers;
    return tid;
}

void CUDATransferEngine::finalize_transfer_locked(TransferRecord& tr, bool ok) {
    if (tr.finalized) return;
    tr.finalized = true;

    auto pit = pinned_allocs_.find(tr.pinned_alloc_id);
    if (pit != pinned_allocs_.end() && pit->second.active_refs > 0) pit->second.active_refs -= 1;
    auto dit = device_allocs_.find(tr.dev_alloc_id);
    if (dit != device_allocs_.end() && dit->second.active_refs > 0) dit->second.active_refs -= 1;

    if (stats_.active_transfers > 0) stats_.active_transfers -= 1;
    stats_.transfer_queue_depth = stats_.active_transfers;

    float ms = 0.0f;
    if (tr.start_event && tr.done_event) {
        cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(tr.start_event), static_cast<cudaEvent_t>(tr.done_event));
    }
    if (tr.start_event) { cudaEventDestroy(static_cast<cudaEvent_t>(tr.start_event)); tr.start_event = nullptr; }
    if (tr.done_event)  { cudaEventDestroy(static_cast<cudaEvent_t>(tr.done_event));  tr.done_event = nullptr; }

    if (ok && tr.tier_mgr && tr.kv_block_id > 0) {
        const MemoryTier target = (tr.dir == TransferDirection::H2D) ? MemoryTier::VRAM : MemoryTier::RAM;
        ok = tr.tier_mgr->move_block(tr.kv_block_id, target);
    }

    if (ok) {
        tr.status = TransferStatus::COMPLETED;
        stats_.completed_transfers += 1;
        if (tr.dir == TransferDirection::H2D) stats_.h2d_bytes_transferred += tr.bytes;
        else stats_.d2h_bytes_transferred += tr.bytes;
        total_latency_ms_ += static_cast<double>(ms);
        stats_.avg_transfer_latency_ms = total_latency_ms_ / static_cast<double>(stats_.completed_transfers);
        if (tr.dir == TransferDirection::H2D) stats_.h2d_latency_ms += static_cast<double>(ms);
        else stats_.d2h_latency_ms += static_cast<double>(ms);
    } else {
        tr.status = TransferStatus::FAILED;
        stats_.failed_transfers += 1;
    }
}

std::optional<TransferStatus> CUDATransferEngine::get_transfer_status(uint64_t transfer_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = transfers_.find(transfer_id);
    if (it == transfers_.end()) return std::nullopt;
    if (!it->second.finalized && it->second.done_event) {
        cudaError_t q = cudaEventQuery(static_cast<cudaEvent_t>(it->second.done_event));
        if (q == cudaSuccess) {
            finalize_transfer_locked(it->second, true);
        } else if (q != cudaErrorNotReady) {
            finalize_transfer_locked(it->second, false);
        }
    }
    return it->second.status;
}

bool CUDATransferEngine::wait_for_transfer(uint64_t transfer_id, bool consume) {
    // Pollers and shutdown must not destroy the completion event during a wait.
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = transfers_.find(transfer_id);
    if (it == transfers_.end()) return false;
    if (!it->second.finalized) {
        auto ev = static_cast<cudaEvent_t>(it->second.done_event);
        auto sync_err = ev ? cudaEventSynchronize(ev) : cudaErrorInvalidValue;
        finalize_transfer_locked(it->second, sync_err == cudaSuccess);
    }
    const bool ok = it->second.status == TransferStatus::COMPLETED;
    if (consume) transfers_.erase(it);
    return ok;
}

void CUDATransferEngine::synchronize() {
    std::vector<uint64_t> pending_ids;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& [id, tr] : transfers_) {
            if (!tr.finalized) pending_ids.push_back(id);
        }
    }
    for (uint64_t id : pending_ids) {
        wait_for_transfer(id);
    }
}

CUDATransferStats CUDATransferEngine::get_statistics() {
    std::lock_guard<std::mutex> lock(mtx_);
    return stats_;
}

void CUDATransferEngine::shutdown() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_) return;
    for (auto& [id, tr] : transfers_) {
        if (!tr.finalized) finalize_transfer_locked(tr,
            cudaEventSynchronize(static_cast<cudaEvent_t>(tr.done_event)) == cudaSuccess);
    }

    for (auto& [id, rec] : device_allocs_) {
        if (rec.ptr) cudaFree(rec.ptr);
    }
    device_allocs_.clear();
    stats_.total_vram_allocated = 0;

    for (auto& [id, rec] : pinned_allocs_) {
        if (rec.ptr) cudaFreeHost(rec.ptr);
    }
    pinned_allocs_.clear();
    stats_.total_pinned_ram_allocated = 0;

    for (void* s : streams_) {
        if (s) cudaStreamDestroy(static_cast<cudaStream_t>(s));
    }
    streams_.clear();
    transfers_.clear();
    initialized_ = false;
}

} // namespace bhrama::flash_kv
