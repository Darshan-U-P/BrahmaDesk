#ifdef NDEBUG
#undef NDEBUG // This test uses assert expressions for checked operations in Release builds.
#endif

#include "../backends/cuda/kv_transfer.cuh"
#include "../storage/bhrama_flash_kv/flash_kv.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <vector>

using namespace bhrama::flash_kv;

int main() {
    CUDATransferEngine cuda_tx;
    CUDATransferConfig cfg;
    cfg.num_streams = 2;
    cfg.vram_budget_bytes = 64ULL * 1024 * 1024;
    cfg.pinned_ram_budget_bytes = 64ULL * 1024 * 1024;

    if (!cuda_tx.initialize(cfg)) {
        std::cout << "[SKIP] No CUDA GPU available.\n";
        return 77;
    }

    const size_t blk_bytes = 16384; // 16 KiB KV block

    // 1, 2, 3. Pinned host & device allocation
    uint64_t p1 = cuda_tx.allocate_pinned_host_block(blk_bytes);
    uint64_t p2 = cuda_tx.allocate_pinned_host_block(blk_bytes);
    uint64_t d1 = cuda_tx.allocate_device_block(blk_bytes);
    uint64_t d2 = cuda_tx.allocate_device_block(blk_bytes);
    assert(p1 && p2 && d1 && d2);

    auto* hp1 = static_cast<uint8_t*>(cuda_tx.get_pinned_ptr(p1));
    auto* hp2 = static_cast<uint8_t*>(cuda_tx.get_pinned_ptr(p2));
    assert(hp1 && hp2);
    for (size_t i = 0; i < blk_bytes; ++i) hp1[i] = static_cast<uint8_t>((i * 29 + 7) & 0xFF);
    std::memset(hp2, 0, blk_bytes);

    // 4, 5, 6, 9, 10. H2D -> D2H byte-for-byte round-trip + MemoryTierManager integration
    MemoryTierConfig tcfg;
    tcfg.vram_budget_bytes = 1024 * 1024;
    tcfg.ram_budget_bytes = 1024 * 1024;
    MemoryTierManager tm(tcfg);
    assert(tm.register_block(42, MemoryTier::RAM, blk_bytes));

    uint64_t t_h2d = cuda_tx.copy_host_to_device_async(p1, d1, blk_bytes, &tm, 42);
    assert(t_h2d != 0);
    // Buffer lifetime protection: cannot release while transfer is active
    assert(!cuda_tx.release_pinned_host_block(p1));
    assert(!cuda_tx.release_device_block(d1));
    assert(cuda_tx.wait_for_transfer(t_h2d));
    assert(tm.stats().vram_blocks == 1 && tm.stats().ram_blocks == 0);

    uint64_t t_d2h = cuda_tx.copy_device_to_host_async(d1, p2, blk_bytes, &tm, 42);
    assert(t_d2h != 0);
    assert(cuda_tx.wait_for_transfer(t_d2h));
    assert(tm.stats().ram_blocks == 1 && tm.stats().vram_blocks == 0);
    assert(std::memcmp(hp1, hp2, blk_bytes) == 0);

    // 7 & 8. Multiple concurrent transfers across multiple streams
    uint64_t ta = cuda_tx.copy_host_to_device_async(p1, d1, blk_bytes);
    uint64_t tb = cuda_tx.copy_host_to_device_async(p2, d2, blk_bytes);
    assert(ta != 0 && tb != 0);
    cuda_tx.synchronize();
    assert(cuda_tx.get_transfer_status(ta) == TransferStatus::COMPLETED);
    assert(cuda_tx.get_transfer_status(tb) == TransferStatus::COMPLETED);

    // 11 & 12 & 13. Budget enforcement & invalid transfer handling
    assert(cuda_tx.allocate_device_block(128ULL * 1024 * 1024) == 0);
    assert(cuda_tx.allocate_pinned_host_block(128ULL * 1024 * 1024) == 0);
    assert(cuda_tx.copy_host_to_device_async(9999, d1, blk_bytes) == 0);

    // 15. Statistics accuracy
    auto st = cuda_tx.get_statistics();
    assert(st.num_streams == 2);
    assert(st.completed_transfers == 4);
    assert(st.h2d_bytes_transferred == 3 * blk_bytes);
    assert(st.d2h_bytes_transferred == blk_bytes);
    assert(st.active_transfers == 0);

    // A failed tier transition must fail the transfer record and leave accounting in RAM.
    MemoryTierConfig fail_cfg;
    fail_cfg.vram_budget_bytes = 1;
    MemoryTierManager fail_tm(fail_cfg);
    assert(fail_tm.register_block(99, MemoryTier::RAM, blk_bytes));
    const uint64_t tfail = cuda_tx.copy_host_to_device_async(p1, d1, blk_bytes, &fail_tm, 99);
    assert(tfail != 0 && !cuda_tx.wait_for_transfer(tfail));
    assert(cuda_tx.get_transfer_status(tfail) == TransferStatus::FAILED);
    assert(fail_tm.stats().ram_blocks == 1 && fail_tm.stats().vram_blocks == 0);
    st = cuda_tx.get_statistics();
    assert(st.failed_transfers == 1 && st.active_transfers == 0);

    // FlashKV lifecycle: primary-tier transitions release/recreate the CPU allocation,
    // and the existing block reference prevents eviction during each transfer.
    BhramaFlashKVConfig fcfg{};
    fcfg.enabled = true;
    fcfg.block_size_tokens = 16;
    fcfg.ram_budget_bytes = 2 * 16ULL * 256 * sizeof(float);
    fcfg.vram_budget_bytes = 2 * 16ULL * 256 * sizeof(float);
    fcfg.ssd_budget_bytes = 1024 * 1024;
    fcfg.cache_directory = std::filesystem::temp_directory_path() / "bhrama_cuda_flashkv_test";
    FlashKVCacheStorage storage(fcfg);
    assert(storage.initialize(1, 48, 256));
    float* fk = storage.k_ptr_for_write(0, 0);
    float* fv = storage.v_ptr_for_write(0, 0);
    assert(fk && fv);
    for (int i = 0; i < 256; ++i) { fk[i] = float(i) * 0.25f; fv[i] = -float(i) * 0.5f; }
    assert(storage.k_ptr_for_write(0, 16) != nullptr);
    assert(storage.get_statistics().vram_used_bytes == 2ULL * 16 * 256 * sizeof(float));
    assert(storage.k_ptr_for_write(0, 32) != nullptr); // RAM pressure evicts the RAM block, never the VRAM block.
    const float* restored_k = storage.k_ptr_for_read(0, 0);
    const float* restored_v = storage.v_ptr_for_read(0, 0);
    assert(restored_k && restored_v && restored_k[200] == 50.0f && restored_v[200] == -100.0f);
    assert(storage.k_ptr_for_write(0, 16) != nullptr); // Restored RAM block can be evicted to SSD.
    assert(storage.get_statistics().evictions > 0);
    storage.reset();

    // 14. Shutdown with pending transfer
    uint64_t tc = cuda_tx.copy_host_to_device_async(p1, d1, blk_bytes);
    assert(tc != 0);
    cuda_tx.shutdown();

    const double h2d_mbps = st.h2d_latency_ms > 0.0
        ? (static_cast<double>(st.h2d_bytes_transferred) / (st.h2d_latency_ms / 1000.0)) / (1024.0 * 1024.0) : 0.0;
    const double d2h_mbps = st.d2h_latency_ms > 0.0
        ? (static_cast<double>(st.d2h_bytes_transferred) / (st.d2h_latency_ms / 1000.0)) / (1024.0 * 1024.0) : 0.0;
    std::cout << std::fixed << std::setprecision(3)
              << "[PASS] test_cuda_kv_transfer: real CUDA GPU and FlashKV assertions passed\n"
              << "  H2D: " << st.h2d_latency_ms << " ms total, " << h2d_mbps << " MiB/s, " << st.h2d_bytes_transferred << " bytes\n"
              << "  D2H: " << st.d2h_latency_ms << " ms total, " << d2h_mbps << " MiB/s, " << st.d2h_bytes_transferred << " bytes\n"
              << "  peak VRAM: " << st.peak_vram_allocated << " bytes; failed transfers: " << st.failed_transfers
              << "; queue depth: " << st.transfer_queue_depth << "; average latency: " << st.avg_transfer_latency_ms << " ms\n";
    return 0;
}
