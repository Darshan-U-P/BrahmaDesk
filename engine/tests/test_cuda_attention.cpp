#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../backends/cuda/attention.cuh"
#include "../backends/cuda/kv_transfer.cuh"
#include "../storage/bhrama_flash_kv/flash_kv.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <vector>
#include <thread>

using namespace bhrama::flash_kv;
using bhrama::cuda_attention::AttentionTiming;
using bhrama::cuda_attention::CUDAAttentionEngine;

struct Case {
    int heads;
    int kv_heads;
    int head_dim;
    int context;
    float query_scale = 1.0f;
};

static float key_value(int token, int dim, int kv_heads, int head_dim) {
    const int kv_head = dim / head_dim;
    const int component = dim % head_dim;
    return std::sin(float((token + 1) * (component + 3)) * 0.013f + kv_head * 0.17f) * 0.8f;
}

static float value_value(int token, int dim, int kv_heads, int head_dim) {
    const int kv_head = dim / head_dim;
    const int component = dim % head_dim;
    return std::cos(float((token + 5) * (component + 1)) * 0.009f + kv_head * 0.11f) * 0.6f;
}

static std::vector<float> cpu_attention(
    const std::vector<float>& query,
    const std::vector<std::vector<float>>& blocks,
    const Case& c,
    int block_tokens
) {
    const int kv_dim = c.kv_heads * c.head_dim;
    const int kv_mul = c.heads / c.kv_heads;
    const float scale = 1.0f / std::sqrt(float(c.head_dim));
    std::vector<float> out(static_cast<size_t>(c.heads) * c.head_dim, 0.0f);
    for (int h = 0; h < c.heads; ++h) {
        const int kv_head = h / kv_mul;
        std::vector<float> scores(c.context);
        float max_score = -INFINITY;
        for (int t = 0; t < c.context; ++t) {
            const auto& block = blocks[static_cast<size_t>(t / block_tokens)];
            const int local = t % block_tokens;
            float score = 0.0f;
            for (int d = 0; d < c.head_dim; ++d) {
                score += query[static_cast<size_t>(h) * c.head_dim + d] *
                         block[static_cast<size_t>(local) * kv_dim + kv_head * c.head_dim + d];
            }
            scores[t] = score * scale;
            max_score = std::max(max_score, scores[t]);
        }
        float denom = 0.0f;
        for (float score : scores) denom += std::exp(score - max_score);
        for (int d = 0; d < c.head_dim; ++d) {
            float result = 0.0f;
            for (int t = 0; t < c.context; ++t) {
                const auto& block = blocks[static_cast<size_t>(t / block_tokens)];
                const int local = t % block_tokens;
                const size_t v_base = static_cast<size_t>(block_tokens) * kv_dim;
                const size_t offset = v_base + static_cast<size_t>(local) * kv_dim + kv_head * c.head_dim + d;
                result += (std::exp(scores[t] - max_score) / denom) * block[offset];
            }
            out[static_cast<size_t>(h) * c.head_dim + d] = result;
        }
    }
    return out;
}

static bool run_case(const Case& c, int block_tokens, double& max_abs, double& max_rel, double& mean_abs,
                     double& cpu_ms, double& gpu_wall_ms, AttentionTiming& gpu_timing,
                     uint64_t& kv_vram_bytes, uint64_t& attention_vram_bytes, double& kv_h2d_ms) {
    const int kv_dim = c.kv_heads * c.head_dim;
    const size_t n_blocks = static_cast<size_t>((c.context + block_tokens - 1) / block_tokens);
    const size_t block_bytes = static_cast<size_t>(2) * block_tokens * kv_dim * sizeof(float);
    CUDATransferEngine tx;
    CUDATransferConfig tx_cfg{};
    tx_cfg.vram_budget_bytes = std::max<uint64_t>(64ULL * 1024 * 1024, block_bytes * n_blocks + 1024 * 1024);
    tx_cfg.pinned_ram_budget_bytes = tx_cfg.vram_budget_bytes;
    if (!tx.initialize(tx_cfg)) return false;

    std::vector<std::vector<float>> host_blocks(n_blocks, std::vector<float>(block_bytes / sizeof(float), 0.0f));
    std::vector<const float*> device_ptrs;
    std::vector<uint64_t> pinned_ids, device_ids;
    device_ptrs.reserve(n_blocks);
    for (size_t b = 0; b < n_blocks; ++b) {
        auto& block = host_blocks[b];
        for (int local = 0; local < block_tokens; ++local) {
            const int token = static_cast<int>(b) * block_tokens + local;
            for (int d = 0; d < kv_dim; ++d) {
                block[static_cast<size_t>(local) * kv_dim + d] = token < c.context
                    ? key_value(token, d, c.kv_heads, c.head_dim) : 10000.0f;
                block[static_cast<size_t>(block_tokens) * kv_dim + static_cast<size_t>(local) * kv_dim + d] = token < c.context
                    ? value_value(token, d, c.kv_heads, c.head_dim) : 10000.0f;
            }
        }
        const uint64_t p = tx.allocate_pinned_host_block(block_bytes);
        const uint64_t d = tx.allocate_device_block(block_bytes);
        if (!p || !d) return false;
        std::memcpy(tx.get_pinned_ptr(p), block.data(), block_bytes);
        const uint64_t transfer = tx.copy_host_to_device_async(p, d, block_bytes);
        if (!transfer || !tx.wait_for_transfer(transfer)) return false;
        device_ptrs.push_back(static_cast<const float*>(tx.get_device_ptr(d)));
        pinned_ids.push_back(p);
        device_ids.push_back(d);
    }
    const auto transfer_stats = tx.get_statistics();
    kv_vram_bytes = transfer_stats.peak_vram_allocated;
    kv_h2d_ms = transfer_stats.h2d_latency_ms;

    std::vector<float> query(static_cast<size_t>(c.heads) * c.head_dim);
    for (size_t i = 0; i < query.size(); ++i) {
        query[i] = c.query_scale * std::sin(float(i + 9) * 0.037f);
    }
    CUDAAttentionEngine gpu;
    if (!gpu.initialize(c.heads, c.kv_heads, c.head_dim, c.context, block_tokens)) return false;
    std::vector<float> output(query.size(), -123.0f);
    std::vector<float> reference;
    const auto cpu_start = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; ++i) reference = cpu_attention(query, host_blocks, c, block_tokens);
    const auto cpu_end = std::chrono::steady_clock::now();
    cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count() / 5.0;

    if (!gpu.run(query.data(), device_ptrs.data(), device_ptrs.size(), c.context, output.data(), nullptr)) return false;
    AttentionTiming totals{};
    const auto gpu_start = std::chrono::steady_clock::now();
    for (int i = 0; i < 5; ++i) {
        AttentionTiming sample{};
        if (!gpu.run(query.data(), device_ptrs.data(), device_ptrs.size(), c.context, output.data(), &sample)) return false;
        totals.h2d_ms += sample.h2d_ms;
        totals.kernel_ms += sample.kernel_ms;
        totals.d2h_ms += sample.d2h_ms;
    }
    const auto gpu_end = std::chrono::steady_clock::now();
    gpu_wall_ms = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count() / 5.0;
    gpu_timing.h2d_ms = totals.h2d_ms / 5.0;
    gpu_timing.kernel_ms = totals.kernel_ms / 5.0;
    gpu_timing.d2h_ms = totals.d2h_ms / 5.0;
    attention_vram_bytes = gpu.allocated_device_bytes();
    max_abs = 0.0;
    max_rel = 0.0;
    mean_abs = 0.0;
    for (size_t i = 0; i < output.size(); ++i) {
        const double error = std::abs(static_cast<double>(output[i]) - reference[i]);
        max_abs = std::max(max_abs, error);
        max_rel = std::max(max_rel, error / std::max(1.0e-6, std::abs(static_cast<double>(reference[i]))));
        mean_abs += error;
    }
    mean_abs /= output.size();
    if (c.head_dim == 128 && c.context <= 2080) {
        for (int batch : {1, 8}) {
            std::vector<float> q(query.size()*batch), baseline(q.size()), shared(q.size());
            for (size_t i=0; i<q.size(); ++i) q[i] = std::cos(float(i+1)*.0027f);
            assert(gpu.run(q.data(),device_ptrs.data(),n_blocks,c.context,baseline.data(),
                           nullptr,nullptr,nullptr,batch));
            assert(gpu.run(q.data(),device_ptrs.data(),n_blocks,c.context,shared.data(),
                           nullptr,nullptr,nullptr,batch,nullptr,nullptr,0,true));
            assert(baseline == shared);
            if (batch == 1) {
                AttentionTiming detail{};
                detail.detail=true;
                assert(gpu.run(q.data(),device_ptrs.data(),n_blocks,c.context,shared.data(),
                               &detail,nullptr,nullptr,batch,nullptr,nullptr,0,true));
                assert(baseline == shared);
                assert(detail.score_ms >= 0 && detail.score_ms <= detail.kernel_ms + 0.001);
                assert(detail.softmax_cycles > 0 && detail.aggregation_cycles > 0);
            }
        }
    }
    if (n_blocks>=3) {
        // Preserve absolute key vectors but normalize over just the first and last blocks.
        auto compact=c;
        compact.context-=int(n_blocks-2)*block_tokens;
        const float* table[]={device_ptrs.front(),device_ptrs.back()};
        auto sparse=cpu_attention(query,{host_blocks.front(),host_blocks.back()},compact,block_tokens);
        assert(gpu.run(query.data(),table,2,compact.context,output.data()));
        for(size_t i=0;i<output.size();++i) assert(std::abs(sparse[i]-output[i])<1e-4f);
    }
    gpu.shutdown();
    for (size_t i = 0; i < n_blocks; ++i) {
        assert(tx.release_device_block(device_ids[i]));
        assert(tx.release_pinned_host_block(pinned_ids[i]));
    }
    tx.shutdown();
    return true;
}

int main() {
    CUDATransferEngine probe;
    if (!probe.initialize()) {
        std::cout << "[SKIP] No CUDA GPU available.\n";
        return 77;
    }
    probe.shutdown();

    const std::vector<Case> cases = {
        {1, 1, 16, 1}, {2, 2, 32, 15}, {4, 4, 32, 17}, {8, 2, 64, 33},
        {16, 2, 128, 2047}, {16, 2, 128, 2048}, {16, 2, 128, 4097},
        {8, 2, 64, 128}, {8, 2, 64, 512}, {8, 2, 64, 1024}, {8, 2, 64, 2048},
        {4, 2, 32, 65, 40.0f}, {4, 2, 32, 65, 0.0001f}
    };
    double all_max_abs = 0.0, all_max_rel = 0.0, all_abs_sum = 0.0;
    size_t all_elements = 0;
    for (const Case& c : cases) {
        double max_abs = 0.0, max_rel = 0.0, mean_abs = 0.0, cpu_ms = 0.0, gpu_wall_ms = 0.0, kv_h2d_ms = 0.0;
        AttentionTiming timing{};
        uint64_t kv_vram_bytes = 0, attention_vram_bytes = 0;
        assert(run_case(c, 16, max_abs, max_rel, mean_abs, cpu_ms, gpu_wall_ms, timing,
                        kv_vram_bytes, attention_vram_bytes, kv_h2d_ms));
        assert(max_abs < 2.0e-4);
        assert(max_rel < 1.0e-2);
        all_max_abs = std::max(all_max_abs, max_abs);
        all_max_rel = std::max(all_max_rel, max_rel);
        const size_t count = static_cast<size_t>(c.heads) * c.head_dim;
        all_abs_sum += mean_abs * count;
        all_elements += count;
        const uint64_t host_kv_bytes = static_cast<uint64_t>(c.context) * c.kv_heads * c.head_dim * 2 * sizeof(float);
        std::cout << "ctx=" << c.context << " heads=" << c.heads << "/" << c.kv_heads
                  << " hd=" << c.head_dim << " CPU=" << cpu_ms << "ms CUDA wall=" << gpu_wall_ms
                  << "ms kernel=" << timing.kernel_ms
                  << "ms H2D=" << timing.h2d_ms << "ms D2H=" << timing.d2h_ms
                  << "ms KV-H2D=" << kv_h2d_ms << "ms RAM-KV=" << host_kv_bytes
                  << " bytes VRAM-KV=" << kv_vram_bytes << " bytes attention-scratch="
                  << attention_vram_bytes << " bytes\n";
    }
    const double all_mean_abs = all_abs_sum / all_elements;

    // End-to-end FlashKV path: write two blocks, stage them, execute on their device
    // pointers, and compare against the same CPU reference.
    BhramaFlashKVConfig fcfg{};
    fcfg.enabled = true;
    fcfg.block_size_tokens = 16;
    fcfg.ram_budget_bytes = 1024 * 1024;
    fcfg.vram_budget_bytes = 1024 * 1024;
    fcfg.ssd_budget_bytes = 1024 * 1024;
    fcfg.cache_directory = std::filesystem::temp_directory_path() / "bhrama_cuda_attention_flashkv_test";
    FlashKVCacheStorage flash(fcfg);
    assert(flash.initialize(1, 32, 32));
    Case integration{4, 2, 16, 17};
    std::vector<float> query(integration.heads * integration.head_dim);
    for (size_t i = 0; i < query.size(); ++i) query[i] = std::sin(float(i + 9) * 0.037f);
    std::vector<std::vector<float>> host_blocks(2, std::vector<float>(2 * 16 * 32, 0.0f));
    for (int t = 0; t < integration.context; ++t) {
        const int b = t / 16, local = t % 16;
        float* k = flash.k_ptr_for_write(0, t);
        float* v = flash.v_ptr_for_write(0, t);
        assert(k && v);
        for (int d = 0; d < 32; ++d) {
            k[d] = key_value(t, d, 2, 16);
            v[d] = value_value(t, d, 2, 16);
            host_blocks[b][static_cast<size_t>(local) * 32 + d] = k[d];
            host_blocks[b][16 * 32 + static_cast<size_t>(local) * 32 + d] = v[d];
        }
    }
    std::vector<float> flash_out(query.size());
    AttentionTiming flash_timing{};
    assert(flash.run_cuda_attention(0, query.data(), 4, 2, 16, 17, flash_out.data(), &flash_timing));
    assert(flash.get_statistics().vram_used_bytes == 2ULL * 2 * 16 * 32 * sizeof(float));
    const auto flash_ref = cpu_attention(query, host_blocks, integration, 16);
    double flash_max = 0.0;
    for (size_t i = 0; i < flash_out.size(); ++i) flash_max = std::max(flash_max, std::abs(double(flash_out[i]) - flash_ref[i]));
    assert(flash_max < 2.0e-4);
    std::vector<float> batch_query(2 * query.size()), batch_out(2 * query.size());
    std::copy(query.begin(),query.end(),batch_query.begin());
    for(size_t i=0;i<query.size();++i)batch_query[query.size()+i]=std::cos(float(i+17)*.021f);
    auto before_batch = flash.get_statistics();
    assert(flash.run_cuda_attention(0,batch_query.data(),4,2,16,17,batch_out.data(),nullptr,nullptr,nullptr,2));
    auto after_batch = flash.get_statistics();
    assert(after_batch.h2d - before_batch.h2d == batch_query.size()*sizeof(float) + 2*sizeof(float*));
    assert(after_batch.d2h - before_batch.d2h == batch_out.size()*sizeof(float));
    Case prior=integration;prior.context=16;
    auto prior_ref=cpu_attention(std::vector<float>(batch_query.begin(),batch_query.begin()+query.size()),
                                 host_blocks,prior,16);
    auto final_ref=cpu_attention(std::vector<float>(batch_query.begin()+query.size(),batch_query.end()),
                                 host_blocks,integration,16);
    double batch_max=0.0;
    for(size_t i=0;i<query.size();++i) {
        batch_max=std::max(batch_max,std::abs(double(batch_out[i])-prior_ref[i]));
        batch_max=std::max(batch_max,std::abs(double(batch_out[query.size()+i])-final_ref[i]));
    }
    assert(batch_max<2.0e-4);
    assert(flash.transfer_block_to_ram(0, 0)); // Kernel completion released the block references.
    flash.reset();

    // One device and one RAM slot force a spill. A pinned RAM block cannot be displaced.
    fcfg.vram_budget_bytes = fcfg.ram_budget_bytes = 2*16*32*sizeof(float);
    FlashKVCacheStorage pressure(fcfg);
    assert(pressure.initialize(3, 16, 32));
    for (int l=0; l<3; ++l) {
        auto k = pressure.k_ptr_for_write(l,0);
        auto v = pressure.v_ptr_for_write(l,0);
        assert(k && v);
        k[0] = 10.f+l;
        v[0] = 20.f+l;
        if (!l) assert(pressure.transfer_block_to_vram(0,0));
    }
    assert(pressure.get_statistics().ssd_used_bytes == fcfg.ram_budget_bytes);
    assert(pressure.acquire_block(2,0));
    assert(!pressure.run_cuda_attention(1,query.data(),4,2,16,1,flash_out.data()));
    pressure.release_block(2,0);
    auto check = [&](int l) {
        std::vector<float> out(64);
        for (int r=0; r<4; ++r) {
            assert(pressure.run_cuda_attention(l,query.data(),4,2,16,1,out.data()));
            assert(out[0] == 20.f+l);
        }
    };
    std::thread a(check,1), b(check,0);
    a.join();
    b.join();
    check(2);
    assert(pressure.get_statistics().restorations > 0);
    pressure.reset();

    // VRAM budget exhaustion must leave the host copy intact for the engine's CPU fallback.
    fcfg.vram_budget_bytes = 1;
    fcfg.cache_directory = std::filesystem::temp_directory_path() / "bhrama_cuda_attention_fallback_test";
    FlashKVCacheStorage fallback(fcfg);
    assert(fallback.initialize(1, 16, 32));
    float* fallback_k = fallback.k_ptr_for_write(0, 0);
    float* fallback_v = fallback.v_ptr_for_write(0, 0);
    assert(fallback_k && fallback_v);
    fallback_k[0] = 3.25f;
    fallback_v[0] = -7.5f;
    std::vector<float> fallback_out(64, 123.0f);
    assert(!fallback.run_cuda_attention(0, query.data(), 4, 2, 16, 1, fallback_out.data()));
    assert(fallback.k_ptr_for_read(0, 0)[0] == 3.25f && fallback.v_ptr_for_read(0, 0)[0] == -7.5f);
    fallback.reset();

    std::cout << "[PASS] CUDA attention numeric validation; max_abs=" << all_max_abs
              << " max_rel=" << all_max_rel << " mean_abs=" << all_mean_abs
              << " FlashKV max_abs=" << flash_max << "\n";
    return 0;
}
