#include "../BhramaEngine_cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

// Compare independent single-vector launches and the exact packed path used
// by routed prefill. Exercise partial warp blocks and a partial 8-token tile.
bool packed_expert_parity(int type, int block_bytes) {
    constexpr int rows = 7, cols = 768, count = 13;
    const size_t stride = block_bytes * (cols / 256);
    std::vector<unsigned char> weights(rows * stride);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<unsigned char>((i * 37 + i / 13) % 251);
    for (size_t b = 0; b < weights.size(); b += block_bytes) {
        size_t scale = type == 14 ? b + 208 : b;
        weights[scale] = 0;
        weights[scale + 1] = 0x20;
        if (type != 14) {
            weights[scale + 2] = 0;
            weights[scale + 3] = 0x1c;
        }
    }
    std::vector<float> input(cols * count), grouped(rows * count), single(rows * count);
    for (size_t i = 0; i < input.size(); ++i) input[i] = std::sin(float(i) * .0137f);
    auto w = bhrama_cuda::alloc_and_upload(weights.data(), weights.size());
    auto x = static_cast<float *>(bhrama_cuda::alloc_and_upload(input.data(), input.size()*sizeof(float)));
    auto y = static_cast<float *>(bhrama_cuda::alloc_weight_tile(grouped.size()*sizeof(float)));
    bool ok = w && x && y && bhrama_cuda::matmul_vec_device(w,type,rows,cols,stride,x,y,count)
              && bhrama_cuda::download(grouped.data(),y,grouped.size());
    for (int i = 0; ok && i < count; ++i)
        ok = bhrama_cuda::matmul_vec_device(w,type,rows,cols,stride,x+i*cols,y+i*rows);
    ok = ok && bhrama_cuda::download(single.data(),y,single.size()) && grouped == single;
    // Z slices must handle distinct addresses and preserve the original row
    // reduction for both shared gate/up input and per-expert down input.
    constexpr int experts=8;
    bhrama_cuda::ExpertMatrices tables{};
    std::vector<unsigned char> bank;
    for (int i=0;i<experts;++i) {
        std::rotate(weights.begin(),weights.begin()+stride,weights.end());
        bank.insert(bank.end(),weights.begin(),weights.end());
    }
    auto base=static_cast<unsigned char*>(bhrama_cuda::alloc_and_upload(bank.data(),bank.size()));
    ok = ok && base;
    for(int i=0;ok && i<experts;++i) tables.weights[i]=base+i*weights.size();
    for (bool shared : {false,true}) {
        ok = ok && bhrama_cuda::routed_gemv_device(tables,experts,type,rows,cols,stride,x,y,shared)
                && bhrama_cuda::download(grouped.data(),y,experts*rows);
        for (int i=0; ok && i<experts; ++i)
            ok=bhrama_cuda::matmul_vec_device(tables.weights[i],type,rows,cols,stride,x+(shared?0:i*cols),y+i*rows);
        ok = ok && bhrama_cuda::download(single.data(),y,experts*rows)
                && std::equal(grouped.begin(),grouped.begin()+experts*rows,single.begin());
    }
    ok=ok && !bhrama_cuda::routed_gemv_device(tables,9,type,rows,cols,stride,x,y,true);
    bhrama_cuda::free_device(base);
    bhrama_cuda::free_device(w);
    bhrama_cuda::free_device(x);
    bhrama_cuda::free_device(y);
    return ok;
}

bool close_enough(float a, float b, float tol = 2e-4f) {
    return std::abs(a - b) <= tol * std::max(1.0f, std::abs(b));
}

} // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) return 77;
    // Four adjacent NeoX positions. A repeated position or wrong row stride fails.
    {
        const float x[]{1,2,3,4, 1,2,3,4, 1,2,3,4, 1,2,3,4};
        const float cosines[]{1,1, 0,0, -1,-1, 0,0};
        const float sines[]{0,0, 1,1, 0,0, -1,-1};
        const float expected[]{1,2,3,4, -3,-4,1,2, -1,-2,-3,-4, 3,4,-1,-2};
        auto put=[](const float* v, size_t bytes) {
            return static_cast<float*>(bhrama_cuda::alloc_and_upload(v,bytes));
        };
        auto* rows=put(x,sizeof x);
        auto* c=put(cosines,sizeof cosines);
        auto* s=put(sines,sizeof sines);
        float result[16];
        const bool ok=rows && c && s && bhrama_cuda::rope_device(rows,c,s,1,4,true,4)
            && bhrama_cuda::download(result,rows,16) && std::equal(result,result+16,expected);
        bhrama_cuda::free_device(rows);
        bhrama_cuda::free_device(c);
        bhrama_cuda::free_device(s);
        if (!ok) return 1;
    }
    if (!packed_expert_parity(12,144) || !packed_expert_parity(13,176) ||
        !packed_expert_parity(14,210)) {
        std::cerr << "Batched expert results differ from individual GEMVs\n";
        return 1;
    }
    if (!bhrama_cuda::alloc_scratch(8, 8)) return 1;
    if (bhrama_cuda::alloc_activations(4,4,2,8,8,1) || bhrama_cuda::activation_bytes()) return 1;
    // Exceed the address space even on drivers supporting VRAM oversubscription.
    if (bhrama_cuda::alloc_activations(4,4,2,8,SIZE_MAX / 8,0) || bhrama_cuda::activation_bytes()) return 1;
    cudaGetLastError(); // Clear expected allocation failure before subsequent launches.
    size_t allocated_bytes = 0;
    if (!bhrama_cuda::alloc_activations(4, 4, 2, 8, 8, 1ull << 20, &allocated_bytes) || allocated_bytes == 0) {
        bhrama_cuda::free_scratch();
        return 1;
    }

    auto* d_x = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::X));
    auto* d_xb = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::XB));
    auto* d_xb2 = static_cast<float*>(bhrama_cuda::activation_buffer(bhrama_cuda::ActivationSlot::XB2));
    if (!d_x || !d_xb || !d_xb2) { bhrama_cuda::free_scratch(); return 1; }

    float max_abs = 0.0f, max_rel = 0.0f, sum_abs = 0.0f;
    size_t compared = 0;
    auto record = [&](float actual, float reference) {
        const float error = std::abs(actual - reference);
        max_abs = std::max(max_abs, error);
        max_rel = std::max(max_rel, error / std::max(std::abs(reference), 1e-8f));
        sum_abs += error;
        ++compared;
        return close_enough(actual, reference);
    };

    const std::vector<float> x{1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> w{1.0f, 2.0f, 3.0f, 4.0f,
                               -1.0f, 0.5f, 2.0f, 1.0f,
                               0.25f, -2.0f, 1.5f, 3.0f};
    void* d_w = bhrama_cuda::alloc_and_upload(w.data(), w.size() * sizeof(float));
    if (!d_w || !bhrama_cuda::upload(d_x, x.data(), x.size()) ||
        !bhrama_cuda::matmul_vec_device(d_w, 0, 3, 4, 4 * sizeof(float), d_x, d_xb)) {
        bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    std::vector<float> got(3);
    if (!bhrama_cuda::download(got.data(), d_xb, got.size())) {
        bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    const std::vector<float> expected{30.0f, 10.0f, 12.75f};
    for (size_t i = 0; i < got.size(); ++i) {
        if (!record(got[i], expected[i])) { bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1; }
    }

    const std::vector<float> norm_weights{1.0f, 0.5f, 2.0f, 1.0f};
    void* d_norm = bhrama_cuda::alloc_and_upload(norm_weights.data(), norm_weights.size() * sizeof(float));
    if (!d_norm || !bhrama_cuda::rms_norm_device(d_xb, d_x, static_cast<const float*>(d_norm), 4, 1, 1e-5f)) {
        bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    std::vector<float> norm_out(4);
    if (!bhrama_cuda::download(norm_out.data(), d_xb, norm_out.size())) {
        bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    const float rms_scale = 1.0f / std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + 1e-5f);
    for (size_t i = 0; i < norm_out.size(); ++i)
        if (!record(norm_out[i], x[i] * rms_scale * norm_weights[i])) {
            bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
        }

    const std::vector<float> cos_row{0.0f, 0.0f}, sin_row{1.0f, 1.0f};
    void* d_cos = bhrama_cuda::alloc_and_upload(cos_row.data(), cos_row.size() * sizeof(float));
    void* d_sin = bhrama_cuda::alloc_and_upload(sin_row.data(), sin_row.size() * sizeof(float));
    if (!d_cos || !d_sin || !bhrama_cuda::upload(d_x, x.data(), x.size()) ||
        !bhrama_cuda::rope_device(d_x, static_cast<const float*>(d_cos), static_cast<const float*>(d_sin), 1, 4, false)) {
        bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    std::vector<float> rope_out(4);
    if (!bhrama_cuda::download(rope_out.data(), d_x, rope_out.size()) ||
        !record(rope_out[0], -2.0f) || !record(rope_out[1], 1.0f) ||
        !record(rope_out[2], -4.0f) || !record(rope_out[3], 3.0f)) {
        bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }

    const std::vector<float> bias{0.5f, -1.0f, 2.0f, -0.25f};
    void* d_bias = bhrama_cuda::alloc_and_upload(bias.data(), bias.size() * sizeof(float));
    if (!d_bias || !bhrama_cuda::upload(d_x, x.data(), x.size()) ||
        !bhrama_cuda::add_bias_device(d_x, static_cast<const float*>(d_bias), x.size()) ||
        !bhrama_cuda::add_device(d_xb, d_x, d_x, x.size()) ||
        !bhrama_cuda::silu_mul_device(d_xb, d_x, x.size())) {
        bhrama_cuda::free_device(d_bias); bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    std::vector<float> fused_out(4);
    if (!bhrama_cuda::download(fused_out.data(), d_xb, fused_out.size())) {
        bhrama_cuda::free_device(d_bias); bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    for (size_t i = 0; i < x.size(); ++i) {
        const float z = x[i] + bias[i];
        const float doubled = 2.0f * z;
        const float reference = (doubled / (1.0f + std::exp(-doubled))) * z;
        if (!record(fused_out[i], reference)) {
            bhrama_cuda::free_device(d_bias); bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm); bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
        }
    }

    const std::vector<float> gate_weights{0.1f, -0.2f, 0.3f, 0.4f,
                                          -0.5f, 0.25f, 0.75f, -0.1f,
                                          0.6f, 0.2f, -0.4f, 0.3f};
    const std::vector<float> up_weights{0.9f, 0.1f, -0.3f, 0.2f,
                                        0.2f, -0.7f, 0.4f, 0.6f,
                                        -0.2f, 0.5f, 0.8f, -0.1f};
    void* d_gate = bhrama_cuda::alloc_and_upload(gate_weights.data(), gate_weights.size() * sizeof(float));
    void* d_up = bhrama_cuda::alloc_and_upload(up_weights.data(), up_weights.size() * sizeof(float));
    if (!d_gate || !d_up || !bhrama_cuda::upload(d_x, x.data(), x.size()) ||
        !bhrama_cuda::moe_gate_up_silu_device(d_gate, 0, d_up, 0, 3, 4, 4 * sizeof(float), 4 * sizeof(float),
                                               d_x, nullptr, 1, d_xb2)) {
        bhrama_cuda::free_device(d_up); bhrama_cuda::free_device(d_gate); bhrama_cuda::free_device(d_bias);
        bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm);
        bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    std::vector<float> gate_up(3);
    if (!bhrama_cuda::download(gate_up.data(), d_xb2, gate_up.size())) {
        bhrama_cuda::free_device(d_up); bhrama_cuda::free_device(d_gate); bhrama_cuda::free_device(d_bias);
        bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm);
        bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
    }
    for (size_t row = 0; row < gate_up.size(); ++row) {
        float g = 0.0f, u = 0.0f;
        for (size_t col = 0; col < x.size(); ++col) {
            g += gate_weights[row * x.size() + col] * x[col];
            u += up_weights[row * x.size() + col] * x[col];
        }
        const float reference = (g / (1.0f + std::exp(-g))) * u;
        if (!record(gate_up[row], reference)) {
            bhrama_cuda::free_device(d_up); bhrama_cuda::free_device(d_gate); bhrama_cuda::free_device(d_bias);
            bhrama_cuda::free_device(d_cos); bhrama_cuda::free_device(d_sin); bhrama_cuda::free_device(d_norm);
            bhrama_cuda::free_device(d_w); bhrama_cuda::free_scratch(); return 1;
        }
    }

    bhrama_cuda::free_device(d_up);
    bhrama_cuda::free_device(d_gate);
    bhrama_cuda::free_device(d_bias);
    bhrama_cuda::free_device(d_cos);
    bhrama_cuda::free_device(d_sin);
    bhrama_cuda::free_device(d_norm);
    bhrama_cuda::free_device(d_w);
    bhrama_cuda::free_scratch();
    std::cout << "CUDA execution primitives passed; GEMV max_abs=" << max_abs
              << " max_rel=" << max_rel << " mean_abs=" << (compared ? sum_abs / compared : 0.0f) << "\n";
    return 0;
}
