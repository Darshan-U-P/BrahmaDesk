#include "../BhramaEngine_cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

bool close_enough(float a, float b, float tol = 2e-4f) {
    return std::abs(a - b) <= tol * std::max(1.0f, std::abs(b));
}

} // namespace

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) return 77;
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
