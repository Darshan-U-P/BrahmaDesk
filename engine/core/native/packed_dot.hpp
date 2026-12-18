#pragma once
#include "../weights/gguf.hpp"

namespace bhrama::native {
// Q2_K and Q3_K share a 16-value group. Decode scales once per group
// and accumulate directly, without a full float row allocation.
template <bool ThreeBit> inline float packed_dot(const void *row, const float *input, int width) {
    auto block = static_cast<const uint8_t *>(row);
    float result = 0;
    auto half = [](const uint8_t *p) { return fp16_to_fp32(uint16_t(p[0]) | uint16_t(p[1] << 8)); };
    for (int i = 0; i < width; i += 256, block += ThreeBit ? 110 : 84) {
        const float d = half(block + (ThreeBit ? 108 : 80));
        const float m = ThreeBit ? 0 : half(block + 82);
        for (int g = 0; g < 16; ++g) {
            int lane = 16 * (g % 2), shift = 2 * ((g / 2) % 4);
            auto q = block + (ThreeBit ? 32 : 16) + 32 * (g / 8) + lane;
            int scale;
            if constexpr (ThreeBit) {
                int low = (block[96 + g % 8] >> (4 * (g / 8))) & 15;
                int high = (block[104 + g % 4] >> (2 * (g / 4))) & 3;
                scale = low + 16 * high - 32;
            } else
                scale = block[g] & 15;
            float mul = d * scale, offset = m * (block[g] >> 4);
            float values[16];
            for (int j = 0; j < 16; ++j) {
                int code = (q[j] >> shift) & 3;
                if constexpr (ThreeBit)
                    code -= (block[lane + j] & (1 << (g / 2))) ? 0 : 4;
                values[j] = mul * code - offset;
            }
            for (int j = 0; j < 16; ++j)
                result += values[j] * input[i + 16 * g + j];
        }
    }
    return result;
}
inline float dot(const void *row, GGMLType type, const float *x, int n) {
    if (type == GGMLType::Q2_K)
        return packed_dot<false>(row, x, n);
    if (type == GGMLType::Q3_K)
        return packed_dot<true>(row, x, n);
    return vec_dot_row(row, type, x, n);
}
} // namespace bhrama::native
