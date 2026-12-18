#include "core/native/packed_dot.hpp"
#include <iostream>
#include <random>
int main() {
    using namespace bhrama;
    std::mt19937 rng(11);
    for (auto type : {GGMLType::Q2_K, GGMLType::Q3_K}) {
        int stride = int(ggml_type_bytes(type));
        for (int trial = 0; trial < 32; ++trial) {
            std::vector<uint8_t> bytes(stride * 3);
            for (auto &b : bytes)
                b = uint8_t(rng());
            for (int i = 0; i < 3; i++) {
                auto p = bytes.data() + i * stride;
                if (type == GGMLType::Q2_K) {
                    p[81] = 0x19;
                    p[83] = 0x18;
                } else
                    p[109] = 0x12;
            }
            std::vector<float> x(768);
            for (auto &v : x)
                v = float(int(rng() % 101) - 50) / 41;
            auto ref = vec_dot_row(bytes.data(), type, x.data(), 768);
            auto got = native::dot(bytes.data(), type, x.data(), 768);
            if (!std::isfinite(got) || std::abs(got - ref) > 1e-5f) {
                std::cerr << ref << " vs " << got;
                return 1;
            }
        }
    }
}
