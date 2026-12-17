#include "../core/kv_cache/kv_cache_storage.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>

using namespace bhrama::flash_kv;

int main() {
    const int n_layer = 4;
    const int max_seq = 32;
    const int kv_dim  = 16;

    ContiguousKVCacheStorage storage;
    // 1. Initialization
    bool init_ok = storage.initialize(n_layer, max_seq, kv_dim);
    assert(init_ok);
    if (!init_ok) return 1;
    assert(storage.get_statistics().ram_used_bytes == 2ULL * n_layer * max_seq * kv_dim * sizeof(float));

    // Reference contiguous layout
    std::vector<float> ref_k(static_cast<size_t>(n_layer) * max_seq * kv_dim, 0.0f);
    std::vector<float> ref_v(static_cast<size_t>(n_layer) * max_seq * kv_dim, 0.0f);

    // 2, 3, 4, 5, 6, 12. K/V write/read across multiple layers, positions, and boundaries
    for (int l = 0; l < n_layer; ++l) {
        for (int p : {0, 1, 15, 16, max_seq - 1}) {
            float* kw = storage.k_ptr_for_write(l, p);
            float* vw = storage.v_ptr_for_write(l, p);
            assert(kw != nullptr && vw != nullptr);
            float* rkw = ref_k.data() + (static_cast<size_t>(l) * max_seq + p) * kv_dim;
            float* rvw = ref_v.data() + (static_cast<size_t>(l) * max_seq + p) * kv_dim;
            for (int d = 0; d < kv_dim; ++d) {
                const float kval = static_cast<float>(l * 1000 + p * 10 + d) + 0.25f;
                const float vval = static_cast<float>(l * 2000 + p * 20 + d) + 0.75f;
                kw[d] = kval; rkw[d] = kval;
                vw[d] = vval; rvw[d] = vval;
            }
        }
    }

    // 10 & 11. Prefix-cache-compatible reads & byte-for-byte comparison against reference
    for (int l = 0; l < n_layer; ++l) {
        for (int p = 0; p < max_seq; ++p) {
            const float* kr = storage.k_ptr_for_read(l, p);
            const float* vr = storage.v_ptr_for_read(l, p);
            assert(kr != nullptr && vr != nullptr);
            const float* rkr = ref_k.data() + (static_cast<size_t>(l) * max_seq + p) * kv_dim;
            const float* rvr = ref_v.data() + (static_cast<size_t>(l) * max_seq + p) * kv_dim;
            assert(std::memcmp(kr, rkr, kv_dim * sizeof(float)) == 0);
            assert(std::memcmp(vr, rvr, kv_dim * sizeof(float)) == 0);
        }
    }

    // 9. Invalid positions
    assert(storage.k_ptr_for_write(-1, 0) == nullptr);
    assert(storage.k_ptr_for_write(n_layer, 0) == nullptr);
    assert(storage.v_ptr_for_read(0, -1) == nullptr);
    assert(storage.v_ptr_for_read(0, max_seq) == nullptr);

    // 7 & 8. Reset & reinitialization
    storage.reset();
    assert(storage.get_statistics().ram_used_bytes == 0);
    assert(storage.k_ptr_for_read(0, 0) == nullptr);
    bool reinit_ok = storage.initialize(2, 8, 8);
    assert(reinit_ok);
    if (!reinit_ok) return 1;
    assert(storage.get_statistics().ram_used_bytes == 2ULL * 2 * 8 * 8 * sizeof(float));

    std::cout << "[PASS] test_kv_cache_storage: all 12 test cases passed.\n";
    return 0;
}
