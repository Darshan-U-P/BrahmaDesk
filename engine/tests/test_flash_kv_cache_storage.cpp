#include "../storage/bhrama_flash_kv/flash_kv.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace bhrama::flash_kv;

int main() {
    const auto temp_dir = std::filesystem::temp_directory_path() / "bhrama_flash_kv_storage_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);

    {
        const int n_layer = 2;
        const int max_seq = 37; // Non-multiple of block_size (16) -> tests partial final block!
        const int kv_dim  = 16;
        const int blk_tok = 16;
        const size_t blk_bytes = 2ULL * blk_tok * kv_dim * sizeof(float);

        BhramaFlashKVConfig cfg;
        cfg.enabled = true;
        cfg.block_size_tokens = blk_tok;
        cfg.ram_budget_bytes  = blk_bytes * 2; // Only 2 blocks fit in RAM -> forces SSD eviction!
        cfg.ssd_budget_bytes  = blk_bytes * 16;
        cfg.cache_directory   = temp_dir;
        cfg.enable_lru_eviction = true;

        FlashKVCacheStorage flash_kv(cfg);
        ContiguousKVCacheStorage ref_kv;

        bool ok1 = flash_kv.initialize(n_layer, max_seq, kv_dim);
        bool ok2 = ref_kv.initialize(n_layer, max_seq, kv_dim);
        assert(ok1 && ok2);
        if (!ok1 || !ok2) return 1;

        // Write K/V across all layers & positions (including partial final block 32..36)
        for (int l = 0; l < n_layer; ++l) {
            for (int p = 0; p < max_seq; ++p) {
                float* fk = flash_kv.k_ptr_for_write(l, p);
                float* fv = flash_kv.v_ptr_for_write(l, p);
                float* rk = ref_kv.k_ptr_for_write(l, p);
                float* rv = ref_kv.v_ptr_for_write(l, p);
                assert(fk && fv && rk && rv);
                for (int d = 0; d < kv_dim; ++d) {
                    const float kv = static_cast<float>(l * 1000 + p * 10 + d) + 0.125f;
                    const float vv = static_cast<float>(l * 2000 + p * 20 + d) + 0.625f;
                    fk[d] = kv; rk[d] = kv;
                    fv[d] = vv; rv[d] = vv;
                }
            }
        }

        // Verify evictions occurred due to 2-block RAM budget
        auto st = flash_kv.get_statistics();
        assert(st.evictions >= 4);
        assert(st.ssd_used_bytes > 0);

        // Read back all positions (triggers SSD -> RAM restoration) and compare byte-for-byte
        for (int l = 0; l < n_layer; ++l) {
            for (int p = 0; p < max_seq; ++p) {
                assert(flash_kv.acquire_block(l, p));
                const float* fk = flash_kv.k_ptr_for_read(l, p);
                const float* fv = flash_kv.v_ptr_for_read(l, p);
                const float* rk = ref_kv.k_ptr_for_read(l, p);
                const float* rv = ref_kv.v_ptr_for_read(l, p);
                assert(fk && fv && rk && rv);
                assert(std::memcmp(fk, rk, kv_dim * sizeof(float)) == 0);
                assert(std::memcmp(fv, rv, kv_dim * sizeof(float)) == 0);
                flash_kv.release_block(l, p);
            }
        }

        // One pin covers every contiguous row, even after SSD restoration.
        for (int l = 0; l < n_layer; ++l) {
            for (int start = 0; start < max_seq; start += blk_tok) {
                if (!flash_kv.acquire_block(l, start)) return 2;
                const auto* k = flash_kv.k_ptr_for_read(l, start);
                const auto* v = flash_kv.v_ptr_for_read(l, start);
                if (!k || !v) return 3;
                for (int j = 0; j < blk_tok && start+j < max_seq; ++j) {
                    if (std::memcmp(k+j*kv_dim, ref_kv.k_ptr_for_read(l,start+j), kv_dim*sizeof(float)) ||
                        std::memcmp(v+j*kv_dim, ref_kv.v_ptr_for_read(l,start+j), kv_dim*sizeof(float))) return 4;
                }
                flash_kv.release_block(l, start);
            }
        }

        st = flash_kv.get_statistics();
        assert(st.restorations >= 4);

        // Invalid layer & position handling
        assert(flash_kv.k_ptr_for_write(-1, 0) == nullptr);
        assert(flash_kv.v_ptr_for_read(n_layer, 0) == nullptr);
        assert(flash_kv.k_ptr_for_read(0, max_seq) == nullptr);
        assert(!flash_kv.acquire_block(-1, 0));

        // Reset & reinitialization
        flash_kv.reset();
        assert(flash_kv.k_ptr_for_read(0, 0) == nullptr);
        bool reinit = flash_kv.initialize(1, 16, 8);
        assert(reinit);
        if (!reinit) return 1;
        flash_kv.reset();
    }

    std::filesystem::remove_all(temp_dir, ec);
    std::cout << "[PASS] test_flash_kv_cache_storage: all assertions passed.\n";
    return 0;
}
