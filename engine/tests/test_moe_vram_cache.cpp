#include "../core/moe/moe_expert_cache.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

using bhrama::moe::VramExpertCache;

int main() {
    std::vector<int> freed;
    int next_id = 1;
    auto alloc_fn = [&](const void*, size_t) -> void* {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(next_id++));
    };
    auto free_fn = [&](void* p) {
        freed.push_back(static_cast<int>(reinterpret_cast<uintptr_t>(p)));
    };

    VramExpertCache cache;
    // Each expert = 3 * 100 = 300 bytes. Budget = 600 bytes -> holds 2 experts.
    cache.configure(600);

    // Oversized expert (> budget) returns nullptr and does not pollute cache
    assert(cache.get_or_upload(0, 99, &next_id, 400, &next_id, 200, &next_id, 200, alloc_fn, free_fn) == nullptr);
    assert(cache.stats().misses == 1);
    assert(cache.stats().resident_experts == 0);

    // Insert (0, 0) and (0, 1)
    auto* e0 = cache.get_or_upload(0, 0, &next_id, 100, &next_id, 100, &next_id, 100, alloc_fn, free_fn);
    auto* e1 = cache.get_or_upload(0, 1, &next_id, 100, &next_id, 100, &next_id, 100, alloc_fn, free_fn);
    assert(e0 != nullptr && e1 != nullptr);
    assert(cache.stats().resident_experts == 2);
    assert(cache.stats().used_bytes == 600);

    // Touch (0, 0) -> cache hit, makes (0, 1) the LRU entry
    auto* e0_hit = cache.get_or_upload(0, 0, &next_id, 100, &next_id, 100, &next_id, 100, alloc_fn, free_fn);
    assert(e0_hit == e0);
    assert(cache.stats().hits == 1);

    // Insert (0, 2) -> must evict (0, 1)
    auto* e2 = cache.get_or_upload(0, 2, &next_id, 100, &next_id, 100, &next_id, 100, alloc_fn, free_fn);
    assert(e2 != nullptr);
    assert(cache.stats().evictions == 1);
    assert(cache.stats().resident_experts == 2);
    assert(freed.size() == 3); // gate, up, down of (0, 1)

    // (0, 0) is still resident (hit)
    assert(cache.get_or_upload(0, 0, &next_id, 100, &next_id, 100, &next_id, 100, alloc_fn, free_fn) == e0);
    assert(cache.stats().hits == 2);

    cache.clear(free_fn);
    assert(cache.stats().resident_experts == 0);
    assert(cache.stats().used_bytes == 0);
    assert(freed.size() == 9);

    std::cout << "[test_moe_vram_cache] ALL TESTS PASSED\n";
    return 0;
}
