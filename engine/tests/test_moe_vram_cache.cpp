#include "../core/moe/moe_expert_cache.hpp"
#include <cassert>
#include <cstring>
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

    // Real storage and explicit checks even in NDEBUG builds.
    VramExpertCache slots;
    slots.configure(12);
    int allocations=0, live=0;
    auto alloc=[&](const void* src, size_t n) -> void* {
        ++allocations; ++live;
        return std::memcpy(new unsigned char[n], src, n);
    };
    auto release=[&](void* ptr){ delete[] static_cast<unsigned char*>(ptr); --live; };
    auto copy=[](void* dst,const void* src,size_t n){
        if (!src) return false;
        std::memcpy(dst,src,n);
        return true;
    };
    unsigned char input[8]{};
    auto load=[&](int id, size_t gate, bool fail=false){
        std::memset(input,id,sizeof input);
        return slots.get_or_upload_sync(0,id,input,gate,fail?nullptr:input,8-gate,input,4,
                                        alloc,release,[]{},copy);
    };
    if (!load(1,4) || !load(2,4) || slots.contains(0,1) || slots.stats().reused!=1 ||
        allocations!=3 || live!=3 || slots.used_bytes()!=12) return 1;
    auto hit=load(2,4);
    if (!hit || std::memcmp(hit->d_gate,input,4) || std::memcmp(hit->d_up,input,4) ||
        std::memcmp(hit->d_down,input,4)) return 2;
    // Same total size but incompatible gate/up allocations.
    if (!load(3,5) || allocations!=6 || live!=3) return 3;
    if (load(4,5,true) || live || slots.used_bytes() || slots.contains(0,3) ||
        slots.contains(0,4) || slots.stats().h2d_bytes!=41) return 4;
    if (!slots.prefetch_async(0,5,input,4,input,4,input,4,alloc,release)) return 5;
    if (!load(6,4) || allocations!=12 || slots.stats().reused!=1) return 6;
    for (int i=7;i<1007;++i) if (!load(i,4) || live!=3) return 7;
    slots.clear(release);
    if (live || slots.stats().reused || slots.used_bytes()) return 8;

    std::cout << "[test_moe_vram_cache] ALL TESTS PASSED\n";
    return 0;
}
