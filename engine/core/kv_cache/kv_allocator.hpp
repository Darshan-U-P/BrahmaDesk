#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace bhrama::flash_kv {

enum class MemoryTier : uint8_t {
    VRAM = 0,
    RAM  = 1,
    SSD  = 2,
};

enum class BlockState : uint8_t {
    FREE      = 0,
    ALLOCATED = 1,
    PINNED    = 2, // Actively referenced by CPU/GPU attention
    EVICTING  = 3,
    ON_SSD    = 4,
    LOADING   = 5,
};

inline const char* tier_name(MemoryTier t) noexcept {
    switch (t) {
        case MemoryTier::VRAM: return "VRAM";
        case MemoryTier::RAM:  return "RAM";
        case MemoryTier::SSD:  return "SSD";
    }
    return "UNKNOWN";
}

// 64-byte cache-line aligned host memory allocator for KV blocks.
struct KVAllocator {
    static constexpr size_t kAlignment = 64;

    static void* alloc_aligned(size_t bytes) noexcept {
        if (bytes == 0) return nullptr;
        const size_t aligned_bytes = ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
#ifdef _WIN32
        return _aligned_malloc(aligned_bytes, kAlignment);
#else
        return std::aligned_alloc(kAlignment, aligned_bytes);
#endif
    }

    static void free_aligned(void* ptr) noexcept {
        if (!ptr) return;
#ifdef _WIN32
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }
};

} // namespace bhrama::flash_kv
