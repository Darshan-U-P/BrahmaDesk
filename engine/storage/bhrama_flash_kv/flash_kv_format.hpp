#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bhrama::flash_kv {

inline constexpr char kBFKVMagic[4] = {'B', 'F', 'K', 'V'};
inline constexpr uint32_t kBFKVFormatVersion = 1;
inline constexpr uint64_t kMaxBFKVPayloadBytes = 512ULL * 1024ULL * 1024ULL; // 512 MiB sanity cap

enum class KVDataType : uint32_t {
    F32  = 0,
    F16  = 1,
    BF16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
};

#pragma pack(push, 1)
struct BFKVHeader {
    char     magic[4];
    uint32_t version;
    uint64_t block_id;
    int32_t  layer_id;
    int32_t  token_start;
    int32_t  token_count;
    uint64_t element_count;
    uint32_t data_type;
    uint64_t payload_size;
    uint64_t checksum;
};
#pragma pack(pop)

static_assert(sizeof(BFKVHeader) == 56, "BFKVHeader must be packed to 56 bytes");

inline uint64_t fnv1a_64(const void* data, size_t size) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool validate_bfkv_header(
    const BFKVHeader& hdr,
    uint64_t expected_block_id,
    uint64_t max_payload_bytes = kMaxBFKVPayloadBytes
) noexcept {
    if (std::memcmp(hdr.magic, kBFKVMagic, 4) != 0) return false;
    if (hdr.version != kBFKVFormatVersion) return false;
    if (hdr.block_id == 0 || (expected_block_id != 0 && hdr.block_id != expected_block_id)) return false;
    if (hdr.layer_id < 0 || hdr.token_start < 0 || hdr.token_count <= 0) return false;
    if (hdr.payload_size == 0 || hdr.payload_size > max_payload_bytes) return false;
    return true;
}

} // namespace bhrama::flash_kv
