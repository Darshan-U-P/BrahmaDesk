#include "../storage/bhrama_flash_kv/ssd_backend.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace bhrama::flash_kv;

static KVBlockMetadata make_meta(uint64_t id, int32_t layer, int32_t tok_start, int32_t tok_cnt, size_t bytes) {
    KVBlockMetadata m{};
    m.block_id = id;
    m.layer_id = layer;
    m.token_start = tok_start;
    m.token_count = tok_cnt;
    m.block_bytes = bytes;
    return m;
}

int main() {
    const auto temp_dir = std::filesystem::temp_directory_path() / "bhrama_flash_kv_ssd_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);

    {
        SSDStorageBackend ssd;
        assert(ssd.initialize(temp_dir));

        // 1 & 2 & 3. Successful write, read, and byte-for-byte round-trip
        std::vector<uint8_t> payload(4096);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
        auto m1 = make_meta(1, 0, 0, 16, payload.size());
        assert(ssd.write_block(m1, payload.data(), payload.size(), KVDataType::F32));
        assert(ssd.block_exists(1));
        auto info1 = ssd.get_block_metadata(1);
        assert(info1.has_value() && info1->payload_size == payload.size() && info1->layer_id == 0);

        std::vector<uint8_t> restored(payload.size(), 0);
        size_t out_bytes = 0;
        assert(ssd.read_block(1, restored.data(), restored.size(), &out_bytes));
        assert(out_bytes == payload.size());
        assert(std::memcmp(payload.data(), restored.data(), payload.size()) == 0);

        // 4. Empty block handling
        assert(!ssd.write_block(m1, payload.data(), 0));
        assert(!ssd.write_block(m1, nullptr, 16));

        // 5. Invalid block metadata
        assert(!ssd.write_block(make_meta(0, 0, 0, 16, 16), payload.data(), 16));
        assert(!ssd.write_block(make_meta(2, -1, 0, 16, 16), payload.data(), 16));
        assert(!ssd.write_block(make_meta(2, 0, 0, 0, 16), payload.data(), 16));

        // 6. Invalid magic identifier
        {
            const auto p = ssd.block_path(1);
            std::vector<uint8_t> raw(sizeof(BFKVHeader) + payload.size());
            { std::ifstream ifs(p, std::ios::binary); ifs.read(reinterpret_cast<char*>(raw.data()), raw.size()); }
            auto bad_magic = temp_dir / "blocks" / "block_000010.bfkv";
            raw[0] = 'X';
            { std::ofstream ofs(bad_magic, std::ios::binary); ofs.write(reinterpret_cast<char*>(raw.data()), raw.size()); }
            std::vector<uint8_t> dst(payload.size());
            assert(!ssd.read_block(10, dst.data(), dst.size()));
            std::filesystem::remove(bad_magic, ec);
        }

        // 7. Unsupported format version
        {
            const auto p = ssd.block_path(1);
            BFKVHeader hdr{};
            { std::ifstream ifs(p, std::ios::binary); ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)); }
            hdr.block_id = 11;
            hdr.version = 999;
            auto bad_ver = ssd.block_path(11);
            {
                std::ofstream ofs(bad_ver, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                ofs.write(reinterpret_cast<const char*>(payload.data()), payload.size());
            }
            std::vector<uint8_t> dst(payload.size());
            assert(!ssd.read_block(11, dst.data(), dst.size()));
            std::filesystem::remove(bad_ver, ec);
        }

        // 8. Checksum mismatch
        {
            const auto p = ssd.block_path(1);
            std::vector<uint8_t> raw(sizeof(BFKVHeader) + payload.size());
            { std::ifstream ifs(p, std::ios::binary); ifs.read(reinterpret_cast<char*>(raw.data()), raw.size()); }
            raw[sizeof(BFKVHeader) + 10] ^= 0xFF;
            auto bad_crc = ssd.block_path(12);
            BFKVHeader* hdr = reinterpret_cast<BFKVHeader*>(raw.data());
            hdr->block_id = 12;
            { std::ofstream ofs(bad_crc, std::ios::binary); ofs.write(reinterpret_cast<char*>(raw.data()), raw.size()); }
            std::vector<uint8_t> dst(payload.size(), 0xAA);
            assert(!ssd.read_block(12, dst.data(), dst.size()));
            assert(dst[0] == 0xAA); // Destination untouched on failure
            std::filesystem::remove(bad_crc, ec);
        }

        // 9. Truncated file
        {
            auto trunc_p = ssd.block_path(13);
            BFKVHeader hdr{};
            std::memcpy(hdr.magic, kBFKVMagic, 4);
            hdr.version = kBFKVFormatVersion;
            hdr.block_id = 13;
            hdr.token_count = 16;
            hdr.payload_size = 1024;
            {
                std::ofstream ofs(trunc_p, std::ios::binary);
                ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                ofs.write("short", 5);
            }
            std::vector<uint8_t> dst(1024);
            assert(!ssd.read_block(13, dst.data(), dst.size()));
            std::filesystem::remove(trunc_p, ec);
        }

        // 10. Missing block
        assert(!ssd.block_exists(9999));
        assert(!ssd.read_block(9999, restored.data(), restored.size()));

        // 11. Duplicate block write (overwrite)
        std::vector<uint8_t> payload2(4096, 0x5A);
        assert(ssd.write_block(m1, payload2.data(), payload2.size()));
        assert(ssd.read_block(1, restored.data(), restored.size()));
        assert(std::memcmp(payload2.data(), restored.data(), payload2.size()) == 0);

        // 12 & 13. Delete operation & storage usage calculation
        assert(ssd.get_storage_usage() == sizeof(BFKVHeader) + payload2.size());
        assert(ssd.delete_block(1));
        assert(!ssd.block_exists(1));
        assert(ssd.get_storage_usage() == 0);

        // 14. Incomplete temporary file recovery
        {
            auto orphan_tmp = temp_dir / "blocks" / "block_000099.bfkv.tmp";
            { std::ofstream ofs(orphan_tmp, std::ios::binary); ofs << "incomplete"; }
            assert(std::filesystem::exists(orphan_tmp));
            SSDStorageBackend ssd2;
            assert(ssd2.initialize(temp_dir));
            assert(!std::filesystem::exists(orphan_tmp));
        }

        // 15. Large block persistence (4 MiB)
        {
            std::vector<uint8_t> large(4ULL * 1024 * 1024);
            for (size_t i = 0; i < large.size(); ++i) large[i] = static_cast<uint8_t>(i & 0xFF);
            auto ml = make_meta(200, 31, 1024, 16, large.size());
            assert(ssd.write_block(ml, large.data(), large.size()));
            std::vector<uint8_t> large_out(large.size());
            assert(ssd.read_block(200, large_out.data(), large_out.size()));
            assert(std::memcmp(large.data(), large_out.data(), large.size()) == 0);
            assert(ssd.delete_block(200));
        }

        ssd.shutdown();
    }

    std::filesystem::remove_all(temp_dir, ec);
    std::cout << "[PASS] test_ssd_backend: all 15 test cases passed.\n";
    return 0;
}
