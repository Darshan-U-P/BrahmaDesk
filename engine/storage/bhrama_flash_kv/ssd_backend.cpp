#include "ssd_backend.hpp"
#include "adaptive.hpp"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

namespace bhrama::flash_kv {

SSDStorageBackend::~SSDStorageBackend() {
    shutdown();
}

std::filesystem::path SSDStorageBackend::block_path(uint64_t block_id) const {
    std::ostringstream oss;
    oss << "block_" << std::setw(6) << std::setfill('0') << block_id << ".bfkv";
    return blocks_dir_ / oss.str();
}

bool SSDStorageBackend::initialize(const std::filesystem::path& storage_directory) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (storage_directory.empty()) return false;

    std::error_code ec;
    root_dir_ = storage_directory;
    blocks_dir_ = root_dir_ / "blocks";
    manifest_dir_ = root_dir_ / "manifest";
    std::filesystem::create_directories(blocks_dir_, ec);
    if (ec) return false;
    std::filesystem::create_directories(manifest_dir_, ec);
    if (ec) return false;

    index_.clear();
    storage_usage_bytes_ = 0;

    // Clean up any leftover .tmp files from interrupted writes and index existing .bfkv files
    for (const auto& entry : std::filesystem::directory_iterator(blocks_dir_, ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        const auto ext = entry.path().extension().string();
        if (ext == ".tmp") {
            std::filesystem::remove(entry.path(), ec);
            continue;
        }
        if (ext == ".bfkv") {
            std::ifstream ifs(entry.path(), std::ios::binary);
            BFKVHeader hdr{};
            if (ifs && ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) && validate_bfkv_header(hdr, 0)) {
                const uint64_t fsize = entry.file_size(ec);
                if (!ec && fsize == sizeof(BFKVHeader) + hdr.payload_size) {
                    SSDBlockInfo info{};
                    info.block_id = hdr.block_id;
                    info.layer_id = hdr.layer_id;
                    info.token_start = hdr.token_start;
                    info.token_count = hdr.token_count;
                    info.element_count = hdr.element_count;
                    info.data_type = static_cast<KVDataType>(hdr.data_type);
                    info.payload_size = hdr.payload_size;
                    info.checksum = hdr.checksum;
                    index_[hdr.block_id] = info;
                    storage_usage_bytes_ += fsize;
                }
            }
        }
    }

    initialized_ = true;
    return true;
}

bool SSDStorageBackend::write_block(
    const KVBlockMetadata& meta,
    const void* data,
    size_t size,
    KVDataType dtype
) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_ || !data || size == 0 || size > kMaxBFKVPayloadBytes) return false;
    if (meta.block_id == 0 || meta.layer_id < 0 || meta.token_start < 0 || meta.token_count <= 0) return false;

    BFKVHeader hdr{};
    std::memcpy(hdr.magic, kBFKVMagic, 4);
    hdr.version = kBFKVFormatVersion;
    hdr.block_id = meta.block_id;
    hdr.layer_id = meta.layer_id;
    hdr.token_start = meta.token_start;
    hdr.token_count = meta.token_count;
    hdr.element_count = size / (dtype == KVDataType::F32 ? 4ULL : 2ULL);
    hdr.data_type = static_cast<uint32_t>(dtype);
    hdr.payload_size = static_cast<uint64_t>(size);
    hdr.checksum = fnv1a_64(data, size);

    const auto dst = block_path(meta.block_id);
    const auto tmp = std::filesystem::path(dst.string() + ".tmp");

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }

    std::error_code ec;
    uint64_t old_size = 0;
    if (std::filesystem::exists(dst, ec)) {
        old_size = std::filesystem::file_size(dst, ec);
        std::filesystem::remove(dst, ec);
    }
    std::filesystem::rename(tmp, dst, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }

    const uint64_t new_size = sizeof(BFKVHeader) + hdr.payload_size;
    storage_usage_bytes_ = (storage_usage_bytes_ >= old_size) ? (storage_usage_bytes_ - old_size + new_size) : new_size;

    SSDBlockInfo info{};
    info.block_id = hdr.block_id;
    info.layer_id = hdr.layer_id;
    info.token_start = hdr.token_start;
    info.token_count = hdr.token_count;
    info.element_count = hdr.element_count;
    info.data_type = dtype;
    info.payload_size = hdr.payload_size;
    info.checksum = hdr.checksum;
    index_[meta.block_id] = info;
    return true;
}

bool SSDStorageBackend::read_block(uint64_t block_id, void* destination, size_t capacity, size_t* out_bytes) {
    std::lock_guard<std::mutex> lock(mtx_);
    struct Measure {
        LogicalReads &r;
        double start = now_ms();
        ~Measure() { r.ms += now_ms() - start; }
    } measure{reads_};
    ++reads_.count;
    ++reads_.failed;
    if (!initialized_ || block_id == 0 || !destination || capacity == 0) return false;

    const auto path = block_path(block_id);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return false;

    const uint64_t fsize = std::filesystem::file_size(path, ec);
    if (ec || fsize < sizeof(BFKVHeader)) return false;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;

    BFKVHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
    if (!validate_bfkv_header(hdr, block_id)) return false;
    if (hdr.payload_size > capacity) return false;
    if (fsize != sizeof(BFKVHeader) + hdr.payload_size) return false; // Truncated or trailing garbage

    std::vector<uint8_t> staging(static_cast<size_t>(hdr.payload_size));
    if (!ifs.read(reinterpret_cast<char*>(staging.data()), static_cast<std::streamsize>(hdr.payload_size))) {
        return false;
    }
    if (fnv1a_64(staging.data(), staging.size()) != hdr.checksum) {
        return false; // Corrupted payload
    }

    std::memcpy(destination, staging.data(), staging.size());
    reads_.bytes += staging.size();
    --reads_.failed;
    if (out_bytes) *out_bytes = staging.size();
    return true;
}

bool SSDStorageBackend::delete_block(uint64_t block_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_ || block_id == 0) return false;

    const auto path = block_path(block_id);
    std::error_code ec;
    uint64_t fsize = 0;
    if (std::filesystem::exists(path, ec)) {
        fsize = std::filesystem::file_size(path, ec);
        if (!std::filesystem::remove(path, ec)) return false;
    } else if (index_.find(block_id) == index_.end()) {
        return false;
    }

    index_.erase(block_id);
    storage_usage_bytes_ = (storage_usage_bytes_ >= fsize) ? (storage_usage_bytes_ - fsize) : 0;
    return true;
}

bool SSDStorageBackend::block_exists(uint64_t block_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!initialized_) return false;
    std::error_code ec;
    return std::filesystem::exists(block_path(block_id), ec);
}

std::optional<SSDBlockInfo> SSDStorageBackend::get_block_metadata(uint64_t block_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    auto it = index_.find(block_id);
    if (it == index_.end()) return std::nullopt;
    return it->second;
}

uint64_t SSDStorageBackend::get_storage_usage() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return storage_usage_bytes_;
}

void SSDStorageBackend::flush() {
    // Each write_block flushes and closes its file before atomic rename.
}

void SSDStorageBackend::shutdown() {
    std::lock_guard<std::mutex> lock(mtx_);
    initialized_ = false;
    index_.clear();
    storage_usage_bytes_ = 0;
}

} // namespace bhrama::flash_kv
