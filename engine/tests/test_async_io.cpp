#include "../storage/bhrama_flash_kv/async_io.hpp"

#include <cassert>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

using namespace bhrama::flash_kv;

static KVBlockMetadata make_meta(uint64_t id, size_t bytes) {
    KVBlockMetadata m{};
    m.block_id = id;
    m.layer_id = 0;
    m.token_start = static_cast<int32_t>(id * 16);
    m.token_count = 16;
    m.block_bytes = bytes;
    return m;
}

int main() {
    const auto temp_dir = std::filesystem::temp_directory_path() / "bhrama_flash_kv_async_io_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);

    {
        SSDStorageBackend ssd;
        assert(ssd.initialize(temp_dir));

        AsyncIOScheduler io(ssd);
        AsyncIOConfig cfg;
        cfg.worker_count = 4;
        cfg.max_queue_size = 32;
        assert(io.initialize(cfg));

        // 1, 2, 3, 12. Async write, buffer lifetime safety, async read, round-trip
        std::vector<uint8_t> expected(8192);
        for (size_t i = 0; i < expected.size(); ++i) expected[i] = static_cast<uint8_t>((i * 17 + 5) & 0xFF);
        uint64_t w1 = 0;
        {
            std::vector<uint8_t> caller_owned = expected;
            w1 = io.submit_write(make_meta(1, caller_owned.size()), caller_owned.data(), caller_owned.size(), IOPriority::NORMAL);
            assert(w1 != 0);
            // caller_owned destroyed immediately before wait()!
        }
        auto wres = io.wait(w1);
        assert(wres.status == IORequestStatus::COMPLETED && wres.bytes_transferred == expected.size());

        uint64_t r1 = io.submit_read(1, expected.size(), IOPriority::HIGH);
        assert(r1 != 0);
        auto rres = io.wait(r1,true);
        assert(rres.status == IORequestStatus::COMPLETED && rres.data == expected);
        std::vector<uint8_t> direct_buffer(expected.size());
        std::atomic<bool> notified=false;
        uint64_t direct_id=io.submit_read_into(1,direct_buffer.data(),direct_buffer.size(),IOPriority::HIGH,
            [&](bool ok,size_t size,double start,double end){
                assert(ok && size==expected.size() && start<=end);
                notified.store(true,std::memory_order_release);
            });
        assert(direct_id);
        auto direct_result=io.wait(direct_id,true);
        assert(direct_result.status==IORequestStatus::COMPLETED &&
               direct_result.data.empty() && direct_result.bytes_transferred==expected.size());
        assert(direct_result.queued_at<=direct_result.worker_start &&
               direct_result.worker_start<=direct_result.read_start &&
               direct_result.read_start<=direct_result.read_end && direct_buffer==expected);
        assert(notified.load(std::memory_order_acquire));

        // 4 & 5. Multiple concurrent writes and concurrent reads
        std::vector<uint64_t> wids;
        for (uint64_t id = 10; id < 20; ++id) {
            std::vector<uint8_t> buf(1 << 20, static_cast<uint8_t>(id));
            uint64_t wid = io.submit_write(make_meta(id, buf.size()), buf.data(), buf.size(), IOPriority::LOW);
            assert(wid != 0);
            wids.push_back(wid);
        }
        for (uint64_t wid : wids) {
            assert(io.wait(wid).status == IORequestStatus::COMPLETED);
        }

        std::vector<uint64_t> rids;
        for (uint64_t id = 10; id < 20; ++id) {
            uint64_t rid = io.submit_read(id, 1 << 20, IOPriority::HIGH);
            assert(rid != 0);
            rids.push_back(rid);
        }
        for (size_t i = 0; i < rids.size(); ++i) {
            auto res = io.wait(rids[i]);
            assert(res.status == IORequestStatus::COMPLETED && res.data.size() == (1 << 20));
            assert(res.data[0] == static_cast<uint8_t>(10 + i));
        }
        assert(ssd.reads().peak_concurrent >= 2);

        // 13. Duplicate writes to the same block_id (serialized safely)
        std::vector<uint8_t> d1(1024, 0xAA), d2(1024, 0xBB);
        uint64_t dw1 = io.submit_write(make_meta(50, 1024), d1.data(), 1024);
        uint64_t dw2 = io.submit_write(make_meta(50, 1024), d2.data(), 1024);
        assert(io.wait(dw1).status == IORequestStatus::COMPLETED);
        assert(io.wait(dw2).status == IORequestStatus::COMPLETED);
        auto dr = io.wait(io.submit_read(50, 1024));
        assert(dr.status == IORequestStatus::COMPLETED && dr.data.size() == 1024);
        assert(dr.data[0] == 0xAA || dr.data[0] == 0xBB);

        // 9. Invalid block / missing block read
        auto missing = io.wait(io.submit_read(99999, 1024));
        assert(missing.status == IORequestStatus::FAILED);
        assert(io.submit_read(0, 1024) == 0);
        assert(io.submit_write(make_meta(1, 0), nullptr, 0) == 0);

        // 15. Statistics accuracy
        auto st = io.get_statistics();
        assert(st.requests_submitted > 0);
        assert(st.requests_completed + st.failed_requests + st.cancelled_requests == st.requests_submitted);
        assert(st.total_bytes_read > 0 && st.total_bytes_written > 0);

        // 6, 8, 11. Queue capacity enforcement, cancellation, and shutdown with pending requests
        io.shutdown();
        AsyncIOScheduler io_small(ssd);
        assert(io_small.initialize(AsyncIOConfig{1, 4}));
        std::vector<uint64_t> pending_ids;
        for (int i = 0; i < 4; ++i) {
            uint64_t id = io_small.submit_write(make_meta(100 + i, 1024), d1.data(), 1024, IOPriority::LOW);
            if (id != 0) pending_ids.push_back(id);
        }
        // Cancel if still queued, then shutdown cleanly
        if (!pending_ids.empty()) io_small.cancel(pending_ids.back());
        io_small.shutdown();
        for (uint64_t id : pending_ids) {
            auto res = io_small.wait(id);
            assert(res.status == IORequestStatus::COMPLETED || res.status == IORequestStatus::CANCELLED);
        }

        // 10. SSD error propagation after ssd.shutdown()
        AsyncIOScheduler io_err(ssd);
        assert(io_err.initialize(AsyncIOConfig{1, 4}));
        ssd.shutdown();
        auto err_res = io_err.wait(io_err.submit_read(1, 1024));
        assert(err_res.status == IORequestStatus::FAILED);
        io_err.shutdown();
    }

    std::filesystem::remove_all(temp_dir, ec);
    std::cout << "[PASS] test_async_io: all assertions passed.\n";
    return 0;
}
