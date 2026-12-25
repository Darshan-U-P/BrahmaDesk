#pragma once
#include <atomic>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <cstdint>

namespace bhrama {
// One session. Only the inference owner partitions capacity before workers start.
// Transfer counters may be updated concurrently. No waiting while holding a lease.
struct StreamBudget {
    struct Allocation {
        size_t pageable = 0, pinned = 0, device = 0;
    };
    size_t host_limit, device_limit;
    size_t pageable = 0, pinned = 0, device = 0;
    std::atomic<size_t> kv{}, weights{}, kv_peak{}, weight_peak{}, contention{};
    StreamBudget(size_t host = 0, size_t gpu = 0)
        : host_limit(host ? host : SIZE_MAX), device_limit(gpu ? gpu : SIZE_MAX) {}
    struct Lease {
        StreamBudget &owner;
        Allocation a;
        Lease(StreamBudget &b, Allocation request) : owner(b), a(request) {
            auto left = b.host_limit - b.pageable - b.pinned;
            if (a.pageable > left || a.pinned > left - a.pageable)
                throw std::runtime_error("combined weight and KV host budgets exceed shared limit");
            if (a.device > b.device_limit - b.device)
                throw std::runtime_error("combined weight and KV device budgets exceed shared limit");
            b.pageable += a.pageable;
            b.pinned += a.pinned;
            b.device += a.device;
        }
        Lease(const Lease &) = delete;
        ~Lease() {
            owner.pageable -= a.pageable;
            owner.pinned -= a.pinned;
            owner.device -= a.device;
        }
    };
    void begin(bool is_kv) {
        auto n = ++(is_kv ? kv : weights);
        auto &peak = is_kv ? kv_peak : weight_peak;
        auto old = peak.load();
        while (n > old && !peak.compare_exchange_weak(old, n)) {
        }
        if ((is_kv ? weights : kv).load())
            ++contention;
    }
    void end(bool is_kv) { --(is_kv ? kv : weights); }
    struct Transfer {
        StreamBudget *budget;
        explicit Transfer(StreamBudget *b) : budget(b) {
            if (b)
                b->begin(true);
        }
        Transfer(const Transfer &) = delete;
        ~Transfer() {
            if (budget)
                budget->end(true);
        }
    };
};
} // namespace bhrama
