#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <stdexcept>

namespace bhrama::weights {
enum class WeightMode { Sync, Pinned, Async, Both, Predict, Residency, Full };
inline WeightMode parse_mode(const std::string &name) {
    const char *names[] = {"sync", "pinned", "async", "both", "predict", "residency", "full"};
    for (int i = 0; i < 7; ++i)
        if (name == names[i])
            return WeightMode(i);
    throw std::invalid_argument("Expected --flash-weight sync|pinned|async|both|predict|residency|full");
}
struct ResourceLimit {
    size_t host = 0, device = 0;
    static bool within(size_t limit, std::initializer_list<size_t> parts) {
        if (!limit)
            return true;
        for (auto n : parts) {
            if (n > limit)
                return false;
            limit -= n;
        }
        return true;
    }
};
// Direct-mapped history. Collisions can forget a score, never establish a cache hit.
class MatrixHistory {
    struct Record {
        size_t key = 0, last = 0, distance = 0, uses = 0, until = 0;
    };
    std::array<Record, 2048> entries{};
    size_t tick = 0;
    Record &record(size_t key) {
        auto &r = entries[((key >> 5) * 11400714819323198485ull) >> 53];
        if (r.key != key)
            r = {key};
        return r;
    }

  public:
    void anticipate(size_t key, size_t horizon) { record(key).until = tick + std::min<size_t>(96, horizon); }
    void cancel(size_t key) { record(key).until = 0; }
    void demand(size_t key) {
        auto &r = record(key);
        ++tick;
        if (r.last) {
            auto gap = tick - r.last;
            r.distance = r.distance ? (3 * r.distance + gap) / 4 : gap;
            if (gap > 256)
                r.uses /= 2;
        }
        r.last = tick;
        r.uses = std::min<size_t>(16, r.uses + 1);
        r.until = 0;
    }
    double score(size_t key, size_t bytes, size_t capacity) {
        auto &r = record(key);
        if (r.until > tick)
            return 100;
        if (!r.uses || !capacity)
            return 0;
        auto age = tick - r.last;
        double imminent = r.distance && age <= r.distance && r.distance - age <= 3 ? 2 : 0;
        return (r.uses + imminent) / ((1. + age / 32.) * (1. + double(bytes) / capacity));
    }
};
struct TilePlan {
    uint64_t offset = 0;
    size_t stride = 0, rows = 0, cols = 0, index = 0;
    int layer = 0, projection = 0, expert = -1;
    double due = 0, read = 0, copy = 0, confidence = 1;
    bool resident = false;
    double slack() const { return due - read - copy; }
};
struct BhramaWeightPredictor {
    double read = 0, copy = 0, compute = 0, margin = .25;
    size_t tiles = 0, tile_late = 0;
    size_t attempts = 0, accepted = 0, useful = 0, late = 0, cancelled = 0, discarded = 0, duplicates = 0,
           missed = 0;
    static void sample(double &mean, double value) {
        if (value > 0 && std::isfinite(value))
            mean = mean > 0 ? .8 * mean + .2 * value : value;
    }
    int horizon(int available) const {
        if (available <= 0)
            return 0;
        if (!(compute > 0))
            return 1;
        return int(std::clamp(std::ceil((read + copy + margin) / compute), 1., double(available)));
    }
    TilePlan plan(TilePlan p, double now, int distance) const {
        p.due = now + distance * compute;
        p.read = read;
        p.copy = copy;
        return p;
    }
    static bool ahead(const TilePlan &a, const TilePlan &b) {
        if (a.slack() != b.slack())
            return a.slack() < b.slack();
        return a.confidence != b.confidence ? a.confidence > b.confidence : a.offset < b.offset;
    }
};
} // namespace bhrama::weights
