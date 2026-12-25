#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
namespace bhrama::flash_kv {
using PredictionClock = std::chrono::steady_clock;
inline double now_ms() {
    return std::chrono::duration<double, std::milli>(PredictionClock::now().time_since_epoch()).count();
}
inline void smooth(double &mean, double x) {
    if (std::isfinite(x) && x > 0 && x < 60000)
        mean = mean > 0 ? mean * .8 + x * .2 : x;
}
enum class Policy { Fixed, Adaptive, Deadline, Combined, Full };
struct AdaptiveConfig {
    Policy mode = Policy::Fixed;
    int minimum = 1, maximum = 6;
    double margin = 5, frequency = .25, recent = .25, progression = .5;
    bool adaptive() const { return mode == Policy::Adaptive || mode == Policy::Combined || mode == Policy::Full; }
    bool deadlines() const { return mode == Policy::Deadline || mode == Policy::Combined || mode == Policy::Full; }
    bool option(const std::string &key, const std::string &v) {
        if (key == "--kv-policy") {
            if (v == "fixed")
                mode = Policy::Fixed;
            else if (v == "adaptive")
                mode = Policy::Adaptive;
            else if (v == "deadline")
                mode = Policy::Deadline;
            else if (v == "combined")
                mode = Policy::Combined;
            else if (v == "full")
                mode = Policy::Full;
            else
                return false;
            return true;
        }
        try {
            size_t n = 0;
            double x = std::stod(v, &n);
            if (n != v.size() || !std::isfinite(x) || x < 0 || x > 10000)
                return false;
            if (key == "--kv-margin-ms")
                margin = x;
            else if (key == "--kv-frequency")
                frequency = x;
            else if (key == "--kv-recent")
                recent = x;
            else if (key == "--kv-progression")
                progression = x;
            else if (x < 1 || x > 64 || std::floor(x) != x)
                return false;
            else if (key == "--kv-min")
                minimum = int(x);
            else if (key == "--kv-max")
                maximum = int(x);
            else
                return false;
            return true;
        } catch (...) {
            return false;
        }
    }
};
struct Forecast {
    int layer = -1, pos = -1;
    double deadline = 0, load = 0, confidence = 0;
    bool ordered = false;
    double latest_start() const { return deadline - load; }
};
inline bool earlier(const Forecast &a, uint64_t ai, const Forecast &b, uint64_t bi) {
    if (a.ordered != b.ordered)
        return !a.ordered;
    if (a.latest_start() != b.latest_start())
        return a.latest_start() < b.latest_start();
    if (a.confidence != b.confidence)
        return a.confidence > b.confidence;
    return ai < bi;
}
struct AdaptiveHistory {
    struct Record {
        uint64_t id = 0, tick = 0, uses = 0, hits = 0, late = 0, moves = 0;
        int tier = -1;
    };
    std::array<Record, 1024> slots{};
    struct Layer {
        double ms = 0;
        uint64_t uses = 0;
    };
    std::vector<Layer> layers;
    uint64_t tick = 0;
    int last = -1, token = -1;
    double stamp = 0, average = 0, restore = 0;
    Record &observe(uint64_t id, int tier) {
        auto &r = slots[id % slots.size()];
        if (r.id != id) {
            r = {};
            r.id = id;
        }
        if (r.tier >= 0 && r.tier != tier)
            ++r.moves;
        r.tier = tier;
        return r;
    }
    void touch(uint64_t id, int layer, int tier, bool hit) {
        auto &r = observe(id, tier);
        r.tick = ++tick;
        ++r.uses;
        r.hits += hit;
        ++layers[layer].uses;
    }
    double score(const AdaptiveConfig &c, uint64_t id, int layer, int distance, int tier) {
        const auto &r = observe(id, tier);
        double freq = double(r.uses) / (r.uses + 1.);
        double recent = r.uses ? 1. / (1. + double(tick - r.tick) / layers.size()) : 0;
        double sum = c.frequency + c.recent + c.progression;
        return sum > 0 ? (freq * c.frequency + recent * c.recent + c.progression / distance) / sum : 0;
    }
    double sample(int layer, int pos, double now) {
        if (last >= 0 && layer == last + 1 && pos == token) {
            smooth(layers[last].ms, now - stamp);
            smooth(average, now - stamp);
        }
        last = layer;
        token = pos;
        stamp = now;
        return layers[layer].ms > 0 ? layers[layer].ms : average;
    }
    static int horizon(const AdaptiveConfig &c, int fixed, int remaining, int pos, int block, double ms,
                       double load, size_t slotsFree) {
        if (remaining <= 0 || pos < block)
            return 0;
        if (!c.adaptive())
            return std::min(remaining, fixed);
        if (!slotsFree)
            return 0;
        int h = fixed;
        if (ms > 0 && std::isfinite(ms) && std::isfinite(load) && load >= 0 && c.minimum >= 1 &&
            c.maximum >= c.minimum && c.maximum <= 64 && std::isfinite(c.margin))
            h = int(std::clamp(std::ceil((load + c.margin) / ms), double(c.minimum), double(c.maximum)));
        return std::min({remaining, h, int(std::min<size_t>(slotsFree, 64))});
    }
};
} // namespace bhrama::flash_kv
