#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace bhrama::weights {
// Bounded logarithmic histogram. Percentiles return the upper bin edge.
class LatencyHistogram {
    static constexpr size_t bins = 512;
    std::array<uint64_t,bins> counts{};
    uint64_t n=0;
public:
    void add(double ms) {
        if (!std::isfinite(ms) || ms<0) return;
        // 0.001 ms base, sixteen bins per doubling.
        size_t i=static_cast<size_t>(std::clamp(std::ceil(16*std::log2(1+ms/0.001)),0.,double(bins-1)));
        ++counts[i]; ++n;
    }
    uint64_t count() const { return n; }
    double percentile(double q) const {
        if (!n) return 0;
        uint64_t target=std::max<uint64_t>(1,static_cast<uint64_t>(std::ceil(std::clamp(q,0.,1.)*n)));
        uint64_t sum=0;
        for(size_t i=0;i<bins;++i){
            sum+=counts[i];
            if(sum>=target) return 0.001*(std::exp2(double(i)/16)-1);
        }
        return 0;
    }
};
}
