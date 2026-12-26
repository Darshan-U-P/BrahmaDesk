#pragma once
#include <cstdint>
#include <ostream>
namespace bhrama::kv {
struct PredictionMetrics {
    uint64_t selected=0, required=0, matched=0, submitted=0, used=0, late=0;
    uint64_t duplicate=0, resident=0, rejected=0, fallback=0;
    double wait_ms=0;
    void report(std::ostream& out) const {
        out << "lookahead selected="<<selected<<" required="<<required<<" matched="<<matched
            <<" submitted="<<submitted<<" used="<<used<<" late="<<late<<" unused="<<submitted-used
            <<" duplicate="<<duplicate<<" resident="<<resident<<" rejected="<<rejected
            <<" fallback="<<fallback<<" wait_ms="<<wait_ms
            <<" late_rate="<<(submitted?double(late)/submitted:0.)
            <<" unused_rate="<<(submitted?double(submitted-used)/submitted:0.)<<"\n";
    }
};
}
