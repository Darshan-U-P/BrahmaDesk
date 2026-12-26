#pragma once
#include <cstddef>
#include <string>
namespace bhrama::kv {
struct PredictionConfig {
    bool enabled = false;
    static constexpr int distance = 2;
    size_t top_k = 32;
    enum class Mode { Legacy, Async, Batch, Full, Adaptive };
    Mode mode=Mode::Legacy;
    size_t pinned=8ull<<20, reserve=512ull<<20;
    bool trace=false;
    bool parse(const std::string& value) {
        if(value=="async")mode=Mode::Async;
        else if(value=="batch")mode=Mode::Batch;
        else if(value=="pipeline")mode=Mode::Full;
        else if(value=="adaptive")mode=Mode::Adaptive;
        else if(value=="adaptive")mode=Mode::Adaptive;
        else if(value=="off" || value=="on" || value=="lookahead")mode=Mode::Legacy;
        else return false;
        enabled=value=="lookahead" || mode!=Mode::Legacy;
        return true;
    }
};
}
