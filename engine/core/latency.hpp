#pragma once
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

// Opt-in host wall times. Parent spans include blocking work and nested spans.
// Log files can contain generated IDs. Use a private path for test workloads.
namespace bhrama::latency {
using Clock = std::chrono::steady_clock;
inline const char* path() { static const auto p = std::getenv("BHRAMA_LATENCY_LOG"); return p; }
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
struct Stages {
    size_t cpu_bytes = 0;
    double attention = 0, gpu_experts = 0, cpu_experts = 0, routing = 0, output = 0;
    double cache_wait = 0, prefetch = 0, weight_read = 0, cpu_compute = 0, sample = 0;
    void write(std::ostream& out) const {
        out << "{\"attention\":" << attention << ",\"gpu_experts\":" << gpu_experts
            << ",\"cpu_experts\":" << cpu_experts << ",\"routing\":" << routing
            << ",\"output\":" << output << ",\"cache_wait\":" << cache_wait
            << ",\"prefetch\":" << prefetch << ",\"weight_read\":" << weight_read
            << ",\"cpu_compute\":" << cpu_compute << ",\"cpu_bytes\":" << cpu_bytes << ",\"sample\":" << sample << "}";
    }
};
inline thread_local Stages* active = nullptr;
struct Bind {
    Stages* previous = active;
    explicit Bind(Stages& stages) { if (path()) active = &stages; }
    ~Bind() { active = previous; }
};
struct Span {
    double* dest;
    Clock::time_point start;
    explicit Span(double Stages::*field) : dest(active ? &(active->*field) : nullptr),
        start(dest ? Clock::now() : Clock::time_point{}) {}
    void end() { if (dest) { *dest += elapsed(start); dest=nullptr; } }
    ~Span() { end(); }
};
struct Trace {
    Stages prompt, decode;
    std::vector<int> ids;
    Clock::time_point start = path() ? Clock::now() : Clock::time_point{};
    double tokenize_ms=0, first=0, last=0;
    void token(int id) {
        last=elapsed(start);
        if(ids.empty()) first=last;
        ids.push_back(id);
    }
    void write(std::ostream& out) const {
        out << "\"total_ms\":" << elapsed(start) << ",\"tokenize_ms\":" << tokenize_ms
            << ",\"first_ms\":" << first << ",\"last_ms\":" << last << ",\"prompt\":";
        prompt.write(out);
        out << ",\"decode\":";
        decode.write(out);
        out << ",\"ids\":[";
        for (size_t i=0;i<ids.size();++i) out << (i?",":"") << ids[i];
        out << "]";
    }
};
} // namespace bhrama::latency
