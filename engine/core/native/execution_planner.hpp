#pragma once
#include <array>
#include <map>
#include <chrono>
#include <thread>
#include <cstdint>
#include <algorithm>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
namespace bhrama::native {
enum class Placement { Fixed, Mapped, Auto };

// The cost unit is one dependent gate/up/activation/down chain. Sampling
// complete chains includes transfers, backpressure and mandatory result sync.
struct ChainCosts {
    struct Mean {
        double ms=0;
        size_t samples=0;
        void add(double t) {
            if(!(t>0))return;
            ms=samples ? ms*.875+t*.125 : t;
            ++samples;
        }
    };
    Mean cpu;
    std::array<Mean,4> gpu;
    size_t calls=0;
    bool select(unsigned missing,bool available) {
        if(!available || missing>3)return false;
        ++calls;
        if(cpu.samples<3)return false;
        if(gpu[missing].samples<3)return true;
        // Allow load changes to be observed without switching individual
        // projections inside a live expert.
        if(calls%256==0)return false;
        if(calls%256==128)return true;
        return gpu[missing].ms < cpu.ms;
    }
};
struct ExecutionPlanner {
    using Shape=std::array<size_t,7>;
    std::map<Shape,ChainCosts> costs;
    size_t cpu=0,gpu=0,mapped_bytes=0;
    static uint64_t free_host() {
#ifdef _WIN32
        MEMORYSTATUSEX s{};s.dwLength=sizeof(s);
        if(GlobalMemoryStatusEx(&s))return s.ullAvailPhys;
#endif
        return 0;
    }
    static bool allow_mapping(uint64_t file,uint64_t free,uint64_t limit) {
        constexpr uint64_t reserve=2ull<<30;
        // Mapped pages are evictable. Use a conservative working set for sparse
        // checkpoints, retaining headroom for the OS and other applications.
        return !limit && free>reserve && file<=free-reserve;
    }
};
}
