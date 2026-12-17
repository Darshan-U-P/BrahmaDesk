#pragma once
#include "moe_executor_cpu.hpp"
#include "../weights/gguf.hpp"
#include "../weights/projection_cache.hpp"

namespace bhrama::moe {

// Owns a single immutable GGUF and its file-local cache. Single inference owner.
// Separate gate/up/down tensors, GGUF dimension order [in, out, expert].
class StreamedExperts {
    GGUFFile file_;
    weights::WeightStream reader_;
    weights::ProjectionCache cache_;
    std::vector<float> gate_, activation_, outputs_;
public:
    StreamedExperts(const std::string& path, std::size_t staging_bytes, std::size_t cache_bytes);
    bool execute(std::size_t layer, const RoutingResult& routing, const MoeDispatchPlan& plan,
                 std::size_t hidden, std::size_t intermediate, std::span<const float> input,
                 std::span<float> output, std::string& error);
    const weights::WeightStream& reader() const { return reader_; }
    const weights::ProjectionCache& cache() const { return cache_; }
};
} // namespace bhrama::moe
