#pragma once
#include "weight_stream.hpp"
#include <list>
#include <unordered_map>

namespace bhrama::weights {

// File-local cache. Dense decode scans all matrices in the same order, so keep
// the first matrices that fit. For sparse expert access evict least recently used.
class ProjectionCache {
public:
    enum class Policy { Fixed, Lru };
private:
    struct Entry {
        std::uint64_t start;
        std::vector<std::uint8_t> data;
    };
    std::list<Entry> entries_;
    std::unordered_map<std::uint64_t, std::list<Entry>::iterator> index_;
    const std::size_t budget_;
    const Policy policy_;
    std::size_t used_ = 0;
    std::uint64_t hits_ = 0, evictions_ = 0, misses_ = 0;
public:
    ProjectionCache(std::size_t bytes, Policy policy) : budget_(bytes), policy_(policy) {}
    ProjectionCache(const ProjectionCache&) = delete;
    ProjectionCache& operator=(const ProjectionCache&) = delete;
    std::size_t used() const { return used_; }
    std::uint64_t hits() const { return hits_; }
    std::uint64_t misses() const { return misses_; }
    std::uint64_t evictions() const { return evictions_; }

    bool contains(uint64_t offset)const{return index_.contains(offset);}
    template<class Consume>
    void project(WeightStream& stream, std::uint64_t start, std::size_t stride,
                 std::size_t rows, Consume consume) {
        if (!budget_ || !stride || !rows || rows > budget_ / stride) {
            ++misses_;
            return stream.rows(start, stride, rows, consume);
        }
        const auto bytes = stride*rows;
        auto found = index_.find(start);
        if (found != index_.end()) {
            auto entry = found->second;
            if (entry->data.size() != bytes) throw std::invalid_argument("Aliased projection range");
            entries_.splice(entries_.begin(), entries_, entry);
            ++hits_;
            consume(0, rows, entry->data.data());
            return;
        }
        ++misses_;
        if (policy_ == Policy::Fixed && bytes > budget_ - used_)
            return stream.rows(start, stride, rows, consume);
        while (bytes > budget_ - used_) {
            auto& victim = entries_.back();
            used_ -= victim.data.size();
            index_.erase(victim.start);
            entries_.pop_back();
            ++evictions_;
        }
        Entry e{start, std::vector<std::uint8_t>(bytes)};
        stream.rows(start, stride, rows, [&](auto first, auto count, const auto* data) {
            std::copy_n(data, count*stride, e.data.data()+first*stride);
            consume(first, count, data);
        });
        entries_.push_front(std::move(e));
        try {
            index_.emplace(start, entries_.begin());
        } catch (...) {
            entries_.pop_front();
            throw;
        }
        used_ += bytes;
    }
};
} // namespace bhrama::weights
