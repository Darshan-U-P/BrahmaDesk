#pragma once
#include <cstdint>
#include <optional>
#include <unordered_map>
namespace bhrama::kv {
// A physical ID is valid only for this cache instance and target position.
struct Ticket { int layer, position; bool accepted=false, late=false; };
using BlockIndex = std::unordered_map<uint64_t,Ticket>;
}
