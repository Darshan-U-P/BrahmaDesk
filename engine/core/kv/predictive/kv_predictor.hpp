#pragma once
#include "kv_prediction_config.hpp"
#include <algorithm>
#include <exception>
#include <span>
#include <vector>
namespace bhrama::kv {
// Only a validated architecture adapter may supply a trained branch.
// Outputs are logical ordinals of completed blocks, never device addresses.
struct IndexBranch {
    virtual ~IndexBranch()=default;
    virtual bool compatible(int target,size_t width) const=0;
    virtual std::vector<int> select(int target,int pos,std::span<const float> residual,size_t k) const=0;
};
inline std::vector<int> predict(const IndexBranch* branch,int target,int pos,
        std::span<const float> residual,int history,size_t k) {
    if(history<=0 || !k)return {};
    k=std::min(k,size_t(history));
    if(branch && !residual.empty() && branch->compatible(target,residual.size()))
        return branch->select(target,pos,residual,k);
    // Conventional exact attention consumes every historical block.
    std::vector<int> blocks(k);
    for(size_t i=0;i<k;++i)blocks[i]=int(i);
    return blocks;
}
}
