#pragma once
#include "kv_predictor.hpp"
#include <type_traits>
#include "kv_block_index.hpp"
#include "kv_prediction_metrics.hpp"
namespace bhrama::kv {
enum class Admission { Resident, Submitted, Rejected };
class PrefetchScheduler {
    BlockIndex index;
    int position=-1;
public:
    PredictionMetrics metrics;
    template<class Lookup,class Submit,class Score=std::nullptr_t>
    void plan(const PredictionConfig& cfg,int source,int layers,int pos,int history,
              std::span<const float> residual,const IndexBranch* branch,Lookup lookup,Submit submit,Score score=nullptr) {
        if(!cfg.enabled || source<0 || pos<0)return;
        if(pos!=position || source==0){index.clear();position=pos;}
        int target=source+cfg.distance;
        if(target>=layers || history<=0)return;
        metrics.required+=history;
        std::vector<int> candidates;
        try { candidates=predict(branch,target,pos,residual,history,cfg.top_k); }
        catch(const std::exception&){++metrics.rejected;return;}
        if constexpr(!std::is_same_v<Score,std::nullptr_t>){
            if(cfg.mode==PredictionConfig::Mode::Full){
                std::stable_sort(candidates.begin(),candidates.end(),[&](int a,int b){
                    auto utility=[&](int ordinal){
                        return ordinal<0 || ordinal>=history ? -1.0 : score(target,ordinal);
                    };
                    return utility(a)>utility(b);
                });
            }
        }
        size_t remaining=cfg.top_k;
        for(int ordinal:candidates){
            if(!remaining)break;
            --remaining;
            if(ordinal<0 || ordinal>=history){++metrics.rejected;continue;}
            auto id=lookup(target,ordinal);
            if(!id){++metrics.rejected;continue;}
            auto [i,inserted]=index.emplace(*id,Ticket{target,pos});
            if(!inserted){++metrics.duplicate;continue;}
            ++metrics.selected;
            auto result=submit(*id,target);
            if(result==Admission::Resident)++metrics.resident;
            else if(result==Admission::Submitted){i->second.accepted=true;++metrics.submitted;}
            else ++metrics.rejected;
        }
    }
    void waited(uint64_t id,double ms){
        auto i=index.find(id);
        if(i!=index.end() && i->second.accepted){
            i->second.late=true;
            metrics.wait_ms+=ms;
        }
    }
    void consume(uint64_t id,bool prefetched){
        auto i=index.find(id);
        if(i==index.end())return;
        ++metrics.matched;
        if(i->second.accepted){
            if(i->second.late)++metrics.late;
            if(prefetched)++metrics.used;
            else ++metrics.fallback;
        }
        index.erase(i);
    }
};
}
