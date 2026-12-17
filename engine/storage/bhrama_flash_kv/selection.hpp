#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace bhrama::flash_kv {
enum class Selection { Exact, Recent, Importance, Hybrid };

struct BlockRanking {
    int length = 0;
    std::vector<float> peaks;
    std::vector<int> order;

    void update(int end) {
        length=0;
        if (peaks.empty() || !std::all_of(peaks.begin(),peaks.end(),[](float x){return std::isfinite(x);})) return;
        order.resize(peaks.size());
        std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b){
            return peaks[a]==peaks[b] ? a<b : peaks[a]>peaks[b];
        });
        length=end;
    }

    // Empty means dense. The recent window and current row outrank the budget.
    void choose(Selection mode,int end,int width,int budget,int recent,std::vector<int>& ids) const {
        ids.clear();
        if (mode==Selection::Exact || end<=0 || width<=0 || budget<1) return;
        const int count=1+(end-1)/width;
        if (budget>=count) return;
        const int tail=std::max(0,end-std::max(1,recent))/width;
        if (!tail) return;
        const int want=std::max(budget,count-tail);
        if (mode==Selection::Recent) {
            ids.resize(want);
            std::iota(ids.begin(),ids.end(),count-want);
            return;
        }
        if (!length || length>=end) return;
        for(int i=tail;i<count;++i) ids.push_back(i);
        if (mode==Selection::Hybrid && int(ids.size())<want) ids.push_back(0);
        for(int i:order) {
            if (int(ids.size())>=want) break;
            if (i<tail && (mode!=Selection::Hybrid || i!=0)) ids.push_back(i);
        }
        if (int(ids.size())!=want) ids.clear();
        else std::sort(ids.begin(),ids.end());
    }
};
}
