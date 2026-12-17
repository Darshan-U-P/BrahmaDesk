#include "../storage/bhrama_flash_kv/selection.hpp"
#include <limits>
using namespace bhrama::flash_kv;
int main() {
    BlockRanking r;
    std::vector<int> v;
    r.choose(Selection::Recent,129,16,1,16,v);
    if (v!=std::vector<int>{7,8}) return 1;
    r.choose(Selection::Recent,12,16,2,1,v);
    if (!v.empty()) return 2;
    r.choose(Selection::Importance,129,16,4,16,v);
    if (!v.empty()) return 3;
    r.peaks={1,2,7,7,3,4,6,1};
    r.update(128);
    r.choose(Selection::Importance,129,16,4,16,v);
    if (v!=std::vector<int>{2,3,7,8}) return 4;
    r.choose(Selection::Hybrid,129,16,4,16,v);
    if (v!=std::vector<int>{0,2,7,8}) return 5;
    r.peaks[0]=std::numeric_limits<float>::quiet_NaN();
    r.update(128);
    if (r.length) return 6;
    for(int n=1;n<=8256;++n) {
        r.choose(Selection::Recent,n,16,4,16,v);
        if (!v.empty() && (v.back()!=(n-1)/16 || v.front()<0 || v.size()!=4)) return 7;
    }
}
