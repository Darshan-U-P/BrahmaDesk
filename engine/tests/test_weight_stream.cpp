#include "core/moe/moe_streamed_experts.hpp"
#include <filesystem>
#include <iostream>
#include <chrono>
using namespace bhrama;
#define CHECK(c) do { if (!(c)) { std::cerr << __LINE__ << " failed " #c " " << error << '\n'; return 1; } } while (false)

namespace {
// Real GGUF layout, three experts and mixed Q8_0/FP32 diagonal matrices.
void fixture(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    auto put = [&](auto v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    out.write("GGUF",4);
    put(uint32_t(3)); put(uint64_t(3)); put(uint64_t(0));
    uint64_t offset = 0;
    for (std::string name : {"gate","up","down"}) {
        const auto key = "blk.7.ffn_"+name+"_exps.weight";
        put(uint64_t(key.size()));
        out.write(key.data(),key.size());
        put(uint32_t(3)); put(uint64_t(32)); put(uint64_t(32)); put(uint64_t(3));
        put(uint32_t(name=="up" ? 0 : 8)); put(offset);
        offset += 3*32*(name=="up" ? 128 : 34);
    }
    while (out.tellp()%32) put(uint8_t(0));
    for (int m=0; m<3; ++m) for (int e=0; e<3; ++e) for (int r=0; r<32; ++r) {
        if (m!=1) put(uint16_t(0x3c00)); // unit scale
        for (int c=0; c<32; ++c) {
            int value = c==r ? e+m+1 : 0;
            if (m==1) put(float(value));
            else put(int8_t(value));
        }
    }
}
}

int main() {
    std::string error;
    const auto path = "weight_stream_"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".gguf";
    struct Cleanup { std::string path; ~Cleanup(){ std::filesystem::remove(path); } } cleanup{path};
    fixture(path);
    {
        weights::WeightStream stream(path, 16);
        try {
            stream.rows(0,1,128,[](auto,auto,auto){ throw 42; });
            CHECK(false);
        } catch (int) {}
        bool ok = false;
        stream.rows(0,1,4,[&](auto,auto,auto p){ ok = std::memcmp(p,"GGUF",4)==0; });
        CHECK(ok);
        for (auto offset : {UINT64_MAX,stream.file_size()-1}) {
            try { stream.rows(offset,2,1,[](auto,auto,auto){}); CHECK(false); }
            catch (const std::out_of_range&) {}
        }
        try { stream.rows(0,9,1,[](auto,auto,auto){}); CHECK(false); }
        catch (const std::out_of_range&) {}
    }
    moe::RoutingResult routing;
    routing.expert_count=3; routing.experts_per_token=2; routing.token_count=2;
    routing.token_offsets={0,2,4}; routing.expert_indices={2,0,0,2};
    routing.selected_scores=routing.routing_weights={0.75f,0.25f,0.6f,0.4f};
    moe::MoeDispatchPlan plan;
    moe::DispatchScratch scratch;
    CHECK(moe::build_dispatch_plan(routing,plan,scratch,error));
    std::vector<float> x(64), y(64);
    for (int i=0;i<64;++i) x[i]=(i-32)/64.f;
    constexpr std::size_t payload = 2*32*(34+128+34);
    for (std::size_t budget : {0,4096,16384}) {
        moe::StreamedExperts experts(path,512,budget);
        CHECK(!experts.execute(0,routing,plan,32,32,x,y,error));
        CHECK(!experts.execute(7,routing,plan,32,31,x,y,error));
        CHECK(experts.reader().reads()==0);
        for (int pass=0; pass<2; ++pass) {
            CHECK(experts.execute(7,routing,plan,32,32,x,y,error));
            for (int i=0; i<64; ++i) {
                double ref=0;
                for (int j=i/32*2; j<i/32*2+2; ++j) {
                    double e=routing.expert_indices[j], g=(e+1)*x[i];
                    ref+=routing.routing_weights[j]*g/(1+std::exp(-g))*(e+2)*x[i]*(e+3);
                }
                CHECK(std::abs(y[i]-ref)<1e-5);
            }
            CHECK(experts.cache().used()<=budget);
            CHECK(experts.reader().delivered_bytes()==payload*(budget>=payload ? 1 : pass+1));
        }
        if (budget>=payload) CHECK(experts.cache().hits()==6);
        if (budget==4096) CHECK(experts.cache().evictions()>0);
    }
    std::filesystem::resize_file(path,std::filesystem::file_size(path)-1);
    moe::StreamedExperts truncated(path,512,0);
    CHECK(!truncated.execute(7,routing,plan,32,32,x,y,error));
    CHECK(truncated.reader().reads()==0);
    std::cout<<"Two selected experts, "<<payload<<" bytes, six warm hits, max error below 1e-5\n";
}
