#include "storage/bhrama_flash_kv/flash_kv.hpp"
#include <chrono>
#include <stdexcept>
#include <iostream>
using namespace bhrama;
using namespace bhrama::flash_kv;
namespace fs=std::filesystem;
#define REQUIRE(x) do {if(!(x))throw std::runtime_error(#x);}while(0)

struct Faults final:kv::IndexBranch {
    bool throwing=false;
    mutable int calls=0;
    bool compatible(int l,size_t w) const override {return l==2 && w==4;}
    std::vector<int> select(int,int,std::span<const float> x,size_t)const override{
        ++calls;
        if(throwing || x[0]!=7)throw std::runtime_error("index failure");
        return {-1,0,0,100}; // omits valid ordinal 1
    }
};
static void check_window(){
    kv::PrefetchScheduler scheduler;
    kv::PredictionConfig config;
    auto lookup=[](int layer,int ordinal){
        REQUIRE(layer==2);
        return std::optional<uint64_t>(ordinal+1);
    };
    int calls=0;
    auto submit=[&](uint64_t id,int){
        ++calls;
        return id==1 ? kv::Admission::Resident : kv::Admission::Submitted;
    };
    scheduler.plan(config,0,4,160,40,{},nullptr,lookup,submit);
    REQUIRE(!calls);
    config.enabled=true;
    scheduler.plan(config,2,4,160,40,{},nullptr,lookup,submit);
    REQUIRE(!calls);
    scheduler.plan(config,0,4,160,40,{},nullptr,lookup,submit);
    REQUIRE(calls==32);
    scheduler.waited(2,1.25);
    for(unsigned i=1;i<=40;++i)scheduler.consume(i,i==2);
    scheduler.consume(2,true);
    auto m=scheduler.metrics;
    REQUIRE(m.required==40 && m.selected==32 && m.matched==32);
    REQUIRE(m.resident==1 && m.submitted==31 && m.used==1 && m.fallback==30);
    REQUIRE(m.late==1 && m.wait_ms==1.25);
}
int main(){
    check_window();
    auto dir=fs::temp_directory_path()/("kv5-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(dir));
    try{
        BhramaFlashKVConfig c;
        c.cache_directory=dir/"cache";
        c.block_size_tokens=4;
        c.enabled=c.enable_prefetch=c.lookahead.enabled=true;
        c.ram_budget_bytes=3*4*2*4*sizeof(float);
        c.allow_cuda=false;
        FlashKVCacheStorage cache(c);
        REQUIRE(cache.initialize(4,12,4));
        for(int l=0;l<4;++l)for(int p=0;p<10;++p){
            float* k=cache.k_ptr_for_write(l,p);
            REQUIRE(k);
            for(int i=0;i<4;++i)k[i]=l*100+p*4+i;
            float* v=cache.v_ptr_for_write(l,p);
            REQUIRE(v);
            for(int i=0;i<4;++i)v[i]=-float(l*100+p*4+i);
        }
        REQUIRE(cache.get_statistics().evictions>0);
        Faults branch;
        float residual[4]={7};
        cache.schedule(0,8,0,true,residual,&branch);
        auto verify=[&](){
            for(int p=0;p<10;++p){
                auto k=cache.k_ptr_for_read(2,p);
                REQUIRE(k);
                for(int i=0;i<4;++i)REQUIRE(k[i]==200+4*p+i);
                auto v=cache.v_ptr_for_read(2,p);
                REQUIRE(v);
                for(int i=0;i<4;++i)REQUIRE(v[i]==-(200+4*p+i));
            }
        };
        verify();
        auto m=cache.lookahead_metrics();
        REQUIRE(branch.calls==1 && m.required==2 && m.matched==1 && m.duplicate==1 && m.rejected==2);
        branch.throwing=true;
        cache.schedule(0,9,0,true,residual,&branch);
        verify();
        REQUIRE(branch.calls==2 && cache.lookahead_metrics().rejected==3);
        REQUIRE(cache.archive(dir/"snapshot",10));
        REQUIRE(!cache.archive(dir/"snapshot",10));
        REQUIRE(fs::exists(dir/"snapshot"/"history.complete"));
        SSDStorageBackend store;
        REQUIRE(store.initialize(dir/"snapshot"));
        int found=0;
        for(int i=1;i<=12;++i){
            auto meta=store.get_block_metadata(i);
            REQUIRE(meta);
            float payload[32]{};
            size_t size=0;
            REQUIRE(store.read_block(i,payload,sizeof(payload),&size));
            int width=meta->token_count*4;
            REQUIRE(size==2*width*sizeof(float));
            for(int j=0;j<width;++j){
                REQUIRE(payload[j]==meta->layer_id*100+meta->token_start*4+j);
                REQUIRE(payload[j+width]==-payload[j]);
            }
            found+=meta->token_count;
        }
        REQUIRE(found==40);
    }catch(const std::exception& e){std::cerr<<e.what()<<" "<<dir<<"\n";return 1;}
    fs::remove_all(dir);
}
