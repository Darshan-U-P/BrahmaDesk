#include "storage/bhrama_flash_kv/flash_kv.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <random>

namespace fs=std::filesystem;
using namespace bhrama::flash_kv;
#define REQUIRE(x) do {if(!(x))throw std::runtime_error(#x);}while(0)
constexpr int layers=6, width=64, step=128;
constexpr size_t bytes=width*step*2*sizeof(float);
using Values=std::vector<float>;

static void fill(FlashKVCacheStorage& cache,int layer,int pos){
    auto k=cache.k_ptr_for_write(layer,pos);
    REQUIRE(k);
    for(int i=0;i<width*step;++i)k[i]=float((i+pos+layer)%23)/23;
    auto v=cache.v_ptr_for_write(layer,pos);
    REQUIRE(v);
    for(int i=0;i<width*step;++i)v[i]=layer+float((i+pos)%127)/127;
}
static BhramaFlashKVConfig config(const fs::path& path,const char* mode,int blocks){
    BhramaFlashKVConfig c;
    c.cache_directory=path;
    c.block_size_tokens=step;
    c.enabled=c.enable_prefetch=true;
    c.vram_budget_bytes=bytes*(blocks+1);
    c.ram_budget_bytes=bytes*(blocks+1)*2;
    REQUIRE(c.lookahead.parse(mode));
    return c;
}
static void failures(const fs::path& path){
    auto c=config(path,"pipeline",2);
    c.lookahead.trace=true;
    c.ram_budget_bytes=bytes*2;
    FlashKVCacheStorage cache(c);
    REQUIRE(cache.initialize(layers,3*step,width));
    // Make layer 2 first in the SSD spill order, after three initial GPU promotions.
    for(int l:{0,2,1,3,4,5})for(int p=0;p<3*step;p+=step)fill(cache,l,p);
    auto file=path/"blocks"/"block_000004.bfkv";
    REQUIRE(fs::exists(file));
    fs::rename(file,path/"saved");
    cache.schedule(0,2*step,layers,true);
    for(int i=0;i<1000 && !cache.prefetch_statistics().logical.failed;++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(cache.prefetch_statistics().logical.failed);
    fs::rename(path/"saved",file);
    Values query(width,.1f),output(width);
    REQUIRE(cache.run_cuda_attention(2,query.data(),1,1,width,2*step+1,output.data()));
    REQUIRE(cache.lookahead_metrics().fallback>=1);
    for(float v:output)REQUIRE(v>=2 && v<3);
    // Reset with outstanding reads and uploads. No stale replica may survive a new session.
    cache.schedule(1,2*step,layers,true);
    cache.reset();
    REQUIRE(cache.initialize(layers,3*step,width));
    for(int p=0;p<3*step;p+=step)fill(cache,2,p);
    cache.schedule(0,2*step,layers,true);
    auto v=cache.v_ptr_for_write(2,0);
    REQUIRE(v);
    std::fill_n(v,step*width,100.f);
    REQUIRE(cache.run_cuda_attention(2,query.data(),1,1,width,2*step+1,output.data()));
    for(float f:output)REQUIRE(f>25);
}
static void run(const fs::path& root,int blocks,bool bench,bool deep=false,int limit=32){
    const int pos=blocks*step;
    Values reference;
    static std::mt19937 rng(0x26B4u);
    std::vector<const char*> modes{"on","lookahead","async","batch","pipeline","adaptive"};
    if(deep)std::shuffle(modes.begin(),modes.end(),rng);
    for(auto mode:modes){
        if(deep && std::string(mode)!="on" && std::string(mode)!="lookahead" &&
           std::string(mode)!="pipeline" && std::string(mode)!="adaptive")continue;
        auto label=std::string(mode)+(deep ? "_"+std::to_string(limit) : "");
        auto c=config(root/std::to_string(pos)/label,mode,blocks);
        if(deep && (std::string(mode)=="pipeline" || std::string(mode)=="adaptive"))c.prefetch_inflight=limit;
        else if(std::string(mode)=="adaptive")c.prefetch_inflight=48;
        FlashKVCacheStorage cache(c);
        REQUIRE(cache.initialize(layers,pos+step,width));
        for(int l=0;l<layers;++l)for(int p=0;p<=pos;p+=step)fill(cache,l,p);
        Values q(width*4,.125f),out(layers*q.size());
        for(int rep=-1;rep<(bench?10:2);++rep){
            auto ss=cache.get_statistics();
            auto io=cache.prefetch_statistics().logical;
            double start=now_ms();
            for(int l=0;l<layers;++l){
                cache.schedule(l,pos,layers,true);
                REQUIRE(cache.run_cuda_attention(l,q.data(),4,1,width,pos+1,out.data()+l*q.size()));
            }
            double elapsed=now_ms()-start;
            if(reference.empty())reference=out;
            REQUIRE(out==reference);
            auto after=cache.get_statistics();
            auto reads=cache.prefetch_statistics().logical;
            REQUIRE(after.vram_used_bytes<=c.vram_budget_bytes && after.ram_used_bytes<=c.ram_budget_bytes);
            REQUIRE(!reads.failed);
            if(bench && rep>=0){
                std::cout<<label<<','<<pos+1<<','<<rep<<','<<elapsed<<','<<after.h2d-ss.h2d<<','
                    <<after.d2h-ss.d2h<<','<<reads.bytes-io.bytes<<','<<reads.ms-io.ms<<','
                    <<after.evictions-ss.evictions<<','<<after.staging_ms-ss.staging_ms<<'\n';
            }
        }
        if(c.lookahead.mode!=bhrama::kv::PredictionConfig::Mode::Legacy){
            auto m=cache.lookahead_metrics();
            REQUIRE(m.used && m.used<=m.submitted);
            std::ostringstream report;
            cache.pipeline_report(report);
            REQUIRE(report.str().find("disabled")==std::string::npos);
            std::cerr<<mode<<" context="<<pos+1<<" "<<report.str();
        }
    }
}
int main(int argc,char** argv){
    CUDATransferEngine probe;
    if(!probe.initialize())return 77;
    probe.shutdown();
    bool deep=argc>1 && std::string(argv[1])=="--deep";
    bool bench=deep || (argc>1 && std::string(argv[1])=="--bench");
    auto root=fs::current_path()/("kv25-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    REQUIRE(fs::create_directory(root));
    try{
        if(!bench)failures(root/"fault");
        if(bench)std::cout<<"mode,context,rep,ms,h2d,d2h,read_bytes,read_ms,evictions,staging_ms\n";
        bool sweep=argc>1 && std::string(argv[1])=="--concurrency-sweep";
        if(sweep){
            std::cout<<"mode,context,rep,ms,h2d,d2h,read_bytes,read_ms,evictions,staging_ms\n";
            std::vector<int> limits{8,16,24,32,48};
            std::mt19937 rng(0x26C0u);
            std::shuffle(limits.begin(),limits.end(),rng);
            for(int limit:limits)run(root,64,true,true,limit);
        }else if(deep)run(root,64,true,true,32);
        else {
            run(root,2,bench);
            if(bench){run(root,16,true);run(root,64,true);}
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<" "<<root<<"\n";return 1;}
    fs::remove_all(root);
}
