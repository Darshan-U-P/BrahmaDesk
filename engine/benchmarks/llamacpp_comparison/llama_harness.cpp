#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
int main(int argc,char **argv) {
    if(argc!=5) {std::cerr<<"usage: harness model prompt-file cpu-expert-layers tokens\n";return 2;}
    std::ifstream f(argv[2],std::ios::binary);
    std::string prompt((std::istreambuf_iterator<char>(f)),{});
    int cpu_layers=std::stoi(argv[3]), limit=std::stoi(argv[4]);
    llama_log_set([](ggml_log_level level,const char *msg,void *) {
        if(level != GGML_LOG_LEVEL_DEBUG && std::string(msg).find("llama_graph_n_input_tensors:")==std::string::npos)
            std::cerr<<msg;
    },nullptr);
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=cpu_layers<0?0:99;
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    if(cpu_layers>=0) {
        patterns.reserve(cpu_layers);
        for(int i=0;i<cpu_layers;++i)
            patterns.push_back("blk\\."+std::to_string(i)+"\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        for(auto &p:patterns) overrides.push_back({p.c_str(),ggml_backend_cpu_buffer_type()});
        overrides.push_back({nullptr,nullptr});
        mp.tensor_buft_overrides=overrides.data();
    }
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 3;
    auto vocab=llama_model_get_vocab(model);
    int n=-llama_tokenize(vocab,prompt.data(),int(prompt.size()),nullptr,0,true,true);
    if(n<=0) return 4;
    std::vector<llama_token> ids(n);
    if(llama_tokenize(vocab,prompt.data(),int(prompt.size()),ids.data(),n,true,true)!=n) return 4;
    auto cp=llama_context_default_params();
    cp.n_ctx=256;cp.n_batch=256;cp.n_ubatch=256;cp.n_threads=6;cp.n_threads_batch=6;cp.no_perf=false;
    if(cpu_layers<0) { cp.offload_kqv=false; cp.op_offload=false; }
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx) return 5;
    std::vector<double> intervals;
    std::vector<int> output;
    auto begin=Clock::now();
    if(llama_decode(ctx,llama_batch_get_one(ids.data(),n))) return 6;
    llama_synchronize(ctx);
    auto prefilled=Clock::now(),first=prefilled,last=first;
    for(int i=0;i<limit;++i) {
        auto logits=llama_get_logits_ith(ctx,-1);
        if(!logits) return 7;
        for(int j=0;j<llama_vocab_n_tokens(vocab);++j) if(!std::isfinite(logits[j])) return 8;
        int id=int(std::max_element(logits,logits+llama_vocab_n_tokens(vocab))-logits);
        if(llama_vocab_is_eog(vocab,id)) break;
        output.push_back(id);
        auto now=Clock::now();
        if(output.size()>1) intervals.push_back(std::chrono::duration<double,std::milli>(now-last).count());
        if(output.size()==1) first=now;
        last=now;
        if(i+1<limit) {
            llama_token t=id;
            if(llama_decode(ctx,llama_batch_get_one(&t,1))) return 6;
            llama_synchronize(ctx);
        }
    }
    std::cout<<"BENCH_JSON {\"input\":"<<n<<",\"generated\":"<<output.size()
             <<",\"prefill_s\":"<<std::chrono::duration<double>(prefilled-begin).count()
             <<",\"ttft_s\":"<<std::chrono::duration<double>(first-begin).count()
             <<",\"decode_s\":"<<std::chrono::duration<double>(last-first).count()<<",\"ids\":[";
    for(size_t i=0;i<output.size();++i) std::cout<<(i?",":"")<<output[i];
    std::cout<<"],\"interval_ms\":[";
    for(size_t i=0;i<intervals.size();++i) std::cout<<(i?",":"")<<intervals[i];
    std::cout<<"],\"text_hex\":\"";
    const char *hex="0123456789abcdef";
    for(int id:output) {
        char buf[1024]; int len=llama_token_to_piece(vocab,id,buf,sizeof(buf),0,false);
        for(int j=0;j<len;++j) { unsigned char c=buf[j]; std::cout<<hex[c>>4]<<hex[c&15]; }
    }
    std::cout<<"\"}\n";
    llama_free(ctx);llama_model_free(model);llama_backend_free();
}
