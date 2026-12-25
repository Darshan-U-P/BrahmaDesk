#define main bhrama_original_main
#include "BhramaEngine.cpp"
#undef main
#include <iterator>
int main(int argc,char **argv) {
    using namespace bhrama::native;
    if(argc!=6) {std::cerr<<"model prompt-file vram-MiB tokens kv-directory\n";return 2;}
    try {
        std::ifstream f(argv[2],std::ios::binary);
        S prompt((std::istreambuf_iterator<char>(f)),{});
        int vram=std::stoi(argv[3]),limit=std::stoi(argv[4]);
        bhrama::PersistentThreadPool pool(6);
        StreamOptions opt;
        opt.mode=WeightMode::Full;opt.vram=size_t(vram)<<20;opt.ram=512ull<<20;
        opt.staging=8ull<<20;opt.measure=true;
        Decoder model(argv[1],pool,&opt);
        auto &tok=model.tokenizer;
        std::vector<int> input;
        auto bos=model.file.meta("tokenizer.ggml.add_bos_token");
        if(bos?bos->b:!tok.is_gpt2_bpe) input.push_back(tok.bos_id);
        auto t=tok.encode(prompt,false);
        input.insert(input.end(),t.begin(),t.end());
        if(input.empty() || input.size()+limit>256) return 3;
        bhrama::flash_kv::BhramaFlashKVConfig cfg;
        cfg.enabled=true;cfg.cache_directory=argv[5];cfg.ram_budget_bytes=512ull<<20;
        cfg.vram_budget_bytes=vram?256ull<<20:0;cfg.enable_prefetch=true; cfg.prefetch_vram=vram?8ull<<20:0;
        model.use_flash(cfg,256);
        MultiToken prediction(model,1,input);
        using Clock=std::chrono::steady_clock;
        auto begin=Clock::now(),first=begin,last=begin;
        V logits;
        if(model.arch=="qwen3moe") logits=model.prefill_moe(input);
        else for(size_t i=0;i<input.size();++i)
            logits=model.forward(model.row("token_embd.weight",input[i]),int(i),i+1==input.size());
        auto prefilled=Clock::now();
        std::vector<int> output;
        std::vector<double> intervals;
        for(int i=0;i<limit;++i) {
            for(float x:logits) if(!std::isfinite(x)) throw std::runtime_error("nonfinite logits");
            int id=int(std::max_element(logits.begin(),logits.end())-logits.begin());
            if(id==tok.eos_id || tok.vocab[id]=="<end_of_utterance>" || tok.vocab[id]=="<|eot_id|>" || tok.vocab[id]=="<|im_end|>") break;
            auto now=Clock::now();
            if(output.empty()) first=now; else intervals.push_back(std::chrono::duration<double,std::milli>(now-last).count());
            last=now;output.push_back(id);
            auto embedding=prediction.verified_embedding(id,limit-i-1);
            if(i+1<limit) logits=model.forward(std::move(embedding),int(input.size())+i,true);
        }
        std::cout<<"BENCH_JSON {\"input\":"<<input.size()<<",\"generated\":"<<output.size()
            <<",\"prefill_s\":"<<std::chrono::duration<double>(prefilled-begin).count()
             <<",\"ttft_s\":"<<std::chrono::duration<double>(first-begin).count()
            <<",\"decode_s\":"<<std::chrono::duration<double>(last-first).count()<<",\"ids\":[";
        for(size_t i=0;i<output.size();++i)std::cout<<(i?",":"")<<output[i];
        std::cout<<"],\"interval_ms\":[";
        for(size_t i=0;i<intervals.size();++i)std::cout<<(i?",":"")<<intervals[i];
        std::cout<<"],\"text_hex\":\"";
        const char *hex="0123456789abcdef";
        for(int id:output) for(unsigned char c:tok.decode(id)) std::cout<<hex[c>>4]<<hex[c&15];
        std::cout<<"\"}\n";
        model.hybrid->report();
        auto st=model.flash->get_statistics();
        std::cerr<<"kv_memory ram="<<st.ram_used_bytes<<" vram="<<st.vram_used_bytes<<" ssd="<<st.ssd_used_bytes<<"\n";
    } catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}


