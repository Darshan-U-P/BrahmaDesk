#define main engine_entry
#define BHRAMA_CPU_DIAGNOSTICS
#include "BhramaEngine.cpp"
#undef main
using namespace bhrama;
int main(int argc,char** argv) {
    if(argc<2)return 2;
    GGUFFile f;std::string err;
    if(!f.load(argv[1],err)){std::cerr<<err;return 3;}
    using weights::clock_ms;
    for(auto name:{"blk.0.attn_q.weight","blk.0.attn_k.weight","blk.0.attn_v.weight","blk.0.attn_output.weight","blk.0.ffn_gate_exps.weight","blk.0.ffn_down_exps.weight","output.weight"}) {
        auto t=f.tensor(name);if(!t) continue;
        int rows=int(std::min<int64_t>(1024,t->ne1())), cols=int(t->ne0());
        for(int batch:{1,8}) {
            std::vector<float> x(batch*cols),y(rows*batch),ref(y.size());
            for(int i=0;i<x.size();++i)x[i]=std::sin(float(i)*.034f);
            auto report=[&](int nt,int rep,double ms,double sync,double launch) {
                double diff=0;
                for(size_t j=0;j<y.size();++j){
                    if(!std::isfinite(y[j])) throw std::runtime_error("nonfinite result");
                    diff=std::max(diff,std::abs(double(y[j])-ref[j]));
                }
                std::cout<<name<<","<<int(t->type)<<","<<rows<<","<<cols<<","<<batch<<","<<nt<<","<<rep<<","<<ms<<","<<sync<<","<<launch<<","<<diff<<"\n";
                if(diff>.005)throw std::runtime_error("projection mismatch");
            };
            for(int nt:{1,2,4,6,8}) {
                PersistentThreadPool pool(nt);
                for(int rep=-2;rep<10;rep++) {
                    auto wait=pool.diagnostic_sync_wait_ns();auto start=clock_ms();
                    pool.parallel_for(rows,[&](int64_t a,int64_t b){
                        std::vector<float> tmp(batch>1?cols:0);
                        for(;a<b;++a){
                            auto ptr=t->row_ptr(a);
                            if(batch==1)y[a]=native::dot(ptr,t->type,x.data(),cols);
                            else {
                                dequantize_row(ptr,t->type,tmp.data(),cols);
                                native::batch_dot(tmp.data(),x.data(),cols,batch,y.data()+a,rows);
                            }
                        }
                    });
                    double ms=clock_ms()-start;
                    if(nt==1 && rep==-2)ref=y;
                    report(nt,rep,ms,(pool.diagnostic_sync_wait_ns()-wait)/1e6,0);
                }
            }
#ifdef BHRAMA_USE_CUDA
            if(!bhrama_cuda::supports_ggml_type(int(t->type)))continue;
            using namespace bhrama_cuda;
            void *w=alloc_and_upload(t->data,rows*t->row_bytes());
            auto a=(float*)alloc_and_upload(x.data(),x.size()*4);
            auto b=(float*)alloc_weight_tile(y.size()*4);
            if(!w||!a||!b)return 4;
            weights::WeightEvent begin,end;
            for(int rep=-2;rep<10;rep++) {
                begin.mark();auto start=clock_ms();
                if(!matmul_vec_device(w,int(t->type),rows,cols,t->row_bytes(),a,b,batch))return 5;
                auto launch=clock_ms()-start;end.mark();auto sync=clock_ms();
                weights::require_cuda(cudaEventSynchronize(end.handle));sync=clock_ms()-sync;
                if(!download(y.data(),b,y.size()))return 6;
                report(0,rep,end.since(begin),sync,launch);
            }
            free_device(w);free_device(a);free_device(b);
#endif
        }
    }
}
