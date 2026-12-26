#include "pipeline.hpp"
#include <cstring>
#include <iomanip>

namespace bhrama::flash_kv {
using Mode=kv::PredictionConfig::Mode;
Pipeline::Pipeline(AsyncIOScheduler& q,const BhramaFlashKVConfig& c,size_t b):io(q),cfg(c),bytes(b){}
bool Pipeline::init(){
    size_t free=0,total=0;
    if(!bytes || cudaMemGetInfo(&free,&total)!=cudaSuccess || free<=cfg.lookahead.reserve ||
       free-cfg.lookahead.reserve<=cfg.vram_budget_bytes)return false;
    auto available=free-cfg.lookahead.reserve-cfg.vram_budget_bytes;
    capacity=std::min({size_t(cfg.prefetch_vram),cfg.lookahead.pinned,available})/bytes/3;
    capacity=std::min(capacity,cfg.lookahead.top_k);
    max_limit=std::max<size_t>(1,cfg.prefetch_inflight);
    limit=cfg.lookahead.mode==Mode::Adaptive?std::min<size_t>(8,max_limit):max_limit;
    if(!capacity)return false;
    if(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess ||
       cudaMallocHost(reinterpret_cast<void**>(&host),allocation())!=cudaSuccess || cudaMalloc(reinterpret_cast<void**>(&device),allocation())!=cudaSuccess ||
       cudaEventCreate(&epoch)!=cudaSuccess)return false;
    events.resize(capacity*3);
    slot_state=std::make_unique<std::atomic<int>[]>(events.size());
    for(size_t i=0;i<events.size();++i)slot_state[i].store(0);
    if(cudaGetDevice(&cuda_device)!=cudaSuccess)return false;
    for(auto& e:events)
        if(cudaEventCreate(&e.begin)!=cudaSuccess || cudaEventCreate(&e.end)!=cudaSuccess)return false;
    if(cudaEventRecord(epoch,stream)!=cudaSuccess || cudaEventSynchronize(epoch)!=cudaSuccess)return false;
    origin=now_ms();
    return true;
}
Pipeline::~Pipeline(){
    for(auto& g:groups)drain(g);
    for(auto e:events){
        if(e.begin)cudaEventDestroy(e.begin);
        if(e.end)cudaEventDestroy(e.end);
    }
    if(epoch)cudaEventDestroy(epoch);
    if(stream)cudaStreamDestroy(stream);
    if(host)cudaFreeHost(host);
    if(device)cudaFree(device);
}
void Pipeline::stamp(Record& r){
    if(r.event<0 || r.uploaded)return;
    auto e=events[r.event];
    float a=0,b=0;
    if(cudaEventElapsedTime(&a,epoch,e.begin)==cudaSuccess &&
       cudaEventElapsedTime(&b,epoch,e.end)==cudaSuccess){
        r.upload=origin+a;
        r.uploaded=origin+b;
        smooth(dma_ms,b-a);
    }
}
void Pipeline::retire(Record& r){
    if(r.request){
        io.cancel(r.request);
        io.wait(r.request,true);
        --reading;
        r.request=0;
    }
    if(r.event>=0 && !r.uploaded && slot_state[r.event].load(std::memory_order_acquire)==1){
        cudaEventSynchronize(events[r.event].end);
        stamp(r);
    }
    if(r.accepted && !r.consumed)++cancelled;
    if(r.id && cfg.lookahead.trace && trace.size()<65536)trace.push_back(r);
}
void Pipeline::drain(Group& g){
    for(auto& r:g.rows)retire(r);
    g.rows.clear();
    g.layer=-1;
}
Pipeline::Record* Pipeline::find(uint64_t id){
    for(auto& g:groups)for(auto& r:g.rows)if(r.id==id)return &r;
    return nullptr;
}
void Pipeline::invalidate(uint64_t id){
    if(auto r=find(id)){
        retire(*r);
        int slot=r->slot;
        *r={};
        r->slot=slot;
    }
}
void Pipeline::begin(int layer,int pos){
    if(layer==2)for(auto& g:groups)drain(g);
    double t=now_ms();
    if(last && layer)smooth(layer_ms,t-last);
    last=t;
    auto& g=groups[layer%3];
    if(g.layer!=layer || g.pos!=pos){
        drain(g);
        g.layer=layer;
        g.pos=pos;
    }
    pump();
}
double Pipeline::priority(const KVBlockMetadata& m,double occupancy) const {
    // Exact history has confidence 1. Missing, mutable or busy candidates have none.
    if(m.ref_count || (m.state!=BlockState::ALLOCATED && m.tier!=MemoryTier::SSD))return 0;
    if(m.tier==MemoryTier::VRAM)return 2;
    const double horizon=layer_ms ? layer_ms*2 : 1;
    const double cost=(dma_ms?dma_ms:.02)+(m.tier==MemoryTier::SSD?(ssd_ms?ssd_ms:.2):0);
    const double pressure=1+occupancy*(m.tier==MemoryTier::RAM?1.:.25);
    const double confidence=double(used+8)/double(used+failed+cancelled+8);
    const double queue=m.tier==MemoryTier::SSD ? 1.+double(reading)/std::max<size_t>(1,limit) : 1.;
    if(confidence<.5 && cost*queue>horizon)return 0;
    return confidence*pressure*std::min(horizon,cost)/(1+cost*queue/horizon)/
        (1+0.01*(m.token_start/cfg.block_size_tokens));
}
kv::Admission Pipeline::offer(const KVBlockMetadata& m,int pos,double occupancy){
    using kv::Admission;
    auto& g=groups[m.layer_id%3];
    if(find(m.block_id))return Admission::Rejected;
    Record r;
    r.id=m.block_id;r.pos=pos;r.layer=m.layer_id;r.start=m.token_start;r.predicted=now_ms();
    if(m.tier==MemoryTier::VRAM){
        r.resident=true;
        ++resident;
        g.rows.push_back(r);
        return Admission::Resident;
    }
    auto count=std::count_if(g.rows.begin(),g.rows.end(),[](auto& x){return x.slot>=0;});
    if(size_t(count)>=capacity || m.block_bytes!=bytes || m.ref_count)return Admission::Rejected;
    if((cfg.lookahead.mode==Mode::Full || cfg.lookahead.mode==Mode::Adaptive) && priority(m,occupancy)<=0)return Admission::Rejected;
    r.slot=int(m.layer_id%3*capacity+count);
    if(m.tier==MemoryTier::SSD){
        if(reading>=limit || reading>=cfg.prefetch_ram/bytes){
            if(cfg.lookahead.mode==Mode::Adaptive)++deferred;
            return Admission::Rejected;
        }
        int slot=r.slot;
        bool notify=cfg.lookahead.mode==Mode::Async || cfg.lookahead.mode==Mode::Full ||
                    cfg.lookahead.mode==Mode::Adaptive;
        if(notify){r.event=slot;slot_state[slot].store(0,std::memory_order_release);}
        r.request=io.submit_read_into(m.block_id,host+bytes*slot,bytes,IOPriority::HIGH,
            notify ? std::function<void(bool,size_t,double,double)>(
                [this,slot](bool ok,size_t n,double,double){
                    if(ok && n==bytes)upload_slot(slot);
                    else{slot_state[slot].store(2,std::memory_order_release);++async_failures;}
                }) : std::function<void(bool,size_t,double,double)>{});
        if(!r.request){r.event=-1;return Admission::Rejected;}
        r.queued=now_ms();
        ++reading;
    }else if(m.tier==MemoryTier::RAM && m.host_ptr){
        std::memcpy(host+bytes*r.slot,m.host_ptr,bytes);
        r.ram=now_ms();
    }else return Admission::Rejected;
    r.accepted=true;
    g.rows.push_back(r);
    return Admission::Submitted;
}
bool Pipeline::collect(Record& r,bool wait_for_read){
    if(!r.request)return r.ram!=0;
    if(!wait_for_read){
        auto s=io.get_request_status(r.request);
        if(s==IORequestStatus::QUEUED || s==IORequestStatus::RUNNING)return false;
    }
    auto result=io.wait(r.request,true);
    r.request=0;
    --reading;
    r.queued=result.queued_at;
    r.worker=result.worker_start;
    r.read=result.read_start;
    r.read_end=result.read_end;
    if(result.status!=IORequestStatus::COMPLETED || result.bytes_transferred!=bytes ||
       (r.event>=0 && slot_state[r.event].load(std::memory_order_acquire)==2)){
        r.failed=true;
        ++failed;
        return false;
    }
    // The file worker read and checksummed directly into this pinned ring slot.
    r.ram=r.read_end;
    ++reads;
    io_time+=r.read_end-r.read;
    queue_time+=std::max(0.,r.worker-r.queued);
    worker_gap+=std::max(0.,r.read-r.worker);
    read_samples.push_back(r.read_end-r.read);
    queue_samples.push_back(std::max(0.,r.worker-r.queued));
    smooth(ssd_ms,r.read_end-r.read);
    if(cfg.lookahead.mode==Mode::Adaptive && reads%8==0){
        ++controller_updates;
        auto percentile=[](std::vector<double> v){
            if(v.empty())return 0.;
            // Use a recent rolling window so a past latency spike does not
            // keep forcing the controller downward after conditions recover.
            if(v.size()>8)v.erase(v.begin(),v.end()-8);
            std::sort(v.begin(),v.end());
            return v[std::min(v.size()-1,(v.size()*95+99)/100-1)];
        };
        double p95=percentile(read_samples);
        double baseline=std::max(0.05,ssd_ms);
        double queue_p95=percentile(queue_samples);
        // Queue delay is acceptable while it fits inside the available lookahead.
        // Compare it to measured lead time with hysteresis, instead of treating
        // every queue wait longer than one SSD read as overload.
        double lead_ms=used ? lead/used : 0.0;
        double queue_high=std::max(16.0,std::min(40.0,lead_ms*0.12));
        double queue_low=std::max(8.0,queue_high*0.70);
            size_t uploads_pending=0, occupied=0;
        for(const auto& group:groups)for(const auto& x:group.rows){
            bool read_active=false;
            if(x.request){
                auto state=io.get_request_status(x.request);
                read_active=state && (*state==IORequestStatus::QUEUED || *state==IORequestStatus::RUNNING);
            }
            bool upload_active=x.event>=0 && slot_state[x.event].load(std::memory_order_acquire)==1 &&
                !x.uploaded && cudaEventQuery(events[x.event].end)==cudaErrorNotReady;
            if(read_active || upload_active)++occupied;
            if(upload_active)++uploads_pending;
        }
        const bool pressure=double(reading*bytes)>=double(cfg.prefetch_ram)*.8 ||
            double(occupied)>=double(3*capacity)*.75 || uploads_pending>=std::max<size_t>(1,capacity/2);
        const bool late_pressure=used && double(late)/used>.02;
        const bool read_pressure=p95>baseline*2.5;
        const bool queue_pressure=queue_p95>queue_high;
        if(pressure){
            controller_high_windows=controller_low_windows=0;
            size_t next=std::max<size_t>(1,limit>4?limit-4:1);
            if(next<limit){
                limit=next;++controller_down;
                ++controller_resource_down;
            }
        }else if(read_pressure || queue_pressure){
            controller_low_windows=0;
            if(++controller_high_windows>=2){
                size_t next=std::max<size_t>(1,limit>4?limit-4:1);
                if(next<limit){
                    limit=next;++controller_down;
                    controller_read_down+=read_pressure;
                    controller_queue_down+=queue_pressure;
                }
                controller_high_windows=0;
            }
        }else{
            controller_high_windows=0;
            if((deferred || late_pressure || limit<max_limit) &&
               p95<=baseline*2.5 && queue_p95<=queue_low){
                if(++controller_low_windows>=2){
                    size_t next=std::min(max_limit,limit+4);
                    if(next>limit){limit=next;++controller_up;}
                    controller_low_windows=0;
                }
            }else controller_low_windows=0;
        }
        deferred=0;
    }
    return true;
}
void Pipeline::send(Record* r,size_t n){
    auto offset=bytes*r->slot;
    bool ok=true;
    for(size_t i=0;i<n;++i)ok=ok && cudaEventRecord(events[r[i].slot].begin,stream)==cudaSuccess;
    ok=ok && cudaMemcpyAsync(device+offset,host+offset,n*bytes,cudaMemcpyHostToDevice,stream)==cudaSuccess;
    for(size_t i=0;i<n;++i)ok=ok && cudaEventRecord(events[r[i].slot].end,stream)==cudaSuccess;
    if(!ok){
        cudaStreamSynchronize(stream); // exceptional path only, buffers must not be reused early
        for(size_t i=0;i<n;++i)r[i].failed=true;
        cudaStreamSynchronize(stream);
        failed+=n;
        for(size_t i=0;i<n;++i){r[i].failed=true;slot_state[r[i].slot].store(2,std::memory_order_release);}
        return;
    }
    for(size_t i=0;i<n;++i){r[i].event=r[i].slot;slot_state[r[i].slot].store(1,std::memory_order_release);}
    uploads+=n;
    ++copies;
}
void Pipeline::upload_slot(int slot){
    int previous=0;
    if(cudaGetDevice(&previous)!=cudaSuccess || cudaSetDevice(cuda_device)!=cudaSuccess){
        slot_state[slot].store(2,std::memory_order_release);++async_failures;return;
    }
    auto e=events[slot];
    auto offset=bytes*slot;
    bool ok=cudaEventRecord(e.begin,stream)==cudaSuccess &&
        cudaMemcpyAsync(device+offset,host+offset,bytes,cudaMemcpyHostToDevice,stream)==cudaSuccess &&
        cudaEventRecord(e.end,stream)==cudaSuccess;
    if(!ok){
        cudaStreamSynchronize(stream);
        slot_state[slot].store(2,std::memory_order_release);++async_failures;
    }else{
        slot_state[slot].store(1,std::memory_order_release);++async_uploads;++uploads;++async_copies;++copies;
    }
    if(previous!=cuda_device)cudaSetDevice(previous);
}
void Pipeline::pump(){
    for(auto& g:groups){
        for(auto& r:g.rows)if(r.request)collect(r,false);
        for(size_t i=0;i<g.rows.size();){
            auto& r=g.rows[i++];
            if(!r.ram || r.failed || r.event>=0)continue;
            size_t n=1;
            while(cfg.lookahead.mode!=Mode::Async && i<g.rows.size()){
                auto& next=g.rows[i];
                if(!next.ram || next.failed || next.event>=0 || next.slot!=r.slot+int(n) ||
                   next.start!=r.start+int(n)*cfg.block_size_tokens)break;
                ++i;++n;
            }
            send(&r,n);
        }
    }
}
const float* Pipeline::demand(uint64_t id,int layer,int pos,kv::PrefetchScheduler& scheduler){
    auto r=find(id);
    if(!r || r->layer!=layer || r->pos!=pos)return nullptr;
    r->demand=now_ms();
    if(!r->accepted)return nullptr;
    if(r->event>=0 && slot_state[r->event].load(std::memory_order_acquire)==2){
        if(r->request)collect(*r,true);
        r->failed=true;r->event=-1;return nullptr;
    }
    if(r->event<0 && !r->failed && collect(*r,true))send(r,1);
    else if(r->request && r->event>=0 &&
        io.get_request_status(r->request)==IORequestStatus::COMPLETED)collect(*r,false);
    if(r->failed || r->event<0)return nullptr;
    auto done=events[r->event].end;
    auto status=cudaEventQuery(done);
    if(status!=cudaSuccess && status!=cudaErrorNotReady){++failed;return nullptr;}
    if(status==cudaErrorNotReady || r->read_end>r->demand || r->ram>r->demand){
        r->late=true;
        scheduler.waited(id,now_ms()-r->demand);
    }
    if(std::find(dependencies.begin(),dependencies.end(),done)==dependencies.end())
        dependencies.push_back(done);
    r->used=true;
    return reinterpret_cast<const float*>(device+bytes*r->slot);
}
void Pipeline::complete(int layer,int pos,bool ok,kv::PrefetchScheduler& scheduler){
    auto& g=groups[layer%3];
    if(g.layer!=layer || g.pos!=pos)return;
    const double t=now_ms();
    for(auto& r:g.rows)if(ok && r.demand){
        r.consumed=t;
        if(r.used){
            stamp(r);
            ++used;
            late+=r.late;
            lead+=r.demand-r.predicted;
            if(r.uploaded){
                ram_time+=r.uploaded-r.ram;
                upload_lead+=r.demand-r.uploaded;
                wait+=std::max(0.,r.uploaded-r.demand);
            }
            scheduler.consume(r.id,true);
        }
    }
    drain(g);
}
void Pipeline::report(std::ostream& out,int generated,uint64_t primary) const {
    auto avg=[](double x,uint64_t n){return n?x/n:0.;};
    out<<"pipeline uploads="<<uploads.load()<<" copies="<<copies.load()<<" used="<<used<<" late="<<late
       <<" reads="<<reads
       <<" unused="<<uploads.load()-used<<" failed="<<failed.load()<<" cancelled="<<cancelled
       <<" async_uploads="<<async_uploads.load()<<" async_copies="<<async_copies.load()
       <<" async_failures="<<async_failures.load()
       <<" resident="<<resident<<" pinned="<<allocation()<<" device="<<allocation()
       <<" queue_ms="<<avg(queue_time,reads)<<" read_ms="<<avg(io_time,reads)
       <<" queue_p95_ms="<<(queue_samples.empty()?0:([&]{auto x=queue_samples;std::sort(x.begin(),x.end());return x[std::min(x.size()-1,(x.size()*95+99)/100-1)];})())
       <<" read_p95_ms="<<(read_samples.empty()?0:([&]{auto x=read_samples;std::sort(x.begin(),x.end());return x[std::min(x.size()-1,(x.size()*95+99)/100-1)];})())
       <<" controller_limit="<<limit<<" controller_up="<<controller_up<<" controller_down="<<controller_down
       <<" controller_resource_down="<<controller_resource_down<<" controller_read_down="<<controller_read_down
       <<" controller_queue_down="<<controller_queue_down<<" controller_high_windows="<<controller_high_windows
       <<" controller_low_windows="<<controller_low_windows
       <<" worker_gap_ms="<<avg(worker_gap,reads)<<" ssd_ram_ms="<<avg(io_time,reads)<<" ram_vram_ms="<<avg(ram_time,used)
       <<" lead_ms="<<avg(lead,used)<<" upload_lead_ms="<<avg(upload_lead,used)
       <<" late_gap_ms="<<wait<<" kv_h2d="<<primary+uploaded_bytes()
       <<" bytes_token="<<avg(double(primary+uploaded_bytes()),generated)<<"\n";
    if(!cfg.lookahead.trace)return;
    auto precision=out.precision(15);
    for(const auto& r:trace)out<<"kv_event "<<r.id<<' '<<r.layer<<' '<<r.pos<<' '<<r.start
        <<' '<<r.predicted<<' '<<r.queued<<' '<<r.worker<<' '<<r.read<<' '<<r.read_end<<' '<<r.ram<<' '<<r.upload<<' '<<r.uploaded
        <<' '<<r.demand<<' '<<r.consumed<<' '<<r.used<<' '<<r.failed<<' '<<r.late<<'\n';
    out.precision(precision);
}
}
