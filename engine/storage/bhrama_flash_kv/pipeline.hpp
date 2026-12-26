#pragma once
#include "async_io.hpp"
#include "../../core/kv/predictive/kv_prefetch_scheduler.hpp"
#include "../../core/kv_cache/kv_cache_storage.hpp"
#include <cuda_runtime_api.h>
#include <array>
#include <atomic>

namespace bhrama::flash_kv {
// Non-authoritative, immutable copies. All calls serialized by FlashKV's owner lock.
// I/O workers only access their own payload. CUDA only reads the pinned slab.
class Pipeline {
    struct Record {
        uint64_t id=0, request=0;
        int layer=0,pos=0,start=0,slot=-1,event=-1;
        double predicted=0,queued=0,worker=0,read=0,read_end=0,ram=0,upload=0,uploaded=0,demand=0,consumed=0;
        bool late=false,failed=false,accepted=false,used=false,resident=false;
    };
    struct Group {
        int layer=-1,pos=-1;
        std::vector<Record> rows;
    };
    struct Event {cudaEvent_t begin=nullptr,end=nullptr;};
    std::array<Group,3> groups;
    std::vector<Event> events;
    std::unique_ptr<std::atomic<int>[]> slot_state;
    int cuda_device=0;
    std::atomic<uint64_t> async_uploads{},async_copies{},async_failures{};
    AsyncIOScheduler& io;
    const BhramaFlashKVConfig& cfg;
    size_t bytes,capacity=0,reading=0;
    char *host=nullptr,*device=nullptr;
    cudaStream_t stream=nullptr;
    cudaEvent_t epoch=nullptr;
    double origin=0,last=0,layer_ms=0,ssd_ms=0,dma_ms=0;
    std::atomic<uint64_t> uploads{},copies{},failed{};
    uint64_t used=0,late=0,cancelled=0,resident=0;
    double lead=0,upload_lead=0,ram_time=0,io_time=0,queue_time=0,worker_gap=0,wait=0;
    uint64_t reads=0;
    std::vector<double> read_samples,queue_samples;
    size_t limit=0,max_limit=0;
    uint64_t deferred=0;
    uint64_t controller_updates=0,controller_down=0,controller_up=0;
    uint64_t controller_resource_down=0,controller_read_down=0,controller_queue_down=0;
    uint64_t controller_high_windows=0,controller_low_windows=0;
    std::vector<Record> trace;
    void drain(Group&);
    bool collect(Record&,bool);
    void send(Record*,size_t);
    void upload_slot(int);
    void stamp(Record&);
    void retire(Record&);
    Record* find(uint64_t);
public:
    Pipeline(AsyncIOScheduler&,const BhramaFlashKVConfig&,size_t);
    ~Pipeline();
    bool init();
    void begin(int layer,int pos);
    double priority(const KVBlockMetadata&,double occupancy) const;
    kv::Admission offer(const KVBlockMetadata&,int pos,double occupancy);
    void pump();
    void invalidate(uint64_t);
    std::vector<void*> dependencies;
    const float* demand(uint64_t,int layer,int pos,kv::PrefetchScheduler&);
    void complete(int layer,int pos,bool ok,kv::PrefetchScheduler&);
    void report(std::ostream&,int generated,uint64_t primary) const;
    size_t allocation() const {return 3*capacity*bytes;}
    uint64_t uploaded_bytes() const {return uploads.load()*bytes;}
};
}
