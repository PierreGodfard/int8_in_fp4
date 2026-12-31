// GPU activity collection for one warmed, isolated phase. No hardware counters.
// Build against the same CUDA 13 headers validated by 527.
#include <cupti.h>
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <string>
#include <unordered_map>
#include <mutex>
#include <algorithm>
namespace {
struct Span { uint64_t start, end, node; uint32_t stream, name; };
std::mutex mu;
std::atomic<size_t> errors{0}, missing{0};
std::unordered_map<std::string,uint32_t> names;
std::vector<Span> spans;
bool ok(CUptiResult code) {
    if (code==CUPTI_SUCCESS) return true;
    const char *why=nullptr;
    cuptiGetResultString(code,&why);
    fprintf(stderr,"CUPTI error %d %s\n",(int)code,why?why:"unknown");
    ++errors; return false;
}
void CUPTIAPI request(uint8_t **buf, size_t *size, size_t *max) {
    *max=0;
    *size=8u<<20;
    *buf=(uint8_t*)malloc(*size);
    if (!*buf) abort();
}
void add(uint64_t start,uint64_t end,uint64_t node,uint32_t stream,const char *name) {
    if(!start || end<start || !name || spans.size()>=6000000){ ++errors; return; }
    auto id=names.emplace(name,names.size()).first->second;
    spans.push_back({start,end,node,stream,id});
}
void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t *buf,size_t,size_t valid) {
    std::lock_guard<std::mutex> guard(mu);
    CUpti_Activity *a=nullptr;
    while(valid){
        auto r=cuptiActivityGetNextRecord(buf,valid,&a);
        if(r==CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if(!ok(r)) break;
        if(a->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL || a->kind==CUPTI_ACTIVITY_KIND_KERNEL){
            auto *k=reinterpret_cast<CUpti_ActivityKernel10*>(a);
            add(k->start,k->end,k->graphNodeId,k->streamId,k->name);
        }
#ifndef NO_MEM541
        if(a->kind==CUPTI_ACTIVITY_KIND_MEMCPY){
            auto *k=reinterpret_cast<CUpti_ActivityMemcpy6*>(a);
            add(k->start,k->end,0,k->streamId,"@copy");
        }
        if(a->kind==CUPTI_ACTIVITY_KIND_MEMSET){
            auto *k=reinterpret_cast<CUpti_ActivityMemset4*>(a);
            add(k->start,k->end,0,k->streamId,"@set");
        }
#endif
    }
    size_t count=0;
    if(ok(cuptiActivityGetNumDroppedRecords(ctx,stream,&count))) missing+=count;
    free(buf);
}
}
extern "C" int begin541() {
    spans.reserve(4000000);
    if(!ok(cuptiActivityRegisterCallbacks(request,complete))) return 1;
    if(!ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL))) return 2;
#ifndef NO_MEM541
    if(!ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY))) return 3;
    if(!ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET))) return 4;
#endif
    return 0;
}
extern "C" int end541(const char *symbols, const char *data) {
    ok(cuptiActivityFlushAll(0));
    ok(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
#ifndef NO_MEM541
    ok(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY));
    ok(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMSET));
#endif
    std::lock_guard<std::mutex> guard(mu);
    if(errors || missing || spans.empty()){
        fprintf(stderr,"CUPTI errors=%zu lost=%zu records=%zu\n",errors.load(),missing.load(),spans.size());
        return 1;
    }
    std::stable_sort(spans.begin(),spans.end(),[](auto &a,auto &b){return a.start<b.start;});
    FILE *f=fopen(symbols,"wx"); if(!f)return 2;
    fprintf(f,"%zu\t%llu\n",spans.size(),(unsigned long long)spans[0].start);
    for(const auto &[name,id]:names) fprintf(f,"%u\t%s\n",id,name.c_str());
    if(ferror(f) || fclose(f)) return 3;
    f=fopen(data,"wbx"); if(!f)return 4;
    uint64_t last=spans[0].start;
    for(const auto &s:spans){
        if(s.start-last>UINT32_MAX || s.end-s.start>UINT32_MAX) return 5;
        uint32_t v[]={(uint32_t)(s.start-last),(uint32_t)(s.end-s.start),s.stream,s.name,
                       (uint32_t)s.node,(uint32_t)(s.node>>32)};
        if(fwrite(v,sizeof(v),1,f)!=1) return 6;
        last=s.start;
    }
    if(ferror(f) || fclose(f)) return 7;
    fprintf(stderr,"CUPTI verified %zu records, %zu symbols, no dropped activities.\n",spans.size(),names.size());
    return 0;
}
