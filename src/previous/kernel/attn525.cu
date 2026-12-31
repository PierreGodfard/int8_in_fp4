// Work 525 uses the verified work 524 transpose CUDA source and vendor plans.
#include "attn524.cu"

namespace {
constexpr int EIGHT = 2;
constexpr int RETAIN_BYTES = 16384*sizeof(float);

__global__ void lut525(const int *table, unsigned *lut, Counter *audit) {
    const int tag=blockIdx.x*blockDim.x+threadIdx.x;
    if (tag>MASK_TAG) return;
    int m=tag==MASK_TAG ? 0 : table[tag];
    if (m<0 || m>2047) {
        atomicAdd(audit+256,1ULL);
        m=0;
    }
    // Low 11 bits keep the original mass, then the four radix-8 nibbles.
    lut[tag]=unsigned(m)|(mass_code(m,EIGHT)<<11);
}

__device__ float2 read_pair525(const float *score,int pair,int live) {
    if (2*pair+1<live) return reinterpret_cast<const float2 *>(score)[pair];
    return make_float2(score[2*pair],0.0f);
}

__device__ Byte pack_lane525(unsigned a,unsigned b,int shift) {
    return Byte(((a>>shift)&15)|(((b>>shift)&15)<<4));
}

template<bool RETAIN>
__global__ void mass525(const int8_t *q,const int16_t *k0,const int *pos,const float *scores,
                        const unsigned *gain,const unsigned *lut,Byte *packed,int2 *bos,
                        int16_t *debug,Counter *audit,int head,int offset,int first,int rows,
                        int n,int np,int kp) {
    extern __shared__ float2 stored[];
    const int r=blockIdx.x, lane=threadIdx.x;
    const bool valid=r<rows;
    int live=0,s0=0,peak=0;
    unsigned g=0;
    const float *score=scores+size_t(valid?r:0)*np;
    if (valid) {
        const int token=offset+r/4, qh=head*4+r%4, position=pos[token];
        if (lane==0 && (position<1 || position>n || position!=(long long)pos[0]+token
                        || (first>0 && pos[0]!=first)))
            atomicAdd(audit+256,1ULL);
        live=min(n,max(position,0));
        g=gain[qh];
        const int8_t *qr=q+(size_t(token)*32+qh)*D;
        const int term=lane<D ? int(qr[lane])*int(k0[head*D+lane]) : 0;
        s0=(reduce<false>(term)+8)>>4;
        peak=s0;
        for (int pair=lane;2*pair<live;pair+=THREADS) {
            const float2 s=read_pair525(score,pair,live);
            if constexpr (RETAIN) stored[pair]=s;
            peak=max(peak,__float2int_rn(s.x));
            if (2*pair+1<live) peak=max(peak,__float2int_rn(s.y));
        }
        peak=reduce<true>(peak);
    }

    // Physical A is [rounded(2*rows), 2*kp] E2M1 elements. Every
    // thread owns the two nibbles of each byte for each plane/row.
    Byte *high=packed+size_t(r+rows)*kp;
    if (!valid) {
        for (int pair=lane;pair<kp/2;pair+=THREADS) {
            high[pair]=0;
            high[pair+kp/2]=0;
        }
        return;
    }
    Byte *low=packed+size_t(r)*kp;
    int subtotal=0;
    for (int pair=lane;pair<kp/2;pair+=THREADS) {
        const int j=2*pair;
        unsigned a=0,b=0;
        if (j<live) {
            const float2 s=RETAIN ? stored[pair] : read_pair525(score,pair,live);
            a=lut[ms_index(peak,__float2int_rn(s.x),g)];
            if (j+1<live) b=lut[ms_index(peak,__float2int_rn(s.y),g)];
        }
        const int m=a&2047, next=b&2047;
        subtotal+=m+next;
        if (debug) {
            if (j<n) debug[size_t(r)*n+j]=m;
            if (j+1<n) debug[size_t(r)*n+j+1]=next;
        }
        low[pair]=pack_lane525(a,b,11);
        low[pair+kp/2]=pack_lane525(a,b,15);
        high[pair]=pack_lane525(a,b,19);
        high[pair+kp/2]=pack_lane525(a,b,23);
    }
    const int total=reduce<false>(subtotal);
    if (lane==0) {
        const int m0=lut[ms_index(peak,s0,g)]&2047;
        bos[r]=make_int2(m0,int(checked_reciprocal(total+m0,live+1,audit)));
    }
}
} // namespace

struct Window525 {
    void *qs,*ks,*ms,*vs;
    size_t bos,x,key,scores,mass,value,pv,debug;
    int first,offset,count,n,mp,np,rp,kp;
};

struct Call525 {
    const Byte *rec;
    const int8_t *q;
    const int16_t *k0,*v0;
    const unsigned *gain;
    const int *table,*mo,*so;
    int8_t *out;
    Counter *audit;
    const int *pos;
    Byte *arena;
    void *workspace;
    size_t workspace_bytes;
    const Window525 *windows;
    int width,cap,windows_per_batch;
    int batch_start,batches,head_start,heads,window_start,window_count;
    int algorithm,allow_plan;
};

extern "C" size_t a525_window_size() { return sizeof(Window525); }
extern "C" size_t a525_call_size() { return sizeof(Call525); }

extern "C" int a525_prepare(int algorithm) {
    if (algorithm!=2) return 0;
    return cudaFuncSetAttribute(mass525<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,RETAIN_BYTES);
}

extern "C" int a525_run(const Call525 *c,cudaStream_t stream) {
    Byte *arena=c->arena;
    if (!arena || c->algorithm<0 || c->algorithm>2) return -526;
    if (c->algorithm==0) {
        if (int rc=a524_lut(c->table,reinterpret_cast<uint2 *>(arena),EIGHT,c->audit,stream)) return rc;
    } else {
        lut525<<<4,THREADS,0,stream>>>(c->table,reinterpret_cast<unsigned *>(arena),c->audit);
        if (int rc=cudaGetLastError()) return rc;
    }
    for (int b=c->batch_start;b<c->batch_start+c->batches;++b) {
        const Byte *rec=c->rec+size_t(b)*c->cap*8*160;
        const int8_t *q=c->q+size_t(b)*c->width*32*D;
        int8_t *out=c->out+size_t(b)*c->width*32*D;
        const int16_t *k0=c->k0+b*8*D,*v0=c->v0+b*8*D;
        const int *pos=c->pos+b*c->width;
        for (int h=c->head_start;h<c->head_start+c->heads;++h) {
            for (int w=c->window_start;w<c->window_start+c->window_count;++w) {
                const Window525 &a=c->windows[b*c->windows_per_batch+w];
                auto *score=reinterpret_cast<float *>(arena+a.scores);
                auto *pv=reinterpret_cast<float *>(arena+a.pv);
                auto *bos=reinterpret_cast<int2 *>(arena+a.bos);
                auto *debug=a.debug ? reinterpret_cast<int16_t *>(arena+a.debug) : nullptr;
                const int rows=4*a.count;
                if (int rc=a524_qk(rec,q,pos,arena+a.x,arena+a.key,h,a.offset,a.count,
                                   a.n,c->cap,a.mp,a.np,stream)) return rc;
                if (int rc=a524_gemm(arena+a.x,arena+a.key,a.qs,a.ks,score,c->workspace,
                                     c->workspace_bytes,a.mp,a.np,6*D,c->allow_plan,stream)) return rc;
                if (c->algorithm==0) {
                    if (int rc=a524_form(q,k0,pos,score,c->gain,reinterpret_cast<uint2 *>(arena),
                                         arena+a.mass,nullptr,bos,debug,c->audit,h,a.offset,a.first,
                                         rows,a.n,a.np,a.n,a.kp,0,EIGHT,stream)) return rc;
                } else {
                    const auto *lut=reinterpret_cast<unsigned *>(arena);
                    if (c->algorithm==2) {
                        const size_t bytes=size_t((a.n+1)/2)*sizeof(float2);
                        mass525<true><<<a.rp-rows,THREADS,bytes,stream>>>
                            (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                    } else {
                        mass525<false><<<a.rp-rows,THREADS,0,stream>>>
                            (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                    }
                    if (int rc=cudaGetLastError()) return rc;
                }
                if (int rc=a524_value(rec,pos,arena+a.value,nullptr,h,a.offset+a.count-1,
                                      0,a.n,a.kp,c->cap,EIGHT,stream)) return rc;
                if (int rc=a524_gemm(arena+a.mass,arena+a.value,a.ms,a.vs,pv,c->workspace,
                                     c->workspace_bytes,a.rp,2*D,2*a.kp,c->allow_plan,stream)) return rc;
                if (int rc=a524_output(pv,nullptr,nullptr,nullptr,v0,bos,c->mo,c->so,out,c->audit,
                                       h,a.offset,rows,EIGHT,stream)) return rc;
            }
        }
    }
    return 0;
}
