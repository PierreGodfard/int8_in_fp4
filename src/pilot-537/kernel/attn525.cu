// Work 525 uses the verified work 524 transpose CUDA source and vendor plans.
#include "attn524.cu"

namespace {
constexpr int EIGHT = 2;
constexpr int RETAIN_BYTES = 16384*sizeof(float);

template<int Shift>
__global__ void lut525(const int *table, unsigned *lut, Counter *audit) {
    const int tag=blockIdx.x*blockDim.x+threadIdx.x;
    if (tag>MASK_TAG) return;
    int m=tag==MASK_TAG ? 0 : table[tag];
    if (m<0 || m>2047) {
        atomicAdd(audit+256,1ULL);
        m=0;
    }
    // Packed digits start at bit Shift. Low 11 bits store the mass.
    lut[tag]=unsigned(m)|(mass_code(m,EIGHT)<<Shift);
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
    size_t workspace_bytes,extra528;
    const Window525 *windows;
    int width,cap,windows_per_batch;
    int batch_start,batches,head_start,heads,window_start,window_count;
    int algorithm,allow_plan;
};

// Included after Window525 and Call525 in the staged attn525.cu translation unit.
namespace {
struct Fan528 {
    Byte *p[4];
    int kp[4];
};

// An already-published chunk contains all records through its last token.
// For algorithm 3, earlier tiles may include up to 63 extra scratch lanes.
// mass528 ignores them in the maximum and emits zero for all four digits.
// The final pack still reads only published records. Preserve each V stride.
template<int N>
__global__ void values528(const Byte *cache,const int *pos,int h,int end,int n,int cap,Fan528 fan) {
    __shared__ unsigned tile[32][33];
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    const int live=min(n,min(cap,pos[end]));
    #pragma unroll
    for(int j=warp;j<32;j+=8) {
        const int byte=32*blockIdx.y+lane, i=64*blockIdx.x+2*j;
        const size_t off=(size_t(i)*8+h)*160+96+byte;
        const unsigned lo=i<live ? cache[off] : 0;
        const unsigned hi=i+1<live ? cache[off+1280] : 0;
        tile[j][lane]=lo|(hi<<8);
    }
    __syncthreads();
    const int pair=32*blockIdx.x+lane;
    #pragma unroll
    for(int j=warp;j<32;j+=8) {
        const unsigned bits=tile[lane][j];
        #pragma unroll
        for(int c=0;c<2;c++) {
            const int d=2*(32*blockIdx.y+j)+c;
            const int a=int(((bits>>(4*c))&15u)^8u)-8;
            const int b=int(((bits>>(8+4*c))&15u)^8u)-8;
            const int x=leading(a), y=leading(b);
            const Byte major=Byte(nibble(x)|(nibble(y)<<4));
            const Byte minor=Byte(nibble(a-x)|(nibble(b-y)<<4));
            #pragma unroll
            for(int w=0;w<N;w++) {
                const int k=fan.kp[w];
                if (pair<k/2) {
                    Byte *base=fan.p[w]+size_t(d)*k+pair;
                    base[0]=base[k/2]=major;
                    base[size_t(D)*k]=base[size_t(D)*k+k/2]=minor;
                }
            }
        }
    }
}

int launch_values528(const Byte *rec,const int *pos,int h,int cap,const Window525 *windows,int nw,
                     Fan528 fan,cudaStream_t stream) {
    const auto &last=windows[nw-1];
    const int end=last.offset+last.count-1;
    dim3 grid(last.kp/64,2);
    if (nw==4) values528<4><<<grid,256,0,stream>>>(rec,pos,h,end,last.n,cap,fan);
    else if (nw==3) values528<3><<<grid,256,0,stream>>>(rec,pos,h,end,last.n,cap,fan);
    else if (nw==2) values528<2><<<grid,256,0,stream>>>(rec,pos,h,end,last.n,cap,fan);
    else return -528;
    return cudaGetLastError();
}

// Each block covers one attention row. The last reduction uses
// the eight warp results and 24 neutral elements in every warp.
template<bool MAXIMUM>
__device__ __forceinline__ int reduce528(int x,int *scratch) {
    const int t=threadIdx.x;
    const int a=MAXIMUM ? __reduce_max_sync(0xffffffffu,x) : __reduce_add_sync(0xffffffffu,x);
    if ((t&31)==0) scratch[t>>5]=a;
    __syncthreads();
    // Each warp sees the same eight lanes and reduces them once.
    const int b=(t&31)<8 ? scratch[t&31] : (MAXIMUM ? (-2147483647-1) : 0);
    return MAXIMUM ? __reduce_max_sync(0xffffffffu,b) : __reduce_add_sync(0xffffffffu,b);
}

template<unsigned S>
__device__ __forceinline__ uint16_t join528(unsigned a,unsigned b,unsigned c,unsigned d) {
    return uint16_t(((a>>S)&15u)|(((b>>S)&15u)<<4)|(((c>>S)&15u)<<8)|(((d>>S)&15u)<<12));
}

// Each input is a 16-bit mass followed by four FP4 digits. The byte
// permutation pairs the first and third inputs, then the second and fourth.
struct Pair535 { unsigned lo, hi; };
__device__ __forceinline__ Pair535 transpose535(unsigned a, unsigned b, unsigned c, unsigned d) {
    unsigned ac=__byte_perm(a,c,0x7632);
    unsigned bd=__byte_perm(b,d,0x7632);
    unsigned even=(ac & 0x0f0f0f0fu) | ((bd<<4)&0xf0f0f0f0u);
    unsigned odd=((ac>>4)&0x0f0f0f0fu) | (bd & 0xf0f0f0f0u);
    return {__byte_perm(even,odd,0x6420),__byte_perm(even,odd,0x7531)};
}
__global__ void mass528(const int8_t *q,const int16_t *k0,const int *pos,const float *scores,
                        const unsigned *gain,const unsigned *lut,Byte *packed,int2 *bos,
                        int16_t *debug,Counter *audit,int head,int offset,int first,int rows,
                        int n,int np,int kp) {
    __shared__ int scratch[3][8];
    const int r=blockIdx.x, lane=threadIdx.x;
    uint16_t *high=reinterpret_cast<uint16_t *>(packed+size_t(r+rows)*kp);
    if (r>=rows) {
        for (int j=lane;j<kp/2;j+=THREADS) high[j]=0;
        return;
    }
    const int token=offset+r/4, qh=head*4+r%4, position=pos[token];
    if (lane==0 && (position<1 || position>n || position!=(long long)pos[0]+token
                    || (first>0 && pos[0]!=first)))
        atomicAdd(audit+256,1ULL);
    const int live=min(n,max(position,0));
    const unsigned g=gain[qh];
    const int8_t *qr=q+(size_t(token)*32+qh)*D;
    const int term=lane<D ? int(qr[lane])*int(k0[head*D+lane]) : 0;
    const int s0=(reduce528<false>(term,scratch[0])+8)>>4;
    // Every score up to np is materialized. Masked score lanes may be
    // fetched from the temporary, never from unpublished cache entries.
    const auto *score=reinterpret_cast<const float4 *>(scores+size_t(r)*np);
    float maxs=-8388608.0f;  // below the minimum K6 score, exact in binary32
    int i=lane;
    for (;4*i+3<live;i+=THREADS) {
        const float4 v=score[i];
        maxs=fmaxf(maxs,fmaxf(fmaxf(v.x,v.y),fmaxf(v.z,v.w)));
    }
    if (4*i<live) {
        const float4 v=score[i];
        maxs=fmaxf(maxs,v.x);
        if (4*i+1<live) maxs=fmaxf(maxs,v.y);
        if (4*i+2<live) maxs=fmaxf(maxs,v.z);
    }
    const int peak=reduce528<true>(max(s0,__float2int_rn(maxs)),scratch[1]);
    uint16_t *low=reinterpret_cast<uint16_t *>(packed+size_t(r)*kp);
    int subtotal=0;
    for (int t=lane;t<kp/4;t+=THREADS) {
        const int j=4*t;
        unsigned a=0,b=0,c=0,d=0;
        // All warps except at most one per row take only full groups or zeros.
        if ((j|127)<live) {
            const float4 s=score[t];
            a=lut[ms_index(peak,__float2int_rn(s.x),g)];
            b=lut[ms_index(peak,__float2int_rn(s.y),g)];
            c=lut[ms_index(peak,__float2int_rn(s.z),g)];
            d=lut[ms_index(peak,__float2int_rn(s.w),g)];
        } else if (j<live) {
            const float4 s=score[t];
            a=lut[ms_index(peak,__float2int_rn(s.x),g)];
            if (j+1<live) b=lut[ms_index(peak,__float2int_rn(s.y),g)];
            if (j+2<live) c=lut[ms_index(peak,__float2int_rn(s.z),g)];
            if (j+3<live) d=lut[ms_index(peak,__float2int_rn(s.w),g)];
        }
        subtotal+=int((a+b+c+d)&65535u);
        if (debug) {
            if (j<n) debug[size_t(r)*n+j]=a&2047;
            if (j+1<n) debug[size_t(r)*n+j+1]=b&2047;
            if (j+2<n) debug[size_t(r)*n+j+2]=c&2047;
            if (j+3<n) debug[size_t(r)*n+j+3]=d&2047;
        }
        const Pair535 v=transpose535(a,b,c,d);
        low[t]=uint16_t(v.lo);
        low[t+kp/4]=uint16_t(v.lo>>16);
        high[t]=uint16_t(v.hi);
        high[t+kp/4]=uint16_t(v.hi>>16);
    }
    const int total=reduce528<false>(subtotal,scratch[2]);
    if (lane==0) {
        const int m0=lut[ms_index(peak,s0,g)]&2047;
        bos[r]=make_int2(m0,int(checked_reciprocal(total+m0,live+1,audit)));
    }
}
// Work 537. Insert in the same anonymous namespace after mass528.
// BLOCK threads per row. GROUPS is the count of float4 stripes in a row.
// All except the final stripe are fully visible, checked on the host.
// KEEP is a static bound on the number of stripes saved across the reduction.

template<int BLOCK, bool MAXIMUM>
__device__ __forceinline__ int reduce537(int x, int *scratch) {
    const int t=threadIdx.x;
    const int a=MAXIMUM ? __reduce_max_sync(0xffffffffu,x) : __reduce_add_sync(0xffffffffu,x);
    if ((t&31)==0) scratch[t>>5]=a;
    __syncthreads();
    const int b=(t&31)<BLOCK/32 ? scratch[t&31] : (MAXIMUM ? (-2147483647-1) : 0);
    return MAXIMUM ? __reduce_max_sync(0xffffffffu,b) : __reduce_add_sync(0xffffffffu,b);
}

__device__ __forceinline__ float max4537(float4 v) {
    return fmaxf(fmaxf(v.x,v.y),fmaxf(v.z,v.w));
}

template<bool TAIL>
__device__ __forceinline__ int put537(float4 s, int peak, unsigned g, const unsigned *lut,
             int t, int live, int kp, int n, uint16_t *low, uint16_t *high, int16_t *debug) {
    const int j=4*t;
    const unsigned a=(!TAIL || j<live)   ? lut[ms_index(peak,__float2int_rn(s.x),g)] : 0;
    const unsigned b=(!TAIL || j+1<live) ? lut[ms_index(peak,__float2int_rn(s.y),g)] : 0;
    const unsigned c=(!TAIL || j+2<live) ? lut[ms_index(peak,__float2int_rn(s.z),g)] : 0;
    const unsigned d=(!TAIL || j+3<live) ? lut[ms_index(peak,__float2int_rn(s.w),g)] : 0;
    if (debug) {
        if (!TAIL || j<n) debug[j]=a&2047;
        if (!TAIL || j+1<n) debug[j+1]=b&2047;
        if (!TAIL || j+2<n) debug[j+2]=c&2047;
        if (!TAIL || j+3<n) debug[j+3]=d&2047;
    }
    const Pair535 v=transpose535(a,b,c,d);
    low[t]=uint16_t(v.lo);
    low[t+kp/4]=uint16_t(v.lo>>16);
    high[t]=uint16_t(v.hi);
    high[t+kp/4]=uint16_t(v.hi>>16);
    return int((a+b+c+d)&65535u);
}

// Force a distinct vector load for stripes discarded before the reduction.
// Score storage is a contiguous, aligned result of the previous QK launch.
__device__ __forceinline__ float4 reread537(const float4 *p) {
#ifdef __CUDA_ARCH__
    float4 s;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
         : "=f"(s.x),"=f"(s.y),"=f"(s.z),"=f"(s.w) : "l"(p) : "memory");
    return s;
#else
    return *p;
#endif
}

template<int BLOCK, int GROUPS, int KEEP>
__global__ void __launch_bounds__(BLOCK) mass537(const int8_t *q,const int16_t *k0,const int *pos,const float *scores,
                        const unsigned *gain,const unsigned *lut,Byte *packed,int2 *bos,
                        int16_t *debug,Counter *audit,int head,int offset,int first,int rows,
                        int n,int np,int kp) {
    static_assert((BLOCK==256 || BLOCK==512) && 1<=KEEP && KEEP<=GROUPS && GROUPS<=8);
    __shared__ int scratch[2][BLOCK/32];
    const int r=blockIdx.x, lane=threadIdx.x;
    uint16_t *high=reinterpret_cast<uint16_t *>(packed+size_t(r+rows)*kp);
    if (r>=rows) {
        for (int j=lane;j<kp/2;j+=BLOCK) high[j]=0;
        return;
    }
    const int token=offset+r/4, qh=head*4+r%4, position=pos[token];
    if (lane==0 && (position<1 || position>n || position!=(long long)pos[0]+token
                    || (first>0 && pos[0]!=first)))
        atomicAdd(audit+256,1ULL);
    const int live=min(n,max(position,0));
    const unsigned g=gain[qh];
    const auto *score=reinterpret_cast<const float4 *>(scores+size_t(r)*np);
    // Only the final stripe contains masked or out-of-bounds elements.
    // The minimum valid score is >= -524288. Padding never affects maxs.
    constexpr float NEG=-8388608.0f;
    float maxs=NEG;
    float4 held[KEEP];
    #pragma unroll
    for (int i=0;i<GROUPS-1;i++) {
        const float4 v=score[lane+BLOCK*i];
        maxs=fmaxf(maxs,max4537(v));
        if (i>=GROUPS-KEEP) held[i-(GROUPS-KEEP)]=v;
    }
    const int last=lane+BLOCK*(GROUPS-1), j=4*last;
    float4 tail={NEG,NEG,NEG,NEG};
    if (j<live) {
        tail=score[last];  // np is a multiple of 64, at least n.
        if (j+1>=live) tail.y=NEG;
        if (j+2>=live) tail.z=NEG;
        if (j+3>=live) tail.w=NEG;
    }
    held[KEEP-1]=tail;
    maxs=fmaxf(maxs,max4537(tail));

    // Only warp 0 includes the wide score. Keep it integer all the way.
    int s0=0, local=__float2int_rn(maxs);
    if (lane<32) {
        const int8_t *qr=q+(size_t(token)*32+qh)*D;
        int z=0;
        #pragma unroll
        for (int i=0;i<4;i++) {
            const int d=lane+32*i;
            z+=int(qr[d])*int(k0[head*D+d]);
        }
        s0=(__reduce_add_sync(0xffffffffu,z)+8)>>4;
        local=max(local,s0);
    }
    const int peak=reduce537<BLOCK,true>(local,scratch[0]);
    uint16_t *low=reinterpret_cast<uint16_t *>(packed+size_t(r)*kp);
    int16_t *dbg=debug ? debug+size_t(r)*n : nullptr;
    int subtotal=0;
    #pragma unroll
    for (int i=0;i<GROUPS-1;i++) {
        const int t=lane+BLOCK*i;
        const float4 s=i<GROUPS-KEEP ? reread537(score+t) : held[i-(GROUPS-KEEP)];
        subtotal+=put537<false>(s,peak,g,lut,t,live,kp,n,low,high,dbg);
    }
    if (j<kp)
        subtotal+=put537<true>(held[KEEP-1],peak,g,lut,last,live,kp,n,low,high,dbg);
    const int total=reduce537<BLOCK,false>(subtotal,scratch[1]);
    if (lane==0) {
        const int m0=lut[ms_index(peak,s0,g)]&2047;
        bos[r]=make_int2(m0,int(checked_reciprocal(total+m0,live+1,audit)));
    }
}

} // namespace

extern "C" size_t a525_window_size() { return sizeof(Window525); }
extern "C" size_t a525_call_size() { return sizeof(Call525); }

extern "C" int a525_prepare(int algorithm) {
    if (algorithm!=2) return 0;
    return cudaFuncSetAttribute(mass525<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,RETAIN_BYTES);
}

extern "C" int a525_run(const Call525 *c,cudaStream_t stream) {
    Byte *arena=c->arena;
    if (!arena || c->algorithm<0 || c->algorithm>6) return -526;
    if (c->algorithm==0) {
        if (int rc=a524_lut(c->table,reinterpret_cast<uint2 *>(arena),EIGHT,c->audit,stream)) return rc;
    } else {
        if (c->algorithm==3 || c->algorithm==5) lut525<16><<<4,THREADS,0,stream>>>(c->table,reinterpret_cast<unsigned *>(arena),c->audit);
        else lut525<11><<<4,THREADS,0,stream>>>(c->table,reinterpret_cast<unsigned *>(arena),c->audit);
        if (int rc=cudaGetLastError()) return rc;
    }
    for (int b=c->batch_start;b<c->batch_start+c->batches;++b) {
        const Byte *rec=c->rec+size_t(b)*c->cap*8*160;
        const int8_t *q=c->q+size_t(b)*c->width*32*D;
        int8_t *out=c->out+size_t(b)*c->width*32*D;
        const int16_t *k0=c->k0+b*8*D,*v0=c->v0+b*8*D;
        const int *pos=c->pos+b*c->width;
        const Window525 *group=c->windows+b*c->windows_per_batch;
        const int nw=c->windows_per_batch;
        const auto &tail=group[nw-1];
        const bool reuse=c->extra528 && group[0].first>0
                         && (c->algorithm==3 || (group[0].first-1)%64==0)
                         && nw>=2 && nw<=4 && c->window_start==0 && c->window_count==nw;
        const bool share_v=reuse && c->algorithm!=6;
        Byte *shared_k=arena+c->extra528;
        Fan528 fan{};
        if (share_v) {
            Byte *dst=shared_k+size_t(tail.np)*384;
            for (int w=0;w<nw;++w) {
                fan.p[w]=dst;
                fan.kp[w]=group[w].kp;
                dst+=size_t(256)*group[w].kp;
            }
        }
        for (int h=c->head_start;h<c->head_start+c->heads;++h) {
            if (reuse) {
                pack_k<<<(tail.np*(D/2)+THREADS-1)/THREADS,THREADS,0,stream>>>(
                    rec,pos,shared_k,h,tail.offset+tail.count-1,tail.n,c->cap,tail.np);
                if (int rc=cudaGetLastError()) return rc;
            }
            for (int w=c->window_start;w<c->window_start+c->window_count;++w) {
                const Window525 &a=c->windows[b*c->windows_per_batch+w];
                auto *score=reinterpret_cast<float *>(arena+a.scores);
                auto *pv=reinterpret_cast<float *>(arena+a.pv);
                auto *bos=reinterpret_cast<int2 *>(arena+a.bos);
                auto *debug=a.debug ? reinterpret_cast<int16_t *>(arena+a.debug) : nullptr;
                const int rows=4*a.count;
                if (reuse) {
                    pack_q<<<(a.mp*(D/2)+THREADS-1)/THREADS,THREADS,0,stream>>>(
                        q,arena+a.x,h,a.offset,rows,a.mp);
                    if (int rc=cudaGetLastError()) return rc;
                } else if (int rc=a524_qk(rec,q,pos,arena+a.x,arena+a.key,h,a.offset,a.count,
                                   a.n,c->cap,a.mp,a.np,stream)) return rc;
                if (int rc=a524_gemm(arena+a.x,reuse ? shared_k : arena+a.key,a.qs,a.ks,score,c->workspace,
                                     c->workspace_bytes,a.mp,a.np,6*D,c->allow_plan,stream)) return rc;
                if (c->algorithm==0) {
                    if (int rc=a524_form(q,k0,pos,score,c->gain,reinterpret_cast<uint2 *>(arena),
                                         arena+a.mass,nullptr,bos,debug,c->audit,h,a.offset,a.first,
                                         rows,a.n,a.np,a.n,a.kp,0,EIGHT,stream)) return rc;
                } else {
                    const auto *lut=reinterpret_cast<unsigned *>(arena);
                    if (c->algorithm==3 || c->algorithm==5) {
                        const int stride=a.kp<=4096 ? 1024 : 2048;
                        const int stripes=(a.kp+stride-1)/stride;
                        const bool regular=a.first>0 && a.n==a.first-1+a.offset+a.count
                            && a.kp==a.np && a.kp>=a.n && a.kp<=16384 && a.kp%64==0
                            && a.first+a.offset>=(stripes-1)*stride;
                        if (!regular) {
                            mass528<<<a.rp-rows,THREADS,0,stream>>>
                            (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                        } else {
                            switch (stride+stripes) {
                            case 1025:
                                mass537<256,1,1><<<a.rp-rows,256,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 1026:
                                mass537<256,2,2><<<a.rp-rows,256,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 1027:
                                mass537<256,3,3><<<a.rp-rows,256,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 1028:
                                mass537<256,4,4><<<a.rp-rows,256,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 2051:
                                mass537<512,3,3><<<a.rp-rows,512,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 2052:
                                mass537<512,4,4><<<a.rp-rows,512,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 2053:
                                mass537<512,5,5><<<a.rp-rows,512,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 2054:
                                mass537<512,6,6><<<a.rp-rows,512,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 2055:
                                mass537<512,7,7><<<a.rp-rows,512,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            case 2056:
                                mass537<512,8,8><<<a.rp-rows,512,0,stream>>>
                                    (q,k0,pos,score,c->gain,lut,arena+a.mass,bos,debug,c->audit,
                             h,a.offset,a.first,rows,a.n,a.np,a.kp);
                                break;
                            default: return -537;
                            }
                        }
                    } else if (c->algorithm==2) {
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
                if (share_v) {
                    if (w==0) {
                        if (int rc=launch_values528(rec,pos,h,c->cap,group,nw,fan,stream)) return rc;
                    }
                } else if (int rc=a524_value(rec,pos,arena+a.value,nullptr,h,a.offset+a.count-1,
                                      0,a.n,a.kp,c->cap,EIGHT,stream)) return rc;
                if (int rc=a524_gemm(arena+a.mass,share_v ? fan.p[w] : arena+a.value,a.ms,a.vs,pv,c->workspace,
                                     c->workspace_bytes,a.rp,2*D,2*a.kp,c->allow_plan,stream)) return rc;
                if (int rc=a524_output(pv,nullptr,nullptr,nullptr,v0,bos,c->mo,c->so,out,c->audit,
                                       h,a.offset,rows,EIGHT,stream)) return rc;
            }
        }
    }
    return 0;
}
