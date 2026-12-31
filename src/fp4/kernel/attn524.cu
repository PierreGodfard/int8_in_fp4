// Exact K6/V4 attention operands and integer postprocessing for cuBLASLt.
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>
#include <cstdio>
#include <map>
#include <tuple>
#include "audit.cuh"

namespace {
using Byte = uint8_t;
using Counter = unsigned long long;
constexpr int D = 128, THREADS = 256, MASK_TAG = 769;

__device__ int nibble(int x) {
    constexpr int code[13] = {0,1,2,3,4,0,5,0,6,0,0,0,7};
    return code[abs(x)] | (x < 0 ? 8 : 0);
}

__device__ int split8(int &x) {
    const int high = (x + 4) >> 3;
    const int low = x - 8*high;
    x = high;
    return low;
}

__device__ unsigned code5(int x, bool negate_last) {
    // Minimum |b| first, then minimum |a| among a+5b=x and |a-b|<=4.
    int best_a = 0, best_b = 0, score = 99;
    for (int b=-4; b<=4; ++b) {
        const int a = x-5*b;
        const int cost = 9*abs(b)+abs(a);
        if (abs(a)<=4 && abs(a-b)<=4 && cost<score) {
            best_a = a;
            best_b = b;
            score = cost;
        }
    }
    const int d = best_a-best_b;
    return nibble(best_a) | (nibble(best_b)<<4) | (nibble(negate_last?-d:d)<<8);
}

__device__ unsigned mass_code(int mass, int planes) {
    if (planes==3) {
        const int shifted = mass-1000;
        // C++ division truncates toward zero.
        const int high = shifted<0 ? (shifted-47)/48 : shifted/48;
        const int low = mass-1024-48*high;
        return code5(low,false) | (code5(high,false)<<12);
    }
    unsigned code = 0;
    for (int i=0;i<3;++i) code |= unsigned(nibble(split8(mass)))<<(4*i);
    return code | (nibble(mass)<<12);
}

__global__ void make_lut(const int *table, uint2 *lut, int planes, Counter *audit) {
    const int tag = blockIdx.x*blockDim.x+threadIdx.x;
    if (tag>MASK_TAG) return;
    int m = tag==MASK_TAG ? 0 : table[tag];
    if (m<0 || m>2047) {
        atomicAdd(audit+256,1ULL);
        m=0;
    }
    lut[tag]=make_uint2(m,mass_code(m,planes));
}

__device__ int read_key(const Byte *record, int d) {
    const int lo = (record[d/2]>>(4*(d&1)))&15;
    const int hi = (record[64+d/4]>>(2*(d&3)))&3;
    return ((lo | (hi<<4))^32)-32;
}

__device__ int read_value(const Byte *cache, int key, int h, int d, int live, int cap) {
    if (key>=live || key>=cap) return 0;
    const Byte *record = cache + (size_t(key)*8+h)*160;
    return (((record[96+d/2]>>(4*(d&1)))&15)^8)-8;
}

__device__ unsigned encode_query(int q) {
    const unsigned a = nibble(split8(q));
    const unsigned b = nibble(split8(q));
    const unsigned c = nibble(q);
    return a*0x11u | (b*0x1100u) | (c*0x110000u);
}

__device__ unsigned encode_key(int k) {
    const unsigned a = nibble(split8(k)), b = nibble(k);
    return (a | b<<4)*0x010101u;
}

__device__ void store_pair(Byte *dst, int stride, unsigned lo, unsigned hi, int planes) {
    for (int p=0;p<planes;++p) {
        dst[p*stride]=Byte((lo&15)|((hi&15)<<4));
        lo>>=4;
        hi>>=4;
    }
}

__global__ void pack_q(const int8_t *q, Byte *packed, int h, int offset, int rows, int mp) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=i/(D/2), d=2*(i%(D/2));
    if (row>=mp) return;
    unsigned a=0,b=0;
    if (row<rows) {
        const int8_t *src=q+(size_t(offset+row/4)*32+4*h+row%4)*D;
        a=encode_query(src[d]);
        b=encode_query(src[d+1]);
    }
    store_pair(packed+size_t(row)*6*(D/2)+d/2,D/2,a,b,6);
}

__global__ void pack_k(const Byte *cache, const int *pos, Byte *packed,
                       int h, int end, int n, int cap, int np) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int key=i/(D/2), d=2*(i%(D/2));
    if (key>=np) return;
    unsigned a=0,b=0;
    if (key<n && key<cap && key<pos[end]) {
        const Byte *record=cache+(size_t(key)*8+h)*160;
        a=encode_key(read_key(record,d));
        b=encode_key(read_key(record,d+1));
    }
    store_pair(packed+size_t(key)*6*(D/2)+d/2,D/2,a,b,6);
}

template<bool MAXIMUM>
__device__ int reduce(int x) {
    __shared__ int partial[THREADS/32];
    for (int i=16;i;i>>=1) {
        const int y=__shfl_xor_sync(0xffffffffu,x,i);
        x=MAXIMUM ? max(x,y) : x+y;
    }
    if ((threadIdx.x&31)==0) partial[threadIdx.x/32]=x;
    __syncthreads();
    x=partial[threadIdx.x%(THREADS/32)];
    for (int i=(THREADS/32)/2;i;i>>=1) {
        const int y=__shfl_xor_sync(0xffffffffu,x,i);
        x=MAXIMUM ? max(x,y) : x+y;
    }
    __syncthreads();
    return x;
}

__device__ int leading(int value) {
    const int magnitude=abs(value);
    const int largest=magnitude>=8 ? 8 : (magnitude>=6 ? 6 : min(magnitude,4));
    return value<0 ? -largest : largest;
}

__device__ unsigned encode_value6(int x) {
    // The minimum-|b| radix-5 code reduces to this on the signed nibble domain.
    const int b=x>4 ? 1 : (x< -4 ? -1 : 0);
    const int a=x-5*b;
    return nibble(a) | (nibble(b)<<4) | (nibble(b-a)<<8);
}

__global__ void pack_v(const Byte *cache, const int *pos, Byte *packed, int *sum,
                       int h, int end, int start, int n, int kp, int cap, int planes) {
    const int d=blockIdx.x, live=pos[end];
    int subtotal=0;
    for (int pair=threadIdx.x;pair<kp/2;pair+=THREADS) {
        const int j=2*pair;
        const int a=j<n ? read_value(cache,start+j,h,d,live,cap) : 0;
        const int b=j+1<n ? read_value(cache,start+j+1,h,d,live,cap) : 0;
        Byte *base=packed+size_t(d)*planes*(kp/2)+pair;
        if (planes==3) {
            store_pair(base,kp/2,encode_value6(a),encode_value6(b),3);
            subtotal+=a+b;
        } else {
            const int x=leading(a), y=leading(b);
            store_pair(base,kp/2,nibble(x)*0x11u,nibble(y)*0x11u,2);
            const size_t stride=size_t(D)*kp;
            store_pair(base+stride,kp/2,nibble(a-x)*0x11u,nibble(b-y)*0x11u,2);
        }
    }
    if (planes==3) {
        const int total=reduce<false>(subtotal);
        if (threadIdx.x==0) sum[d]=total;
    }
}

#include "transpose524.cuh"
__device__ int ms_index(int peak, int score, unsigned gain) {
    return min((__umulhi(unsigned(peak-score),gain)+1u)>>1,768u);
}

__global__ void form(const int8_t *q, const int16_t *k0, const int *pos, const float *scores,
                     const unsigned *gain, const uint2 *lut, Byte *packed0, Byte *packed1,
                     int2 *bos, int16_t *debug, Counter *audit, int h, int offset, int first,
                     int rows, int n, int np, int part0, int kp0, int kp1, int planes) {
    const int r=blockIdx.x, t=threadIdx.x;
    const bool valid=r<rows;
    int peak=0, s0=0, live=0;
    unsigned g=0;
    const float *score=nullptr;
    if (valid) {
        const int token=offset+r/4, qh=h*4+r%4, p=pos[token];
        if (t==0 && (p<1 || p>n || p!=(long long)pos[0]+token || (first>0 && pos[0]!=first)))
            atomicAdd(audit+256,1ULL);
        live=min(n,max(p,0));
        g=gain[qh];
        const int8_t *qr=q+(size_t(token)*32+qh)*D;
        const int prod=t<D ? int(qr[t])*int(k0[h*D+t]) : 0;
        s0=(reduce<false>(prod)+8)>>4;
        peak=s0;
        score=scores+size_t(r)*np;
        for (int j=t;j<live;j+=THREADS) peak=max(peak,__float2int_rn(score[j]));
        peak=reduce<true>(peak);
    }
    int subtotal=0;
    for (int segment=0;segment<(packed1?2:1);++segment) {
        const int start=segment ? part0 : 0;
        const int end=segment ? n : part0;
        const int kp=segment ? kp1 : kp0;
        Byte *packed=segment ? packed1 : packed0;
        for (int pair=t;pair<kp/2;pair+=THREADS) {
            const int j=start+2*pair;
            uint2 u=make_uint2(0,0), v=u;
            if (valid) {
                if (j<end) {
                    u=lut[j<live ? ms_index(peak,__float2int_rn(score[j]),g) : MASK_TAG];
                    if (debug) debug[size_t(r)*n+j]=u.x;
                }
                if (j+1<end) {
                    v=lut[j+1<live ? ms_index(peak,__float2int_rn(score[j+1]),g) : MASK_TAG];
                    if (debug) debug[size_t(r)*n+j+1]=v.x;
                }
                subtotal+=u.x+v.x;
                const int bits=4*planes;
                store_pair(packed+size_t(r)*planes*(kp/2)+pair,kp/2,u.y,v.y,planes);
                store_pair(packed+size_t(r+rows)*planes*(kp/2)+pair,kp/2,u.y>>bits,v.y>>bits,planes);
            } else {
                // One block per extra row after the 2R logical rows.
                store_pair(packed+size_t(r+rows)*planes*(kp/2)+pair,kp/2,0,0,planes);
            }
        }
    }
    if (valid) {
        const int total=reduce<false>(subtotal);
        if (t==0) {
            const int m0=lut[ms_index(peak,s0,g)].x;
            bos[r]=make_int2(m0,int(checked_reciprocal(total+m0,live+1,audit)));
        }
    }
}

__device__ int pv_entry(const float *pv, const int *sum, int planes, int r, int d, int rows) {
    if (!pv) return 0;
    if (planes==3)
        return __float2int_rn(pv[r*D+d])+48*__float2int_rn(pv[(r+rows)*D+d])+1024*sum[d];
    const int a=r*(2*D)+d, b=(r+rows)*(2*D)+d;
    return __float2int_rn(pv[a])+__float2int_rn(pv[a+D])
        +64*(__float2int_rn(pv[b])+__float2int_rn(pv[b+D]));
}

__device__ long long rounded(long long x, int s) {
    return s>0 ? (x+(1LL<<(s-1)))>>s : (s==0 ? x : x*(1LL<<(-s)));
}

__global__ void finalize(const float *p0, const float *p1, const int *s0, const int *s1,
                         const int16_t *v0, const int2 *bos, const int *mo, const int *so,
                         int8_t *out, Counter *audit, int head, int offset, int rows, int planes) {
    const int r=blockIdx.x, d=threadIdx.x, qh=4*head+r%4;
    const int pv=pv_entry(p0,s0,planes,r,d,rows)+pv_entry(p1,s1,planes,r,d,rows);
    const long long num=16LL*pv+(long long)bos[r].x*v0[head*D+d];
    const long long result=rounded(rounded(num*bos[r].y,23)*mo[qh],so[qh]);
    out[(size_t(offset+r/4)*32+qh)*D+d]=int8_t(result>127 ? 127 : (result< -127 ? -127 : result));
    record_clips(audit,result>127 || result< -127);
}

__device__ int scale_count(int scheme) {
    return scheme<2 ? 6 : (scheme<4 ? 3 : 2);
}

__global__ void scales(Byte *dst, int rows, int kp, int scheme, size_t size) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i>=size) return;
    const int slabs=(kp/64)*scale_count(scheme);
    const int row=int((i/512)/slabs)*128+int((i/4)%4)*32+int((i/16)%32);
    const int plane=int((i/512)%slabs)/(kp/64);
    constexpr Byte code[6][6]={{64,64,88,88,112,112},{64,88,64,88,64,88},
                               {72,84,72},{76,82,74},{64,88},{64,64}};
    dst[i]=row<rows ? code[scheme][plane] : 0;
}
} // namespace

extern "C" int a524_scales(Byte *out,int rows,int kp,int scheme,cudaStream_t stream) {
    const size_t size=size_t((rows+127)/128*128)*(kp/16)*(scheme<2?6:(scheme<4?3:2));
    scales<<<(size+THREADS-1)/THREADS,THREADS,0,stream>>>(out,rows,kp,scheme,size);
    return cudaGetLastError();
}

extern "C" int a524_lut(const int *table,uint2 *lut,int planes,Counter *audit,cudaStream_t stream) {
    make_lut<<<4,THREADS,0,stream>>>(table,lut,planes,audit);
    return cudaGetLastError();
}

extern "C" int a524_qk(const Byte *cache,const int8_t *q,const int *pos,Byte *x,Byte *y,
                       int h,int offset,int count,int n,int cap,int mp,int np,cudaStream_t stream) {
    pack_q<<<(mp*(D/2)+THREADS-1)/THREADS,THREADS,0,stream>>>(q,x,h,offset,count*4,mp);
    if (int rc=cudaGetLastError()) return rc;
    pack_k<<<(np*(D/2)+THREADS-1)/THREADS,THREADS,0,stream>>>(cache,pos,y,h,offset+count-1,n,cap,np);
    return cudaGetLastError();
}

extern "C" int a524_value(const Byte *cache,const int *pos,Byte *packed,int *sum,
                          int h,int end,int start,int n,int kp,int cap,int planes,cudaStream_t stream) {
    dim3 grid(kp/64,2);
    if (planes==3) {
        if(int rc=cudaMemsetAsync(sum,0,D*sizeof(int),stream)) return rc;
        transpose524<3><<<grid,256,0,stream>>>(cache,pos,packed,sum,h,end,start,n,kp,cap);
    } else {
        transpose524<2><<<grid,256,0,stream>>>(cache,pos,packed,sum,h,end,start,n,kp,cap);
    }
    return cudaGetLastError();
}

extern "C" int a524_form(const int8_t *q,const int16_t *k0,const int *pos,const float *scores,
                         const unsigned *gain,const uint2 *lut,Byte *p0,Byte *p1,int2 *bos,
                         int16_t *debug,Counter *audit,int h,int offset,int first,int rows,
                         int n,int np,int part0,int kp0,int kp1,int planes,cudaStream_t stream) {
    const int mp=(2*rows+31)/32*32;
    form<<<mp-rows,THREADS,0,stream>>>(q,k0,pos,scores,gain,lut,p0,p1,bos,debug,audit,h,offset,first,
                                    rows,n,np,part0,kp0,kp1,planes);
    return cudaGetLastError();
}

extern "C" int a524_output(const float *p0,const float *p1,const int *s0,const int *s1,const int16_t *v0,
                           const int2 *bos,const int *mo,const int *so,int8_t *out,Counter *audit,
                           int h,int offset,int rows,int planes,cudaStream_t stream) {
    finalize<<<rows,D,0,stream>>>(p0,p1,s0,s1,v0,bos,mo,so,out,audit,h,offset,rows,planes);
    return cudaGetLastError();
}

// Column-major vendor matrices and TN match 504. The result is read in
// row-major order with stride N. Plan and scale pointers are stable in capture.
#define LT(call) do { const auto status=(call); if (status!=CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr,"attn524 Lt %s code %d\n",#call,int(status)); return 10000+int(status); }} while(0)

namespace {
struct Plan {
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t w=nullptr,a=nullptr,z=nullptr;
    cublasLtMatmulHeuristicResult_t algo{};
    bool ready=false;

    ~Plan() {
        if (z) cublasLtMatrixLayoutDestroy(z);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (op) cublasLtMatmulDescDestroy(op);
    }

    int prepare(cublasLtHandle_t handle,int m,int n,int k,size_t bytes,void *sa,void *sw) {
        LT(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t t=CUBLAS_OP_T;
        LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        const int mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
        LT(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sa,sizeof(sa)));
        LT(cublasLtMatrixLayoutCreate(&w,CUDA_R_4F_E2M1,k,n,k));
        LT(cublasLtMatrixLayoutCreate(&a,CUDA_R_4F_E2M1,k,m,k));
        LT(cublasLtMatrixLayoutCreate(&z,CUDA_R_32F,n,m,n));
        cublasLtMatmulPreference_t pref=nullptr;
        LT(cublasLtMatmulPreferenceCreate(&pref));
        const auto setting=cublasLtMatmulPreferenceSetAttribute(
            pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes));
        int found=0;
        auto status=setting;
        if (setting==CUBLAS_STATUS_SUCCESS)
            status=cublasLtMatmulAlgoGetHeuristic(handle,op,w,a,z,z,pref,1,&algo,&found);
        cublasLtMatmulPreferenceDestroy(pref);
        if (status==CUBLAS_STATUS_NOT_SUPPORTED ||
            (status==CUBLAS_STATUS_SUCCESS && (!found || algo.state!=CUBLAS_STATUS_SUCCESS))) {
            std::fprintf(stderr,"attn524 NO_PLAN M=%d N=%d K=%d status=%d found=%d\n",m,n,k,int(status),found);
            return -524;
        }
        if (status != CUBLAS_STATUS_SUCCESS) return 10000+int(status);
        int id=-1;
        uint32_t tile=~0u,stages=~0u,split=~0u,reduction=~0u;
        uint16_t cluster=0xffffu;
        size_t written=0;
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_ID,&id,sizeof(id),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stages,sizeof(stages),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&split,sizeof(split),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&reduction,sizeof(reduction),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,&cluster,sizeof(cluster),&written);
        std::fprintf(stderr,"attn524 E2M1 TN scales=UE4M3 vec16 C=D=f32 M=%d N=%d K=%d "
                     "algo=%d workspace=%zu tile=%u stages=%u splitk=%u reduction=%u cluster=%u cublasLt=%zu\n",
                     m,n,k,id,algo.workspaceSize,tile,stages,split,reduction,unsigned(cluster),cublasLtGetVersion());
        ready=true;
        return 0;
    }
};
} // namespace

extern "C" int a524_gemm(const Byte *x,const Byte *w,void *sx,void *sw,float *out,void *workspace,
                         size_t bytes,int m,int n,int k,int allow_plan,cudaStream_t stream) {
    static cublasLtHandle_t handle=nullptr;
    static std::map<std::tuple<int,int,int,uintptr_t,uintptr_t>,Plan> plans;
    if (!handle) {
        if (!allow_plan) return -525;
        LT(cublasLtCreate(&handle));
    }
    const auto key=std::make_tuple(m,n,k,reinterpret_cast<uintptr_t>(sx),reinterpret_cast<uintptr_t>(sw));
    auto found=plans.find(key);
    if (found==plans.end()) {
        if (!allow_plan) return -525;
        found=plans.try_emplace(key).first;
        if (int status=found->second.prepare(handle,m,n,k,bytes,sx,sw)) {
            plans.erase(found);
            return status;
        }
    }
    const auto &p=found->second;
    const float alpha=1,beta=0;
    LT(cublasLtMatmul(handle,p.op,&alpha,w,p.w,x,p.a,&beta,out,p.z,out,p.z,&p.algo.algo,workspace,bytes,stream));
    return 0;
}
