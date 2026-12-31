// Derived from work 240 and verified in work 244. format-S QKV store (SPEC-S step 1-2, ordinary positions b=0) fused with the
// direct K{6,5,4}/V4 cache write. Per row (one token) from the int32 GEMM dots D[row][q 4096 | k 1024 | v 1024]:
//   x = clamp24(B(m*D, sh[o])) (step 2^-12); split-half RoPE pairs (i,i+64): B(c x - s y,15), B(s x + c y,15)
//   u = H128(sign . x) (unnormalised Sylvester, bounded int32); store clamp(B(u*rotm[h], rots[h]), Q:+-127 / K:+-(2^(kb-1)-1))
//   V = clamp(B(mv*D, sh[o]), +-7); K,V packed into the record at (request, position-1) in the cache ABI.
#include <cuda_runtime.h>
#include "audit.cuh"
__device__ __forceinline__ long long rsb(long long x,int k){ return k>0?((x+(1LL<<(k-1)))>>k):(k==0?x:x*(1LL<<(-k))); }
__device__ __forceinline__ long long clampv(long long x,long long m){ return x<-m?-m:(x>m?m:x); }

// B(x*m,k) = (floor(x*(m << (33-k))/2^32) + 1) >> 1.
// The enrolment verifies each signed gain and the H128 bound from the phase table.
__device__ __forceinline__ int round_high(int x,int gain) { return (__mulhi(x,gain)+1)>>1; }
// rotate one head held as 4 lanes per thread (d = l + 32 j); returns the bounded int32 H128 outputs in y[4]
__device__ __forceinline__ void rope_h128(const int* __restrict__ D,long long m,const int* __restrict__ sh,int off,
        const int* __restrict__ cs,const int* __restrict__ sn,const signed char* __restrict__ sgn,int l,int y[4],int &clips){
    int x[4];
    #pragma unroll
    for(int j=0;j<4;j++){const int d=l+32*j;const long long v=round_high(D[off+d],sh[off+d]); // clamp24: [-2^23, 2^23-1]
        clips += (v < -(1LL<<23) || v > (1LL<<23)-1); x[j]=v<-(1LL<<23)?-(1LL<<23):(v>(1LL<<23)-1?(1LL<<23)-1:v);}
    #pragma unroll
    for(int j=0;j<2;j++){
        const int i=l+32*j;const long long c=cs[i],s=sn[i],a=x[j],b=x[j+2];
        x[j]=rsb(c*a-s*b,15);x[j+2]=rsb(s*a+c*b,15);
    }
    #pragma unroll
    for(int j=0;j<4;j++){const int d=l+32*j;if(sgn[d]<0)x[j]=-x[j];}
    #pragma unroll
    for(int mk=1;mk<32;mk<<=1){
        #pragma unroll
        for(int j=0;j<4;j++){const int o=__shfl_xor_sync(0xffffffffu,x[j],mk);x[j]=(l&mk)?o-x[j]:x[j]+o;}
    }
    y[0]=x[0]+x[1]+x[2]+x[3];y[1]=x[0]-x[1]+x[2]-x[3];y[2]=x[0]+x[1]-x[2]-x[3];y[3]=x[0]-x[1]-x[2]+x[3];
}
template<int KB>
__global__ void __launch_bounds__(256) qkv_high(const int* __restrict__ D,long long mq,long long mk,long long mv,const int* __restrict__ sh,
        const int* __restrict__ pos,const int* __restrict__ req,const int* __restrict__ cosT,const int* __restrict__ sinT,
        const signed char* __restrict__ sgq,const signed char* __restrict__ sgk,const long long* __restrict__ rotm,const int* __restrict__ rots,
        signed char* __restrict__ Qo,uint8_t* __restrict__ cache,int Tcap,unsigned long long* counter){
    constexpr int HB=KB==6?32:(KB==5?16:0),RB=128+HB;constexpr long long KM=(1<<(KB-1))-1;
    const int row=blockIdx.x,w=threadIdx.x>>5,l=threadIdx.x&31;
    const int p=pos[row];
    if (p<1 || p>Tcap) {
        if (threadIdx.x==0) atomicAdd(counter+256,1ULL);
        return;
    }
    const int* Dr=D+(size_t)row*6144;const int* cs=cosT+(size_t)p*64;const int* sn=sinT+(size_t)p*64;
    __shared__ signed char sK[8][128],sV[8][128];
    int y[4]; int clips=0;
    for(int hh=0;hh<4;hh++){
        const int h=4*w+hh;
        rope_h128(Dr,mq,sh,h*128,cs,sn,sgq,l,y,clips);
        #pragma unroll
        for(int j=0;j<4;j++){
            const long long v=round_high(y[j],rots[h]);
            clips+=(v < -127 || v > 127);
            Qo[((size_t)row*32+h)*128+l+32*j]=(signed char)clampv(v,127);
        }
    }
    rope_h128(Dr,mk,sh,4096+w*128,cs,sn,sgk,l,y,clips);
    #pragma unroll
    for(int j=0;j<4;j++){
        const long long key=round_high(y[j],rots[32+w]);
        clips += (key < -KM || key > KM);
        sK[w][l+32*j]=(signed char)clampv(key,KM);
        const int o=5120+w*128+l+32*j;
        const long long value=round_high(Dr[o],sh[o]);
        clips += (value < -7 || value > 7);
        sV[w][l+32*j]=(signed char)clampv(value,7);
    }
    record_clips(counter,clips);
    __syncwarp();
    uint8_t* rec=cache+(((size_t)req[row]*Tcap+p-1)*8+w)*RB;
    for(int j=l;j<RB;j+=32){
        unsigned out=0;
        if(j<64) out=((unsigned)sK[w][2*j]&15u)|(((unsigned)sK[w][2*j+1]&15u)<<4);
        else if(j<64+HB){const int q=j-64;
            if(KB==6){for(int f=0;f<4;f++)out|=(((unsigned)(uint8_t)sK[w][4*q+f]>>4)&3u)<<(2*f);}
            else {for(int f=0;f<8;f++)out|=(((unsigned)(uint8_t)sK[w][8*q+f]>>4)&1u)<<f;}
        } else {const int q=j-64-HB;out=((unsigned)sV[w][2*q]&15u)|(((unsigned)sV[w][2*q+1]&15u)<<4);}
        rec[j]=(uint8_t)out;
    }
}
extern "C" int s_qkv_high(int kb,const void* D,long long mq,long long mk,long long mv,const void* sh,const void* pos,const void* req,
        const void* cosT,const void* sinT,const void* sgq,const void* sgk,const void* rotm,const void* rots,void* Qo,void* cache,
        int rows,int Tcap,void* counter,cudaStream_t st){
#define QL(K) qkv_high<K><<<rows,256,0,st>>>((const int*)D,mq,mk,mv,(const int*)sh,(const int*)pos,(const int*)req,(const int*)cosT,\
    (const int*)sinT,(const signed char*)sgq,(const signed char*)sgk,(const long long*)rotm,(const int*)rots,(signed char*)Qo,(uint8_t*)cache,Tcap,(unsigned long long*)counter)
    if(kb==6)QL(6); else if(kb==5)QL(5); else QL(4);
    return (int)cudaGetLastError();
}
