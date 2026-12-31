// Enrolled gate/up projections and exact signed H2048. A CTA uses int32 for
// its butterfly only when the absolute-input sum fits. Wide sums use int64.
#include "audit.cuh"
#include <limits.h>

__device__ __forceinline__ long long rnd(long long v,int s) {
    return s>0?(v+(1LL<<(s-1)))>>s:(s==0?v:v*(1LL<<(-s)));
}
__device__ __forceinline__ int swizzle(int x) {return x^((x>>5)&7);}

template<typename T>
__device__ __forceinline__ void butterfly(long long product[8],void* shared,signed char* out,
                                          long long pm,int ps,int &clips) {
    const int tid=threadIdx.x,w=tid>>5,l=tid&31;
    T* tile=(T*)shared;
    T x[8];
    #pragma unroll
    for (int j=0;j<8;j++) x[j]=(T)product[j];
    #pragma unroll
    for (int bit=1;bit<8;bit<<=1) {
        #pragma unroll
        for (int j=0;j<8;j++) if (!(j&bit)) {
            T a=x[j],b=x[j|bit]; x[j]=a+b; x[j|bit]=a-b;
        }
    }
    #pragma unroll
    for (int bit=1;bit<32;bit<<=1) {
        #pragma unroll
        for (int j=0;j<8;j++) {
            T y=__shfl_xor_sync(0xffffffffu,x[j],bit);
            x[j]=(l&bit)?y-x[j]:x[j]+y;
        }
    }
    #pragma unroll
    for (int j=0;j<8;j++) tile[w*256+swizzle(l*8+j)]=x[j];
    __syncthreads();
    #pragma unroll
    for (int j=0;j<8;j++) x[j]=tile[j*256+swizzle(tid)];
    #pragma unroll
    for (int bit=1;bit<8;bit<<=1) {
        #pragma unroll
        for (int j=0;j<8;j++) if (!(j&bit)) {
            T a=x[j],b=x[j|bit]; x[j]=a+b; x[j|bit]=a-b;
        }
    }
    #pragma unroll
    for (int j=0;j<8;j++) {
        long long v;
        if constexpr(sizeof(T)==4) {
            const int m=(int)pm;
            const int gain=m << max(0,33-ps);
            const int high=__mulhi((int)x[j],gain);
            const int shift=max(1,ps-32);
            v=(high+(1<<(shift-1)))>>shift;
        } else v=rnd((long long)x[j]*pm,ps);
        clips+=(v< -127 || v>127);
        out[j*256+tid]=(signed char)max(-127LL,min(127LL,v));
    }
}

__global__ void __launch_bounds__(256) gate_mulhi(const int* __restrict__ dot,
        const int* __restrict__ sg,const int* __restrict__ su,long long mg,long long mu,
        const int* __restrict__ silu,const signed char* __restrict__ sign,long long pm,int ps,
        signed char* __restrict__ output,unsigned long long* counter) {
    constexpr int W=14336;
    const int tid=threadIdx.x,blk=blockIdx.x,row=blockIdx.y;
    const int first=blk*2048+tid*8;
    const int *z=dot+(size_t)row*(2*W)+first;
    const uint2 signs=*(const uint2*)(sign+first);
    long long product[8]; int clips=0; bool big=false;
    #pragma unroll
    for(int part=0;part<2;part++){
        int4 gz=*(const int4*)(z+4*part),uz=*(const int4*)(z+W+4*part);
        int4 gs=*(const int4*)(sg+first+4*part),us=*(const int4*)(su+first+4*part);
        const int ga[4]={gz.x,gz.y,gz.z,gz.w},ua[4]={uz.x,uz.y,uz.z,uz.w};
        const int si[4]={gs.x,gs.y,gs.z,gs.w},ui[4]={us.x,us.y,us.z,us.w};
        const unsigned sign4=part?signs.y:signs.x;
        #pragma unroll
        for(int k=0;k<4;k++){
            int g=(__mulhi(ga[k],si[k])+1)>>1, u=(__mulhi(ua[k],ui[k])+1)>>1;
            clips+=(g< -32768 || g>32767)+(u< -32768 || u>32767);
            int gate=max(-32768,min(32767,g));
            int up=max(-32768,min(32767,u));
            int f=gate< -2048?0:(gate>=2048?4*gate:__ldg(silu+gate+2048));
            long long p=(long long)f*up;
            product[4*part+k]=(sign4&(0x80u<<(8*k)))?-p:p;
            // 2048 lanes times this bound fits signed 32 bits at every stage.
            big|=(p< -1048575LL || p>1048575LL);
        }
    }
    __shared__ __align__(16) long long scratch[2048];
    signed char* out=output+(size_t)row*W+blk*2048;
    if (__syncthreads_or(big))
        butterfly<long long>(product,scratch,out,pm,ps,clips);
    else
        butterfly<int>(product,scratch,out,pm,ps,clips);
    record_clips(counter,clips);
}

extern "C" int s_gate_mulhi(const void* z,const void* sg,const void* su,long long mg,long long mu,
    const void* silu,const void* sign,long long pm,int ps,void* out,int rows,void* counter,cudaStream_t st){
    gate_mulhi<<<dim3(7,rows),256,0,st>>>((const int*)z,(const int*)sg,(const int*)su,mg,mu,
        (const int*)silu,(const signed char*)sign,pm,ps,(signed char*)out,(unsigned long long*)counter);
    return (int)cudaGetLastError();
}
