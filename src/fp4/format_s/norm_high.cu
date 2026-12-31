// Derived from work 240 and verified in work 244. format-S residual join + gain-free RMS norm + static A8 store
// (SPEC-S "Stores, projection and norm" and step 4, ordinary rows b=0), one CTA per row of 4096:
//   r' = clamp16(r + B(m*D, s[o]))            D = int32 GEMM dot (O or down projection), residual step 2^-8
//   S = sum r'^2 + eps(2684), tau = max(1, isqrt(S)), rho = floor(2^27/tau), a = clamp(B(r'*rho, 16), +-127)
#include <cuda_runtime.h>
#include "audit.cuh"
__device__ __forceinline__ long long rsb(long long x,int k){ return k>0?((x+(1LL<<(k-1)))>>k):(k==0?x:x*(1LL<<(-k))); }
__global__ void __launch_bounds__(256) norm_high(const short* __restrict__ R,const int* __restrict__ D,const int* __restrict__ sh,
        long long m,int eps,short* __restrict__ Rout,signed char* __restrict__ A,unsigned long long* counter){
    const int row=blockIdx.x,tid=threadIdx.x,c0=tid*16;
    __shared__ long long part[8];
    __shared__ long long rho_s;
    const size_t base=(size_t)row*4096+c0;
    const int4 r0=*(const int4*)(R+base),r1=*(const int4*)(R+base+8);
    const short* rv0=(const short*)&r0;const short* rv1=(const short*)&r1;
    int out[16]; int clips=0;long long ss=0;
    #pragma unroll
    for(int q=0;q<4;q++){
        const int4 zero=make_int4(0,0,0,0);
        const int4 d=D?*(const int4*)(D+base+4*q):zero,s=D?*(const int4*)(sh+c0+4*q):zero;
        const int dd[4]={d.x,d.y,d.z,d.w},s4[4]={s.x,s.y,s.z,s.w};
        #pragma unroll
        for(int j=0;j<4;j++){
            const int k=4*q+j;
            long long v=(long long)(k<8?rv0[k]:rv1[k-8])+((__mulhi(dd[j],s4[j])+1)>>1);
            clips+=(v < -32768 || v > 32767);
            v=v<-32768?-32768:(v>32767?32767:v);
            out[k]=(int)v;ss+=v*v;
        }
    }
    #pragma unroll
    for(int o=16;o;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);
    if((tid&31)==0)part[tid>>5]=ss;
    __syncthreads();
    if(tid==0){
        long long S=eps;
        #pragma unroll
        for(int i=0;i<8;i++)S+=part[i];
        long long t=(long long)sqrt((double)S);
        while(t*t>S)t--;
        while((t+1)*(t+1)<=S)t++;
        if(t<1)t=1;
        rho_s=(1LL<<27)/t;
    }
    short4 o16[4];char4 o8[4];
    __syncthreads();
    const long long rho=rho_s;
    #pragma unroll
    for(int q=0;q<4;q++){
        int a[4];
        #pragma unroll
        for(int j=0;j<4;j++){long long v=rsb((long long)out[4*q+j]*rho,16);clips+=(v < -127 || v > 127);a[j]=(int)(v<-127?-127:(v>127?127:v));}
        o16[q]=make_short4(out[4*q],out[4*q+1],out[4*q+2],out[4*q+3]);
        o8[q]=make_char4(a[0],a[1],a[2],a[3]);
    }
    record_clips(counter,clips);
    if(Rout){*(int4*)(Rout+base)=*(int4*)&o16[0];*(int4*)(Rout+base+8)=*(int4*)&o16[2];}
    *(int4*)(A+base)=*(int4*)o8;
}
extern "C" int s_norm_high(const void* R,const void* D,const void* sh,long long m,int eps,void* Rout,void* A,int rows,void* counter,cudaStream_t st){
    norm_high<<<rows,256,0,st>>>((const short*)R,(const int*)D,(const int*)sh,m,eps,(short*)Rout,(signed char*)A,(unsigned long long*)counter);
    return (int)cudaGetLastError();
}
