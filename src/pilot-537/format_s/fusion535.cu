// One device and host issuer. Plans own immutable pointers to cached scale arrays.
// X is packed once per dispatch. W is the unchanged 504e packed allocation.
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
using byte=unsigned char;
#define TRY(expr) do { auto rc=(expr); if(rc){fprintf(stderr,"508:%d %s status %d\n",__LINE__,#expr,int(rc));return __LINE__;} } while(0)

template<bool reuse>
__global__ void pack508(const byte *__restrict__ x, byte *__restrict__ packed,
                         const unsigned *__restrict__ lut, int m,int k,int mp,int kp) {
    // One 32-bit input load, three or six 16-bit stores. Each LUT byte
    // carries the direct digit in its low nibble and a difference in its high.
    int r=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=kp/4)return;
    auto dst=reinterpret_cast<unsigned short*>(packed);
    if(reuse && r>=m){
        dst[(size_t)(2*m+r)*(kp/4)+t]=0;
        return;
    }
    unsigned v=0;
    if(r<m && t*4<k){
        const byte *src=x+(size_t)r*k+t*4;
        if((reinterpret_cast<uintptr_t>(src)&3)==0 && t*4+3<k)
            v=*reinterpret_cast<const unsigned*>(src);
        else {
            #pragma unroll
            for(int s=0;s<4;s++)if(t*4+s<k)v|=unsigned(src[s])<<(8*s);
        }
    }
    // Canonical decomposition of zero is six positive zeros.
    unsigned a=__ldg(lut+(v&255)),b=__ldg(lut+((v>>8)&255));
    unsigned c=__ldg(lut+((v>>16)&255)),d=__ldg(lut+(v>>24));
    constexpr unsigned mask=0x0f0f0f;
    unsigned lo=(a&mask)|((b&mask)<<4),hi=(c&mask)|((d&mask)<<4);
    unsigned le=((a>>4)&mask)|(b&(mask<<4)),he=((c>>4)&mask)|(d&(mask<<4));
    #pragma unroll
    for(int i=0;i<3;i++){
        int row=reuse?i*m+r:3*r+i;
        dst[(size_t)row*(kp/4)+t]=((lo>>(8*i))&255)|((hi>>(8*i))<<8);
        if(!reuse)
            dst[(size_t)(3*mp+row)*(kp/4)+t]=((le>>(8*i))&255)|((he>>(8*i))<<8);
    }
}

__device__ __forceinline__ int six508(float d,float e){
    return (37*__float2int_rn(d)-7*__float2int_rn(e))/2;
}
__device__ __forceinline__ int horner508(int a,int b,int c){return a+7*(b+4*c);}
__device__ __forceinline__ int dot508(float a,float b,float c){
    return horner508(__float2int_rn(a),__float2int_rn(b),__float2int_rn(c));
}
template<bool reuse,bool vec>
__global__ void combine508(const float *__restrict__ p,int *__restrict__ out,int m,int n,int mp,int np){
    int idx=(blockIdx.x*blockDim.x+threadIdx.x)*(vec?4:1);
    if(idx>=m*n)return;
    if(!reuse){
        size_t j=n==np?idx:(size_t)(idx/n)*np+idx%n;
        size_t off=(size_t)mp*np;
        if(vec){
            float4 a=*reinterpret_cast<const float4*>(p+j),b=*reinterpret_cast<const float4*>(p+j+off);
            *reinterpret_cast<int4*>(out+idx)=make_int4(six508(a.x,b.x),six508(a.y,b.y),
                                                         six508(a.z,b.z),six508(a.w,b.w));
        }else out[idx]=six508(p[j],p[j+off]);
    }else{
        size_t j=3*n==np?3*idx:(size_t)(idx/n)*np+3*(idx%n);
        // Reconstruct weights first. |u_i| <= 12*128*K. Outer Horner
        // operations fit signed int32 even using these independent bounds.
        int u[3][4];
        #pragma unroll
        for(int i=0;i<3;i++){
            const float *q=p+j+i*(size_t)m*np;
            if(vec){
                auto v=reinterpret_cast<const float4*>(q);
                float4 a=v[0],b=v[1],c=v[2];
                u[i][0]=dot508(a.x,a.y,a.z);
                u[i][1]=dot508(a.w,b.x,b.y);
                u[i][2]=dot508(b.z,b.w,c.x);
                u[i][3]=dot508(c.y,c.z,c.w);
            }else u[i][0]=dot508(q[0],q[1],q[2]);
        }
        if(vec){
            #pragma unroll
            for(int i=0;i<4;i++)u[0][i]=horner508(u[0][i],u[1][i],u[2][i]);
            *reinterpret_cast<int4*>(out+idx)=make_int4(u[0][0],u[0][1],u[0][2],u[0][3]);
        }else out[idx]=horner508(u[0][0],u[1][0],u[2][0]);
    }
}

struct Meta508 {
    uint64_t attr[11]; // ID, tile, stages, splitK, reduction, cluster, swizzle, custom, workspace, version, sizeof
    byte blob[128];
};
static_assert(sizeof(cublasLtMatmulAlgo_t)<=128);
static cublasLtHandle_t handle=nullptr;
constexpr size_t workspace=32u<<20;
struct Plan508 {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{},x{},z{};
    cublasLtMatmulAlgo_t algos[4]{};
    int count=0;
    int append(cublasLtMatmulHeuristicResult_t& a,Meta508 *dest){
        if(count==4 || a.state!=CUBLAS_STATUS_SUCCESS || a.workspaceSize>workspace)return 0;
        Meta508 meta{};
        const decltype(CUBLASLT_ALGO_CONFIG_ID) attrs[]={
            CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_STAGES_ID,
            CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
            CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
            CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
        for(int i=0;i<8;i++){
            size_t written=0,bytes=i==5?2:4;
            TRY(cublasLtMatmulAlgoConfigGetAttribute(&a.algo,attrs[i],&meta.attr[i],bytes,&written));
            if(written!=bytes)return __LINE__;
        }
        if(meta.attr[3]!=1 || meta.attr[4]!=0)return 0;
        meta.attr[8]=a.workspaceSize;
        meta.attr[9]=cublasLtGetVersion();
        meta.attr[10]=sizeof(a.algo);
        memcpy(meta.blob,&a.algo,sizeof(a.algo));
        for(int i=0;i<count;i++)if(!memcmp(dest[i].attr,meta.attr,sizeof(meta.attr)))return 0;
        dest[count]=meta;
        algos[count++]=a.algo;
        return 0;
    }
};
extern "C" int create508(int m,int k,int n,void *sx,void *sw,Meta508 *dest,int *count,Plan508 **result,
                          const Meta508 *restore){
    if(!handle)TRY(cublasLtCreate(&handle));
    auto p=new Plan508;
    TRY(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=CUBLAS_OP_T;
    TRY(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    int mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    TRY(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
    TRY(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
    TRY(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
    TRY(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sx,sizeof(sx)));
    TRY(cublasLtMatrixLayoutCreate(&p->w,CUDA_R_4F_E2M1,k,n,k));
    TRY(cublasLtMatrixLayoutCreate(&p->x,CUDA_R_4F_E2M1,k,m,k));
    TRY(cublasLtMatrixLayoutCreate(&p->z,CUDA_R_32F,n,m,n));
    if(restore){
        // A cuBLASLt algorithm is a serializable value, without descriptor
        // or tensor pointers. Only allowed on the same UUID and library.
        cublasLtMatmulHeuristicResult_t item{};
        if(restore->attr[10]!=sizeof(item.algo))return __LINE__;
        memcpy(&item.algo,restore->blob,sizeof(item.algo));
        item.workspaceSize=restore->attr[8];
        item.state=CUBLAS_STATUS_SUCCESS;
        TRY(p->append(item,dest));
        if(p->count!=1 || memcmp(dest,restore,sizeof(Meta508)))return __LINE__;
        *count=1;
        *result=p;
        return 0;
    }
    cublasLtMatmulPreference_t pref;
    TRY(cublasLtMatmulPreferenceCreate(&pref));
    TRY(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace)));
    // Ask separately for the default heuristic to include 504's default.
    for(int limit=1;limit<=16;limit*=16){
        int found=0;
        cublasLtMatmulHeuristicResult_t candidates[16]{};
        TRY(cublasLtMatmulAlgoGetHeuristic(handle,p->op,p->w,p->x,p->z,p->z,pref,limit,candidates,&found));
        for(int i=0;i<found && p->count<4;i++)TRY(p->append(candidates[i],dest));
        if(limit==1 && !p->count)return __LINE__;
    }
    TRY(cublasLtMatmulPreferenceDestroy(pref));
    *count=p->count;
    *result=p;
    return 0;
}
extern "C" int run508(const byte *src,const unsigned *lut,byte *x,const byte *w,float *tmp,int *out,
                      void *work,Plan508 *first,Plan508 *second,int m,int k,int n,
                      int mp,int kp,int np,int candidate,cudaStream_t stream){
    bool reuse=!second;
    if(src){
    dim3 grid((kp/4+127)/128,reuse?mp-2*m:mp);
    if(reuse)pack508<true><<<grid,128,0,stream>>>(src,x,lut,m,k,mp,kp);
    else pack508<false><<<grid,128,0,stream>>>(src,x,lut,m,k,mp,kp);
    TRY(cudaGetLastError());
    }
    float alpha=1,beta=0;
    int width=reuse?kp:3*kp;
    for(int h=0;h<(reuse?1:2);h++){
        Plan508 *p=h?second:first;
        if(candidate<0 || candidate>=p->count)return __LINE__;
        float *z=tmp+(size_t)h*mp*np;
        TRY(cublasLtMatmul(handle,p->op,&alpha,w+(size_t)h*np*(width/2),p->w,
                           x+(size_t)h*mp*(width/2),p->x,&beta,z,p->z,z,p->z,
                           &p->algos[candidate],work,workspace,stream));
    }
    if(!out)return 0;
    if(n%4==0){
        int blocks=(m*n+511)/512;
        if(reuse)combine508<true,true><<<blocks,128,0,stream>>>(tmp,out,m,n,mp,np);
        else combine508<false,true><<<blocks,128,0,stream>>>(tmp,out,m,n,mp,np);
    }else{
        int blocks=(m*n+127)/128;
        if(reuse)combine508<true,false><<<blocks,128,0,stream>>>(tmp,out,m,n,mp,np);
        else combine508<false,false><<<blocks,128,0,stream>>>(tmp,out,m,n,mp,np);
    }
    TRY(cudaGetLastError());
    return 0;
}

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


__device__ __forceinline__ int4 project4(const float *a,const float *b,size_t index,int *inspection) {
    float4 x=*reinterpret_cast<const float4*>(a+index);
    float4 y=*reinterpret_cast<const float4*>(b+index);
    int4 v=make_int4(six508(x.x,y.x),six508(x.y,y.y),six508(x.z,y.z),six508(x.w,y.w));
    if(inspection)*reinterpret_cast<int4*>(inspection+index)=v;
    return v;
}

namespace gu_fused {
// Enrolled gate/up projections and exact signed H2048. A CTA uses int32 for
// its butterfly only when the absolute-input sum fits. Wide sums use int64.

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

__global__ void __launch_bounds__(256) gate_mulhi(const float* __restrict__ diag,const float* __restrict__ diff,int* inspection,
        const int* __restrict__ sg,const int* __restrict__ su,long long mg,long long mu,
        const int* __restrict__ silu,const signed char* __restrict__ sign,long long pm,int ps,
        signed char* __restrict__ output,unsigned long long* counter) {
    constexpr int W=14336;
    const int tid=threadIdx.x,blk=blockIdx.x,row=blockIdx.y;
    const int first=blk*2048+tid*8;
    size_t base=(size_t)row*(2*W)+first;
    const uint2 signs=*(const uint2*)(sign+first);
    long long product[8]; int clips=0; bool big=false;
    #pragma unroll
    for(int part=0;part<2;part++){
        int4 gz=project4(diag,diff,base+4*part,inspection),uz=project4(diag,diff,base+W+4*part,inspection);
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

extern "C" int s_gate_fused(const void* z,const void* sg,const void* su,long long mg,long long mu,
    const void* silu,const void* sign,long long pm,int ps,void* out,int rows,void* counter,cudaStream_t st,const void* E,void* audit,void* aux,const void* table,int rp){
    gate_mulhi<<<dim3(7,rows),256,0,st>>>((const float*)z,(const float*)E,(int*)audit,(const int*)sg,(const int*)su,mg,mu,
        (const int*)silu,(const signed char*)sign,pm,ps,(signed char*)out,(unsigned long long*)counter);
    return (int)cudaGetLastError();
}

}

namespace gu_packed {
// Enrolled gate/up projections and exact signed H2048. A CTA uses int32 for
// its butterfly only when the absolute-input sum fits. Wide sums use int64.

__device__ __forceinline__ long long rnd(long long v,int s) {
    return s>0?(v+(1LL<<(s-1)))>>s:(s==0?v:v*(1LL<<(-s)));
}
__device__ __forceinline__ int swizzle(int x) {return x^((x>>5)&7);}

template<typename T>
__device__ __forceinline__ void butterfly(long long product[8],void* shared,signed char* out,
                                          long long pm,int ps,int &clips,byte* packed,const unsigned* lut,int mp) {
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
        
        signed char value=(signed char)max(-127LL,min(127LL,v));
        if(out)out[j*256+tid]=value;
        unsigned code=__ldg(lut+(unsigned char)value);
        unsigned other=__shfl_xor_sync(0xffffffffu,code,1);
        if((tid&1)==0){
            constexpr unsigned mask=0x0f0f0f;
            unsigned lo=(code&mask)|((other&mask)<<4);
            unsigned hi=((code>>4)&mask)|(other&(mask<<4));
            int pair=blockIdx.x*1024+j*128+(tid>>1);
            #pragma unroll
            for(int plane=0;plane<3;plane++){
                size_t target=(size_t)(3*blockIdx.y+plane)*7168+pair;
                packed[target]=lo>>(8*plane);
                packed[target+(size_t)3*mp*7168]=hi>>(8*plane);
            }
        }

    }
}

__global__ void __launch_bounds__(256) gate_mulhi(const float* __restrict__ diag,const float* __restrict__ diff,int* inspection,
        const int* __restrict__ sg,const int* __restrict__ su,long long mg,long long mu,
        const int* __restrict__ silu,const signed char* __restrict__ sign,long long pm,int ps,
        signed char* __restrict__ output,unsigned long long* counter,byte* packed,const unsigned* lut,int rows,int mp) {
    constexpr int W=14336;
    const int tid=threadIdx.x,blk=blockIdx.x,row=blockIdx.y;

    if(row>=rows){
        // Every block owns a distinct contiguous range of 1024 pairs.
        #pragma unroll
        for(int plane=0;plane<6;plane++){
            size_t base=(size_t)(3*(row+(plane/3)*mp)+plane%3)*7168+blk*1024;
            reinterpret_cast<unsigned*>(packed+base)[tid]=0;
        }
        return;
    }
    const int first=blk*2048+tid*8;
    size_t base=(size_t)row*(2*W)+first;
    const uint2 signs=*(const uint2*)(sign+first);
    long long product[8]; int clips=0; bool big=false;
    #pragma unroll
    for(int part=0;part<2;part++){
        int4 gz=project4(diag,diff,base+4*part,inspection),uz=project4(diag,diff,base+W+4*part,inspection);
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
    signed char* out=output?output+(size_t)row*W+blk*2048:nullptr;
    if (__syncthreads_or(big))
        butterfly<long long>(product,scratch,out,pm,ps,clips,packed,lut,mp);
    else
        butterfly<int>(product,scratch,out,pm,ps,clips,packed,lut,mp);
    record_clips(counter,clips);
}

extern "C" int s_gate_packed(const void* z,const void* sg,const void* su,long long mg,long long mu,
    const void* silu,const void* sign,long long pm,int ps,void* out,int rows,void* counter,cudaStream_t st,const void* E,void* audit,void* aux,const void* table,int rp){
    gate_mulhi<<<dim3(7,rp),256,0,st>>>((const float*)z,(const float*)E,(int*)audit,(const int*)sg,(const int*)su,mg,mu,
        (const int*)silu,(const signed char*)sign,pm,ps,(signed char*)out,(unsigned long long*)counter,(byte*)aux,(const unsigned*)table,rows,rp);
    return (int)cudaGetLastError();
}

}

namespace norm_fused {
// Derived from work 240 and verified in work 244. format-S residual join + gain-free RMS norm + static A8 store
// (SPEC-S "Stores, projection and norm" and step 4, ordinary rows b=0), one CTA per row of 4096:
//   r' = clamp16(r + B(m*D, s[o]))            D = int32 GEMM dot (O or down projection), residual step 2^-8
//   S = sum r'^2 + eps(2684), tau = max(1, isqrt(S)), rho = floor(2^27/tau), a = clamp(B(r'*rho, 16), +-127)
__device__ __forceinline__ long long rsb(long long x,int k){ return k>0?((x+(1LL<<(k-1)))>>k):(k==0?x:x*(1LL<<(-k))); }
__global__ void __launch_bounds__(256) norm_high(const short* __restrict__ R,const float* __restrict__ D,const float* __restrict__ E,int* inspection,const int* __restrict__ sh,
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
        const int4 d=project4(D,E,base+4*q,inspection),s=D?*(const int4*)(sh+c0+4*q):zero;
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
extern "C" int s_norm_fused(const void* R,const void* D,const void* sh,long long m,int eps,void* Rout,void* A,int rows,void* counter,cudaStream_t st,const void* E,void* audit){
    norm_high<<<rows,256,0,st>>>((const short*)R,(const float*)D,(const float*)E,(int*)audit,(const int*)sh,m,eps,(short*)Rout,(signed char*)A,(unsigned long long*)counter);
    return (int)cudaGetLastError();
}

}

namespace qkv537 {
struct Reconstruct {
    const float* d;
    const float* e;
    int* inspection;
    __device__ __forceinline__ int operator[](int j) const {
        int x=six508(d[j],e[j]);
        if(inspection) inspection[j]=x;
        return x;
    }
};
// Derived from work 240 and verified in work 244. format-S QKV store (SPEC-S step 1-2, ordinary positions b=0) fused with the
// direct K{6,5,4}/V4 cache write. Per row (one token) from the int32 GEMM dots D[row][q 4096 | k 1024 | v 1024]:
//   x = clamp24(B(m*D, sh[o])) (step 2^-12); split-half RoPE pairs (i,i+64): B(c x - s y,15), B(s x + c y,15)
//   u = H128(sign . x) (unnormalised Sylvester, bounded int32); store clamp(B(u*rotm[h], rots[h]), Q:+-127 / K:+-(2^(kb-1)-1))
//   V = clamp(B(mv*D, sh[o]), +-7); K,V packed into the record at (request, position-1) in the cache ABI.
__device__ __forceinline__ long long rsb(long long x,int k){ return k>0?((x+(1LL<<(k-1)))>>k):(k==0?x:x*(1LL<<(-k))); }
__device__ __forceinline__ long long clampv(long long x,long long m){ return x<-m?-m:(x>m?m:x); }

// B(x*m,k) = (floor(x*(m << (33-k))/2^32) + 1) >> 1.
// The enrolment verifies each signed gain and the H128 bound from the phase table.
__device__ __forceinline__ int round_high(int x,int gain) { return (__mulhi(x,gain)+1)>>1; }
// rotate one head held as 4 lanes per thread (d = l + 32 j); returns the bounded int32 H128 outputs in y[4]
__device__ __forceinline__ void rope_h128(const Reconstruct D,long long m,const int* __restrict__ sh,int off,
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
__global__ void __launch_bounds__(256) qkv_high(const float* __restrict__ D,const float* __restrict__ E,int* inspection,long long mq,long long mk,long long mv,const int* __restrict__ sh,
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
    const size_t offset=(size_t)row*6144;
    const Reconstruct Dr{D+offset,E+offset,inspection?inspection+offset:nullptr};
    const int* cs=cosT+(size_t)p*64;const int* sn=sinT+(size_t)p*64;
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
extern "C" int s_qkv_fused537(int kb,const void* D,long long mq,long long mk,long long mv,const void* sh,const void* pos,const void* req,
        const void* cosT,const void* sinT,const void* sgq,const void* sgk,const void* rotm,const void* rots,void* Qo,void* cache,
        int rows,int Tcap,void* counter,cudaStream_t st,const void* E,void* audit){
#define QL(K) qkv_high<K><<<rows,256,0,st>>>((const float*)D,(const float*)E,(int*)audit,mq,mk,mv,(const int*)sh,(const int*)pos,(const int*)req,(const int*)cosT,\
    (const int*)sinT,(const signed char*)sgq,(const signed char*)sgk,(const long long*)rotm,(const int*)rots,(signed char*)Qo,(uint8_t*)cache,Tcap,(unsigned long long*)counter)
    if(kb!=6)return (int)cudaErrorInvalidValue;
    QL(6);
#undef QL
    return (int)cudaGetLastError();
}
}
