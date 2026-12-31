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
    dim3 grid((kp/4+127)/128,reuse?mp-2*m:mp);
    if(reuse)pack508<true><<<grid,128,0,stream>>>(src,x,lut,m,k,mp,kp);
    else pack508<false><<<grid,128,0,stream>>>(src,x,lut,m,k,mp,kp);
    TRY(cudaGetLastError());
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
