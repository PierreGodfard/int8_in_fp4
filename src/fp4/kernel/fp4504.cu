// Two concatenated 3-plane GEMMs for the six AWE terms.
// CUBLASLt TN, C and D FP32, vector scales are E4M3, never half output.
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdint>
#include <map>
#include <tuple>
#define CHECK(call) do { auto rc=(call); if(rc){fprintf(stderr,"504:%d %s status %d\n",__LINE__,#call,int(rc));return __LINE__;} } while(0)
using byte=unsigned char;

__global__ void encode_pairs(const byte* input,byte* packed,const unsigned* lut,
                             int rows,int K,int padded,int Kp) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=padded*(Kp/2)) return;
    int row=i/(Kp/2),col=i%(Kp/2);
    unsigned a=0,b=0;
    if(row<rows && 2*col<K) {
        size_t s=(size_t)row*K+2*col;
        a=__ldg(lut+input[s]);
        if(2*col+1<K)b=__ldg(lut+input[s+1]);
    }
    #pragma unroll
    for(int t=0;t<6;t++){
        size_t j=(((size_t)(t/3)*padded+row)*3+t%3)*(Kp/2)+col;
        packed[j]=((a>>(4*t))&15)|(((b>>(4*t))&15)<<4);
    }
}
extern "C" int encode504(const byte* src,byte* dst,const unsigned* lut,int r,int k,int rp,int kp,cudaStream_t stream){
    encode_pairs<<<(rp*(kp/2)+255)/256,256,0,stream>>>(src,dst,lut,r,k,rp,kp);
    CHECK(cudaGetLastError());
    return 0;
}

__global__ void combine(const float* partial,int* output,int M,int N,int Mp,int Np) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<M*N){
        size_t j=(size_t)(idx/N)*Np+idx%N;
        int a=__float2int_rn(partial[j]),b=__float2int_rn(partial[(size_t)Mp*Np+j]);
        output[idx]=(37*a-7*b)/2;
    }
}
struct Plan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{},a{},z{};
    cublasLtMatmulHeuristicResult_t algo{};
    bool ready=false;
    int prepare(cublasLtHandle_t handle,int n,int m,int k,size_t bytes,void* sw,void* sa){
        CHECK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t t=CUBLAS_OP_T;
        CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
        int mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
        CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sa,sizeof(sa)));
        CHECK(cublasLtMatrixLayoutCreate(&w,CUDA_R_4F_E2M1,k,n,k));
        CHECK(cublasLtMatrixLayoutCreate(&a,CUDA_R_4F_E2M1,k,m,k));
        CHECK(cublasLtMatrixLayoutCreate(&z,CUDA_R_32F,n,m,n));
        cublasLtMatmulPreference_t pref;
        CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
        int count=0;
        CHECK(cublasLtMatmulAlgoGetHeuristic(handle,op,w,a,z,z,pref,1,&algo,&count));
        CHECK(cublasLtMatmulPreferenceDestroy(pref));
        if(!count || algo.state!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"No FP4 FP32-output algorithm\n");return __LINE__;}
        int id=-1; size_t written=0;
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_ID,&id,sizeof(id),&written));
        // Attributes that NVIDIA's release notes tie to wrong-result bugs. One that cannot be read keeps its all-ones mark.
        uint32_t tile=0xffffffffu,stages=0xffffffffu,splitk=0xffffffffu,reduction=0xffffffffu; uint16_t cluster=0xffff;
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&tile,sizeof(tile),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_STAGES_ID,&stages,sizeof(stages),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&splitk,sizeof(splitk),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,&reduction,sizeof(reduction),&written);
        cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,&cluster,sizeof(cluster),&written);
        fprintf(stderr,"504 E2M1 TN scales=UE4M3 vec16 C=D=f32 M=%d N=%d K=%d algo=%d workspace=%zu tile=%u stages=%u splitk=%u reduction=%u cluster=%u cublasLt=%zu\n",
                m,n,k,id,algo.workspaceSize,tile,stages,splitk,reduction,(unsigned)cluster,cublasLtGetVersion());
        ready=true;
        return 0;
    }
};
// One GPU and one host submission thread per engine, immutable per-shape scales.
extern "C" int gemm504(const byte* x,const byte* w,byte* sx,byte* sw,float* tmp,int* out,
                       void* workspace,size_t bytes,int M,int N,int Mp,int Np,int Kp,cudaStream_t stream){
    static cublasLtHandle_t handle=nullptr;
    static std::map<std::tuple<int,int,int,byte*,byte*>,Plan> plans;
    if(!handle)CHECK(cublasLtCreate(&handle));
    int k=3*Kp;
    float alpha=1,beta=0;
    for(int h=0;h<2;h++){
        auto a=sx+h*((Mp+127)/128)*128*(k/16),b=sw+h*((Np+127)/128)*128*(k/16);
        auto &p=plans[{Mp,Np,k,a,b}];
        if(!p.ready)CHECK(p.prepare(handle,Np,Mp,k,bytes,b,a));
        float* o=tmp+(size_t)h*Mp*Np;
        CHECK(cublasLtMatmul(handle,p.op,&alpha,w+(size_t)h*Np*(k/2),p.w,x+(size_t)h*Mp*(k/2),p.a,
                            &beta,o,p.z,o,p.z,&p.algo.algo,workspace,bytes,stream));
    }
    combine<<<(M*N+255)/256,256,0,stream>>>(tmp,out,M,N,Mp,Np);
    CHECK(cudaGetLastError());
    return 0;
}
