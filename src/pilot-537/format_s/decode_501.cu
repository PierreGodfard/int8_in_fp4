#include "attnS.cu"

// Work 528. Format S with the same three passes, launch ABI and temporary
// record layout as 501. The tile is 256 ordinary keys of a single KV head.
// All four associated query heads are useful. No emulation of MMA fragments.
namespace d528 {
constexpr int T=256;
constexpr unsigned FULL=0xffffffffu;

__device__ __forceinline__ int mass(int peak,int score,unsigned gain9,const int* lut) {
    unsigned i=(__umulhi((unsigned)(peak-score),gain9)+1u)>>1;
    return __ldg(lut+min(i,768u));
}

__device__ __forceinline__ int dot4(unsigned a,unsigned b,int c) {
    asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(c) : "r"(a),"r"(b),"r"(c));
    return c;
}

__device__ __forceinline__ int dot2x2(unsigned u,unsigned v,unsigned b,int c) {
    // u and v each hold two signed halfwords (K0 or nonnegative 11-bit masses).
    asm("dp2a.lo.s32.s32 %0,%1,%2,%3;" : "=r"(c) : "r"(u),"r"(b),"r"(c));
    asm("dp2a.hi.s32.s32 %0,%1,%2,%3;" : "=r"(c) : "r"(v),"r"(b),"r"(c));
    return c;
}

// Shift K6 into the high six bits of a signed byte. Each product is 4x.
__device__ __forceinline__ unsigned high6(unsigned x) {
    x &= 255u;
    const unsigned y=(x*0x1001u)&0x000f000fu;
    return (y*0x1040u)&0xc0c0c0c0u;
}

__global__ void scores(const uint8_t* __restrict__ kv,const int8_t* __restrict__ Q,
                       const int16_t* __restrict__ K0,const int* pos,int cap,
                       int4* S,int4* peak,int4* bos) {
    const int bh=blockIdx.y,b=bh/8,h=bh%8,first=blockIdx.x*T,n=pos[b];
    if(first && first>=n)return;
    const int id=bh*gridDim.x+blockIdx.x;
    const int tid=threadIdx.x,w=tid/32,l=tid%32,t=l%4;
    __shared__ int maxima[8][4];
    const uint8_t* base=kv+((size_t)b*cap*8+h)*160;
    if(first==0 && w<4){
        const int8_t* q=Q+((size_t)bh*4+w)*128;
        const uint2 k=*(const uint2*)(K0+bh*128+4*l);
        int s=dot2x2(k.x,k.y,*(const unsigned*)(q+4*l),0);
        s=__reduce_add_sync(FULL,s);
        if(!l)((int*)bos)[4*bh+w]=(int)rs64(s,4);
    }

    // A team of four threads reads one 96-byte key. Each member holds
    // an independent 32-channel slice of all four queries, reused four times.
    unsigned q[4][8];
    #pragma unroll
    for(int a=0;a<4;a++){
        const uint4* p=(const uint4*)(Q+((size_t)bh*4+a)*128+32*t);
        const uint4 x=p[0],y=p[1];
        q[a][0]=x.x; q[a][1]=x.y; q[a][2]=x.z; q[a][3]=x.w;
        q[a][4]=y.x; q[a][5]=y.y; q[a][6]=y.z; q[a][7]=y.w;
    }
    int mx[4]={INT_MIN,INT_MIN,INT_MIN,INT_MIN};
    #pragma unroll
    for(int u=0;u<4;u++){
        const int off=64*u+tid/4;
        const int key=first+off;
        int c[4]={};
        if(key<n){
            const uint8_t* p=base+(size_t)key*1280;
            const uint4 lo=*(const uint4*)(p+16*t);
            const uint2 hi=*(const uint2*)(p+64+8*t);
            const unsigned L[]={lo.x,lo.y,lo.z,lo.w};
            #pragma unroll
            for(int j=0;j<4;j++){
                const unsigned x=L[j],r=(j<2?hi.x:hi.y)>>(16*(j%2));
                const unsigned e=(x<<2)&0x3c3c3c3cu,o=(x>>2)&0x3c3c3c3cu;
                const unsigned k0=prmt(e,o,0x5140)|high6(r);
                const unsigned k1=prmt(e,o,0x7362)|high6(r>>8);
                #pragma unroll
                for(int a=0;a<4;a++){
                    c[a]=dot4(k0,q[a][2*j],c[a]);
                    c[a]=dot4(k1,q[a][2*j+1],c[a]);
                }
            }
        }
        // All warp lanes join both exchanges. Width four confines each sum
        // to one valid key or to four padded zeros. Invalid teams never store.
        #pragma unroll
        for(int a=0;a<4;a++){
            c[a]+=__shfl_xor_sync(FULL,c[a],1,4);
            c[a]+=__shfl_xor_sync(FULL,c[a],2,4);
            c[a] >>= 2;  // Exactly divisible, including negative scores.
            if(key<n)mx[a]=max(mx[a],c[a]);
        }
        if(!t && key<n) S[(size_t)id*T+off]=make_int4(c[0],c[1],c[2],c[3]);
    }
    #pragma unroll
    for(int a=0;a<4;a++){
        const int m=__reduce_max_sync(FULL,mx[a]);
        if(!l) maxima[w][a]=m;
    }
    __syncthreads();
    if(tid<4){
        int m=maxima[0][tid];
        #pragma unroll
        for(int i=1;i<8;i++)m=max(m,maxima[i][tid]);
        ((int*)peak)[4*id+tid]=m;
    }
}

template<bool DP2>
__global__ void parts(const uint8_t* __restrict__ kv,const int* pos,const int* gain9,const int* lut,
                      int cap,const int4* S,const int4* peak,const int4* bos,
                      int4* sums,int4* m0,int* pv) {
    const int bh=blockIdx.y,b=bh/8,h=bh%8,n=pos[b],first=blockIdx.x*T;
    if(first && first>=n)return;
    const int id=bh*gridDim.x+blockIdx.x;
    const int tid=threadIdx.x,w=tid/32,l=tid%32;
    const bool valid=first+tid<n;
    const int4 score=valid?S[(size_t)id*T+tid]:make_int4(0,0,0,0);
    const int4 zero=bos[bh];
    const unsigned gn[]={(unsigned)gain9[4*h],(unsigned)gain9[4*h+1],
                         (unsigned)gain9[4*h+2],(unsigned)gain9[4*h+3]};
    const int s[]={score.x,score.y,score.z,score.w};
    const int s0[]={zero.x,zero.y,zero.z,zero.w};
    // Only warp zero reads the entire peak array and combines with BOS.
    __shared__ int pk[4];
    if(w==0){
        int4 p=zero;
        for(int j=l;j<(n+T-1)/T;j+=32){
            const int4 v=peak[bh*gridDim.x+j];
            p.x=max(p.x,v.x);p.y=max(p.y,v.y);p.z=max(p.z,v.z);p.w=max(p.w,v.w);
        }
        int x[]={p.x,p.y,p.z,p.w};
        #pragma unroll
        for(int a=0;a<4;a++){
            const int z=__reduce_max_sync(FULL,x[a]);
            if(!l)pk[a]=z;
        }
    }
    __syncthreads();
    __shared__ __align__(16) uint16_t weights[4][T];
    __shared__ int4 red[8][4][32];
    __shared__ int sz[8][4];
    #pragma unroll
    for(int a=0;a<4;a++){
        const int m=valid?mass(pk[a],s[a],gn[a],lut):0;
        weights[a][tid]=(uint16_t)m;
        const int z=__reduce_add_sync(FULL,m);
        if(!l)sz[w][a]=z;
        if(first==0 && tid==0)((int*)m0)[4*bh+a]=mass(pk[a],s0[a],gn[a],lut);
    }
    __syncthreads();
    if(tid<4){
        int z=0;
        #pragma unroll
        for(int i=0;i<8;i++)z+=sz[i][tid];
        ((int*)sums)[4*id+tid]=z;
    }
    // Eight warps each own 32 keys. A lane computes four adjacent V channels
    // for all heads. Four coalesced 16-bit loads give four 4-key dot vectors.
    const uint8_t* base=kv+((size_t)b*cap*8+h)*160+96;
    int lo[4][4]={},hi[4][4]={};
    #pragma unroll 4
    for(int j=0;j<8;j++){
        const int k=w*32+4*j;
        unsigned r[4];
        #pragma unroll
        for(int t=0;t<4;t++){
            const int key=first+k+t;
            r[t]=key<n ? *(const uint16_t*)(base+(size_t)key*1280+l*2) : 0u;
        }
        const unsigned x=r[0]|(r[1]<<16), y=r[2]|(r[3]<<16);
        const unsigned e=prmt(x,y,0x6420),o=prmt(x,y,0x7531);
        // Place the signed V4 nibble at the top of each byte, exactly 16x.
        const unsigned v[]={(e<<4)&0xf0f0f0f0u,e&0xf0f0f0f0u,
                            (o<<4)&0xf0f0f0f0u,o&0xf0f0f0f0u};
        #pragma unroll
        for(int a=0;a<4;a++){
            const uint2 m=*(const uint2*)(&weights[a][k]);
            if constexpr(DP2){
                #pragma unroll
                for(int d=0;d<4;d++)lo[a][d]=dot2x2(m.x,m.y,v[d],lo[a][d]);
            }else{
                // Mass radix 128. Both halves fit positive signed bytes.
                const unsigned u=prmt(m.x,m.y,0x6420)&0x7f7f7f7fu;
                const unsigned z=prmt(m.x>>7,m.y>>7,0x6420);
                #pragma unroll
                for(int d=0;d<4;d++){
                    lo[a][d]=dot4(u,v[d],lo[a][d]);
                    hi[a][d]=dot4(z,v[d],hi[a][d]);
                }
            }
        }
    }
    #pragma unroll
    for(int a=0;a<4;a++){
        if constexpr(!DP2){
            #pragma unroll
            for(int d=0;d<4;d++)lo[a][d]+=128*hi[a][d];
        }
        red[w][a][l]=make_int4(lo[a][0],lo[a][1],lo[a][2],lo[a][3]);
    }
    __syncthreads();
    // Each warp takes 64 consecutive outputs, each thread adds two adjacent
    // channel sums from all eight partial groups.
    const int a=tid/64,d=(tid%64)*2;
    int2 total=make_int2(0,0);
    #pragma unroll
    for(int i=0;i<8;i++){
        const int2 z=((const int2*)red[i][a])[d/2];
        total.x+=z.x;total.y+=z.y;
    }
    // Bound per tile 256*2047*128. Restore the original scratch values.
    ((int2*)pv)[(size_t)id*256+tid]=make_int2(total.x>>4,total.y>>4);
}

__global__ void finish(const int* pos,const int16_t* V0,const int* mo,const int* so,
                       int8_t* out,const int* sums,const int* m0,const int* pv,
                       int nt,unsigned long long* audit) {
    const int qh=blockIdx.x,bh=qh/4,h=qh%32,t=threadIdx.x,w=t/32,l=t%32;
    const int n=pos[bh/8],count=(n+T-1)/T;
    __shared__ unsigned R;
    __shared__ int4 red[8][32];
    if(!w){
        int z=l?0:m0[qh];
        for(int i=l;i<count;i+=32)z+=sums[4*(bh*nt+i)+qh%4];
        z=__reduce_add_sync(FULL,z);
        if(!l)R=checked_reciprocal(z,n+1,audit);
    }
    // Vector loads coalesce each tile. The worst-case chain has 8 contributions.
    int4 u=make_int4(0,0,0,0);
    #pragma unroll
    for(int j=0;j<8;j++){
        const int i=w+8*j;
        if(i<count){
            const int4 a=((const int4*)pv)[((size_t)(bh*nt+i)*4+qh%4)*32+l];
            u.x+=a.x;u.y+=a.y;u.z+=a.z;u.w+=a.w;
        }
    }
    red[w][l]=u;
    __syncthreads();
    if(t<128){
        int acc=0;
        #pragma unroll
        for(int i=0;i<8;i++)acc+=((const int*)red[i])[t];
        long long a=16LL*acc+(long long)m0[qh]*V0[bh*128+t];
        long long y=rs64(rs64(a*R,23)*mo[h],so[h]);
        out[qh*128+t]=y>127?127:(y< -127?-127:y);
        record_clips(audit,y>127 || y< -127);
    }
}
} // namespace d528

#define LONG528_ARGS const uint8_t* kv,const int8_t* q,const int16_t* k0,const int16_t* v0, \
        const int* gain9,const int* lut,const int* mo,const int* so,int8_t* out,const int* pos, \
        int b,int cap,int4* tmp,unsigned long long* audit,cudaStream_t st

template<bool DP2>
static int run528(LONG528_ARGS) {
    using namespace d528;
    if(cap<1||cap>16384||b<1||!tmp)return -1;
    const int nt=(cap+T-1)/T,blocks=b*8*nt;
    int4 *p=tmp+blocks*T, *z=p+blocks, *s0=z+blocks, *m0=s0+b*8;
    int* pv=(int*)(m0+b*8);
    dim3 grid(nt,b*8);
    scores<<<grid,256,0,st>>>(kv,q,k0,pos,cap,tmp,p,s0);
    parts<DP2><<<grid,256,0,st>>>(kv,pos,gain9,lut,cap,tmp,p,s0,z,m0,pv);
    finish<<<b*32,256,0,st>>>(pos,v0,mo,so,out,(int*)z,(int*)m0,pv,nt,audit);
    return cudaGetLastError();
}

extern "C" int s_long501(LONG528_ARGS) {
    return run528<true>(kv,q,k0,v0,gain9,lut,mo,so,out,pos,b,cap,tmp,audit,st);
}
extern "C" int s_long528_dp4a(LONG528_ARGS) {
    return run528<false>(kv,q,k0,v0,gain9,lut,mo,so,out,pos,b,cap,tmp,audit,st);
}
#undef LONG528_ARGS
