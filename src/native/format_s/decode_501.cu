#include "attnS.cu"

// Keep the packed ABI. Each block handles a 256-key slice of one KV head.
// QK and PV use m16n8k32 with four useful columns instead of a 16-column tile.
namespace d501 {
constexpr int T=256;
__device__ __forceinline__ int mass(int peak,int score,unsigned gain9,const int* lut) {
    unsigned i=(__umulhi((unsigned)(peak-score),gain9)+1u)>>1;
    return __ldg(lut+min(i,768u));
}

__global__ void scores(const uint8_t* kv,const int8_t* Q,const int16_t* K0,
                       const int* pos,int cap,int4* S,int4* peak,int4* bos) {
    const int bh=blockIdx.y,b=bh/8,h=bh%8,first=blockIdx.x*T,n=pos[b];
    if(first && first>=n)return;
    const int id=bh*gridDim.x+blockIdx.x;
    const int tid=threadIdx.x,w=tid/32,l=tid%32,g=l/4,t=l%4;
    __shared__ int maxima[8][4];
    const uint8_t* base=kv+((size_t)b*cap*8+h)*160;
    if(first==0 && w<4){
        const int8_t* q=Q+((size_t)bh*4+w)*128;
        int s=0;
        #pragma unroll
        for(int i=0;i<4;i++) s+=q[4*l+i]*(int)K0[bh*128+4*l+i];
        #pragma unroll
        for(int i=16;i;i>>=1)s+=__shfl_xor_sync(0xffffffff,s,i);
        if(!l)((int*)bos)[4*bh+w]=(int)rs64(s,4);
    }
    const int4* qp=(const int4*)(Q+((size_t)bh*4+(g&3))*128+32*t);
    const int4 qa=qp[0],qb=qp[1];
    const int qf[]={qa.x,qa.y,qa.z,qa.w,qb.x,qb.y,qb.z,qb.w};
    int mx=INT_MIN,my=INT_MIN;
    #pragma unroll
    for(int u=0;u<2;u++){
        const int r=first+16*(w+8*u)+g;
        if(first+16*(w+8*u)>=n)break;
        int4 L[2]; uint2 H[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=r+8*j;
            L[j]=make_int4(0,0,0,0);H[j]=make_uint2(0,0);
            if(k<n){
                auto p=base+(size_t)k*1280;
                L[j]=*(const int4*)(p+16*t); H[j]=*(const uint2*)(p+64+8*t);
            }
        }
        int4 c=make_int4(0,0,0,0);
        #pragma unroll
        for(int ch=0;ch<4;ch++){
            unsigned a[4];
            #pragma unroll
            for(int j=0;j<2;j++){
                unsigned v=((unsigned*)&L[j])[ch];
                unsigned hi=(ch<2?H[j].x:H[j].y)>>(16*(ch&1));
                unsigned ev=v&0x0f0f0f0f,od=(v>>4)&0x0f0f0f0f;
                a[j]=sextk<6>(prmt(ev,od,0x5140)|spread2(hi&255u));
                a[j+2]=sextk<6>(prmt(ev,od,0x7362)|spread2((hi>>8)&255u));
            }
            mma8(c,make_int4(a[0],a[1],a[2],a[3]),qf[2*ch],qf[2*ch+1]);
        }
        if(t<2){
            if(r<n){
                ((int2*)S)[2*((size_t)id*T+r-first)+t]=make_int2(c.x,c.y);
                mx=max(mx,c.x);my=max(my,c.y);
            }
            if(r+8<n){
                ((int2*)S)[2*((size_t)id*T+r+8-first)+t]=make_int2(c.z,c.w);
                mx=max(mx,c.z);my=max(my,c.w);
            }
        }
    }
    #pragma unroll
    for(int i=4;i<=16;i*=2){
        mx=max(mx,__shfl_xor_sync(0xffffffff,mx,i));
        my=max(my,__shfl_xor_sync(0xffffffff,my,i));
    }
    if(l<2){maxima[w][2*l]=mx;maxima[w][2*l+1]=my;}
    __syncthreads();
    if(tid<4){
        int m=maxima[0][tid];
        #pragma unroll
        for(int i=1;i<8;i++)m=max(m,maxima[i][tid]);
        ((int*)peak)[4*id+tid]=m;
    }
}

__global__ void parts(const uint8_t* kv,const int* pos,const int* gain9,const int* lut,
                      int cap,const int4* S,const int4* peak,const int4* bos,
                      int4* sums,int4* m0,int* pv) {
    const int bh=blockIdx.y,b=bh/8,h=bh%8,n=pos[b],first=blockIdx.x*T;
    if(first && first>=n)return;
    const int id=bh*gridDim.x+blockIdx.x;
    const int tid=threadIdx.x,w=tid/32,l=tid%32,g=l/4,t=l%4;
    const int4 zero=bos[bh];
    int4 p=zero;
    for(int j=l;j<(n+T-1)/T;j+=32){
        int4 v=peak[bh*gridDim.x+j];
        p.x=max(p.x,v.x);p.y=max(p.y,v.y);p.z=max(p.z,v.z);p.w=max(p.w,v.w);
    }
    #pragma unroll
    for(int i=16;i;i/=2){
        p.x=max(p.x,__shfl_xor_sync(0xffffffff,p.x,i));
        p.y=max(p.y,__shfl_xor_sync(0xffffffff,p.y,i));
        p.z=max(p.z,__shfl_xor_sync(0xffffffff,p.z,i));
        p.w=max(p.w,__shfl_xor_sync(0xffffffff,p.w,i));
    }
    __shared__ __align__(16) uint16_t weights[4][T];
    __shared__ int red[4][4][128],sz[4][4];
    int z[4]={};
    #pragma unroll
    for(int i=tid;i<T;i+=128){
        const bool valid=first+i<n;
        const int4 s=valid?S[(size_t)id*T+i]:p;
        #pragma unroll
        for(int a=0;a<4;a++){
            const unsigned gn=__ldg(gain9+4*h+a);
            int m=valid?mass(((int*)&p)[a],((const int*)&s)[a],gn,lut):0;
            weights[a][i]=m;z[a]+=m;
        }
    }
    #pragma unroll
    for(int a=0;a<4;a++){
        #pragma unroll
        for(int j=16;j;j/=2)z[a]+=__shfl_xor_sync(0xffffffff,z[a],j);
        if(!l)sz[w][a]=z[a];
        if(!first && !tid)((int*)m0)[4*bh+a]=mass(((int*)&p)[a],((const int*)&zero)[a],gain9[4*h+a],lut);
    }
    __syncthreads();
    if(tid<4)((int*)sums)[4*id+tid]=sz[0][tid]+sz[1][tid]+sz[2][tid]+sz[3][tid];
    int4 lo[8],hi[8];
    #pragma unroll
    for(int j=0;j<8;j++){lo[j]=make_int4(0,0,0,0);hi[j]=lo[j];}
    const uint8_t* base=kv+((size_t)b*cap*8+h)*160+96;
    #pragma unroll
    for(int i=0;i<2;i++){
        int k=32*(w+4*i);
        if(first+k>=n)break;
        uint2 v[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            int key=first+k+4*t+(j&3)+16*(j>>2);
            v[j]=key<n?*(const uint2*)(base+(size_t)key*1280+8*g):make_uint2(0,0);
        }
        unsigned ml[2],mh[2];
        #pragma unroll
        for(int j=0;j<2;j++){
            uint2 u=*(const uint2*)&weights[g&3][k+16*j+4*t];
            ml[j]=prmt(u.x,u.y,0x6420)&0x7f7f7f7fu;
            mh[j]=prmt(u.x>>7,u.y>>7,0x6420);
        }
        #pragma unroll
        for(int half=0;half<2;half++){
            unsigned E[2][4],O[2][4];
            #pragma unroll
            for(int s=0;s<2;s++){
                unsigned x[4],y[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    unsigned a=half?v[4*s+j].y:v[4*s+j].x;
                    x[j]=a&0x0f0f0f0f;y[j]=(a>>4)&0x0f0f0f0f;
                }
                tr4(x[0],x[1],x[2],x[3],E[s]);tr4(y[0],y[1],y[2],y[3],O[s]);
            }
            #pragma unroll
            for(int j=0;j<4;j++){
                int4 a=make_int4(sext4(E[0][j]),sext4(O[0][j]),sext4(E[1][j]),sext4(O[1][j]));
                mma8(lo[4*half+j],a,ml[0],ml[1]);mma8(hi[4*half+j],a,mh[0],mh[1]);
            }
        }
    }
    if(t<2){
        #pragma unroll
        for(int j=0;j<8;j++){
            int d=16*g+2*j;
            red[w][2*t][d]=lo[j].x+128*hi[j].x;
            red[w][2*t+1][d]=lo[j].y+128*hi[j].y;
            red[w][2*t][d+1]=lo[j].z+128*hi[j].z;
            red[w][2*t+1][d+1]=lo[j].w+128*hi[j].w;
        }
    }
    __syncthreads();
    #pragma unroll
    for(int a=0;a<4;a++)
        pv[((size_t)id*4+a)*128+tid]=red[0][a][tid]+red[1][a][tid]+red[2][a][tid]+red[3][a][tid];
}

__global__ void finish(const int* pos,const int16_t* V0,const int* mo,const int* so,
                       int8_t* out,const int* sums,const int* m0,const int* pv,
                       int nt,unsigned long long* audit) {
    int qh=blockIdx.x,bh=qh/4,h=qh%32,d=threadIdx.x;
    int n=pos[bh/8],count=(n+T-1)/T;
    __shared__ unsigned R;
    if(d<32){
        int z=d?0:m0[qh];
        for(int i=d;i<count;i+=32)z+=sums[4*(bh*nt+i)+qh%4];
        for(int step=16;step;step>>=1)z+=__shfl_xor_sync(0xffffffff,z,step);
        if(!d)R=checked_reciprocal(z,n+1,audit);
    }
    int acc=0;
    for(int i=0;i<count;i++)acc+=pv[((size_t)(bh*nt+i)*4+qh%4)*128+d];
    __syncthreads();
    long long a=16LL*acc+(long long)m0[qh]*V0[bh*128+d];
    long long y=rs64(rs64(a*R,23)*mo[h],so[h]);
    out[qh*128+d]=y>127?127:(y< -127?-127:y);
    record_clips(audit,y>127 || y< -127);
}
} // namespace

extern "C" int s_long501(const uint8_t* kv,const int8_t* q,const int16_t* k0,const int16_t* v0,
        const int* gain9,const int* lut,const int* mo,const int* so,int8_t* out,const int* pos,
        int b,int cap,int4* tmp,unsigned long long* audit,cudaStream_t st) {
    using namespace d501;
    if(cap<1||cap>16384||b<1||!tmp)return -1;
    const int nt=(cap+T-1)/T,blocks=b*8*nt;
    int4 *p=tmp+blocks*T, *z=p+blocks, *s0=z+blocks, *m0=s0+b*8;
    int* pv=(int*)(m0+b*8);
    dim3 grid(nt,b*8);
    scores<<<grid,256,0,st>>>(kv,q,k0,pos,cap,tmp,p,s0);
    parts<<<grid,128,0,st>>>(kv,pos,gain9,lut,cap,tmp,p,s0,z,m0,pv);
    finish<<<b*32,128,0,st>>>(pos,v0,mo,so,out,(int*)z,(int*)m0,pv,nt,audit);
    return cudaGetLastError();
}
