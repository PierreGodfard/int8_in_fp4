#include "attnS.cu"

// Scratch contains MMA-ready operands, in blocks of 32 keys, shared across
// query tiles and both score passes. Each block has 8 K and 8 V fragments.
// Only keys already written by the caller are read. Tail elements are zero.
// One warp packs two 16-key tiles and a separate warp transposes the values.
__global__ void make_tiles(const uint8_t* __restrict__ cache, int4* __restrict__ tiles,
                           int cap, int width, const int* starts, int stride) {
    constexpr int KB=6, HB=32;
    const int bh=blockIdx.y,b=bh/8,h=bh%8,ks=blockIdx.x;
    const int n=width+(starts ? starts[b*width]-1 : 0);
    if (ks*32>=n) return;
    const int l=threadIdx.x%32,g=l/4,t=l%4;
    const size_t step=8*160;
    const uint8_t* base=cache+((size_t)b*cap*8+h)*160;
    int4* out=tiles+((size_t)bh*stride+ks)*512;
    if (threadIdx.x<32) {
        #pragma unroll
        for(int half=0;half<2;half++){
            int tile16=2*ks+half;
            const int r0=tile16*16+g,r1=r0+8;
            int4 L0=make_int4(0,0,0,0),L1=L0;uint2 H0=make_uint2(0,0),H1=H0;
            if(r0<n){const uint8_t* p=base+(size_t)r0*step;L0=*(const int4*)(p+16*t);
                if(KB==6)H0=*(const uint2*)(p+64+8*t); if(KB==5)H0.x=*(const unsigned*)(p+64+4*t);}
            if(r1<n){const uint8_t* p=base+(size_t)r1*step;L1=*(const int4*)(p+16*t);
                if(KB==6)H1=*(const uint2*)(p+64+8*t); if(KB==5)H1.x=*(const unsigned*)(p+64+4*t);}
            const unsigned w0[4]={(unsigned)L0.x,(unsigned)L0.y,(unsigned)L0.z,(unsigned)L0.w};
            const unsigned w1[4]={(unsigned)L1.x,(unsigned)L1.y,(unsigned)L1.z,(unsigned)L1.w};
            #pragma unroll
            for(int ch=0;ch<4;ch++){
                unsigned e0=w0[ch]&0x0F0F0F0Fu,o0=(w0[ch]>>4)&0x0F0F0F0Fu,e1=w1[ch]&0x0F0F0F0Fu,o1=(w1[ch]>>4)&0x0F0F0F0Fu;
                unsigned ax=prmt(e0,o0,0x5140),az=prmt(e0,o0,0x7362),ay=prmt(e1,o1,0x5140),aw=prmt(e1,o1,0x7362);
                if(KB==6){
                    unsigned h0=(ch<2?H0.x:H0.y)>>(16*(ch&1)),h1=(ch<2?H1.x:H1.y)>>(16*(ch&1));
                    ax|=spread2(h0&0xFF);az|=spread2((h0>>8)&0xFF);ay|=spread2(h1&0xFF);aw|=spread2((h1>>8)&0xFF);
                }
                if(KB==5){
                    unsigned h0=H0.x>>(8*ch),h1=H1.x>>(8*ch);
                    ax|=spread1(h0&0xF);az|=spread1((h0>>4)&0xF);ay|=spread1(h1&0xF);aw|=spread1((h1>>4)&0xF);
                }
                int4 a=make_int4((int)sextk<KB>(ax),(int)sextk<KB>(ay),(int)sextk<KB>(az),(int)sextk<KB>(aw));
                out[(half*4+ch)*32+l]=a;
            }
        }
    } else {
        uint2 v[8];
        #pragma unroll
        for(int i=0;i<8;i++){
            const int key=ks*32+(16*(i/4)+8*((i/2)%2)+2*t+(i%2));
            v[i]=key<n?*(const uint2*)(base+(size_t)key*step+64+HB+8*g):make_uint2(0,0);
        }
        #pragma unroll
        for(int half=0;half<2;half++){
            unsigned Te[2][4],To[2][4];
            #pragma unroll
            for(int s=0;s<2;s++){
                unsigned x0=half?v[4*s].y:v[4*s].x,x1=half?v[4*s+1].y:v[4*s+1].x,
                         x2=half?v[4*s+2].y:v[4*s+2].x,x3=half?v[4*s+3].y:v[4*s+3].x;
                tr4(x0&0x0F0F0F0Fu,x1&0x0F0F0F0Fu,x2&0x0F0F0F0Fu,x3&0x0F0F0F0Fu,Te[s]);
                tr4((x0>>4)&0x0F0F0F0Fu,(x1>>4)&0x0F0F0F0Fu,(x2>>4)&0x0F0F0F0Fu,(x3>>4)&0x0F0F0F0Fu,To[s]);
            }
            #pragma unroll
            for(int jj=0;jj<4;jj++){
                int4 a=make_int4((int)sext4(Te[0][jj]),(int)sext4(To[0][jj]),(int)sext4(Te[1][jj]),(int)sext4(To[1][jj]));
                out[(8+4*half+jj)*32+l]=a;
            }
        }
    }
}

// Appended to the v1 tile packer with a new permutation of the value rows.
// MMA A holds 16 queries (four positions, each with four grouped heads).
// Scores in C feed the next A in key order [2t,2t+1,2t+8,2t+9] per lane.
namespace p501 {
constexpr int NW=4, KEEP=64;
__device__ __forceinline__ int weight(int score,int mx,unsigned gain,const int* lut) {
    unsigned i=(__umulhi((unsigned)(mx-score),gain)+1u)>>1;
    return __ldg(lut+min(i,768u));
}
template<bool FULL>
__global__ void __launch_bounds__(32*NW) attend(
        const int4* tiles,const int8_t* Q,const int16_t* K0,const int16_t* V0,
        const int* gain9,const int* lut,const int* Mo,const int* So,int8_t* O,
        int stride,int width,const int* starts,unsigned long long* counter,
        int4* scratch,int start_warp,int total) {
    const int w=threadIdx.x/32,l=threadIdx.x%32,t=l%4,g=l/4;
    const int local=blockIdx.x*NW+w,warp=start_warp+local;
    if(warp>=total)return;
    const int per=(width+3)/4,bh=warp/per,b=bh/8,h=bh%8;
    const int first=(warp%per)*4,off=starts?starts[b*width]-1:0;
    const int n=off+min(first+4,width),qh=h*4+g%4;
    const int row=first+g/4;
    const int4* fr=tiles+(size_t)bh*stride*512;
    __shared__ int4 cache[FULL?1:NW*(KEEP/8)*32];
    int4* cached=FULL?scratch+(size_t)local*stride*128+l:cache+w*(KEEP/8)*32+l;
    int4 qf[4];
    int words[2][8]={},s0[2]={};
    #pragma unroll
    for(int a=0;a<2;a++){
        const int r=row+2*a;
        if(r<width){
            const int8_t* q=Q+(((size_t)b*width+r)*32+qh)*128+32*t;
            const int16_t* k=K0+(size_t)bh*128+32*t;
            const int4 qa=((const int4*)q)[0],qb=((const int4*)q)[1];
            words[a][0]=qa.x;words[a][1]=qa.y;words[a][2]=qa.z;words[a][3]=qa.w;
            words[a][4]=qb.x;words[a][5]=qb.y;words[a][6]=qb.z;words[a][7]=qb.w;
            #pragma unroll
            for(int i=0;i<32;i++)s0[a]+=q[i]*(int)k[i];
        }
        s0[a]+=__shfl_xor_sync(0xffffffff,s0[a],1);
        s0[a]+=__shfl_xor_sync(0xffffffff,s0[a],2);
        s0[a]=(int)rs64(s0[a],4);
    }
    #pragma unroll
    for(int j=0;j<4;j++)qf[j]=make_int4(words[0][2*j],words[1][2*j],words[0][2*j+1],words[1][2*j+1]);
    auto dot=[&](int i,int4& c,int4& d){
        const int4* k=fr+(i>>1)*512+(i&1)*128+l;
        c=make_int4(0,0,0,0);d=c;
        #pragma unroll
        for(int j=0;j<4;j++){
            int4 x=k[j*32];
            mma8(c,qf[j],x.x,x.z);
            mma8(d,qf[j],x.y,x.w);
        }
    };
    const unsigned gain=(unsigned)__ldg(gain9+qh);
    int mx[2]={s0[0],s0[1]};
    // Include both halves of the last 32-key block. The packer zeroes tails.
    const int pairs=(n+31)/32;
    const int saved=FULL?2*pairs:min(KEEP/16,2*pairs);
    for(int i=0;i<2*pairs;i++){
        int4 c,d;dot(i,c,d);
        if(FULL||i<saved){cached[64*i]=c;cached[64*i+32]=d;}
        #pragma unroll
        for(int a=0;a<2;a++){
            int limit=row+2*a+1+off-(16*i+2*t);
            int v=mx[a];
            if(limit>0)v=max(v,a?c.z:c.x);
            if(limit>1)v=max(v,a?c.w:c.y);
            if(limit>8)v=max(v,a?d.z:d.x);
            if(limit>9)v=max(v,a?d.w:d.y);
            mx[a]=v;
        }
    }
    __syncwarp();
    #pragma unroll
    for(int a=0;a<2;a++){
        mx[a]=max(mx[a],__shfl_xor_sync(0xffffffff,mx[a],1));
        mx[a]=max(mx[a],__shfl_xor_sync(0xffffffff,mx[a],2));
    }
    int z[2]={};
    int4 lo[16],hi[16];
    #pragma unroll
    for(int j=0;j<16;j++){lo[j]=make_int4(0,0,0,0);hi[j]=lo[j];}
    for(int k=0;k<pairs;k++){
        int4 ml,mh;
        #pragma unroll
        for(int half=0;half<2;half++){
            int i=2*k+half;
            int4 c,d;
            if(FULL||i<saved){c=cached[64*i];d=cached[64*i+32];}
            else dot(i,c,d);
            #pragma unroll
            for(int a=0;a<2;a++){
                int limit=row+2*a+1+off-(16*i+2*t);
                int x=limit>0?weight(a?c.z:c.x,mx[a],gain,lut):0;
                int y=limit>1?weight(a?c.w:c.y,mx[a],gain,lut):0;
                int u=limit>8?weight(a?d.z:d.x,mx[a],gain,lut):0;
                int v=limit>9?weight(a?d.w:d.y,mx[a],gain,lut):0;
                z[a]+=x+y+u+v;
                unsigned xy=x|(y<<16),uv=u|(v<<16);
                ((int*)&ml)[2*half+a]=prmt(xy,uv,0x6420)&0x7f7f7f7fu;
                ((int*)&mh)[2*half+a]=prmt(xy>>7,uv>>7,0x6420);
            }
        }
        #pragma unroll
        for(int j=0;j<8;j++){
            int4 a=fr[k*512+(8+j)*32+l];
            mma8(lo[2*j],ml,a.x,a.z);mma8(hi[2*j],mh,a.x,a.z);
            mma8(lo[2*j+1],ml,a.y,a.w);mma8(hi[2*j+1],mh,a.y,a.w);
        }
    }
    int clips=0;
    #pragma unroll
    for(int a=0;a<2;a++){
        int sum=z[a];
        sum+=__shfl_xor_sync(0xffffffff,sum,1);
        sum+=__shfl_xor_sync(0xffffffff,sum,2);
        const int r=row+2*a;
        if(r>=width)continue;
        const int m=weight(s0[a],mx[a],gain,lut);
        const long long R=checked_reciprocal(sum+m,off+r+2,counter);
        const long long mo=Mo[qh];const int so=So[qh];
        int8_t* dst=O+(((size_t)b*width+r)*32+qh)*128;
        #pragma unroll
        for(int e=0;e<2;e++){
            int4 result;
            #pragma unroll
            for(int j=0;j<16;j++){
                int d=16*(2*t+e)+j;
                int v=((int*)&lo[j])[2*a+e]+128*((int*)&hi[j])[2*a+e];
                long long num=16LL*v+(long long)m*V0[bh*128+d];
                long long y=rs64(rs64(num*R,23)*mo,so);
                clips+=(y>127||y< -127);
                ((int8_t*)&result)[j]=y>127?127:(y< -127?-127:y);
            }
            *(int4*)(dst+16*(2*t+e))=result;
        }
    }
    record_clips(counter,clips);
}
}

extern "C" int s_pre501(const uint8_t* kv,const int8_t* q,const int16_t* k0,const int16_t* v0,
        const int* gain9,const int* lut,const int* mo,const int* so,int8_t* out,
        int b,int cap,int width,const int* starts,int4* tiles,unsigned long long* audit,
        int4* scratch,int slots,cudaStream_t st){
    using namespace p501;
    if(width<1||width>cap||cap>16384||b<1||b>8||!tiles|| (scratch && slots<NW))return -1;
    int stride=(cap+31)/32;
    make_tiles<<<dim3(starts?stride:(width+31)/32,b*8),64,0,st>>>(kv,tiles,cap,width,starts,stride);
    int count=b*8*((width+3)/4);
    if(scratch){
        slots=slots/NW*NW;
        for(int start=0;start<count;start+=slots){
            int nw=min(slots,count-start);
            attend<true><<<(nw+NW-1)/NW,32*NW,0,st>>>(tiles,q,k0,v0,gain9,lut,mo,so,out,stride,width,starts,audit,scratch,start,count);
        }
    }else{
        attend<false><<<(count+NW-1)/NW,32*NW,0,st>>>(tiles,q,k0,v0,gain9,lut,mo,so,out,stride,width,starts,audit,nullptr,0,count);
    }
    return cudaGetLastError();
}
