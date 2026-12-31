// Work 240 (Opus, unreviewed by GPT): format-S decode attention on a packed K{6,5,4}/V4 cache.
// Cache ABI (KERNEL-CHOICES.md, work 239): records [request][token-1][KV head][RB bytes], RB = 64 (K low
// nibbles, even lane low) + HB (K6: 32 bytes of 4x2 bits; K5: 16 bytes of 8x1 bit; K4: 0) + 64 (V nibbles).
// Position zero: K0,V0 signed int16 [request][KV head][128], step ordinary/16.
// Arithmetic (K3,K4 of KERNEL-CHOICES): s = Q.K (int), s0 = rs(Q.K0,4); m = max; g = rs(d*C*2^class,24);
// mass = LUT[g] (g<768) else 0; Z = sum mass; R = floor(2^31/Z); num = sum mass*16*V + mass0*V0;
// y = rs(num*R,23) (units V step/4096); o = clip(rs(y*Mo,So),+-127) int8.
#include <cuda_runtime.h>
#include <stdint.h>
#include <limits.h>
#include "audit.cuh"

// Map m16n8k{16,32} fragment registers to ordinary packed-byte dot products.
// Each 4-lane subgroup owns two A rows. Each lane needs two columns of B.
namespace fallback525 {
template<int type>
__device__ __forceinline__ int dot(unsigned a,unsigned b,int c) {
    int z;
    if constexpr (type==0)
        asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(z):"r"(a),"r"(b),"r"(c));
    else if constexpr (type==1)
        asm("dp4a.u32.u32 %0,%1,%2,%3;":"=r"(z):"r"(a),"r"(b),"r"(c));
    else
        asm("dp4a.u32.s32 %0,%1,%2,%3;":"=r"(z):"r"(a),"r"(b),"r"(c));
    return z;
}
template<int type>
__device__ __forceinline__ void halfdot(int4 &c,int a0,int a1,int b) {
    unsigned lane;
    asm("mov.u32 %0, %%laneid;":"=r"(lane));
    #pragma unroll
    for (int j=0;j<4;++j) {
        unsigned u=__shfl_sync(0xffffffffu,a0,j,4);
        unsigned v=__shfl_sync(0xffffffffu,a1,j,4);
        int src=(lane%4)*8+j;
        unsigned x=__shfl_sync(0xffffffffu,b,src);
        unsigned y=__shfl_sync(0xffffffffu,b,src+4);
        c.x=dot<type>(u,x,c.x); c.y=dot<type>(u,y,c.y);
        c.z=dot<type>(v,x,c.z); c.w=dot<type>(v,y,c.w);
    }
}
template<int type>
__device__ __forceinline__ void tile(int4 &c,int4 a,int b0,int b1) {
    halfdot<type>(c,a.x,a.y,b0); halfdot<type>(c,a.z,a.w,b1);
}
}
__device__ __forceinline__ void mma8(int4 &c,int4 a,int b0,int b1) {
    fallback525::tile<0>(c,a,b0,b1);
}
__device__ __forceinline__ void mma_uu32(int4 &c,int4 a,int b0,int b1) {
    fallback525::tile<1>(c,a,b0,b1);
}
__device__ __forceinline__ void mma_us32(int4 &c,int4 a,int b0,int b1) {
    fallback525::tile<2>(c,a,b0,b1);
}
__device__ __forceinline__ void mma_uu16(int4 &c,unsigned a0,unsigned a1,int b0) {
    fallback525::halfdot<1>(c,a0,a1,b0);
}

__device__ __forceinline__ long long rs64(long long x,int k){
    return k>0 ? ((x + (1LL<<(k-1)))>>k) : (k==0?x:x*(1LL<<(-k)));
}
__device__ __forceinline__ unsigned prmt(unsigned a,unsigned b,unsigned s){ return __byte_perm(a,b,s); }
template<int KB> __device__ __forceinline__ unsigned sextk(unsigned v){
    if(KB==6) return v | ((v & 0x20202020u)*6u);
    if(KB==5) return v | ((v & 0x10101010u)*14u);
    return v | ((v & 0x08080808u)*30u);
}
__device__ __forceinline__ unsigned sext4(unsigned v){ return v | ((v & 0x08080808u)*30u); }
__device__ __forceinline__ unsigned spread2(unsigned b){ // 4 fields of 2 bits -> bits 4-5 of bytes 0..3
    return ((b&0x03u)<<4)|((b&0x0Cu)<<10)|((b&0x30u)<<16)|((b&0xC0u)<<22);
}
__device__ __forceinline__ unsigned spread1(unsigned n){ // 4 bits -> bit 4 of bytes 0..3
    return ((n&1u)<<4)|((n&2u)<<11)|((n&4u)<<18)|((n&8u)<<25);
}
__device__ __forceinline__ void tr4(unsigned e0,unsigned e1,unsigned e2,unsigned e3,unsigned T[4]){
    unsigned a=prmt(e0,e1,0x5140),b=prmt(e0,e1,0x7362),c=prmt(e2,e3,0x5140),d=prmt(e2,e3,0x7362);
    T[0]=prmt(a,c,0x5410);T[1]=prmt(a,c,0x7632);T[2]=prmt(b,d,0x5410);T[3]=prmt(b,d,0x7632);
}

template<int KB> struct Rec { static constexpr int HB = KB==6?32:(KB==5?16:0); static constexpr int RB = 128+HB; };

template<int KB,int NW,int PF>
__global__ void __launch_bounds__(NW*32) decodeS(const uint8_t* __restrict__ cache,const int8_t* __restrict__ Q,
        const int16_t* __restrict__ K0,const int16_t* __restrict__ V0,const int* __restrict__ cls,
        const int* __restrict__ lut,const int* __restrict__ Mo,const int* __restrict__ So,int8_t* __restrict__ O,
        int Tcap,const int* pos,long long C,unsigned long long* counter)
{
    const int n=pos[0]; int clips=0;
    constexpr int HB=Rec<KB>::HB, RB=Rec<KB>::RB;
    const int bh=blockIdx.x,b=bh>>3,h=bh&7;
    const int tid=threadIdx.x,w=tid>>5,l=tid&31,g=l>>2,t=l&3;
    __shared__ int S[4][1024];
    __shared__ __align__(16) unsigned char Mlo[4][1056],Mhi[4][1056];
    __shared__ int red[4][128];
    __shared__ int smax[4],sZ[4],s0[4],m0[4];
    const uint8_t* base=cache+((size_t)b*Tcap*8+h)*RB;
    const size_t step=(size_t)8*RB;
    for(int i=tid;i<512;i+=NW*32)(&red[0][0])[i]=0;
    if(w<4){ // position-zero score, head w
        const int8_t* q=Q+((size_t)bh*4+w)*128;const int16_t* k0=K0+(size_t)bh*128;
        int acc=0;
        #pragma unroll
        for(int i=0;i<4;i++)acc+=(int)q[4*l+i]*(int)k0[4*l+i];
        #pragma unroll
        for(int s=16;s;s>>=1)acc+=__shfl_xor_sync(0xffffffffu,acc,s);
        if(!l){int v=(int)rs64(acc,4);s0[w]=v;smax[w]=v;sZ[w]=0;}
    }
    const int4* qp=(const int4*)(Q+((size_t)bh*4+(g&3))*128+32*t);
    const int4 qa=qp[0],qb=qp[1];
    const int qf[8]={qa.x,qa.y,qa.z,qa.w,qb.x,qb.y,qb.z,qb.w};
    __syncthreads();
    int mx0=INT_MIN,mx1=INT_MIN;
    auto kload=[&](int tile,int4& L0,int4& L1,uint2& H0,uint2& H1){
        const int r0=tile*16+g,r1=r0+8;
        L0=make_int4(0,0,0,0);L1=L0;H0=make_uint2(0,0);H1=H0;
        if(r0<n){const uint8_t* p=base+(size_t)r0*step;L0=*(const int4*)(p+16*t);
            if(KB==6)H0=*(const uint2*)(p+64+8*t); if(KB==5)H0.x=*(const unsigned*)(p+64+4*t);}
        if(r1<n){const uint8_t* p=base+(size_t)r1*step;L1=*(const int4*)(p+16*t);
            if(KB==6)H1=*(const uint2*)(p+64+8*t); if(KB==5)H1.x=*(const unsigned*)(p+64+4*t);}
        if(PF){ // warm L2 with this key's V bytes for pass 2
            const int r=t<2?r0:r1;
            if(r<n){const uint8_t* p=base+(size_t)r*step+64+HB+32*(t&1);
                asm volatile("prefetch.global.L2 [%0];"::"l"(p));
                if(KB==5 && (t&1))asm volatile("prefetch.global.L2 [%0];"::"l"(p+31));}
        }
    };
    int4 nL0,nL1;uint2 nH0,nH1;
    if(w*16<n)kload(w,nL0,nL1,nH0,nH1);
    for(int tile=w;tile*16<n;tile+=NW){
        const int r0=tile*16+g,r1=r0+8;
        const int4 L0=nL0,L1=nL1;const uint2 H0=nH0,H1=nH1;
        if((tile+NW)*16<n)kload(tile+NW,nL0,nL1,nH0,nH1);
        const unsigned w0[4]={(unsigned)L0.x,(unsigned)L0.y,(unsigned)L0.z,(unsigned)L0.w};
        const unsigned w1[4]={(unsigned)L1.x,(unsigned)L1.y,(unsigned)L1.z,(unsigned)L1.w};
        int4 c=make_int4(0,0,0,0);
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
            mma8(c,a,qf[2*ch],qf[2*ch+1]);
        }
        if(t<2){
            if(r0<n){S[2*t][r0]=c.x;S[2*t+1][r0]=c.y;mx0=max(mx0,c.x);mx1=max(mx1,c.y);}
            if(r1<n){S[2*t][r1]=c.z;S[2*t+1][r1]=c.w;mx0=max(mx0,c.z);mx1=max(mx1,c.w);}
        }
    }
    if(t<2){atomicMax(&smax[2*t],mx0);atomicMax(&smax[2*t+1],mx1);}
    __syncthreads();
    const int npad=(n+31)&~31;
    {
        int z[4]={0,0,0,0};
        for(int idx=tid;idx<4*npad;idx+=NW*32){
            const int hq=idx/npad,k=idx-hq*npad;
            int m=0;
            if(k<n){
                long long d=(long long)(smax[hq]-S[hq][k]);
                long long gg=rs64((d*C)<<__ldg(cls+h*4+hq),24);
                m=gg<768?__ldg(lut+gg):0;
            }
            Mlo[hq][k]=(unsigned char)(m&127);Mhi[hq][k]=(unsigned char)(m>>7);
            z[hq]+=m;
        }
        #pragma unroll
        for(int j=0;j<4;j++){
            int v=z[j];
            #pragma unroll
            for(int s=16;s;s>>=1)v+=__shfl_xor_sync(0xffffffffu,v,s);
            if(!l && v)atomicAdd(&sZ[j],v);
        }
        if(tid<4){
            long long d=(long long)(smax[tid]-s0[tid]);
            long long gg=rs64((d*C)<<__ldg(cls+h*4+tid),24);
            int m=gg<768?__ldg(lut+gg):0;m0[tid]=m;atomicAdd(&sZ[tid],m);
        }
    }
    __syncthreads();
    int4 al[8],ah[8];
    #pragma unroll
    for(int j=0;j<8;j++){al[j]=make_int4(0,0,0,0);ah[j]=al[j];}
    auto vload=[&](int ks,uint2* v){
        #pragma unroll
        for(int i=0;i<8;i++){
            const int key=ks*32+(i<4?4*t+i:16+4*t+i-4);
            v[i]=key<n?*(const uint2*)(base+(size_t)key*step+64+HB+8*g):make_uint2(0,0);
        }
    };
    uint2 nv[8];
    if(w*32<n)vload(w,nv);
    for(int ks=w;ks*32<n;ks+=NW){
        uint2 v[8];
        #pragma unroll
        for(int i=0;i<8;i++)v[i]=nv[i];
        if((ks+NW)*32<n)vload(ks+NW,nv);
        const int bl0=*(const int*)&Mlo[g&3][ks*32+4*t],bl1=*(const int*)&Mlo[g&3][ks*32+16+4*t];
        const int bh0=*(const int*)&Mhi[g&3][ks*32+4*t],bh1=*(const int*)&Mhi[g&3][ks*32+16+4*t];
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
                mma8(al[4*half+jj],a,bl0,bl1);mma8(ah[4*half+jj],a,bh0,bh1);
            }
        }
    }
    if(t<2){
        #pragma unroll
        for(int j=0;j<8;j++){
            atomicAdd(&red[2*t][16*g+2*j],al[j].x+128*ah[j].x);
            atomicAdd(&red[2*t+1][16*g+2*j],al[j].y+128*ah[j].y);
            atomicAdd(&red[2*t][16*g+2*j+1],al[j].z+128*ah[j].z);
            atomicAdd(&red[2*t+1][16*g+2*j+1],al[j].w+128*ah[j].w);
        }
    }
    __syncthreads();
    for(int idx=tid;idx<512;idx+=NW*32){
        const int hq=idx>>7,d=idx&127,qh=h*4+hq;
        long long num=16LL*red[hq][d]+(long long)m0[hq]*V0[(size_t)bh*128+d];
        long long R=checked_reciprocal(sZ[hq],n+1,counter);
        long long y=rs64(num*R,23);
        long long o=rs64(y*(long long)__ldg(Mo+qh),__ldg(So+qh));
        clips+=(o < -127 || o > 127);o=o>127?127:(o<-127?-127:o);
        O[((size_t)bh*4+hq)*128+d]=(int8_t)o;
    }
    record_clips(counter,clips);
}

// Pack nb requests x ntok tokens x 8 heads of K (int8 values in key range) and V (int8 in [-7,7]) into records
// at token positions tok0.. of a cache with capacity Tcap (record index = token-1 for ordinary tokens).
template<int KB>
__global__ void packS(const int8_t* __restrict__ Kv,const int8_t* __restrict__ Vv,uint8_t* __restrict__ cache,
                      int nb,int ntok,int tok0,int Tcap){
    constexpr int HB=Rec<KB>::HB,RB=Rec<KB>::RB;
    const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    const long long total=(long long)nb*ntok*8*RB;
    if(i>=total)return;
    const int j=(int)(i%RB);const long long r=i/RB; // r = (b*ntok+tk)*8+h
    const int hh=(int)(r%8);const long long bt=r/8;const int tk=(int)(bt%ntok);const long long b=bt/ntok;
    const int8_t* k=Kv+r*128;const int8_t* v=Vv+r*128;
    unsigned out;
    if(j<64) out=((unsigned)k[2*j]&15u)|(((unsigned)k[2*j+1]&15u)<<4);
    else if(j<64+HB){
        const int q=j-64;
        if(KB==6){out=0;for(int f=0;f<4;f++)out|=(((unsigned)(uint8_t)k[4*q+f]>>4)&3u)<<(2*f);}
        else {out=0;for(int f=0;f<8;f++)out|=(((unsigned)(uint8_t)k[8*q+f]>>4)&1u)<<f;}
    } else {const int q=j-64-HB;out=((unsigned)v[2*q]&15u)|(((unsigned)v[2*q+1]&15u)<<4);}
    cache[((b*Tcap+tok0+tk)*8+hh)*RB+j]=(uint8_t)out;
}

extern "C" int s_pack(int kb,const void* Kv,const void* Vv,void* cache,int nb,int ntok,int tok0,int Tcap,cudaStream_t st){
    if ((kb!=4 && kb!=5 && kb!=6) || nb<1 || ntok<0 || tok0<0 || Tcap<0 ||
        tok0>Tcap || ntok>Tcap-tok0) return -1;
    if (ntok==0) return 0;
    const int RB=kb==6?160:(kb==5?144:128);
    const long long total=(long long)nb*ntok*8*RB;const int blocks=(int)((total+255)/256);
    if(kb==6)packS<6><<<blocks,256,0,st>>>((const int8_t*)Kv,(const int8_t*)Vv,(uint8_t*)cache,nb,ntok,tok0,Tcap);
    else if(kb==5)packS<5><<<blocks,256,0,st>>>((const int8_t*)Kv,(const int8_t*)Vv,(uint8_t*)cache,nb,ntok,tok0,Tcap);
    else packS<4><<<blocks,256,0,st>>>((const int8_t*)Kv,(const int8_t*)Vv,(uint8_t*)cache,nb,ntok,tok0,Tcap);
    return (int)cudaGetLastError();
}
#define LAUNCH(KBV,NWV,PFV) decodeS<KBV,NWV,PFV><<<bh,NWV*32,0,st>>>((const uint8_t*)cache,(const int8_t*)Q,(const int16_t*)K0,\
    (const int16_t*)V0,(const int*)cls,(const int*)lut,(const int*)Mo,(const int*)So,(int8_t*)O,Tcap,pos,C,(unsigned long long*)counter)
extern "C" int s_decode(int kb,int nw,const void* cache,const void* Q,const void* K0,const void* V0,const void* cls,
                        const void* lut,const void* Mo,const void* So,void* O,int bh,int Tcap,const int* pos,long long C,void* counter,cudaStream_t st){
    if(!pos || Tcap>1024 || bh<8 || bh%8 || C<1 || C>INT_MAX ||
       (kb!=4 && kb!=5 && kb!=6) ||
       (nw!=4 && nw!=8 && nw!=16 && nw!=104 && nw!=108 && nw!=116)) return -1;
    const int pf=nw>=100;nw%=100;
#define NWSW(KBV,PFV) { if(nw==4)LAUNCH(KBV,4,PFV); else if(nw==8)LAUNCH(KBV,8,PFV); else LAUNCH(KBV,16,PFV);}
    if(kb==6){ if(pf)NWSW(6,1) else NWSW(6,0) }
    else if(kb==5){ if(pf)NWSW(5,1) else NWSW(5,0) }
    else { if(pf)NWSW(4,1) else NWSW(4,0) }
    return (int)cudaGetLastError();
}

__global__ void singleton239(const int16_t* v0, const int* mo, const int* so, int16_t* out,unsigned long long* counter) {
    const int bh=blockIdx.x;
    const int lane=threadIdx.x;
    int clips=0;
    for (int h=0; h<4; ++h) {
        const int qh=(bh%8)*4+h;
        const long long den=2047;
        const long long reciprocal=(1LL<<31)/den;
        const long long mix=rs64((long long)v0[(size_t)bh*128+lane]*den*reciprocal,23);
        const long long word=rs64(mix*mo[qh],so[qh]-4);
        clips+=(word < -32768 || word > 32767);
        out[((size_t)bh*4+h)*128+lane]=(int16_t)(word < -32768 ? -32768 : (word > 32767 ? 32767 : word));
    }
    record_clips(counter,clips);
}
extern "C" int s_decode_zero(const int16_t* v0,const int* mo,const int* so,int16_t* out,int bh,void *counter,cudaStream_t st) {
    if (bh<8 || bh%8) return -1;
    singleton239<<<bh,128,0,st>>>(v0,mo,so,out,(unsigned long long*)counter);
    return (int)cudaGetLastError();
}
