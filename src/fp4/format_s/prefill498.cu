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
            const int key=ks*32+(i<4?4*t+i:16+4*t+i-4);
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

// Warp w covers two consecutive positions and their four grouped query heads.
// The original score order, masks, mass limbs, reciprocal and output are kept.
__global__ void __launch_bounds__(256) attend_tiles(
        const int4* __restrict__ tiles,const int8_t* __restrict__ Q,
        const int16_t* __restrict__ K0,const int16_t* __restrict__ V0,
        const int* __restrict__ gain9,const int* __restrict__ lut,
        const int* __restrict__ Mo,const int* __restrict__ So,int8_t* __restrict__ O,
        int stride,int L,const int* starts,unsigned long long* counter) {
    const int ntile=(L-1+15)/16;
    const int tile=blockIdx.x%ntile,bh=blockIdx.x/ntile,b=bh>>3,h=bh&7;
    const int tid=threadIdx.x,w=tid>>5,l=tid&31,g=l>>2,t=l&3;
    __shared__ __align__(16) unsigned char Ml[8][8][48],Mh[8][8][48];
    const int p0=1+tile*16+2*w;
    if(p0>L-1)return;
    const int offset=starts ? starts[b*(L-1)]-1 : 0;
    const int n=offset+((p0+1<=L-1)?p0+1:p0);
    const int4* fragments=tiles+(size_t)bh*stride*512;
    // B operand: column g -> query row g (position p0+(g>>2), head g&3)
    int qf[8]={0,0,0,0,0,0,0,0};
    {
        const int pg=p0+(g>>2);
        if(pg<=L-1){const int4* qp=(const int4*)(Q+(((size_t)b*(L-1)+pg-1)*32+h*4+(g&3))*128+32*t);
            const int4 qa=qp[0],qb=qp[1];qf[0]=qa.x;qf[1]=qa.y;qf[2]=qa.z;qf[3]=qa.w;qf[4]=qb.x;qf[5]=qb.y;qf[6]=qb.z;qf[7]=qb.w;}
    }
    // columns owned by this thread in C fragments: 2t+e, position pc, query head hd
    const int pc=p0+(t>>1);const bool vc=pc<=L-1;
    int s0[2],cl[2];
    #pragma unroll
    for(int r=0;r<8;r++){
        const int pr=p0+(r>>2);int acc=0;
        if(pr<=L-1){const int8_t* q=Q+(((size_t)b*(L-1)+pr-1)*32+h*4+(r&3))*128;const int16_t* k0=K0+(size_t)bh*128;
            #pragma unroll
            for(int i=0;i<4;i++)acc+=(int)q[4*l+i]*(int)k0[4*l+i];}
        #pragma unroll
        for(int s=16;s;s>>=1)acc+=__shfl_xor_sync(0xffffffffu,acc,s);
        if(r==2*t)s0[0]=(int)rs64(acc,4);
        if(r==2*t+1)s0[1]=(int)rs64(acc,4);
    }
    cl[0]=__ldg(gain9+h*4+((2*t)&3));cl[1]=__ldg(gain9+h*4+((2*t+1)&3));
    auto qk=[&](int tile16,int4& c){
        const int4* k=fragments+(tile16>>1)*512+(tile16&1)*128+l;
        c=make_int4(0,0,0,0);
        #pragma unroll
        for(int ch=0;ch<4;ch++) mma8(c,k[32*ch],qf[2*ch],qf[2*ch+1]);
    };
    // pass 1: row maxima over visible keys (k < position) and the position-zero score
    int mx[2]={s0[0],s0[1]};
    for(int tl=0;tl*16<n;tl++){
        int4 c;qk(tl,c);
        const int k0=tl*16+g,k1=k0+8;
        if(vc&&k0<pc+offset){mx[0]=max(mx[0],c.x);mx[1]=max(mx[1],c.y);}
        if(vc&&k1<pc+offset){mx[0]=max(mx[0],c.z);mx[1]=max(mx[1],c.w);}
    }
    #pragma unroll
    for(int s=4;s<32;s<<=1){mx[0]=max(mx[0],__shfl_xor_sync(0xffffffffu,mx[0],s));mx[1]=max(mx[1],__shfl_xor_sync(0xffffffffu,mx[1],s));}
    auto mass=[&](int score,int e)->int{
        // gain9 = (C << class) << 9, range-checked at model load.
        unsigned idx=(__umulhi((unsigned)(mx[e]-score),(unsigned)cl[e])+1u)>>1;
        return __ldg(lut+min(idx,768u));
    };
    int z[2]={0,0};
    int4 al[8],ah[8];
    #pragma unroll
    for(int j=0;j<8;j++){al[j]=make_int4(0,0,0,0);ah[j]=al[j];}
    for(int ks=0;ks*32<n;ks++){
        #pragma unroll
        for(int half=0;half<2;half++){
            int4 c;qk(2*ks+half,c);
            const int k0=ks*32+half*16+g,k1=k0+8;
            const int m00=(vc&&k0<pc+offset)?mass(c.x,0):0,m01=(vc&&k0<pc+offset)?mass(c.y,1):0;
            const int m10=(vc&&k1<pc+offset)?mass(c.z,0):0,m11=(vc&&k1<pc+offset)?mass(c.w,1):0;
            z[0]+=m00+m10;z[1]+=m01+m11;
            const int ko=half*16+g;
            Ml[w][2*t][ko]=(unsigned char)(m00&127);Mh[w][2*t][ko]=(unsigned char)(m00>>7);
            Ml[w][2*t+1][ko]=(unsigned char)(m01&127);Mh[w][2*t+1][ko]=(unsigned char)(m01>>7);
            Ml[w][2*t][ko+8]=(unsigned char)(m10&127);Mh[w][2*t][ko+8]=(unsigned char)(m10>>7);
            Ml[w][2*t+1][ko+8]=(unsigned char)(m11&127);Mh[w][2*t+1][ko+8]=(unsigned char)(m11>>7);
        }
        __syncwarp();
        const int bl0=*(const int*)&Ml[w][g][4*t],bl1=*(const int*)&Ml[w][g][16+4*t];
        const int bh0=*(const int*)&Mh[w][g][4*t],bh1=*(const int*)&Mh[w][g][16+4*t];
        #pragma unroll
        for(int j=0;j<8;j++){
            int4 a=fragments[ks*512+(8+j)*32+l];
            mma8(al[j],a,bl0,bl1);
            mma8(ah[j],a,bh0,bh1);
        }
        __syncwarp();
    }
    #pragma unroll
    for(int s=4;s<32;s<<=1){z[0]+=__shfl_xor_sync(0xffffffffu,z[0],s);z[1]+=__shfl_xor_sync(0xffffffffu,z[1],s);}
    int clips=0;
    if(vc){
    #pragma unroll
    for(int e=0;e<2;e++){
        const int m0=mass(s0[e],e);
        const long long R=checked_reciprocal(z[e]+m0,pc+offset+1,counter);
        const int qh=h*4+((2*t+e)&3);
        const long long mo=__ldg(Mo+qh);const int so=__ldg(So+qh);
        int8_t* orow=O+(((size_t)b*(L-1)+pc-1)*32+qh)*128;
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int u=0;u<2;u++){
                const int d=16*g+2*j+u;
                const int acc=u==0?(e==0?al[j].x+128*ah[j].x:al[j].y+128*ah[j].y):(e==0?al[j].z+128*ah[j].z:al[j].w+128*ah[j].w);
                const long long num=16LL*acc+(long long)m0*V0[(size_t)bh*128+d];
                long long o=rs64(rs64(num*R,23)*mo,so);
                clips+=(o < -127 || o > 127);o=o>127?127:(o<-127?-127:o);
                orow[d]=(int8_t)o;
            }
        }
    }
    }
    record_clips(counter,clips);
}

extern "C" int s_tiles(const void* cache,const void* Q,const void* K0,const void* V0,
        const void* gain9,const void* lut,const void* Mo,const void* So,void* O,
        int batch,int cap,int width,const int* starts,int4* tiles,void* counter,cudaStream_t st){
    if(batch<1 || batch>8 || width<1 || width>cap || cap>16384 || !tiles) return -1;
    const int stride=(cap+31)/32;
    dim3 blocks(starts ? stride : (width+31)/32,batch*8);
    make_tiles<<<blocks,64,0,st>>>((const uint8_t*)cache,tiles,cap,width,starts,stride);
    cudaError_t status=cudaGetLastError();
    if(status!=cudaSuccess)return (int)status;
    const int grid=batch*8*((width+15)/16);
    attend_tiles<<<grid,256,0,st>>>(tiles,(const int8_t*)Q,(const int16_t*)K0,(const int16_t*)V0,
        (const int*)gain9,(const int*)lut,(const int*)Mo,(const int*)So,(int8_t*)O,
        stride,width+1,starts,(unsigned long long*)counter);
    return (int)cudaGetLastError();
}
