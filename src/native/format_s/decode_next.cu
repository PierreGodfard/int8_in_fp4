#include "attnS.cu"
__device__ __forceinline__ void cpa16(void* s,const void* g){
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"::"r"((unsigned)__cvta_generic_to_shared(s)),"l"(g));
}
__device__ __forceinline__ void cpa_commit(){asm volatile("cp.async.commit_group;\n"::);}
__device__ __forceinline__ void cpa_wait1(){asm volatile("cp.async.wait_group 1;\n"::);}
__device__ __forceinline__ void mma_uu32(int4 &c, int4 a, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c.x),"+r"(c.y),"+r"(c.z),"+r"(c.w)
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void mma_us32(int4 &c, int4 a, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c.x),"+r"(c.y),"+r"(c.z),"+r"(c.w)
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void mma_uu16(int4 &c, unsigned a0, unsigned a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+r"(c.x),"+r"(c.y),"+r"(c.z),"+r"(c.w) : "r"(a0),"r"(a1),"r"(b0));
}
__device__ __forceinline__ unsigned lop_andxor(unsigned x,unsigned m,unsigned k){ return (x&m)^k; }
template<int KB,bool EARLY>
__global__ void __launch_bounds__(256) decode_next(const uint8_t* __restrict__ cache,const int8_t* __restrict__ Q,
        const int16_t* __restrict__ K0,const int16_t* __restrict__ V0,const int* __restrict__ cls,
        const int* __restrict__ lut,const int* __restrict__ Mo,const int* __restrict__ So,int8_t* __restrict__ O,
        int Tcap,const int* __restrict__ pos,long long C,unsigned long long* counter)
{
    constexpr int HB=Rec<KB>::HB, RB=Rec<KB>::RB, KBY=64+HB, KST=KBY+16, VST=80, KCH=KBY/16;
    constexpr int SBUF=128*KST;
    constexpr int BIAS=KB==6?32:(KB==5?16:8);
    const int bh=blockIdx.x,h=bh&7,qi=bh>>3;
    const int b=qi,n=pos[0];
    int clips=0;
    const int bk=b*8+h;
    const int tid=threadIdx.x,w=tid>>5,l=tid&31,g=l>>2,t=l&3;
    extern __shared__ __align__(16) unsigned char dsm[];
    unsigned char* ring=dsm;
    int (*S)[1024]=(int(*)[1024])(dsm+3*SBUF);
    unsigned char (*Mlo)[1024]=(unsigned char(*)[1024])(dsm+3*SBUF+16384);
    unsigned char (*Mhi)[1024]=(unsigned char(*)[1024])(dsm+3*SBUF+16384+4096);
    __shared__ int smax[4],sZ[4],s0[4],m0[4],sq[4],warp_z[4][8];
    __shared__ unsigned recip[4];
    __shared__ int red[4][128];
    const uint8_t* base=cache+((size_t)b*Tcap*8+h)*RB;
    const size_t step=(size_t)8*RB;
    const int ns=(n+127)>>7;
    auto issueK=[&](int s){
        if(s<ns){unsigned char* dst=ring+(s%3)*SBUF;
            for(int i=tid;i<128*KCH;i+=256){const int k=i/KCH,c=i-k*KCH,key=s*128+k;
                if(key<n)cpa16(dst+k*KST+16*c,base+(size_t)key*step+16*c); else *(int4*)(dst+k*KST+16*c)=make_int4(0,0,0,0);}}
        cpa_commit();
    };
    auto issueV=[&](int s){
        if(s<ns){unsigned char* dst=ring+(s%3)*SBUF;
            for(int i=tid;i<128*4;i+=256){const int k=i>>2,c=i&3,key=s*128+k;
                if(key<n)cpa16(dst+k*VST+16*c,base+(size_t)key*step+KBY+16*c); else *(int4*)(dst+k*VST+16*c)=make_int4(0,0,0,0);}}
        cpa_commit();
    };
    issueK(0);issueK(1);
    if(!EARLY)for(int i=tid;i<512;i+=256)(&red[0][0])[i]=0;
    if(w<4){
        const int8_t* q=Q+((size_t)bh*4+w)*128;const int16_t* k0=K0+(size_t)bk*128;
        int acc=0,qs=0;
        #pragma unroll
        for(int i=0;i<4;i++){acc+=(int)q[4*l+i]*(int)k0[4*l+i];qs+=q[4*l+i];}
        #pragma unroll
        for(int s=16;s;s>>=1){acc+=__shfl_xor_sync(0xffffffffu,acc,s);qs+=__shfl_xor_sync(0xffffffffu,qs,s);}
        if(!l){int v=(int)rs64(acc,4);s0[w]=v;smax[w]=v;sZ[w]=0;sq[w]=qs;}
    }
    // Q fragments in the two storage orders (B operand column g -> head g&3, rows 4t.. of each chunk)
    int qlo[8],qhi[8];
    {
        const int4* qp=(const int4*)(Q+((size_t)bh*4+(g&3))*128+32*t);
        const int4 qa=qp[0],qb=qp[1];
        const unsigned q[8]={(unsigned)qa.x,(unsigned)qa.y,(unsigned)qa.z,(unsigned)qa.w,(unsigned)qb.x,(unsigned)qb.y,(unsigned)qb.z,(unsigned)qb.w};
        #pragma unroll
        for(int c=0;c<4;c++){
            qlo[2*c]=(int)prmt(q[2*c],q[2*c+1],0x6420);qlo[2*c+1]=(int)prmt(q[2*c],q[2*c+1],0x7531);
            const unsigned sel=(unsigned)(c|((c+4)<<4));
            if(KB==6){
                qhi[2*c]=(int)prmt(prmt(q[0],q[1],sel),prmt(q[2],q[3],sel),0x5410);
                qhi[2*c+1]=(int)prmt(prmt(q[4],q[5],sel),prmt(q[6],q[7],sel),0x5410);
            } else if(KB==5){
                qhi[2*c]=(int)prmt(prmt(q[0],q[2],sel),prmt(q[4],q[6],sel),0x5410);
                qhi[2*c+1]=(int)prmt(prmt(q[1],q[3],sel),prmt(q[5],q[7],sel),0x5410);
            } else {qhi[2*c]=0;qhi[2*c+1]=0;}
        }
    }
    int mx0=INT_MIN,mx1=INT_MIN;
    __syncthreads();   // sq, s0 ready
    const int corr0=BIAS*sq[(2*t)&3],corr1=BIAS*sq[(2*t+1)&3];
    for(int s=0;s<ns;s++){
        cpa_wait1();__syncthreads();
        issueK(s+2);
        const unsigned char* sb=ring+(s%3)*SBUF;
        const int r0=w*16+g,r1=r0+8;
        const int4 L0=*(const int4*)(sb+r0*KST+16*t),L1=*(const int4*)(sb+r1*KST+16*t);
        uint2 H0=make_uint2(0,0),H1=H0;
        if(KB==6){H0=*(const uint2*)(sb+r0*KST+64+8*t);H1=*(const uint2*)(sb+r1*KST+64+8*t);}
        if(KB==5){H0.x=*(const unsigned*)(sb+r0*KST+64+4*t);H1.x=*(const unsigned*)(sb+r1*KST+64+4*t);}
        const unsigned w0[4]={(unsigned)L0.x,(unsigned)L0.y,(unsigned)L0.z,(unsigned)L0.w};
        const unsigned w1[4]={(unsigned)L1.x,(unsigned)L1.y,(unsigned)L1.z,(unsigned)L1.w};
        constexpr unsigned NX=KB==4?0x08080808u:0u;
        int4 cl=make_int4(0,0,0,0),ch_=cl;
        #pragma unroll
        for(int c=0;c<4;c++){
            const int4 a=make_int4((int)lop_andxor(w0[c],0x0F0F0F0Fu,NX),(int)lop_andxor(w1[c],0x0F0F0F0Fu,NX),
                                   (int)lop_andxor(w0[c]>>4,0x0F0F0F0Fu,NX),(int)lop_andxor(w1[c]>>4,0x0F0F0F0Fu,NX));
            mma_us32(cl,a,qlo[2*c],qlo[2*c+1]);
            if(KB==6){
                const int4 ah=make_int4((int)lop_andxor(H0.x>>(2*c),0x03030303u,0x02020202u),(int)lop_andxor(H1.x>>(2*c),0x03030303u,0x02020202u),
                                        (int)lop_andxor(H0.y>>(2*c),0x03030303u,0x02020202u),(int)lop_andxor(H1.y>>(2*c),0x03030303u,0x02020202u));
                mma_us32(ch_,ah,qhi[2*c],qhi[2*c+1]);
            }
            if(KB==5){
                const int4 ah=make_int4((int)lop_andxor(H0.x>>c,0x01010101u,0x01010101u),(int)lop_andxor(H1.x>>c,0x01010101u,0x01010101u),
                                        (int)lop_andxor(H0.x>>(c+4),0x01010101u,0x01010101u),(int)lop_andxor(H1.x>>(c+4),0x01010101u,0x01010101u));
                mma_us32(ch_,ah,qhi[2*c],qhi[2*c+1]);
            }
        }
        const int sx=cl.x+16*ch_.x-corr0,sy=cl.y+16*ch_.y-corr1,sz=cl.z+16*ch_.z-corr0,sw=cl.w+16*ch_.w-corr1;
        const int k0=s*128+r0,k1=s*128+r1;
        if(t<2){
            if(k0<n){S[2*t][k0]=sx;S[2*t+1][k0]=sy;mx0=max(mx0,sx);mx1=max(mx1,sy);}
            if(k1<n){S[2*t][k1]=sz;S[2*t+1][k1]=sw;mx0=max(mx0,sz);mx1=max(mx1,sw);}
        }
    }
    #pragma unroll
    for(int step=16;step>=4;step>>=1) {
        mx0=max(mx0,__shfl_xor_sync(0xffffffffu,mx0,step));
        mx1=max(mx1,__shfl_xor_sync(0xffffffffu,mx1,step));
    }
    if(l<2){atomicMax(&smax[2*l],mx0);atomicMax(&smax[2*l+1],mx1);}
    __syncthreads();
    issueV(0);issueV(1);
    const int nfull=ns*128;
    #pragma unroll
    for(int hq=0;hq<4;hq++){
        const int mxh=smax[hq];
        const unsigned gain9=(unsigned)__ldg(cls+h*4+hq);
        int z=0;
        for(int k=tid;k<nfull;k+=256){
            int m=0;
            if(k<n){
                const unsigned gg=(__umulhi((unsigned)(mxh-S[hq][k]),gain9)+1u)>>1;
                m=__ldg(lut+min(gg,768u));
            }
            Mlo[hq][k]=(unsigned char)(m&127);Mhi[hq][k]=(unsigned char)(m>>7);
            z+=m;
        }
        #pragma unroll
        for(int s=16;s;s>>=1)z+=__shfl_xor_sync(0xffffffffu,z,s);
        if(!l)warp_z[hq][w]=z;
    }
    __syncthreads();
    if(tid<4){
        const unsigned d=(unsigned)(smax[tid]-s0[tid]);
        const unsigned gg=(__umulhi(d,(unsigned)__ldg(cls+h*4+tid))+1u)>>1;
        int m=__ldg(lut+min(gg,768u));m0[tid]=m;
        #pragma unroll
        for(int j=0;j<8;j++) m+=warp_z[tid][j];
        sZ[tid]=m;recip[tid]=checked_reciprocal(m,n+1,counter);
    }
    if constexpr(EARLY){
    int4 al=make_int4(0,0,0,0),ah=al;
    const int j=w;   // dim tile: rows g -> dim 16g+2j, g+8 -> dim 16g+2j+1
    for(int s=0;s<ns;s++){
        cpa_wait1();__syncthreads();
        issueV(s+2);
        const unsigned char* sb=ring+(s%3)*SBUF;
        #pragma unroll
        for(int ck=0;ck<4;ck++){
            const int kb0=ck*32;
            unsigned x[2];
            #pragma unroll
            for(int u=0;u<2;u++){
                const int kk=kb0+16*u+4*t;
                const unsigned b0=sb[(kk)*VST+8*g+j],b1=sb[(kk+1)*VST+8*g+j],b2=sb[(kk+2)*VST+8*g+j],b3=sb[(kk+3)*VST+8*g+j];
                x[u]=b0|(b1<<8)|(b2<<16)|(b3<<24);
            }
            const int4 a=make_int4((int)lop_andxor(x[0],0x0F0F0F0Fu,0x08080808u),(int)lop_andxor(x[0]>>4,0x0F0F0F0Fu,0x08080808u),
                                   (int)lop_andxor(x[1],0x0F0F0F0Fu,0x08080808u),(int)lop_andxor(x[1]>>4,0x0F0F0F0Fu,0x08080808u));
            const int key=s*128+kb0;
            const int bl0=*(const int*)&Mlo[g&3][key+4*t],bl1=*(const int*)&Mlo[g&3][key+16+4*t];
            const int bh0=*(const int*)&Mhi[g&3][key+4*t],bh1=*(const int*)&Mhi[g&3][key+16+4*t];
            mma_uu32(al,a,bl0,bl1);mma_uu32(ah,a,bh0,bh1);
        }
    }
    __syncthreads();   // sZ, m0 final (written before the V loop by other threads)
    if(t<2){
        #pragma unroll
        for(int e=0;e<2;e++){
            const int hq=2*t+e,qh=h*4+hq;
            const long long R=(long long)recip[hq];
            const long long mo=__ldg(Mo+qh);const int so=__ldg(So+qh);
            #pragma unroll
            for(int u=0;u<2;u++){
                const int d=16*g+2*j+u;
                const int acc0=u==0?(e==0?al.x+128*ah.x:al.y+128*ah.y):(e==0?al.z+128*ah.z:al.w+128*ah.w);
                const long long acc=(long long)acc0-8LL*(sZ[hq]-m0[hq]);
                const long long num=16LL*acc+(long long)m0[hq]*V0[(size_t)bk*128+d];
                long long o=rs64(rs64(num*R,23)*mo,so);
                clips+=(o < -127 || o > 127);o=o>127?127:(o<-127?-127:o);
                O[((size_t)bh*4+hq)*128+d]=(int8_t)o;
            }
        }
    }
    }else{
    int4 al[8],ah[8];
    #pragma unroll
    for(int j=0;j<8;j++){al[j]=make_int4(0,0,0,0);ah[j]=al[j];}
    for(int s=0;s<ns;s++){
        cpa_wait1();__syncthreads();
        issueV(s+2);
        const unsigned char* sb=ring+(s%3)*SBUF;
        const int kb0=w*16;
        uint2 v[4];
        #pragma unroll
        for(int i=0;i<4;i++)v[i]=*(const uint2*)(sb+(kb0+4*t+i)*VST+8*g);
        const int key=s*128+kb0;
        const int bl=*(const int*)&Mlo[g&3][key+4*t],bhh=*(const int*)&Mhi[g&3][key+4*t];
        #pragma unroll
        for(int half=0;half<2;half++){
            unsigned Te[4],To[4];
            const unsigned x0=half?v[0].y:v[0].x,x1=half?v[1].y:v[1].x,x2=half?v[2].y:v[2].x,x3=half?v[3].y:v[3].x;
            tr4(lop_andxor(x0,0x0F0F0F0Fu,0x08080808u),lop_andxor(x1,0x0F0F0F0Fu,0x08080808u),
                lop_andxor(x2,0x0F0F0F0Fu,0x08080808u),lop_andxor(x3,0x0F0F0F0Fu,0x08080808u),Te);
            tr4(lop_andxor(x0>>4,0x0F0F0F0Fu,0x08080808u),lop_andxor(x1>>4,0x0F0F0F0Fu,0x08080808u),
                lop_andxor(x2>>4,0x0F0F0F0Fu,0x08080808u),lop_andxor(x3>>4,0x0F0F0F0Fu,0x08080808u),To);
            #pragma unroll
            for(int jj=0;jj<4;jj++){mma_uu16(al[4*half+jj],Te[jj],To[jj],bl);mma_uu16(ah[4*half+jj],Te[jj],To[jj],bhh);}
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
    for(int idx=tid;idx<512;idx+=256){
        const int hq=idx>>7,d=idx&127,qh=h*4+hq;
        const long long acc=(long long)red[hq][d]-8LL*(sZ[hq]-m0[hq]);
        long long num=16LL*acc+(long long)m0[hq]*V0[(size_t)bk*128+d];
        long long R=(long long)recip[hq];
        long long o=rs64(rs64(num*R,23)*(long long)__ldg(Mo+qh),__ldg(So+qh));
        clips+=(o < -127 || o > 127);o=o>127?127:(o<-127?-127:o);
        O[((size_t)bh*4+hq)*128+d]=(int8_t)o;
    }
    }
    record_clips(counter,clips);
}

template<int KB,bool EARLY>
int launch_fast(const void* rec,const void* q,const void* k0,const void* v0,const void* cls,const void* lut,
        const void* mo,const void* so,void* out,int bh,int cap,const int* pos,long long C,void* counter,cudaStream_t st) {
    constexpr int shared=3*128*(Rec<KB>::RB-64+16)+16384+8192;
    auto rc=cudaFuncSetAttribute(decode_next<KB,EARLY>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
    if(rc!=cudaSuccess)return (int)rc;
    decode_next<KB,EARLY><<<bh,256,shared,st>>>((const uint8_t*)rec,(const int8_t*)q,(const int16_t*)k0,(const int16_t*)v0,
        (const int*)cls,(const int*)lut,(const int*)mo,(const int*)so,(int8_t*)out,cap,pos,C,(unsigned long long*)counter);
    return (int)cudaGetLastError();
}
extern "C" int s_next(int bits,int early,const void* rec,const void* q,const void* k0,const void* v0,
        const void* cls,const void* lut,const void* mo,const void* so,void* out,int bh,int cap,
        const int* pos,long long C,void* counter,cudaStream_t st) {
    if((bits!=5 && bits!=6) || cap<1 || cap>1024 || bh<8 || bh%8 || C<1 || C>INT_MAX)return -1;
#define LAUNCH_FAST(K,E) launch_fast<K,E>(rec,q,k0,v0,cls,lut,mo,so,out,bh,cap,pos,C,counter,st)
    if(bits==6)return early?LAUNCH_FAST(6,true):LAUNCH_FAST(6,false);
    return early?LAUNCH_FAST(5,true):LAUNCH_FAST(5,false);
}
