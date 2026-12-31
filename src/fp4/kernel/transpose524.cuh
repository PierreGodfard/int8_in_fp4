// Alternative only. Coalesce loads over adjacent V bytes and stores over key pairs.
// Called from the same translation unit and stream as the original packer.
__device__ __forceinline__ unsigned small_v(int x) {
    const int b = (x>4)-(x< -4);
    const int a = x-5*b;
    const int c = b-a;
    return unsigned(abs(a)+8*(a<0)) | unsigned(abs(b)+8*(b<0))<<4 | unsigned(abs(c)+8*(c<0))<<8;
}
template<int PLANES>
__global__ void transpose524(const Byte *cache, const int *pos, Byte *packed, int *sum,
                             int h,int end,int start,int n,int kp,int cap) {
    __shared__ unsigned tile[32][33];
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    const int live=min(cap,pos[end]);
    #pragma unroll
    for(int j=warp;j<32;j+=8) {
        const int byte=32*blockIdx.y+lane, i=64*blockIdx.x+2*j;
        const size_t off=(size_t(start+i)*8+h)*160+96+byte;
        const unsigned lo=(i<n && start+i<live) ? cache[off] : 0;
        const unsigned hi=(i+1<n && start+i+1<live) ? cache[off+1280] : 0;
        tile[j][lane]=lo|(hi<<8);
    }
    __syncthreads();
    const int pair=32*blockIdx.x+lane;
    #pragma unroll
    for(int j=warp;j<32;j+=8) {
        const unsigned bits=tile[lane][j];
        #pragma unroll
        for(int c=0;c<2;c++) {
            const int d=2*(32*blockIdx.y+j)+c;
            const int a=int(((bits>>(4*c))&15u)^8u)-8;
            const int b=int(((bits>>(8+4*c))&15u)^8u)-8;
            Byte *base=packed+size_t(d)*PLANES*(kp/2)+pair;
            if constexpr (PLANES==3) {
                store_pair(base,kp/2,small_v(a),small_v(b),3);
                int s=a+b;
                #pragma unroll
                for (int w=16;w;w>>=1) s+=__shfl_down_sync(0xffffffffu,s,w);
                if(!lane) atomicAdd(sum+d,s);
            } else {
                const int x=leading(a), y=leading(b);
                store_pair(base,kp/2,nibble(x)*0x11u,nibble(y)*0x11u,2);
                store_pair(base+size_t(D)*kp,kp/2,nibble(a-x)*0x11u,nibble(b-y)*0x11u,2);
            }
        }
    }
}
