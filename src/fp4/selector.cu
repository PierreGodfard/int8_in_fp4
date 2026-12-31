#include <cuda_runtime.h>
#include <cstdint>
#include <cub/cub.cuh>

namespace {
using U = uint64_t;
constexpr unsigned FULL = 0xffffffffu;
constexpr int VOCAB = 128256;
__device__ __constant__ U rc[] = {
    0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull,
    0x8000000080008000ull, 0x000000000000808bull, 0x0000000080000001ull,
    0x8000000080008081ull, 0x8000000000008009ull, 0x000000000000008aull,
    0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
    0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull,
    0x8000000000008003ull, 0x8000000000008002ull, 0x8000000000000080ull,
    0x000000000000800aull, 0x800000008000000aull, 0x8000000080008081ull,
    0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull
};
__device__ __constant__ unsigned rotations[32] = {
    0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14
};

__device__ U rot(U a, unsigned n) { return (a << n) | (a >> ((64 - n) & 63)); }
__device__ U shfl(U a, int src) { return __shfl_sync(FULL, a, src); }

constexpr int BLOCK = 256, TILE = 1024, TILES = (VOCAB + TILE - 1) / TILE;
constexpr int GROUP = 32, GROUPS = (TILES + GROUP - 1) / GROUP;
constexpr int K = 32, CUTOFF = 73728, CAP = 256;

// Inputs are byte-for-byte FormatS/239/sample/{A1,B1}, NUL, seed, next position.
__device__ U shake(U seed, U position, bool shortlist) {
    const int lane = threadIdx.x & 31;
    const int x = lane % 5, y = lane / 5, base = 5 * y;
    const int prev = (x+4)%5, next = (x+1)%5;
    const int src = (3*(y-3*x)+45)%5 + 5*x;
    const U domain = shortlist ? 0x31422f656cull : 0x31412f656cull;
    U a = 0;
    switch (lane) {
        case 0: a = 0x2f5374616d726f46ull; break;
        case 1: a = 0x706d61732f393332ull; break;
        case 2: a = domain | (seed << 48); break;
        case 3: a = (seed >> 16) | (position << 48); break;
        case 4: a = (position >> 16) | (0x1full << 48); break;
        case 16: a = 1ull << 63; break;
    }
    #pragma unroll 4
    for (int r=0; r<24; ++r) {
        U c = shfl(a,x)^shfl(a,x+5)^shfl(a,x+10)^shfl(a,x+15)^shfl(a,x+20);
        U d = shfl(c,prev) ^ rot(shfl(c,next),1);
        U b = shfl(rot(a^d,rotations[lane]),src);
        a = b ^ ((~shfl(b,base+next)) & shfl(b,base+(x+2)%5)) ^ (lane == 0 ? rc[r] : 0);
    }
    return a;
}

__device__ uint32_t mass(int max_word, int word, const uint32_t *lut) {
    const int64_t gap = int64_t(max_word) - word;
    return gap < CUTOFF ? lut[gap] : 0;
}

__global__ void tile_mass(const int *words, const int *maxima, const uint32_t *lut, U *sums) {
    using Sum = cub::BlockReduce<U,BLOCK>;
    __shared__ Sum::TempStorage temp;
    const int row = blockIdx.y, tile = blockIdx.x;
    const int *logits = words + size_t(row) * VOCAB;
    U local = 0;
    if (tile * TILE + TILE <= VOCAB) {
        int4 v = reinterpret_cast<const int4 *>(logits)[tile * (TILE/4) + threadIdx.x];
        local = U(mass(maxima[row],v.x,lut)) + mass(maxima[row],v.y,lut)
              + mass(maxima[row],v.z,lut) + mass(maxima[row],v.w,lut);
    } else {
        for (int id = tile*TILE+threadIdx.x; id < VOCAB; id += BLOCK)
            local += mass(maxima[row],logits[id],lut);
    }
    U total = Sum(temp).Sum(local);
    if (!threadIdx.x) sums[size_t(row)*TILES+tile] = total;
}

__global__ void pick_mass(const int *words, const int *maxima, const U *tile_sums,
                          const uint32_t *lut, const U *seeds, const int *pos,
                          int offset, int64_t *ids) {
    using Scan = cub::BlockScan<U,BLOCK>;
    __shared__ Scan::TempStorage scratch;
    __shared__ U target;
    __shared__ int tile;
    const int row = blockIdx.x, t = threadIdx.x;
    if (t < 32) {
        U draw = shake(seeds[row],U(*pos)+offset,false);
        if (t == 0) {
            const U *sums = tile_sums + size_t(row)*TILES;
            U total = 0;
            for (int i=0;i<TILES;++i) total += sums[i];
            U point = __umul64hi(draw,total);
            tile = 0;
            while (tile+1<TILES && point >= sums[tile]) point -= sums[tile++];
            target = point;
        }
    }
    __syncthreads();
    const int id = tile*TILE + 4*t;
    const int *logits = words + size_t(row)*VOCAB;
    uint32_t w[4] = {};
    if (id+3 < VOCAB) {
        int4 v = reinterpret_cast<const int4 *>(logits)[id/4];
        w[0] = mass(maxima[row],v.x,lut); w[1] = mass(maxima[row],v.y,lut);
        w[2] = mass(maxima[row],v.z,lut); w[3] = mass(maxima[row],v.w,lut);
    }
    const U mine = U(w[0])+w[1]+w[2]+w[3];
    U before;
    Scan(scratch).ExclusiveSum(mine,before);
    #pragma unroll
    for (int j=0;j<4;++j) {
        if (before <= target && target < before+w[j]) ids[row] = id+j;
        before += w[j];
    }
}

__device__ U order_key(int word, int id) {
    return (U(uint32_t(word)^0x80000000u)<<17) | (VOCAB-id);
}

struct KeyMax { __device__ U operator()(U a,U b) const { return max(a,b); } };

__global__ void tile_best(const int *words,U *best) {
    using Reduce = cub::BlockReduce<U,BLOCK>;
    __shared__ Reduce::TempStorage scratch;
    const int row=blockIdx.y, tile=blockIdx.x;
    const int start=tile*TILE+4*threadIdx.x;
    const int *logits=words+size_t(row)*VOCAB;
    U high=0;
    if (start+3<VOCAB) {
        int4 w=reinterpret_cast<const int4 *>(logits)[start/4];
        high=max(max(order_key(w.x,start),order_key(w.y,start+1)),
                 max(order_key(w.z,start+2),order_key(w.w,start+3)));
    }
    U top=Reduce(scratch).Reduce(high,KeyMax{});
    if (!threadIdx.x) best[size_t(row)*TILES+tile]=top;
}

__global__ void cutoff(const U *best,U *threshold,int *counts) {
    using Sort = cub::BlockRadixSort<U,32,4>;
    __shared__ Sort::TempStorage scratch;
    const int row=blockIdx.x, t=threadIdx.x;
    U keys[4];
    #pragma unroll
    for (int j=0;j<4;++j) {
        int i=t*4+j;
        keys[j]=i<TILES ? best[size_t(row)*TILES+i] : 0;
    }
    Sort(scratch).SortDescendingBlockedToStriped(keys,0,49);
    if (t==K-1) threshold[row]=keys[0];
    if (!t) counts[row]=0;
}

__global__ void compact(const int *words,const U *threshold,U *buffer,int *counts) {
    const int row=blockIdx.y, tile=blockIdx.x, lane=threadIdx.x&31;
    const int id=tile*TILE+4*threadIdx.x;
    const int *logits=words+size_t(row)*VOCAB;
    U keys[4]={};
    if (id+3<VOCAB) {
        int4 w=reinterpret_cast<const int4 *>(logits)[id/4];
        keys[0]=order_key(w.x,id); keys[1]=order_key(w.y,id+1);
        keys[2]=order_key(w.z,id+2); keys[3]=order_key(w.w,id+3);
    }
    const U pivot=threshold[row];
    #pragma unroll
    for (int j=0;j<4;++j) {
        unsigned active=__ballot_sync(FULL,keys[j]>=pivot);
        if (active) {
            int base=0;
            if (!lane) base=atomicAdd(counts+row,__popc(active));
            base=__shfl_sync(FULL,base,0);
            const int index=base+__popc(active & ((1u<<lane)-1));
            if (index<CAP && keys[j]>=pivot) buffer[size_t(row)*CAP+index]=keys[j];
        }
    }
}

template <int STAGE>
__global__ void rank_tiles(const int *words, const U *input, U *output, const int *counts) {
    using Sort = cub::BlockRadixSort<U,BLOCK,4>;
    __shared__ Sort::TempStorage scratch;
    const int row = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    if (counts[row]<=CAP) return;
    U keys[4];
    #pragma unroll
    for (int j=0;j<4;++j) {
        int i = tile*TILE+4*t+j;
        if constexpr (STAGE == 0) {
            // The +1 in the low bits reserves key zero for padding.
            keys[j] = i<VOCAB ? order_key(words[size_t(row)*VOCAB+i],i) : 0;
        } else {
            keys[j] = i<TILES*K ? input[size_t(row)*TILES*K+i] : 0;
        }
    }
    Sort(scratch).SortDescendingBlockedToStriped(keys,0,49);
    if (t<K) output[(size_t(row)*(STAGE==0 ? TILES : GROUPS)+tile)*K+t] = keys[0];
}

__device__ void pick_rank(U key,const int *words,const U *seeds,const int *pos,
                          int offset,const int *lut,int64_t *ids) {
    const int row=blockIdx.x,t=threadIdx.x;
    U shake_word = shake(seeds[row],U(*pos)+offset,true);
    uint16_t draw = shfl(shake_word,t/4) >> (16*(t%4));
    int id = VOCAB - int(key & ((1u<<17)-1));
    int64_t score = int64_t(words[size_t(row)*VOCAB+id])+lut[draw];
    for (int delta=16;delta;delta/=2) {
        int64_t other = __shfl_down_sync(FULL,score,delta);
        int other_id = __shfl_down_sync(FULL,id,delta);
        if (other>score || (other==score && other_id<id)) { score=other; id=other_id; }
    }
    if (!t) ids[row]=id;
}

__global__ void pick_shortlist(const U *groups, const int *counts, const int *words,
                               const U *seeds, const int *pos,int offset,const int *lut,int64_t *ids) {
    using Sort = cub::BlockRadixSort<U,32,GROUPS>;
    __shared__ Sort::TempStorage scratch;
    const int row = blockIdx.x, t = threadIdx.x;
    if (counts[row]<=CAP) return;
    U keys[GROUPS];
    #pragma unroll
    for (int j=0;j<GROUPS;++j) keys[j]=groups[size_t(row)*GROUPS*K+4*t+j];
    Sort(scratch).SortDescendingBlockedToStriped(keys,0,49);
    pick_rank(keys[0],words,seeds,pos,offset,lut,ids);
}

__global__ void pick_compact(const U *buffer,const int *counts,const int *words,const U *seeds,
                             const int *pos,int offset,const int *lut,int64_t *ids) {
    using Sort = cub::BlockRadixSort<U,64,4>;
    __shared__ Sort::TempStorage scratch;
    const int row=blockIdx.x,t=threadIdx.x;
    int count=counts[row];
    if (count>CAP) return;
    U keys[4];
    #pragma unroll
    for (int j=0;j<4;++j) {
        int i=t*4+j;
        keys[j]=i<count ? buffer[size_t(row)*CAP+i] : 0;
    }
    Sort(scratch).SortDescendingBlockedToStriped(keys,0,49);
    if (t<32) pick_rank(keys[0],words,seeds,pos,offset,lut,ids);
}
}

extern "C" int sample_a(const int *words,const int *maxima,U *sums,const uint32_t *lut,
                        const U *seeds,const int *pos,int offset,int64_t *ids,int rows,cudaStream_t stream) {
    tile_mass<<<dim3(TILES,rows),BLOCK,0,stream>>>(words,maxima,lut,sums);
    if (cudaPeekAtLastError() != cudaSuccess) return 10000+cudaPeekAtLastError();
    pick_mass<<<rows,BLOCK,0,stream>>>(words,maxima,sums,lut,seeds,pos,offset,ids);
    return cudaPeekAtLastError();
}

extern "C" int sample_b(const int *words,U *tiles,U *groups,const int *lut,
                        const U *seeds,const int *pos,int offset,int64_t *ids,int rows,cudaStream_t stream) {
    U *best=groups+size_t(rows)*GROUPS*K;
    U *threshold=best+size_t(rows)*TILES;
    U *buffer=threshold+rows;
    int *counts=reinterpret_cast<int *>(buffer+size_t(rows)*CAP);
    tile_best<<<dim3(TILES,rows),BLOCK,0,stream>>>(words,best);
    cutoff<<<rows,32,0,stream>>>(best,threshold,counts);
    compact<<<dim3(TILES,rows),BLOCK,0,stream>>>(words,threshold,buffer,counts);
    pick_compact<<<rows,64,0,stream>>>(buffer,counts,words,seeds,pos,offset,lut,ids);
    rank_tiles<0><<<dim3(TILES,rows),BLOCK,0,stream>>>(words,nullptr,tiles,counts);
    rank_tiles<1><<<dim3(GROUPS,rows),BLOCK,0,stream>>>(nullptr,tiles,groups,counts);
    pick_shortlist<<<rows,32,0,stream>>>(groups,counts,words,seeds,pos,offset,lut,ids);
    return cudaPeekAtLastError();
}
