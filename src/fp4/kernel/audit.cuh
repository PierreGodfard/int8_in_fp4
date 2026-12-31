#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Each active warp reduces its strict overflows. Shards avoid serializing unrelated CTAs.
__device__ __forceinline__ void record_clips(unsigned long long *counter, int count) {
    for (int offset=16; offset; offset>>=1)
        count += __shfl_down_sync(0xffffffffu,count,offset);
    if ((threadIdx.x & 31)==0 && count)
        atomicAdd(counter + ((blockIdx.x + gridDim.x*blockIdx.y) & 255), (unsigned long long)count);
}

// A visible maximum has mass 2047, and every visible mass is at most 2047.
// Count violations separately from intentional saturations and avoid a bad divide.
__device__ __forceinline__ unsigned checked_reciprocal(int z,int keys,unsigned long long* counter) {
    if (z<2047 || z>2047*keys) {
        atomicAdd(counter+256,1ULL);
        return 0;
    }
    return 0x80000000u/(unsigned)z;
}
