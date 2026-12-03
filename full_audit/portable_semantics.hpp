// HIP device code for three CUDA behaviors observed in the full catalogue audit.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__device__ inline float cuda_saturate(float x) {
    if (!(x > 0.0f)) return 0.0f;  // +0 for negative values, both zeros and NaN
    return x < 1.0f ? x : 1.0f;
}
__device__ inline int cuda_half_isinf(__half x) {
    unsigned bits = __half_as_ushort(x);
    if ((bits & 0x7fffu) != 0x7c00u) return 0;
    return bits & 0x8000u ? -1 : 1;
}
template<bool Max>
__device__ inline __half cuda_half_extreme(__half x, __half y) {
    unsigned a = __half_as_ushort(x), b = __half_as_ushort(y);
    if (((a | b) & 0x7fffu) == 0) return __ushort_as_half(Max ? (a & b) : (a | b));
    return Max ? __hmax(x, y) : __hmin(x, y);
}
template<bool Max>
__device__ inline __half2 cuda_pair_extreme(__half2 x, __half2 y) {
    return __halves2half2(cuda_half_extreme<Max>(__low2half(x), __low2half(y)),
                          cuda_half_extreme<Max>(__high2half(x), __high2half(y)));
}
