#pragma once

extern "C" __global__ void bounds_none(unsigned* out) {
  out[threadIdx.x] = threadIdx.x * 17u + 3u;
}
extern "C" __global__ __launch_bounds__(256) void bounds_max256(unsigned* out) {
  out[threadIdx.x] = threadIdx.x * 17u + 3u;
}
extern "C" __global__ __launch_bounds__(256, 2) void bounds_min2(unsigned* out) {
  out[threadIdx.x] = threadIdx.x * 17u + 3u;
}
extern "C" __global__ __launch_bounds__(256, 4) void bounds_min4(unsigned* out) {
  out[threadIdx.x] = threadIdx.x * 17u + 3u;
}
