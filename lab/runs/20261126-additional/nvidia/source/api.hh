#pragma once

#if defined(LAB_HIP)
#include <hip/hip_runtime.h>
namespace api {
using Error = hipError_t;
using Stream = hipStream_t;
using Event = hipEvent_t;
using Props = hipDeviceProp_t;
using Attributes = hipFuncAttributes;
using Cache = hipFuncCache_t;
constexpr auto success = hipSuccess;
constexpr auto not_ready = hipErrorNotReady;
constexpr auto h2d = hipMemcpyHostToDevice;
constexpr auto d2h = hipMemcpyDeviceToHost;
constexpr unsigned nonblocking = hipStreamNonBlocking;
constexpr unsigned disable_timing = hipEventDisableTiming;
inline const char* error(Error e) { return hipGetErrorString(e); }
#define API_FN(name) inline auto name = hip##name
API_FN(GetDeviceCount); API_FN(SetDevice); API_FN(GetDeviceProperties);
API_FN(DeviceGetPCIBusId); API_FN(RuntimeGetVersion); API_FN(DriverGetVersion);
API_FN(StreamCreateWithFlags); API_FN(StreamDestroy); API_FN(StreamSynchronize);
API_FN(StreamQuery); API_FN(DeviceSynchronize); API_FN(Free);
API_FN(Memcpy); API_FN(EventCreateWithFlags);
API_FN(EventRecord); API_FN(EventDestroy); API_FN(EventSynchronize);
API_FN(GetLastError); API_FN(DeviceGetCacheConfig);
API_FN(DeviceSetCacheConfig);
#undef API_FN
inline Error Malloc(void** p, size_t n) { return hipMalloc(p, n); }
inline Error FuncGetAttributes(Attributes* a, const void* f) { return hipFuncGetAttributes(a, f); }
inline Error MemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind kind, Stream s) {
  return hipMemcpyAsync(dst, src, n, kind, s);
}
constexpr const char* backend = "hip";
}
#else
#include <cuda.h>
#include <cuda_runtime.h>
namespace api {
using Error = cudaError_t;
using Stream = cudaStream_t;
using Event = cudaEvent_t;
using Props = cudaDeviceProp;
using Attributes = cudaFuncAttributes;
using Cache = cudaFuncCache;
constexpr auto success = cudaSuccess;
constexpr auto not_ready = cudaErrorNotReady;
constexpr auto h2d = cudaMemcpyHostToDevice;
constexpr auto d2h = cudaMemcpyDeviceToHost;
constexpr unsigned nonblocking = cudaStreamNonBlocking;
constexpr unsigned disable_timing = cudaEventDisableTiming;
inline const char* error(Error e) { return cudaGetErrorString(e); }
#define API_FN(name) inline auto name = cuda##name
API_FN(GetDeviceCount); API_FN(SetDevice); API_FN(GetDeviceProperties);
API_FN(DeviceGetPCIBusId); API_FN(RuntimeGetVersion); API_FN(DriverGetVersion);
API_FN(StreamCreateWithFlags); API_FN(StreamDestroy); API_FN(StreamSynchronize);
API_FN(StreamQuery); API_FN(DeviceSynchronize); API_FN(Free);
API_FN(Memcpy); API_FN(EventCreateWithFlags);
API_FN(EventRecord); API_FN(EventDestroy); API_FN(EventSynchronize);
API_FN(GetLastError); API_FN(DeviceGetCacheConfig);
API_FN(DeviceSetCacheConfig);
#undef API_FN
inline Error Malloc(void** p, size_t n) { return cudaMalloc(p, n); }
inline Error FuncGetAttributes(Attributes* a, const void* f) { return cudaFuncGetAttributes(a, f); }
inline Error MemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, Stream s) {
  return cudaMemcpyAsync(dst, src, n, kind, s);
}
constexpr const char* backend = "cuda";
}
#endif
