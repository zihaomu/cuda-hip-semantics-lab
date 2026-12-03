#include "api.hh"

#if defined(LAB_EVENT_FLAG)
unsigned probe() {
#if defined(LAB_HIP)
  return hipEventReleaseToSystem;
#else
  return cudaEventReleaseToSystem;
#endif
}
#else
void probe(api::Stream stream, void* address) {
#if defined(LAB_HIP)
  hipStreamWaitValue32(stream, address, 7u, hipStreamWaitValueEq, 0xffu);
#else
  cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                      reinterpret_cast<CUdeviceptr>(address), 7u,
                      CU_STREAM_WAIT_VALUE_EQ, 0xffu);
#endif
}
#endif
