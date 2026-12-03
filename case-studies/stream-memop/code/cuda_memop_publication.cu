// SPDX-License-Identifier: MIT
// Kernel -> default stream WRITE -> CPU snapshot, without an application fence.
#include <cuda.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if CUDA_VERSION < 12000
#error "Use CUDA Toolkit 12 or newer for this handoff."
#endif

static void runtime_check(cudaError_t rc, const char* call) {
  if (rc == cudaSuccess) return;
  std::fprintf(stderr, "CUDA_RUNTIME_ERROR call=%s code=%d text=%s\n",
               call, int(rc), cudaGetErrorString(rc));
  std::fflush(nullptr);
  std::_Exit(2);
}
static void driver_check(CUresult rc, const char* call, bool allow_skip = false) {
  if (rc == CUDA_SUCCESS) return;
  const char *name = nullptr, *text = nullptr;
  cuGetErrorName(rc, &name);
  cuGetErrorString(rc, &text);
  const int exit_code = allow_skip && rc == CUDA_ERROR_NOT_SUPPORTED ? 77 : 2;
  std::fprintf(stderr, "%s call=%s code=%d name=%s text=%s\n",
               exit_code == 77 ? "SKIP" : "CUDA_DRIVER_ERROR", call, int(rc),
               name ? name : "unknown", text ? text : "unknown");
  std::fflush(nullptr);
  std::_Exit(exit_code);
}
#define RT(call) runtime_check((call), #call)
#define DR(call) driver_check((call), #call)

static __host__ __device__ uint32_t pattern(uint32_t epoch, size_t i) {
  return 0x80000001u ^ (epoch * 107u) ^ (uint32_t(i) * 13007u);
}
__global__ void writeDataShader(uint32_t* output, size_t words, uint32_t epoch) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
       i += size_t(gridDim.x) * blockDim.x)
    output[i] = pattern(epoch, i);
}

static void dump_dsos() {
  std::ifstream maps("/proc/self/maps");
  std::set<std::string> paths;
  for (std::string line; std::getline(maps, line);) {
    const auto pos = line.find('/');
    if (pos != std::string::npos && line.find(".so", pos) != std::string::npos)
      paths.insert(line.substr(pos));
  }
  for (const auto& path : paths) std::printf("DSO %s\n", path.c_str());
  std::fflush(stdout);
}

template <class T>
static int run(unsigned iterations, size_t bytes) {
  using Clock = std::chrono::steady_clock;
  const size_t words = bytes / sizeof(uint32_t);
  uint32_t *host = nullptr, *device = nullptr;
  T *ready_host = nullptr, *ready_device = nullptr;
  RT(cudaHostAlloc(reinterpret_cast<void**>(&host), bytes, cudaHostAllocMapped));
  RT(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0));
  // Separate allocation keeps notification and payload out of the same cache line.
  RT(cudaHostAlloc(reinterpret_cast<void**>(&ready_host), 4096, cudaHostAllocMapped));
  RT(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ready_device), ready_host, 0));
  if (reinterpret_cast<uintptr_t>(ready_host) % alignof(T)) {
    std::fprintf(stderr, "SETUP_ERROR unaligned notification\n");
    return 2;
  }
  __atomic_store_n(ready_host, T{0}, __ATOMIC_RELEASE);
  cudaStream_t stream = nullptr;
  RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  dump_dsos();
  std::vector<uint32_t> snapshot(words);
  std::atomic<unsigned> checked{0};
  std::atomic<bool> started{false}, stop{false}, timed_out{false};
  unsigned bad = 0, bad_after_sync = 0;
  uint64_t bad_words = 0;
  std::thread observer([&] {
    started.store(true, std::memory_order_release);
    for (unsigned epoch = 1; epoch <= iterations; ++epoch) {
      const auto deadline = Clock::now() + std::chrono::seconds(10);
      while (__atomic_load_n(ready_host, __ATOMIC_ACQUIRE) != T(epoch)) {
        if (stop.load(std::memory_order_relaxed)) return;
        if (Clock::now() > deadline) { timed_out.store(true); return; }
      }
      std::memcpy(snapshot.data(), host, bytes);
      size_t wrong = 0, first = 0;
      for (size_t i = 0; i < words; ++i) {
        if (snapshot[i] != pattern(epoch, i)) {
          if (wrong == 0) first = i;
          ++wrong;
        }
      }
      if (wrong) {
        ++bad;
        bad_words += wrong;
        if (bad <= 5)
          std::printf("MISMATCH epoch=%u wrong_words=%zu first_index=%zu "
                      "actual=%08x expected=%08x\n", epoch, wrong, first,
                      snapshot[first], pattern(epoch, first));
      }
      checked.store(epoch, std::memory_order_release);
    }
  });
  while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
  for (unsigned epoch = 1; epoch <= iterations; ++epoch) {
    std::memset(host, 0xa5, bytes);
    writeDataShader<<<256, 256, 0, stream>>>(device, words, epoch);
    RT(cudaGetLastError());
    CUresult rc;
    if constexpr (sizeof(T) == 4)
      rc = cuStreamWriteValue32(reinterpret_cast<CUstream>(stream),
                               reinterpret_cast<CUdeviceptr>(ready_device),
                               cuuint32_t(epoch), 0);
    else
      rc = cuStreamWriteValue64(reinterpret_cast<CUstream>(stream),
                               reinterpret_cast<CUdeviceptr>(ready_device),
                               cuuint64_t(epoch), 0);
    driver_check(rc, "cuStreamWriteValue(default)", true);
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    while (checked.load(std::memory_order_acquire) != epoch && !timed_out.load()) {
      if (Clock::now() > deadline) timed_out.store(true);
      std::this_thread::yield();
    }
    if (timed_out.load()) break;
    // CPU snapshot and validation already finished. This cannot repair that snapshot.
    RT(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < words; ++i) {
      if (host[i] != pattern(epoch, i)) { ++bad_after_sync; break; }
    }
  }
  stop.store(true);
  observer.join();
  const unsigned completed = checked.load();
  const int timeout = timed_out.load() || completed != iterations;
  std::printf("RESULT {\"width\":%zu,\"bytes\":%zu,\"iterations\":%u,"
              "\"checked\":%u,\"bad_before_sync\":%u,\"bad_words\":%llu,"
              "\"bad_after_sync\":%u,\"timeout\":%d}\n",
              sizeof(T) * 8, bytes, iterations, completed, bad,
              static_cast<unsigned long long>(bad_words), bad_after_sync, timeout);
  dump_dsos();
  if (timeout) { std::fflush(nullptr); std::_Exit(124); }
  RT(cudaStreamDestroy(stream));
  RT(cudaFreeHost(ready_host));
  RT(cudaFreeHost(host));
  return bad || bad_after_sync ? 1 : 0;
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    if (argc != 4) throw std::runtime_error("usage: binary WIDTH ITERATIONS BYTES");
    const unsigned long width = std::stoul(argv[1]);
    const unsigned long rounds = std::stoul(argv[2]);
    const size_t bytes = std::stoull(argv[3]);
    if ((width != 32 && width != 64) || !rounds || rounds > 1000000 ||
        bytes < 4 || bytes % 4 || bytes > (size_t{1} << 30))
      throw std::runtime_error("invalid width, iterations or byte size");
    const char* blocking = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (blocking && *blocking && std::strcmp(blocking, "0"))
      throw std::runtime_error("CUDA_LAUNCH_BLOCKING must be unset or 0");
    DR(cuInit(0));
    int count = 0;
    DR(cuDeviceGetCount(&count));
    if (count != 1) throw std::runtime_error("expose exactly one RTX 5090 with CUDA_VISIBLE_DEVICES");
    RT(cudaSetDeviceFlags(cudaDeviceMapHost));
    RT(cudaSetDevice(0));
    cudaDeviceProp prop{};
    RT(cudaGetDeviceProperties(&prop, 0));
    if (!std::strstr(prop.name, "5090") || !prop.canMapHostMemory)
      throw std::runtime_error("requires a 5090 with mapped host memory support");
    CUdevice dev;
    DR(cuDeviceGet(&dev, 0));
    int can64 = 0, driver = 0, runtime = 0;
    DR(cuDeviceGetAttribute(&can64, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, dev));
    DR(cuDriverGetVersion(&driver));
    RT(cudaRuntimeGetVersion(&runtime));
    char pci[32]{};
    RT(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
    std::printf("IDENTITY name=%s pci=%s sm=%d%d header=%d runtime=%d driver=%d "
                "can64=%d mapped=%d host_native_atomics=%d flags=0 blocks=256 threads=256\n",
                prop.name, pci, prop.major, prop.minor, CUDA_VERSION, runtime, driver,
                can64, prop.canMapHostMemory, prop.hostNativeAtomicSupported);
    dump_dsos();
    if (width == 64 && !can64) {
      std::fprintf(stderr, "SKIP 64-bit stream memops not supported\n");
      return 77;
    }
    return width == 32 ? run<uint32_t>(unsigned(rounds), bytes)
                       : run<uint64_t>(unsigned(rounds), bytes);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "SETUP_ERROR %s\n", error.what());
    return 2;
  }
}
