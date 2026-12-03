// Standalone API contract probes; original experiments, no application/library patches.
#include "api.hh"
#include "bounds_kernels.hh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static api::Props properties;
static int device_clock_khz = 0;

static void runtime_check(api::Error rc, const char* operation) {
  if (rc == api::success) return;
  std::printf("API_ERROR {\"operation\":\"%s\",\"code\":%d,\"text\":\"%s\"}\n",
              operation, int(rc), api::error(rc));
  std::fflush(nullptr);
  std::_Exit(2);
}
#define CHECK(call) runtime_check((call), #call)

static void memop_check(int rc, const char* operation) {
  if (!rc) return;
#if defined(LAB_HIP)
  const char* message = hipGetErrorString(static_cast<hipError_t>(rc));
#else
  const char* message = nullptr;
  cuGetErrorString(static_cast<CUresult>(rc), &message);
#endif
  std::printf("API_ERROR {\"operation\":\"%s\",\"code\":%d,\"text\":\"%s\"}\n",
              operation, rc, message ? message : "unknown");
  std::fflush(nullptr);
  std::_Exit(2);
}

static void dump_dsos() {
  std::ifstream maps("/proc/self/maps");
  std::set<std::string> paths;
  for (std::string line; std::getline(maps, line);) {
    const auto start = line.find('/');
    if (start == std::string::npos) continue;
    const auto path = line.substr(start);
    if (path.find("libamdhip64") != std::string::npos ||
        path.find("libhsa-runtime") != std::string::npos ||
        path.find("libcuda") != std::string::npos ||
        path.find("libnvidia") != std::string::npos)
      paths.insert(path);
  }
  for (const auto& path : paths) std::printf("DSO %s\n", path.c_str());
}

struct HostBuffer {
  void* host = nullptr;
  void* device = nullptr;
  bool signal = false;
  bool pageable = false;
  HostBuffer(size_t bytes, bool use_signal = false, bool use_pageable = false,
             bool plain_pinned = false) : signal(use_signal), pageable(use_pageable) {
    if (pageable) {
      host = std::malloc(bytes);
      if (!host) std::_Exit(2);
      device = nullptr;
    } else {
#if defined(LAB_HIP)
      if (signal) {
        CHECK(hipExtMallocWithFlags(&host, bytes, hipMallocSignalMemory));
        device = host;
      } else {
        CHECK(hipHostMalloc(&host, bytes, plain_pinned ? hipHostMallocDefault :
                            hipHostMallocMapped | hipHostMallocCoherent));
        CHECK(hipHostGetDevicePointer(&device, host, 0));
      }
#else
      CHECK(cudaHostAlloc(&host, bytes, plain_pinned ? cudaHostAllocDefault :
                           cudaHostAllocMapped));
      CHECK(cudaHostGetDevicePointer(&device, host, 0));
#endif
    }
  }
  ~HostBuffer() {
    if (pageable) std::free(host);
#if defined(LAB_HIP)
    else if (signal) CHECK(hipFree(host));
    else CHECK(hipHostFree(host));
#else
    else CHECK(cudaFreeHost(host));
#endif
  }
};

template<class T> static int stream_write(api::Stream stream, void* ptr, T value) {
#if defined(LAB_HIP)
  if constexpr (sizeof(T) == 4) return int(hipStreamWriteValue32(stream, ptr, value, 0));
  else return int(hipStreamWriteValue64(stream, ptr, value, 0));
#else
  if constexpr (sizeof(T) == 4)
    return int(cuStreamWriteValue32(reinterpret_cast<CUstream>(stream),
                                    reinterpret_cast<CUdeviceptr>(ptr), value, 0));
  else return int(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream),
                                      reinterpret_cast<CUdeviceptr>(ptr), value, 0));
#endif
}

template<class T> static int stream_wait(api::Stream stream, void* ptr, T value,
                                        bool equal, T mask) {
#if defined(LAB_HIP)
  const unsigned flags = equal ? hipStreamWaitValueEq : hipStreamWaitValueGte;
  if constexpr (sizeof(T) == 4) return int(hipStreamWaitValue32(stream, ptr, value, flags, mask));
  else return int(hipStreamWaitValue64(stream, ptr, value, flags, mask));
#else
  (void)mask;
  const unsigned flags = equal ? CU_STREAM_WAIT_VALUE_EQ : CU_STREAM_WAIT_VALUE_GEQ;
  if constexpr (sizeof(T) == 4)
    return int(cuStreamWaitValue32(reinterpret_cast<CUstream>(stream),
                                   reinterpret_cast<CUdeviceptr>(ptr), value, flags));
  else return int(cuStreamWaitValue64(reinterpret_cast<CUstream>(stream),
                                     reinterpret_cast<CUdeviceptr>(ptr), value, flags));
#endif
}

__host__ __device__ static uint32_t pattern(unsigned epoch, size_t i) {
  return 0x80000001u ^ epoch * 107u ^ uint32_t(i) * 13007u;
}

__global__ void fill_data(uint32_t* out, size_t words, unsigned epoch) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
       i += size_t(gridDim.x) * blockDim.x) out[i] = pattern(epoch, i);
}

__global__ void finish_wait(unsigned* complete) {
  __threadfence_system();
  *reinterpret_cast<volatile unsigned*>(complete) = 1;
  __threadfence_system();
}

__global__ void bounded_delay(unsigned long long cycles) {
  const auto begin = clock64();
  while (clock64() - begin < cycles) { }
}

static api::Event make_event(const std::string& kind, bool& applicable) {
  applicable = true;
  if (kind == "none") return nullptr;
  unsigned flags = api::disable_timing;
#if defined(LAB_HIP)
  if (kind == "system") flags |= hipEventReleaseToSystem;
  else if (kind == "device") flags |= hipEventReleaseToDevice;
  else if (kind == "disable") flags |= hipEventDisableSystemFence;
  else if (kind != "default") std::_Exit(2);
#else
  if (kind != "default") { applicable = false; return nullptr; }
#endif
  api::Event event = nullptr;
  CHECK(api::EventCreateWithFlags(&event, flags));
  return event;
}

template<class T> static int publication(const std::string& producer,
                                        const std::string& event_kind,
                                        unsigned iterations, size_t bytes) {
  bool applicable = true;
  api::Event event = make_event(event_kind, applicable);
  if (!applicable) {
    std::printf("RESULT {\"case\":\"D04\",\"status\":\"not_applicable\",\"event\":\"%s\",\"producer\":\"%s\",\"width\":%zu}\n",
                event_kind.c_str(), producer.c_str(), sizeof(T)*8);
    return 77;
  }
  HostBuffer payload(bytes), ready(sizeof(uint64_t), true);
  auto* host = static_cast<uint32_t*>(payload.host);
  auto* flag = static_cast<T*>(ready.host);
  __atomic_store_n(flag, T(0), __ATOMIC_RELEASE);
  void* device_source = nullptr;
  CHECK(api::Malloc(&device_source, bytes));
  api::Stream stream = nullptr;
  CHECK(api::StreamCreateWithFlags(&stream, api::nonblocking));
  const size_t words = bytes / sizeof(uint32_t);
  std::atomic<unsigned> checked{0};
  std::atomic<bool> started{false}, stop{false}, timed_out{false};
  unsigned stale = 0, after_sync_bad = 0;
  unsigned long long stale_words = 0;
  std::vector<uint32_t> snapshot(words);
  std::thread observer([&] {
    started.store(true, std::memory_order_release);
    for (unsigned epoch = 1; epoch <= iterations; ++epoch) {
      const auto deadline = Clock::now() + std::chrono::seconds(3);
      while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != T(epoch)) {
        if (stop.load(std::memory_order_relaxed)) return;
        if (Clock::now() > deadline) { timed_out.store(true); return; }
      }
      std::memcpy(snapshot.data(), host, bytes);
      size_t wrong = 0;
      for (size_t i = 0; i < words; ++i) wrong += snapshot[i] != pattern(epoch, i);
      if (wrong) { ++stale; stale_words += wrong; }
      checked.store(epoch, std::memory_order_release);
    }
  });
  while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
  for (unsigned epoch = 1; epoch <= iterations; ++epoch) {
    std::memset(host, 0xa5, bytes);
    auto* destination = producer == "kernel" ? static_cast<uint32_t*>(payload.device) :
                                              static_cast<uint32_t*>(device_source);
    fill_data<<<256, 256, 0, stream>>>(destination, words, epoch);
    CHECK(api::GetLastError());
    if (producer == "d2h") CHECK(api::MemcpyAsync(payload.host, device_source, bytes, api::d2h, stream));
    if (event) CHECK(api::EventRecord(event, stream));
    memop_check(stream_write<T>(stream, ready.device, T(epoch)), "stream_write");
    const auto deadline = Clock::now() + std::chrono::seconds(4);
    while (checked.load(std::memory_order_acquire) != epoch && !timed_out.load()) {
      if (Clock::now() > deadline) timed_out.store(true);
      std::this_thread::yield();
    }
    if (timed_out.load()) break;
    CHECK(api::StreamSynchronize(stream));
    for (size_t i = 0; i < words; ++i)
      if (host[i] != pattern(epoch, i)) { ++after_sync_bad; break; }
  }
  stop.store(true);
  observer.join();
  const bool timeout = timed_out.load() || checked.load() != iterations;
  std::printf("RESULT {\"case\":\"%s\",\"producer\":\"%s\",\"event\":\"%s\","
              "\"width\":%zu,\"bytes\":%zu,\"iterations\":%u,\"completed\":%u,"
              "\"stale_snapshots\":%u,\"stale_words\":%llu,\"bad_after_sync\":%u,"
              "\"timeout\":%s,\"status\":\"%s\"}\n",
              event_kind == "none" ? "D01" : "D04", producer.c_str(), event_kind.c_str(),
              sizeof(T)*8, bytes, iterations, checked.load(), stale, stale_words, after_sync_bad,
              timeout ? "true" : "false", timeout ? "timeout" : stale ? "observed_stale" :
              after_sync_bad ? "data_error" : "completed_correct");
  if (timeout) { std::fflush(nullptr); std::_Exit(124); }
  CHECK(api::StreamDestroy(stream));
  CHECK(api::Free(device_source));
  if (event) CHECK(api::EventDestroy(event));
  return stale || after_sync_bad ? 1 : 0;
}

template<class T> static int wait_probe(const std::string& test_case) {
  HostBuffer signal(sizeof(uint64_t), true), completion(4096);
  auto* host = static_cast<T*>(signal.host);
  auto* finished = static_cast<unsigned*>(completion.host);
  T current = 0, target = 0, mask = ~T(0);
  bool equal = false;
  const bool d02 = test_case == "eq-full" || test_case == "eq-mask";
  if (test_case == "eq-full") { current = target = 7; equal = true; }
  else if (test_case == "eq-mask") { current = T(0xA5000007u); target = 7; mask = 0xff; equal = true; }
  else if (test_case == "ahead") { current = 8; target = 7; }
  else if (test_case == "behind") { current = 6; target = 7; }
  else if (test_case == "wrap") { current = 0; target = ~T(0); }
  else if (test_case == "inverse-wrap") { current = ~T(0); target = 0; }
  else if (test_case == "half") { current = T(1) << (sizeof(T)*8-1); target = 0; }
  else if (test_case == "equal-max") current = target = ~T(0);
  else return 2;
  __atomic_store_n(host, current, __ATOMIC_RELEASE);
  __atomic_store_n(finished, 0u, __ATOMIC_RELEASE);
  api::Stream stream = nullptr;
  CHECK(api::StreamCreateWithFlags(&stream, api::nonblocking));
  // Force the completion kernel's module to load before an unsatisfied WAIT.
  // The CPU unlock responder is armed before either API submission below.
  finish_wait<<<1, 1, 0, stream>>>(static_cast<unsigned*>(completion.device));
  CHECK(api::GetLastError());
  CHECK(api::StreamSynchronize(stream));
  __atomic_store_n(finished, 0u, __ATOMIC_RELEASE);
  std::atomic<bool> armed{false};
  bool natural = false, complete = false;
  double elapsed_ms = 0;
  std::thread responder([&] {
    while (!armed.load(std::memory_order_acquire)) std::this_thread::yield();
    const auto begin = Clock::now();
    auto deadline = begin + std::chrono::milliseconds(100);
    while (!__atomic_load_n(finished, __ATOMIC_ACQUIRE) && Clock::now() < deadline)
      std::this_thread::yield();
    natural = __atomic_load_n(finished, __ATOMIC_ACQUIRE) != 0;
    elapsed_ms = std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
    if (!natural) __atomic_store_n(host, target, __ATOMIC_RELEASE);
    deadline = Clock::now() + std::chrono::seconds(2);
    while (!__atomic_load_n(finished, __ATOMIC_ACQUIRE) && Clock::now() < deadline)
      std::this_thread::yield();
    complete = __atomic_load_n(finished, __ATOMIC_ACQUIRE) != 0;
    if (!complete) {
      std::printf("RESULT {\"case\":\"%s\",\"variant\":\"%s\",\"diagnostic_unlock\":true,\"status\":\"timeout\"}\n",
                  d02 ? "D02" : "D03", test_case.c_str());
      std::fflush(nullptr);
      std::_Exit(124);
    }
  });
  armed.store(true, std::memory_order_release);
  memop_check(stream_wait<T>(stream, signal.device, target, equal, mask), "stream_wait");
  finish_wait<<<1, 1, 0, stream>>>(static_cast<unsigned*>(completion.device));
  CHECK(api::GetLastError());
  responder.join();
  std::printf("RESULT {\"case\":\"%s\",\"variant\":\"%s\",\"width\":%zu,"
              "\"initial\":%llu,\"target\":%llu,\"mask_argument\":%llu,"
              "\"native_mask_parameter\":%s,\"natural_completion\":%s,"
              "\"diagnostic_unlock\":%s,\"completed_after_observation\":%s,"
              "\"observation_ms\":%.3f,\"status\":\"%s\"}\n",
              d02 ? "D02" : "D03", test_case.c_str(), sizeof(T)*8,
              (unsigned long long)current, (unsigned long long)target, (unsigned long long)mask,
#if defined(LAB_HIP)
              "true",
#else
              "false",
#endif
              natural ? "true" : "false", natural ? "false" : "true", complete ? "true" : "false",
              elapsed_ms, !complete ? "timeout" : natural ? "completed_correct" : "blocked_then_released");
  if (!complete) { std::fflush(nullptr); std::_Exit(124); }
  CHECK(api::StreamSynchronize(stream));
  CHECK(api::StreamDestroy(stream));
  return 0;
}

static int async_copy(const std::string& direction, bool pageable, size_t bytes) {
  HostBuffer host(bytes, false, pageable, true);
  auto* h = static_cast<uint32_t*>(host.host);
  void* device = nullptr;
  CHECK(api::Malloc(&device, bytes));
  api::Stream stream = nullptr;
  CHECK(api::StreamCreateWithFlags(&stream, api::nonblocking));
  const size_t words = bytes / sizeof(uint32_t);
  for (size_t i = 0; i < words; ++i) h[i] = pattern(11, i);
  CHECK(api::Memcpy(device, h, bytes, api::h2d));
  bounded_delay<<<1, 1, 0, stream>>>(1000);
  CHECK(api::GetLastError());
  CHECK(api::StreamSynchronize(stream));
  for (unsigned repetition = 0; repetition < 3; ++repetition) {
    if (direction == "h2d") {
      for (size_t i = 0; i < words; ++i) h[i] = pattern(repetition+1, i);
    } else {
      fill_data<<<128, 256, 0, stream>>>(static_cast<uint32_t*>(device), words, repetition+1);
      CHECK(api::GetLastError());
      CHECK(api::StreamSynchronize(stream));
      std::memset(h, 0xa5, bytes);
    }
    bounded_delay<<<1, 1, 0, stream>>>(static_cast<unsigned long long>(device_clock_khz)*30);
    CHECK(api::GetLastError());
    const auto begin = Clock::now();
    CHECK(api::MemcpyAsync(direction == "h2d" ? device : host.host,
                           direction == "h2d" ? host.host : device, bytes,
                           direction == "h2d" ? api::h2d : api::d2h, stream));
    const double elapsed_us = std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
    const auto query = api::StreamQuery(stream);
    if (query != api::success && query != api::not_ready) runtime_check(query, "StreamQuery");
    CHECK(api::StreamSynchronize(stream));
    if (direction == "h2d") CHECK(api::Memcpy(h, device, bytes, api::d2h));
    size_t bad = 0;
    for (size_t i = 0; i < words; ++i) bad += h[i] != pattern(repetition+1, i);
    std::printf("RESULT {\"case\":\"D05\",\"direction\":\"%s\",\"host_memory\":\"%s\","
                "\"bytes\":%zu,\"repetition\":%u,\"delay_nominal_ms\":30,\"api_host_us\":%.3f,"
                "\"stream_complete_at_return\":%s,\"query_code\":%d,\"bad_words\":%zu,\"status\":\"%s\"}\n",
                direction.c_str(), pageable ? "pageable" : "pinned_default", bytes, repetition,
                elapsed_us, query == api::success ? "true" : "false", int(query), bad,
                bad ? "data_error" : "completed_correct");
    if (bad) return 1;
  }
  CHECK(api::StreamDestroy(stream));
  CHECK(api::Free(device));
  return 0;
}

__global__ void vote_shuffle(unsigned long long* output) {
  const unsigned lane = threadIdx.x;
#if defined(LAB_HIP)
  const unsigned long long participants = ~0ull;
#else
  const unsigned participants = ~0u;
#endif
  const auto vote = __ballot_sync(participants, lane % 2 == 0);
  const auto active = __activemask();
  auto* row = output + lane*7;
  row[0] = warpSize;
  row[1] = sizeof(vote);
  row[2] = sizeof(active);
  row[3] = static_cast<unsigned long long>(vote);
  row[4] = static_cast<unsigned long long>(active);
  row[5] = __shfl_sync(participants, lane, 0);
  row[6] = __shfl_sync(participants, lane, 0, 32);
}

static int warp_probe() {
  unsigned long long* device = nullptr;
  CHECK(api::Malloc(reinterpret_cast<void**>(&device), 64*7*sizeof(*device)));
  vote_shuffle<<<1, 64>>>(device);
  CHECK(api::GetLastError());
  std::vector<unsigned long long> values(64*7);
  CHECK(api::Memcpy(values.data(), device, values.size()*sizeof(*device), api::d2h));
  unsigned wrong = 0;
  for (unsigned lane = 0; lane < 64; ++lane) {
    auto* row = values.data() + lane*7;
    const auto width = row[0];
    const unsigned long long full = width == 64 ? ~0ull : ((1ull << width)-1);
    const auto even = full & 0x5555555555555555ull;
    wrong += row[3] != even || row[4] != full || row[5] != (lane/width)*width || row[6] != (lane/32)*32;
  }
  std::printf("RESULT {\"case\":\"D06\",\"warp_size\":%llu,\"ballot_result_bytes\":%llu,"
              "\"activemask_result_bytes\":%llu,\"ballot\":%llu,\"activemask\":%llu,"
              "\"lane32_default_shuffle\":%llu,\"lane32_width32_shuffle\":%llu,"
              "\"bad_lanes\":%u,\"status\":\"%s\"}\n", values[0], values[1], values[2],
              values[3], values[4], values[32*7+5], values[32*7+6], wrong,
              wrong ? "data_error" : "completed_correct");
  CHECK(api::Free(device));
  return wrong ? 1 : 0;
}

static int bounds_probe() {
  const void* kernels[] = {reinterpret_cast<const void*>(bounds_none), reinterpret_cast<const void*>(bounds_max256),
                           reinterpret_cast<const void*>(bounds_min2), reinterpret_cast<const void*>(bounds_min4)};
  const char* names[] = {"none", "max256", "min2", "min4"};
  unsigned* device = nullptr;
  CHECK(api::Malloc(reinterpret_cast<void**>(&device), 256*sizeof(unsigned)));
  unsigned total_bad = 0;
  for (unsigned k = 0; k < 4; ++k) {
    api::Attributes attributes{};
    CHECK(api::FuncGetAttributes(&attributes, kernels[k]));
    if (k == 0) bounds_none<<<1,256>>>(device);
    if (k == 1) bounds_max256<<<1,256>>>(device);
    if (k == 2) bounds_min2<<<1,256>>>(device);
    if (k == 3) bounds_min4<<<1,256>>>(device);
    CHECK(api::GetLastError());
    std::vector<unsigned> values(256);
    CHECK(api::Memcpy(values.data(), device, values.size()*sizeof(unsigned), api::d2h));
    unsigned bad = 0;
    for (unsigned i = 0; i < 256; ++i) bad += values[i] != i*17u+3;
    total_bad += bad;
    std::printf("RESULT {\"case\":\"D07\",\"variant\":\"%s\",\"registers\":%d,"
                "\"max_threads_per_block\":%d,\"local_bytes\":%zu,\"bad_words\":%u,\"status\":\"%s\"}\n",
                names[k], attributes.numRegs, attributes.maxThreadsPerBlock, attributes.localSizeBytes,
                bad, bad ? "data_error" : "completed_correct");
  }
  CHECK(api::Free(device));
  return total_bad ? 1 : 0;
}

static int cache_probe() {
  api::Cache original{};
  const auto get_before = api::DeviceGetCacheConfig(&original);
#if defined(LAB_HIP)
  api::Cache configs[] = {hipFuncCachePreferNone, hipFuncCachePreferShared, hipFuncCachePreferL1, hipFuncCachePreferEqual};
#else
  api::Cache configs[] = {cudaFuncCachePreferNone, cudaFuncCachePreferShared, cudaFuncCachePreferL1, cudaFuncCachePreferEqual};
#endif
  const char* labels[] = {"none", "shared", "l1", "equal"};
  unsigned* device = nullptr;
  CHECK(api::Malloc(reinterpret_cast<void**>(&device), 16*sizeof(unsigned)));
  unsigned bad_total = 0;
  for (unsigned i = 0; i < 4; ++i) {
    const auto rc = api::DeviceSetCacheConfig(configs[i]);
    api::Cache observed{};
    const auto get_after = api::DeviceGetCacheConfig(&observed);
    fill_data<<<1,16>>>(device, 16, 17);
    CHECK(api::GetLastError());
    std::vector<unsigned> values(16);
    CHECK(api::Memcpy(values.data(), device, 16*sizeof(unsigned), api::d2h));
    unsigned bad = 0;
    for (unsigned j = 0; j < 16; ++j) bad += values[j] != pattern(17,j);
    bad_total += bad;
    std::printf("RESULT {\"case\":\"D08\",\"preference\":\"%s\",\"enum_value\":%d,"
                "\"get_before_code\":%d,\"set_code\":%d,\"set_text\":\"%s\",\"get_after_code\":%d,"
                "\"reported_value\":%d,\"bad_words\":%u,\"status\":\"%s\"}\n", labels[i],
                int(configs[i]), int(get_before), int(rc), api::error(rc), int(get_after), int(observed),
                bad, bad ? "data_error" : rc == api::success ? "completed_correct" : "api_error");
  }
  if (get_before == api::success) {
    const auto rc = api::DeviceSetCacheConfig(original);
    std::printf("RESTORE {\"case\":\"D08\",\"code\":%d}\n", int(rc));
  }
  CHECK(api::Free(device));
  return bad_total ? 1 : 0;
}

static void identity() {
  int count = 0;
  CHECK(api::GetDeviceCount(&count));
  if (count != 1) { std::printf("SETUP_ERROR expected exactly one visible GPU, got %d\n", count); std::_Exit(2); }
  CHECK(api::SetDevice(0));
  CHECK(api::GetDeviceProperties(&properties, 0));
#if defined(LAB_HIP)
  device_clock_khz = properties.clockRate;
#else
  CHECK(cudaDeviceGetAttribute(&device_clock_khz, cudaDevAttrClockRate, 0));
#endif
  char pci[64]{};
  CHECK(api::DeviceGetPCIBusId(pci, sizeof(pci), 0));
  std::string actual(pci);
  std::transform(actual.begin(), actual.end(), actual.begin(), [](unsigned char c){return char(std::tolower(c));});
  const char* expected = std::getenv("LAB_EXPECT_PCI");
  if (!expected || actual != expected) {
    std::printf("SETUP_ERROR expected PCI=%s actual=%s\n", expected ? expected : "unset", actual.c_str());
    std::_Exit(2);
  }
  if (const char* cp = std::getenv("GPU_STREAMOPS_CP_WAIT"))
    if (std::string(cp) == "1") { std::printf("SETUP_ERROR CP_WAIT=1 forbidden\n"); std::_Exit(2); }
  int runtime = 0, driver = 0;
  CHECK(api::RuntimeGetVersion(&runtime));
  CHECK(api::DriverGetVersion(&driver));
  std::printf("IDENTITY {\"backend\":\"%s\",\"name\":\"%s\",\"pci\":\"%s\","
              "\"runtime_version\":%d,\"driver_api_version\":%d,\"warp_size\":%d,"
              "\"clock_khz\":%d,\"architecture\":\"%s\"}\n", api::backend, properties.name, pci,
              runtime, driver, properties.warpSize, device_clock_khz,
#if defined(LAB_HIP)
              properties.gcnArchName
#else
              "sm_120"
#endif
  );
  dump_dsos();
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 2) return 2;
  identity();
  const std::string command = argv[1];
  int rc = 2;
  if (command == "identity") rc = 0;
  else if (command == "pub" && argc == 7) {
    const unsigned width = std::stoul(argv[2]);
    const unsigned iterations = std::stoul(argv[5]);
    const size_t bytes = std::stoull(argv[6]);
    if (width == 32) rc = publication<uint32_t>(argv[3], argv[4], iterations, bytes);
    else if (width == 64) rc = publication<uint64_t>(argv[3], argv[4], iterations, bytes);
  } else if (command == "wait" && argc == 4) {
    if (std::string(argv[2]) == "32") rc = wait_probe<uint32_t>(argv[3]);
    else if (std::string(argv[2]) == "64") rc = wait_probe<uint64_t>(argv[3]);
  } else if (command == "async" && argc == 5) rc = async_copy(argv[2], std::string(argv[3]) == "pageable", std::stoull(argv[4]));
  else if (command == "warp") rc = warp_probe();
  else if (command == "bounds") rc = bounds_probe();
  else if (command == "cache") rc = cache_probe();
  dump_dsos();
  return rc;
}
