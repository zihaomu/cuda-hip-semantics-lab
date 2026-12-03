// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// Opt-in contract investigation. API-owner confirmation of publication semantics
// and public batch/capture capability discovery precede normal CI registration.
// No OS or backend environment variable is interpreted as a feature query.
#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef HIP_MEMOP_PUBLICATION_STANDALONE
#include <hip_test_common.hh>
#endif

namespace {
void Check(hipError_t error, const char* call) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(call) + ": " + hipGetErrorString(error));
  }
}
#define MEMOP_CHECK(call) Check((call), #call)

enum class Submission { Eager, Batch, Capture, CaptureBatch, ExplicitGraph };

__host__ __device__ uint32_t Pattern(unsigned epoch, size_t i) {
  return 0x80000001u ^ (epoch * 107u) ^ (static_cast<uint32_t>(i) * 13007u);
}

__global__ void WriteDataShader(uint32_t* output, size_t words, unsigned epoch) {
  for (size_t i = size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < words;
       i += size_t{gridDim.x} * blockDim.x) {
    output[i] = Pattern(epoch, i);
  }
}

struct Buffer {
  void* host = nullptr;
  void* device = nullptr;
  bool signal;
  Buffer(size_t bytes, bool signalMemory) : signal(signalMemory) {
    if (signal) {
      MEMOP_CHECK(hipExtMallocWithFlags(&host, bytes, hipMallocSignalMemory));
      device = host;
    } else {
      MEMOP_CHECK(hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocCoherent));
      const auto error = hipHostGetDevicePointer(&device, host, 0);
      if (error != hipSuccess) {
        static_cast<void>(hipHostFree(host));
        host = nullptr;
        Check(error, "hipHostGetDevicePointer");
      }
    }
  }
  ~Buffer() {
    if (host) static_cast<void>(signal ? hipFree(host) : hipHostFree(host));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

struct Stream {
  hipStream_t handle = nullptr;
  Stream() { MEMOP_CHECK(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking)); }
  ~Stream() { static_cast<void>(hipStreamDestroy(handle)); }
};

struct Graph {
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  ~Graph() {
    if (exec) static_cast<void>(hipGraphExecDestroy(exec));
    if (graph) static_cast<void>(hipGraphDestroy(graph));
  }
};

template <typename T> struct Observer {
  std::atomic<unsigned> checked{0};
  std::atomic<bool> started{false}, stop{false}, timedOut{false};
  unsigned bad = 0;
  uint64_t badWords = 0;
  std::vector<uint32_t> snapshot;
  std::thread worker;
  Observer(T* ready, const uint32_t* host, size_t words, unsigned iterations)
      : snapshot(words), worker([this, ready, host, words, iterations] {
          started.store(true, std::memory_order_release);
          for (unsigned epoch = 1; epoch <= iterations; ++epoch) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (__atomic_load_n(ready, __ATOMIC_ACQUIRE) != static_cast<T>(epoch)) {
              if (stop.load(std::memory_order_relaxed)) return;
              if (std::chrono::steady_clock::now() > deadline) {
                timedOut = true;
                return;
              }
            }
            std::memcpy(snapshot.data(), host, words * sizeof(uint32_t));
            size_t wrong = 0;
            for (size_t i = 0; i < words; ++i) wrong += snapshot[i] != Pattern(epoch, i);
            if (wrong) {
              ++bad;
              badWords += wrong;
              if (bad <= 5) std::printf("MISMATCH epoch=%u wrong_words=%zu\n", epoch, wrong);
            }
            checked.store(epoch, std::memory_order_release);
          }
        }) {}
  void Join() {
    stop = true;
    if (worker.joinable()) worker.join();
  }
  ~Observer() { Join(); }
};

struct PublicationEvent {
  hipEvent_t handle = nullptr;
  explicit PublicationEvent(const std::string& kind) {
    if (kind == "none") return;
    unsigned flags = hipEventDisableTiming;
    if (kind == "system") flags |= hipEventReleaseToSystem;
    else if (kind == "device") flags |= hipEventReleaseToDevice;
    else if (kind != "default") throw std::runtime_error("unknown event kind");
    MEMOP_CHECK(hipEventCreateWithFlags(&handle, flags));
  }
  ~PublicationEvent() { if (handle) static_cast<void>(hipEventDestroy(handle)); }
};

struct Result {
  unsigned checked, badBeforeSync, badAfterSync;
  uint64_t badWords;
  bool timeout;
};

template <typename T>
Result Run(Submission submission, unsigned iterations, size_t bytes, bool signalReady, const std::string& eventKind) {
  const size_t words = bytes / sizeof(uint32_t);
  Buffer payload(bytes, false), readyMemory(signalReady ? sizeof(uint64_t) : 4096, signalReady);
  auto* host = static_cast<uint32_t*>(payload.host);
  auto* device = static_cast<uint32_t*>(payload.device);
  auto* ready = static_cast<T*>(readyMemory.host);
  __atomic_store_n(ready, T{0}, __ATOMIC_RELEASE);
  Stream stream;
  PublicationEvent event(eventKind);
  Graph graph;
  unsigned epoch = 1;
  size_t kernelWords = words;
  void* kernelArgs[] = {&device, &kernelWords, &epoch};
  hipKernelNodeParams kernelParams{};
  kernelParams.func = reinterpret_cast<void*>(WriteDataShader);
  kernelParams.gridDim = dim3(256);
  kernelParams.blockDim = dim3(256);
  kernelParams.kernelParams = kernelArgs;
  hipStreamBatchMemOpParams write{};
  write.operation = sizeof(T) == 4 ? hipStreamMemOpWriteValue32 : hipStreamMemOpWriteValue64;
  write.writeValue.address = readyMemory.device;
  write.writeValue.value64 = 1;
  hipBatchMemOpNodeParams batchParams{};
  MEMOP_CHECK(hipCtxGetCurrent(&batchParams.ctx));
  batchParams.count = 1;
  batchParams.paramArray = &write;
  hipGraphNode_t producer = nullptr, notification = nullptr;

  const auto enqueueWrite = [&] {
    if constexpr (sizeof(T) == 4) {
      MEMOP_CHECK(hipStreamWriteValue32(stream.handle, readyMemory.device, epoch,
                                        hipStreamWriteValueDefault));
    } else {
      MEMOP_CHECK(hipStreamWriteValue64(stream.handle, readyMemory.device, epoch,
                                        hipStreamWriteValueDefault));
    }
  };
  if (submission == Submission::Capture || submission == Submission::CaptureBatch) {
    MEMOP_CHECK(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeThreadLocal));
    hipLaunchKernelGGL(WriteDataShader, dim3(256), dim3(256), 0, stream.handle, device, words,
                       epoch);
    MEMOP_CHECK(hipGetLastError());
    if (event.handle) {
      MEMOP_CHECK(hipEventRecordWithFlags(event.handle, stream.handle, hipEventRecordExternal));
    }
    if (submission == Submission::CaptureBatch) {
      MEMOP_CHECK(hipStreamBatchMemOp(stream.handle, 1, &write, 0));
    } else {
      enqueueWrite();
    }
    MEMOP_CHECK(hipStreamEndCapture(stream.handle, &graph.graph));
    size_t count = 0;
    MEMOP_CHECK(hipGraphGetNodes(graph.graph, nullptr, &count));
    std::vector<hipGraphNode_t> nodes(count);
    MEMOP_CHECK(hipGraphGetNodes(graph.graph, nodes.data(), &count));
    for (const auto node : nodes) {
      hipGraphNodeType type;
      MEMOP_CHECK(hipGraphNodeGetType(node, &type));
      if (type == hipGraphNodeTypeKernel && !producer) producer = node;
      if (type == hipGraphNodeTypeBatchMemOp && !notification) notification = node;
    }
    if (count != size_t(2 + bool(event.handle)) || !producer || !notification) {
      throw std::runtime_error("capture did not record one producer and one notification");
    }
  } else if (submission == Submission::ExplicitGraph) {
    MEMOP_CHECK(hipGraphCreate(&graph.graph, 0));
    MEMOP_CHECK(hipGraphAddKernelNode(&producer, graph.graph, nullptr, 0, &kernelParams));
    hipGraphNode_t predecessor = producer;
    if (event.handle) {
      MEMOP_CHECK(hipGraphAddEventRecordNode(&predecessor, graph.graph, &producer, 1, event.handle));
    }
    MEMOP_CHECK(hipGraphAddBatchMemOpNode(&notification, graph.graph, &predecessor, 1, &batchParams));
  }
  if (graph.graph) {
    size_t count = 0;
    MEMOP_CHECK(hipGraphGetNodes(graph.graph, nullptr, &count));
    std::vector<hipGraphNode_t> nodes(count);
    MEMOP_CHECK(hipGraphGetNodes(graph.graph, nodes.data(), &count));
    unsigned events = 0, writes = 0;
    for (auto node : nodes) {
      hipGraphNodeType type;
      MEMOP_CHECK(hipGraphNodeGetType(node, &type));
      events += type == hipGraphNodeTypeEventRecord;
      if (type == hipGraphNodeTypeBatchMemOp) {
        hipBatchMemOpNodeParams params{};
        MEMOP_CHECK(hipGraphBatchMemOpNodeGetParams(node, &params));
        if (params.count != 1 || params.paramArray[0].writeValue.value64 != 1) {
          throw std::runtime_error("unexpected notification or reset WRITE");
        }
        ++writes;
      }
    }
    if (events != unsigned(bool(event.handle)) || writes != 1) {
      throw std::runtime_error("missing publication event or single WRITE");
    }
    std::printf("GRAPH nodes=%zu event_records=%u writes=%u reset_writes=0\n", count, events, writes);
    MEMOP_CHECK(hipGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0));
  }

  Observer<T> observer(ready, host, words, iterations);
  while (!observer.started.load(std::memory_order_acquire)) std::this_thread::yield();
  unsigned badAfterSync = 0;
  for (epoch = 1; epoch <= iterations; ++epoch) {
    std::memset(host, 0xa5, bytes);
    write.writeValue.value64 = epoch;
    if (graph.exec) {
      MEMOP_CHECK(hipGraphExecKernelNodeSetParams(graph.exec, producer, &kernelParams));
      MEMOP_CHECK(hipGraphExecBatchMemOpNodeSetParams(graph.exec, notification, &batchParams));
      MEMOP_CHECK(hipGraphLaunch(graph.exec, stream.handle));
    } else {
      hipLaunchKernelGGL(WriteDataShader, dim3(256), dim3(256), 0, stream.handle, device, words,
                         epoch);
      MEMOP_CHECK(hipGetLastError());
      if (event.handle) MEMOP_CHECK(hipEventRecord(event.handle, stream.handle));
      if (submission == Submission::Batch) {
        MEMOP_CHECK(hipStreamBatchMemOp(stream.handle, 1, &write, 0));
      } else {
        enqueueWrite();
      }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (observer.checked.load(std::memory_order_acquire) != epoch && !observer.timedOut.load()) {
      if (std::chrono::steady_clock::now() > deadline) observer.timedOut = true;
      std::this_thread::yield();
    }
    if (observer.timedOut.load()) break;
    MEMOP_CHECK(hipStreamSynchronize(stream.handle));  // Snapshot is already checked.
    for (size_t i = 0; i < words; ++i) {
      if (host[i] != Pattern(epoch, i)) {
        ++badAfterSync;
        break;
      }
    }
  }
  observer.Join();
  const auto checked = observer.checked.load();
  return {checked, observer.bad, badAfterSync, observer.badWords,
          observer.timedOut.load() || checked != iterations};
}
}  // namespace

#ifdef HIP_MEMOP_PUBLICATION_STANDALONE
int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    if (argc != 7) throw std::runtime_error("usage: WIDTH ITERATIONS BYTES MODE mapped|signal none|system|device|default");
    const auto width = std::stoul(argv[1]);
    const auto iterations = std::stoul(argv[2]);
    const auto bytes = std::stoull(argv[3]);
    const std::string mode = argv[4], ready = argv[5], eventKind = argv[6];
    if ((width != 32 && width != 64) || !iterations || iterations > 1000000 || bytes < 4 ||
        bytes % 4 || bytes > (size_t{1} << 30) || (ready != "mapped" && ready != "signal")) {
      throw std::runtime_error("invalid arguments");
    }
    Submission submission;
    if (mode == "eager")
      submission = Submission::Eager;
    else if (mode == "batch")
      submission = Submission::Batch;
    else if (mode == "capture")
      submission = Submission::Capture;
    else if (mode == "capture-batch")
      submission = Submission::CaptureBatch;
    else if (mode == "graph")
      submission = Submission::ExplicitGraph;
    else
      throw std::runtime_error("unknown submission mode");
    const char* blocking = std::getenv("HIP_LAUNCH_BLOCKING");
    if (blocking && blocking[0] && std::strcmp(blocking, "0")) {
      throw std::runtime_error("HIP_LAUNCH_BLOCKING must be unset or 0");
    }
    int count = 0, version = 0;
    MEMOP_CHECK(hipGetDeviceCount(&count));
    if (count != 1) throw std::runtime_error("requires exactly one visible target GPU");
    MEMOP_CHECK(hipSetDevice(0));
    MEMOP_CHECK(hipRuntimeGetVersion(&version));
    char pci[32]{};
    MEMOP_CHECK(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    const char* expectedPci = std::getenv("MEMOP_EXPECTED_PCI");
    if (!expectedPci || std::strcmp(pci, expectedPci)) throw std::runtime_error("unexpected target PCI");
    hipDeviceProp_t prop{};
    MEMOP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("IDENTITY hip=%d pci=%s arch=%s width=%lu bytes=%llu mode=%s ready=%s\n", version,
                pci, prop.gcnArchName, width, bytes, mode.c_str(), ready.c_str());
    const auto result = width == 32
                            ? Run<uint32_t>(submission, iterations, bytes, ready == "signal", eventKind)
                            : Run<uint64_t>(submission, iterations, bytes, ready == "signal", eventKind);
    std::printf(
        "RESULT {\"width\":%lu,\"bytes\":%llu,\"iterations\":%lu,\"checked\":%u,"
        "\"bad_before_sync\":%u,\"bad_after_sync\":%u,\"bad_words\":%llu,"
        "\"timeout\":%d}\n",
        width, bytes, iterations, result.checked, result.badBeforeSync, result.badAfterSync,
        static_cast<unsigned long long>(result.badWords), int(result.timeout));
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
      if (line.find(".so") != std::string::npos) std::printf("MAP %s\n", line.c_str());
    }
    if (result.timeout) return 124;
    return result.badBeforeSync || result.badAfterSync ? 1 : 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ERROR %s\n", error.what());
    return 2;
  }
}
#else
// Hidden until the default publication contract is agreed. A matching explicit
// filter opts in; this does not claim a generic batch feature-discovery solution.
TEMPLATE_TEST_CASE("Unit_hipStreamMemOp_KernelPublication", "[.memop-publication-contract]",
                   uint32_t, uint64_t) {
  const size_t bytes = GENERATE(size_t{4096}, size_t{1048576}, size_t{8388608});
  const unsigned iterations = bytes == 1048576 ? 2000 : 250;
  const auto result = Run<TestType>(Submission::Eager, iterations, bytes, false);
  INFO("bytes=" << bytes << ", checked=" << result.checked << ", bad=" << result.badBeforeSync);
  CHECK_FALSE(result.timeout);
  CHECK(result.checked == iterations);
  CHECK(result.badBeforeSync == 0);
  CHECK(result.badAfterSync == 0);
}

TEMPLATE_TEST_CASE("Unit_hipStreamMemOp_KernelPublication_BatchGraph", "[.memop-batch-contract]",
                   uint32_t, uint64_t) {
  const auto mode = GENERATE(Submission::Batch, Submission::Capture, Submission::CaptureBatch,
                             Submission::ExplicitGraph);
  const auto result = Run<TestType>(mode, 64, 1048576, false);
  INFO("mode=" << static_cast<unsigned>(mode) << ", bad=" << result.badBeforeSync);
  CHECK_FALSE(result.timeout);
  CHECK(result.checked == 64);
  CHECK(result.badBeforeSync == 0);
  CHECK(result.badAfterSync == 0);
}
#endif
