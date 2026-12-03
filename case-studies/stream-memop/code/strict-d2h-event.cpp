#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static void check(hipError_t rc, const char* expression) {
  if (rc != hipSuccess) throw std::runtime_error(std::string(expression) + ": " + hipGetErrorName(rc));
}
#define HIP(expr) check((expr), #expr)
static uint64_t load(uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
static void store(uint64_t* p, uint64_t value) { __atomic_store_n(p, value, __ATOMIC_RELEASE); }
static constexpr int H = 256, K = 4;
struct Input { uint16_t x[H]; int32_t ids[K]; float weights[K]; };
struct Output { uint16_t y[H]; };
struct Shared { Input input; Output output; };

static Input make_input(int step, int layer) {
  Input input{};
  for (int i = 0; i < H; ++i) input.x[i] = uint16_t(step * 107 + layer * 509 + i * 13 + 1);
  for (int i = 0; i < K; ++i) {
    input.ids[i] = (step * 3 + layer * 5 + i) % 97;
    input.weights[i] = float((step * 7 + layer * 11 + i) % 29 + 1) * 0.125f;
  }
  return input;
}
static Output transform(const Input& input) {
  Output result{};
  for (int i = 0; i < H; ++i) {
    uint32_t bits;
    std::memcpy(&bits, &input.weights[i % K], sizeof(bits));
    result.y[i] = input.x[i] ^ uint16_t(input.ids[i % K] * 31) ^ uint16_t(bits >> 16);
  }
  return result;
}
static uint64_t* signal_word() {
  uint64_t* p{};
  HIP(hipExtMallocWithFlags(reinterpret_cast<void**>(&p), sizeof(uint64_t), hipMallocSignalMemory));
  store(p, 0);
  return p;
}
static hipStreamBatchMemOpParams write_op(uint64_t* p, uint64_t value) {
  hipStreamBatchMemOpParams op{};
  op.operation = hipStreamMemOpWriteValue64;
  op.writeValue.address = reinterpret_cast<hipDeviceptr_t>(p);
  op.writeValue.value64 = value;
  op.writeValue.flags = hipStreamWriteValueDefault;
  return op;
}
static hipStreamBatchMemOpParams wait_op(uint64_t* p) {
  hipStreamBatchMemOpParams op{};
  op.operation = hipStreamMemOpWaitValue64;
  op.waitValue.address = reinterpret_cast<hipDeviceptr_t>(p);
  op.waitValue.value64 = 1;
  op.waitValue.flags = hipStreamWaitValueGte;
  return op;
}
static hipCtx_t context() { hipCtx_t ctx{}; HIP(hipCtxGetCurrent(&ctx)); return ctx; }
static void append_capture_op(hipStream_t stream, hipStreamBatchMemOpParams* op) {
  hipStreamCaptureStatus status{};
  hipGraph_t graph{};
  const hipGraphNode_t* dependencies{};
  size_t count{};
  HIP(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, &dependencies, &count));
  if (status != hipStreamCaptureStatusActive) throw std::runtime_error("capture not active");
  hipBatchMemOpNodeParams params{};
  params.ctx = context(); params.count = 1; params.paramArray = op;
  hipGraphNode_t node{};
  HIP(hipGraphAddBatchMemOpNode(&node, graph, dependencies, count, &params));
  HIP(hipStreamUpdateCaptureDependencies(stream, &node, 1, hipStreamSetCaptureDependencies));
}
static int inspect(hipGraph_t graph, const std::string& mode) {
  size_t count{}, edges{};
  HIP(hipGraphGetNodes(graph, nullptr, &count));
  HIP(hipGraphGetEdges(graph, nullptr, nullptr, &edges));
  std::vector<hipGraphNode_t> nodes(count);
  if (count) HIP(hipGraphGetNodes(graph, nodes.data(), &count));
  int copies = 0, memops = 0, kernels = 0, events = 0, writes = 0, waits = 0;
  for (auto node : nodes) {
    hipGraphNodeType type{}; HIP(hipGraphNodeGetType(node, &type));
    copies += type == hipGraphNodeTypeMemcpy;
    memops += type == hipGraphNodeTypeBatchMemOp;
    kernels += type == hipGraphNodeTypeKernel;
    events += type == hipGraphNodeTypeEventRecord;
    if (type == hipGraphNodeTypeBatchMemOp) {
      hipBatchMemOpNodeParams params{};
      HIP(hipGraphBatchMemOpNodeGetParams(node, &params));
      if (params.count != 1) throw std::runtime_error("expected single memop node");
      const auto& op = params.paramArray[0];
      if (op.operation == hipStreamMemOpWriteValue64) {
        ++writes;
        if (op.writeValue.value64 == 0) throw std::runtime_error("reset WRITE in graph");
      } else if (op.operation == hipStreamMemOpWaitValue64) ++waits;
      else throw std::runtime_error("unexpected graph memop");
    }
  }
  std::cout << "{\"stage\":\"graph\",\"mode\":\"" << mode << "\",\"nodes\":" << count
            << ",\"edges\":" << edges << ",\"memcpy\":" << copies << ",\"memops\":" << memops
            << ",\"kernels\":" << kernels << ",\"event_records\":" << events << "}" << std::endl;
  std::cout << "GRAPH writes=" << writes << " waits=" << waits << " reset_writes=0" << std::endl;
  return memops;
}
static bool native_capture_probe() {
  auto* ready = signal_word(); auto* done = signal_word(); store(done, 1);
  hipStream_t stream{}; hipGraph_t graph{};
  HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
  HIP(hipStreamWriteValue64(stream, ready, 19, hipStreamWriteValueDefault));
  HIP(hipStreamWaitValue64(stream, done, 1, hipStreamWaitValueGte, UINT64_MAX));
  HIP(hipStreamEndCapture(stream, &graph));
  HIP(hipStreamSynchronize(stream));
  const bool recorded = inspect(graph, "native-probe") == 2;
  std::cout << "{\"stage\":\"native_capture\",\"recorded\":" << (recorded ? "true" : "false")
            << ",\"ready_before_launch\":" << load(ready) << "}" << std::endl;
  HIP(hipGraphDestroy(graph)); HIP(hipStreamDestroy(stream)); HIP(hipFree(ready)); HIP(hipFree(done));
  return recorded;
}
static void identity() {
  int count{}, runtime{}, driver{}, capable{};
  HIP(hipGetDeviceCount(&count));
  if (count != 1) throw std::runtime_error("exactly one visible GPU required");
  HIP(hipSetDevice(0)); HIP(hipRuntimeGetVersion(&runtime)); HIP(hipDriverGetVersion(&driver));
  HIP(hipDeviceGetAttribute(&capable, hipDeviceAttributeCanUseStreamWaitValue, 0));
  hipDeviceProp_t prop{}; HIP(hipGetDeviceProperties(&prop, 0));
  char pci[32]{}; HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
  const char* expectedPci = std::getenv("MEMOP_EXPECTED_PCI");
  if (!expectedPci || std::strcmp(pci, expectedPci)) throw std::runtime_error("unexpected target PCI");
  Dl_info dso{}; dladdr(reinterpret_cast<void*>(&hipStreamWriteValue64), &dso);
  std::cout << "{\"stage\":\"identity\",\"runtime\":" << runtime << ",\"driver\":" << driver
            << ",\"device_count\":" << count << ",\"name\":\"" << prop.name << "\",\"arch\":\"" << prop.gcnArchName
            << "\",\"pci\":\"" << pci << "\",\"can_wait\":" << capable << ",\"hip_library\":\"" << dso.dli_fname << "\"}" << std::endl;
  std::ifstream maps("/proc/self/maps"); std::string line;
  while (std::getline(maps, line)) if (line.find(".so") != std::string::npos)
    std::cout << "MAP " << line << '\n';
  std::cout.flush();
  if (!capable) throw std::runtime_error("stream wait unavailable");
}

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "eager";
    const int layers = argc > 2 ? std::stoi(argv[2]) : 3;
    const int iterations = argc > 3 ? std::stoi(argv[3]) : 100;
    const std::string policy = argc > 4 ? argv[4] : "default";
    const std::string event_kind = argc > 5 ? argv[5] : "none";
    const bool release_event = event_kind != "none";
    unsigned event_flags = hipEventDisableTiming;
    if (event_kind == "release-event") event_flags |= hipEventReleaseToSystem;
    else if (event_kind == "device-event") event_flags |= hipEventReleaseToDevice;
    else if (event_kind != "none" && event_kind != "default-event") return 2;
    unsigned host_flags = hipHostMallocPortable | hipHostMallocMapped;
    if (policy == "coherent") host_flags |= hipHostMallocCoherent;
    else if (policy == "noncoherent") host_flags |= hipHostMallocNonCoherent;
    else if (policy != "default") return 2;
    std::cout << "{\"stage\":\"configuration\",\"host_policy\":\"" << policy
      << "\",\"host_flags\":" << host_flags << ",\"event_kind\":\"" << event_kind << "\"}" << std::endl;
    if (layers != 1 || iterations < 1) return 2;
    identity();
    const bool native = native_capture_probe();
    if (mode == "probe") return 0;
    if (mode == "capture-native" && !native) {
      std::cout << "{\"stage\":\"result\",\"mode\":\"capture-native\",\"status\":\"unsupported_native_capture\",\"pass\":false}" << std::endl;
      return 3;
    }
    if (mode != "eager" && mode != "capture-native" && mode != "capture-explicit" && mode != "explicit") return 2;
    auto* ready = signal_word(); auto* done = signal_word();
    Shared* shared{};
    HIP(hipHostMalloc(reinterpret_cast<void**>(&shared), sizeof(Shared), host_flags));
    std::memset(shared, 0xa5, sizeof(Shared));
    Input* device_input{}; Output* device_output{};
    HIP(hipMalloc(reinterpret_cast<void**>(&device_input), layers * sizeof(Input)));
    HIP(hipMalloc(reinterpret_cast<void**>(&device_output), layers * sizeof(Output)));
    hipStream_t stream{}; HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    std::vector<hipEvent_t> events(layers);
    if (release_event) for (auto& event : events) HIP(hipEventCreateWithFlags(&event, event_flags));
    std::vector<hipStreamBatchMemOpParams> ops(layers * 3);
    for (int l = 0; l < layers; ++l) {
      ops[3*l] = write_op(done, 0); ops[3*l+1] = write_op(ready, l + 1); ops[3*l+2] = wait_op(done);
    }
    std::atomic<int> step{0};
    std::atomic<bool> stop{false}, rescue{false};
    std::atomic<int64_t> heartbeat{std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count()};
    int served = 0, bad_input = 0;
    // During any timeout, continue releasing done until teardown. Such a run always fails.
    hipGraph_t graph{}; hipGraphExec_t executable{};
    auto enqueue = [&] {
      for (int l = 0; l < layers; ++l) {
        HIP(hipMemcpyAsync(shared->input.x, device_input[l].x, sizeof(shared->input.x), hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(shared->input.ids, device_input[l].ids, sizeof(shared->input.ids), hipMemcpyDeviceToHost, stream));
        HIP(hipMemcpyAsync(shared->input.weights, device_input[l].weights, sizeof(shared->input.weights), hipMemcpyDeviceToHost, stream));
        if (release_event) {
          if (mode == "eager") HIP(hipEventRecord(events[l], stream));
          else HIP(hipEventRecordWithFlags(events[l], stream, hipEventRecordExternal));
        }
        if (mode == "capture-explicit") {
          for (int i = 1; i < 2; ++i) append_capture_op(stream, &ops[3*l+i]);
          append_capture_op(stream, &ops[3*l+2]);
        } else {
          HIP(hipStreamWriteValue64(stream, ready, l + 1, hipStreamWriteValueDefault));
          HIP(hipStreamWaitValue64(stream, done, 1, hipStreamWaitValueGte, UINT64_MAX));
        }
        HIP(hipMemcpyAsync(device_output[l].y, shared->output.y, sizeof(shared->output.y), hipMemcpyHostToDevice, stream));
      }
    };
    if (mode == "explicit") {
      HIP(hipGraphCreate(&graph, 0));
      hipGraphNode_t previous{};
      auto copy = [&](void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
        hipGraphNode_t node{};
        HIP(hipGraphAddMemcpyNode1D(&node, graph, previous ? &previous : nullptr, previous ? 1 : 0, dst, src, bytes, kind));
        previous = node;
      };
      for (int l = 0; l < layers; ++l) {
        copy(shared->input.x, device_input[l].x, sizeof(shared->input.x), hipMemcpyDeviceToHost);
        copy(shared->input.ids, device_input[l].ids, sizeof(shared->input.ids), hipMemcpyDeviceToHost);
        copy(shared->input.weights, device_input[l].weights, sizeof(shared->input.weights), hipMemcpyDeviceToHost);
        if (release_event) {
          hipGraphNode_t node{};
          HIP(hipGraphAddEventRecordNode(&node, graph, &previous, 1, events[l])); previous = node;
        }
        for (int i = 1; i < 3; ++i) {
          hipBatchMemOpNodeParams params{}; params.ctx = context(); params.count = 1; params.paramArray = &ops[3*l+i];
          hipGraphNode_t node{};
          HIP(hipGraphAddBatchMemOpNode(&node, graph, &previous, 1, &params)); previous = node;
        }
        copy(device_output[l].y, shared->output.y, sizeof(shared->output.y), hipMemcpyHostToDevice);
      }
    } else if (mode != "eager") {
      HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
      enqueue();
      HIP(hipStreamEndCapture(stream, &graph));
    }
    if (graph) {
      const int memops = inspect(graph, mode);
      if (memops != 2*layers) throw std::runtime_error("missing graph memop nodes");
      HIP(hipGraphDebugDotPrint(graph, (mode+".dot").c_str(), 0));
      HIP(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    }
    heartbeat = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
    std::thread worker([&] {
      while (!stop.load()) {
        const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
        const uint64_t task = load(ready);
        if (task) {
          store(ready, 0);
          if (task > uint64_t(layers)) { rescue = true; store(done, 1); continue; }
          const Input expected = make_input(step.load(), int(task) - 1);
          const Input actual = shared->input;
          if (std::memcmp(&actual, &expected, sizeof(Input))) {
            ++bad_input;
            if (bad_input <= 6) std::cout << "{\"stage\":\"bad_cpu_input\",\"step\":" << step.load()
              << ",\"layer\":" << task-1 << ",\"expected_x0\":" << expected.x[0]
              << ",\"actual_x0\":" << actual.x[0] << ",\"expected_id0\":" << expected.ids[0]
              << ",\"actual_id0\":" << actual.ids[0] << "}" << std::endl;
          }
          shared->output = transform(actual);
          ++served; heartbeat = now; store(done, 1);
        } else if (rescue.load() || now - heartbeat.load() > 3000) {
          rescue = true; store(done, 1); std::this_thread::yield();
        } else std::this_thread::yield();
      }
    });
    struct JoinWorker {
      std::thread& thread;
      std::atomic<bool>& stop;
      std::atomic<bool>& rescue;
      ~JoinWorker() {
        if (thread.joinable()) {
          rescue = true;
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
          stop = true;
          thread.join();
        }
      }
    } join_worker{worker, stop, rescue};
    int bad_output = 0;
    std::vector<Input> inputs(layers); std::vector<Output> outputs(layers);
    for (int it = 1; it <= iterations; ++it) {
      for (int l = 0; l < layers; ++l) inputs[l] = make_input(it, l);
      step = it;
      store(done, 0); // One task: host re-arms the response before each launch.
      HIP(hipMemcpyAsync(device_input, inputs.data(), layers*sizeof(Input), hipMemcpyHostToDevice, stream));
      HIP(hipStreamSynchronize(stream));
      if (executable) HIP(hipGraphLaunch(executable, stream)); else enqueue();
      HIP(hipStreamSynchronize(stream));
      HIP(hipMemcpyAsync(outputs.data(), device_output, layers*sizeof(Output), hipMemcpyDeviceToHost, stream));
      HIP(hipStreamSynchronize(stream));
      for (int l = 0; l < layers; ++l) {
        const Output expected = transform(inputs[l]);
        if (std::memcmp(&expected, &outputs[l], sizeof(Output))) {
          ++bad_output;
          if (bad_output <= 6) std::cout << "{\"stage\":\"bad_gpu_output\",\"step\":" << it << ",\"layer\":" << l
            << ",\"expected_y0\":" << expected.y[0] << ",\"actual_y0\":" << outputs[l].y[0] << "}" << std::endl;
        }
      }
      if (rescue) break;
    }
    stop = true; worker.join();
    const bool good = !rescue && bad_input == 0 && bad_output == 0 && served == layers*iterations;
    std::cout << "{\"stage\":\"result\",\"mode\":\"" << mode << "\",\"layers\":" << layers
      << ",\"iterations\":" << iterations << ",\"served\":" << served << ",\"bad_cpu_inputs\":" << bad_input
      << ",\"bad_gpu_outputs\":" << bad_output << ",\"diagnostic_unlock\":" << (rescue?"true":"false")
      << ",\"pass\":" << (good?"true":"false") << "}" << std::endl;
    if (executable) HIP(hipGraphExecDestroy(executable)); if (graph) HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(stream)); HIP(hipFree(device_input)); HIP(hipFree(device_output));
    if (release_event) for (auto event : events) HIP(hipEventDestroy(event));
    HIP(hipHostFree(shared)); HIP(hipFree(ready)); HIP(hipFree(done));
    return good ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "{\"stage\":\"error\",\"message\":\"" << error.what() << "\"}" << std::endl;
    return 2;
  }
}
