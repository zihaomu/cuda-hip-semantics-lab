# CUDA and HIP semantics beyond API mapping

**English** · [简体中文](blog.zh-CN.md)

Porting examples updated 2026-12-03 · Comparisons collected November 26. See the end for validation.

When you port CUDA code to HIP, names are often the first visible change. Include `hip/hip_runtime.h`, replace `cudaMalloc` with `hipMalloc` and the stream, event and kernel calls already look familiar. AMD's HIPIFY provides [official API mappings][mapping-runtime] to help with this step.

These tools do much of the work. Mapping names and compiling the code still leave important questions.

Has the GPU finished when the call returns? After a setter succeeds, will launch enforce the limit? Do identically named fast math functions produce the same special values? Check the contracts, conditions and actual behavior.

We designed two rounds of minimal experiments on a Radeon AI PRO R9700 and a GeForce RTX 5090 across 16 topics. **A CUDA-to-HIP mapping alone cannot establish equivalence of observable behavior.** The findings include differences allowed by documentation, hardware capabilities and questions about the boundary between documentation and implementation.

## What we compared

A subsequent audit covered 13 official HIPIFY 10.1 tables. Consider a one-line example unrelated to synchronization. For the exactly representable half `1.5`, `__half2int_rn(h)` returned `2` on RTX 5090 and `1` on R9700. For ties to even, use `__float2int_rn(__half2float(h))` on the HIP device. Widening to float is exact. This expression matched native CUDA and an independent rounding reference on all 63,488 finite half patterns. [Rounding experiment and full comparison](full_audit/README.md)

| Item | AMD | NVIDIA |
|---|---|---|
| GPU | Radeon AI PRO R9700, gfx1201 | GeForce RTX 5090, sm_120 |
| Software | ROCm 10.1, HIP 7.16.26385 | CUDA Toolkit 13.4.92 |
| Compiler | AMD clang 24 | nvcc 13.4.92 |
| Execution | Isolated stock HIP without a candidate patch | One isolated device, CUDA Driver + Runtime |
| Actual warpSize | 32 | 32 |

The observations apply to these environments. Official sources mainly use HIP `docs-10.1.0` and CUDA `archive/13.0.0`. **The documentation baseline and actual CUDA 13.4 toolchain are labeled separately.** Other releases and the current development branches require their own checks.

We kept commands, source snapshots, binary SHA256 hashes, loaded HIP/CUDA DSO paths and hashes, and raw exit codes. We checked final data as well as API status and timing. See [round one](lab/RESULTS.md), [round two](lab/ADDITIONAL_RESULTS.md) and [reproduction instructions](lab/REPRODUCE.md).

Find porting code by case ID. `HIP(call)` checks status and stops the example on error. Excerpts use the complete program's variable names. Compile the examples first, then adapt a snippet to your stream, allocator or launch path. [16 cases and commands](porting/README.md) · [Complete HIP program](porting/examples.hip) · [Reusable functions](porting/recipes.hpp)

## One fast division function can return 1 or 0

Start with an example independent of streams and CPU/GPU handoffs.

```cpp
__global__ void probe(const float* x, const float* y,
                      float* fast_result, float* ordinary_result) {
    fast_result[0] = __fdividef(x[0], y[0]);
    ordinary_result[0] = x[0] / y[0];
}
```

Both platforms call their fast approximate division `__fdividef`. Inputs come from device buffers to prevent constant folding. We left global fast math off and used ordinary `/` as a control in the same kernel.

| Input | HIP `__fdividef` | CUDA `__fdividef` | Ordinary `/` on both devices |
|---|---:|---:|---:|
| `1 / 3` | Same bits | Same bits | Same bits |
| **`2^127 / 2^127`** | **1** | **0** | **1** |
| `1 / 2^127` | `2^-127` | **0** | `2^-127` |
| `infinity / 2^127` | infinity | NaN | infinity |

Ordinary real arithmetic makes the zero in the second row look wrong. The [CUDA fast intrinsic documentation][cuda-fast-divide] describes special handling for very large denominators. For a finite numerator and denominator magnitude between `2^126` and `2^128`, this fast function can yield the observed zero. The corresponding infinite numerator case yields NaN.

This observation is consistent with the documented CUDA behavior. **Ordinary arithmetic cannot predict every boundary of identically named fast functions.** HIP matched ordinary division for these inputs. Its accuracy across other functions and ranges remains a separate question.

Include the actual range, extremes, subnormals and NaNs in numerical qualification. Distinguish ordinary operations from fast intrinsics. Check whether each contract permits a difference before discussing tolerances, alternatives or fixes.

Boundary cases reveal assumptions that tests with a few small normal values can easily miss.

<a id="d16"></a>

**D16 · Choose the numerical target first.** For an ordinary floating-point quotient, where `2^127 / 2^127` should give 1, use `float q = x / y;` on both sides with fixed flags. We used `-O2` without global fast math. If your CUDA baseline deliberately depends on fast division for very large finite denominators, use this HIP device code.

```cpp
#include <hip/hip_runtime.h>
#include "divide.hpp"
__global__ void divide_one(const float* x, const float* y, float* out) {
    out[0] = fast_divide_large_y(x[0], y[0]);  // CUDA equivalent is __fdividef(x[0], y[0])
}
```

This function checks binary32 bits for the strict interval `2^126 < |y| < +∞`. For finite numerators, XOR of the signs produces signed zero. Infinite or NaN numerators yield NaN. Other denominators go to HIP fast division. Specify a separate policy for NaN payloads or full-domain bitwise equality. We tested the exact lower bound and the next representable value. Of 56 comparisons with native 5090 results, 39 matched bitwise, including signed zeros. The other 17 were NaNs on both sides with different bits. [HIP function](porting/divide.hpp) · [Inputs shared by native CUDA and HIP](porting/divide_probe.cu) · [CUDA math documentation][cuda-fast-divide]

## How long does StreamDestroy wait on the host?

Consider a lifetime operation.

```cpp
// Corresponding operations in the two backends
cudaStreamDestroy(cuda_stream);
hipStreamDestroy(hip_stream);
```

Both calls destroy a stream. In each nonblocking stream we queued a bounded delay kernel of roughly 30 ms, a real data write and a completion event. We then timed destroy on the host. The event only measured completion and played no role in a memop notification protocol.

| Observation | HIP / R9700 | CUDA / RTX 5090 |
|---|---:|---:|
| Host duration of destroy | **25.22 ms** | **3.51 µs** |
| Completion event ready on return | Yes | No |
| Output after waiting for completion | Correct | Correct |

This is one isolated scenario. The queued delay separates waiting from early return. GPU clocks and other conditions affect duration. The table measures neither a latency distribution nor intrinsic destroy overhead.

[CUDA][cuda-stream] describes immediate return with outstanding work and resource reclamation after completion. [HIP][hip-stream] permits waiting for queued commands before destruction. Each observation fits its description.

Code relying on asynchronous destruction for CPU/GPU overlap may acquire a host wait after porting. Conversely, using destroy as a universal completion signal can lead to premature resource access on CUDA.

If the host must wait here, add explicit synchronization. If reclamation latency matters, measure lifetime behavior on the intended version and backend. A prefix substitution leaves these decisions unresolved.

<a id="d10"></a>

**D10 · Release foreground ownership while keeping the CPU busy.** Split the CUDA pattern of submitting the last operation and immediately calling `cudaStreamDestroy(s)`. On HIP, record an event after the final submission. Hand the stream and event to a pending reclamation object so the main loop can continue.

```cpp
RetiredStream ticket;
HIP(retire(s, ticket));                  // Success clears s. Keep the ticket and buffers.
// In later loop iterations retain a NotReady ticket and continue other work.
if (ticket.done) {
    auto rc = collect(ticket);
    if (rc != hipErrorNotReady) HIP(rc);
}
// ……
// Wait for outstanding tickets only when reclaiming everything at shutdown.
if (ticket.done) HIP(collect(ticket, /*drain=*/true));
```

This assumes an ordinary exclusively owned stream whose submissions have ended, managed by the host owner on the same device. Keep one ticket per in-flight stream with the relevant buffer owners until completion. This removes an explicit wait from the critical path. Event creation and submission still cost time. To wait for the result directly, use `HIP(hipStreamSynchronize(s)); HIP(hipStreamDestroy(s));`. [Complete retire / collect implementation](porting/recipes.hpp) · [HIP stream lifetime][hip-stream]

## A pointer offset can change host behavior in Memset

Suppose a program allocates device memory and gives part of the allocation to a suballocator or temporary buffer.

```cpp
// Run in the respective CUDA and HIP programs
cudaMemset(static_cast<unsigned char*>(cuda_base) + 16, 0xab, 4096);
hipMemset(static_cast<unsigned char*>(hip_base) + 16, 0xab, 4096);
```

We queued a bounded delay in the default stream, then called Memset at the base and offsets of 1 and 16 bytes. We repeated each three times, measured host duration, queried stream status at return and checked every byte.

| Address and API | HIP median host time / state at return | CUDA median host time / state at return |
|---|---|---|
| `Memset(base, …)` | 9.03 µs / pending | 3.74 µs / pending |
| `Memset(base+1, …)` | **22.02 ms / complete** | **3.42 µs / pending** |
| `Memset(base+16, …)` | **22.03 ms / complete** | **3.47 µs / pending** |
| `MemsetAsync` at the same addresses | All returned early | All returned early |

All data checks passed. The difference was whether the host waited for earlier work. The 16-byte offset also rules out a simple explanation based solely on misalignment.

[CUDA synchronization behavior][cuda-sync] distinguishes device and host memory cases. The [HIP function page][hip-memory] leaves the observed base versus interior behavior unspecified. We record an observable implementation difference. A HIP specification violation remains unproven.

Check pools, suballocators and tensor views in particular. An application may lack the underlying base address and still incur a pointer-dependent wait. Correct results can hide a change in parallel execution.

The explicit Async control avoided this blocking. Preserve stream order and buffer lifetimes when using it.

<a id="d09"></a>

**D09 · Preserve the sub-buffer bytes and original stream order.** For the ordinary device allocation above, the CUDA call used the default stream. Here is the HIP equivalent. Pass an explicit stream if it already carries every dependency.

```cpp
HIP(hipMemsetAsync(static_cast<unsigned char*>(base) + 16, 0xab, 4096, 0));
```

`base` must have at least `16 + 4096` valid bytes. Match the original default stream mode, including per-thread defaults. Queue consumers in the same stream or add events across streams. Before CPU access or reclamation wait for the last use. The example checks 16 sentinel bytes on either side of the fill. [Offset fill and copy back](porting/examples.hip) · [HIP memory API][hip-memory]

## A successful setter and getter can hide different enforcement

Many applications set a kernel attribute and confirm the value with a getter. Also verify how the attribute constrains subsequent operations.

For a kernel using dynamic shared memory, we ran these calls.

```cpp
cudaFuncSetAttribute(cuda_kernel,
                     cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);

hipFuncSetAttribute(hip_kernel,
                    hipFuncAttributeMaxDynamicSharedMemorySize, 1024);
```

Both setters succeeded and both getters reported 1024 bytes. We then requested 512 and 2048 bytes of dynamic shared memory.

| Operation | HIP / R9700 | CUDA / RTX 5090 |
|---|---|---|
| Launch with 512 bytes | Success, correct output | Success, correct output |
| Launch with 2048 bytes | **Success, correct output** | **Launch rejected, invalid argument** |

Successful kernels wrote the first and last shared memory bytes and returned a result. We checked actual output alongside node counts and API status. The 2048-byte request was within both GPUs' physical capacity.

[CUDA documentation][cuda-execution] describes the requested maximum dynamic shared memory size. The [HIP enum documentation][hip-enums] warns that AMD may ignore some hints and controls. This leaves the status of a potential HIP bug open.

**A readable configuration value does not guarantee enforcement at launch.** If the application relies on a hard boundary, test it or enforce it explicitly in the submission path.

<a id="d14"></a>

**D14 · Enforce the application limit at submission.** If the CUDA caller expects rejection above 1 KiB, route every HIP launch through one launcher. Keep the setter and its error handling, especially when requesting real device resources. The 1 KiB limit below belongs to this kernel's application configuration.

```cpp
constexpr unsigned shared_cap = 1024;
// ... call hipFuncSetAttribute with shared_cap during initialization ...
hipError_t launch_shared(hipStream_t s, unsigned* out, size_t bytes) {
    if (bytes < 2 || bytes > shared_cap) return hipErrorInvalidValue;
    sample_shared<<<1, 1, bytes, s>>>(out, static_cast<unsigned>(bytes));
    return hipGetLastError();
}
```

This kernel needs at least two bytes to write its first and last bytes separately. Valid requests remain subject to device limits. Check asynchronous errors at completion. Store mutable limits per kernel and device and validate Graph node creation and updates too. The example checks that 512 bytes gives 46 and 2048 is rejected without touching the output sentinel. [Full launcher](porting/recipes.hpp) · [Calls and assertions](porting/examples.hip)

## Small type and unit differences reach program logic

Beyond host timing, numerics and configuration, some differences appear directly in types and parameter units.

| Pair | Documentation and evidence | Porting considerations |
|---|---|---|
| `__ballot_sync`, `__activemask` | Both cards used wave32. HIP returned **8 bytes**, CUDA **4 bytes** | Match mask types, shifts and popcount |
| Default width of `__shfl_sync` | Both default to `warpSize` and grouped lanes identically here | Test wave64 separately. AMD targets vary |
| Second argument of `__launch_bounds__(256, 2)` | AMD LLVM IR `waves-per-eu=2`, CUDA PTX `minnctapersm 2` | Warps per execution unit versus blocks per SM |

See [HIP language extensions][hip-language] for ballot types and shuffle conditions. AMD's [porting guide][hip-porting] specifies the launch-bounds conversion. We retained [LLVM IR](lab/runs/20261126-initial/amd-formal/bounds.ll) and [PTX](lab/runs/20261126-initial/nvidia-remote/formal/bounds.ptx).

All launch-bounds variants returned correct data. An unchanged register count in a small kernel says little about performance in a complex one. The tests establish units and representations. Measure costs separately.

<a id="d06"></a>

**D06 · Preserve CUDA's 32-lane vote and broadcast.** CUDA code often uses `__ballot_sync(0xffffffffu, pred)` and `__shfl_sync(0xffffffffu, value, 0)` with a mask per 32 threads. This HIP implementation assumes **one-dimensional blocks and full, converged 32-lane groups**.

```cpp
const unsigned long long participants = __activemask();
const unsigned base = (threadIdx.x % warpSize) & ~31u;
const auto wave_votes = __ballot_sync(participants, pred);
const unsigned votes32 = static_cast<unsigned>(wave_votes >> base);
const unsigned count = __popc(votes32);
const auto first = __shfl_sync(participants, value, 0, 32);
```

On wave64, shift the upper group before taking the low 32 bits. On wave32 the shift is zero. For a whole-wave vote keep the 64-bit result and use `__popcll(wave_votes)`. For partial CUDA masks, map logical participants to physical lanes. All named threads must execute the same call and shuffle source lanes must participate. This example covers full groups and was tested on wave32. [vote32 function](porting/recipes.hpp) · [HIP warp built-ins][hip-language]

<a id="d07"></a>

**D07 · Preserve the launch limit, then tune occupancy.** Start a functional port of CUDA `__launch_bounds__(256, 2)` with one argument. The maximum threads per block remains in force. Retune the second argument for the AMD target.

```cpp
__global__ __launch_bounds__(256) void group_example(/* original kernel parameters */);
// Query theoretical resident blocks for this build with 64 threads and zero dynamic LDS.
int blocks;
HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, group_example, 64, 0));
```

To port the tuning hint, use AMD's configuration-specific conversion. In **WGP mode with wave32**, `(2 * 256) / (32 * 4) = 4`, so try `__launch_bounds__(256, 4)`. CU mode uses a separate formula in the guide. Query with the real block size and dynamic LDS. Decide using actual throughput, registers and spills. Resource availability and scheduling determine real concurrency. [Kernel and occupancy query](porting/examples.hip) · [AMD porting guide][hip-porting]

## Check what “greater than or equal” means at wraparound

Comparison rules can change a protocol. CUDA Driver `cuStreamWaitValue*` and HIP `hipStreamWaitValue*` have official mappings with differences in arguments and boundaries.

HIP adds a mask absent from [CUDA WAIT][cuda-memop]. With `current=0xA5000007` and `target=7`, HIP EQ on the low eight bits completed naturally. CUDA full-word EQ remained pending until we wrote 7 diagnostically. That release is counted separately.

GTE wraparound is easy to overlook. [CUDA documentation][cuda-memop] specifies a cyclic comparison using a wrapped difference interpreted as signed. The [HIP page][hip-memop] shows a masked magnitude comparison. We observed the following at both 32 and 64 bits.

| current / target, max means all bits set | HIP | CUDA |
|---|---|---|
| `8 / 7` | Completed naturally | Completed naturally |
| `6 / 7` | Pending | Pending |
| **`0 / max`** | **Pending** | **Completed naturally** |
| **`max / 0`** | **Completed naturally** | **Pending** |

Pending means incomplete during the observation window. An independent CPU responder then released the wait for cleanup. The raw results distinguish natural completion, diagnostic release and final cleanup.

Ordinary unsigned `>=` and cyclic GTE differ. Specify wraparound and maximum outstanding distance. This issue is independent of pre-notification publication. A fence cannot repair a comparison algorithm.

<a id="d02"></a>

**D02 · Map full-word CUDA equality to HIP EQ with all bits set.** Allocate a separate signal slot and use the same width on both ends. Check stream WAIT support with `hipDeviceAttributeCanUseStreamWaitValue`. The producer must progress independently and retain the value until consumer acknowledgement so an unobserved EQ value cannot be overwritten.

```cpp
void* signal;
HIP(hipExtMallocWithFlags(&signal, sizeof(uint64_t), hipMallocSignalMemory));
__atomic_store_n(static_cast<uint64_t*>(signal), uint64_t{0}, __ATOMIC_RELEASE);
// Start an independent producer to publish target before queuing an operation that may wait.
HIP(hipStreamWaitValue64(s, signal, target, hipStreamWaitValueEq, UINT64_MAX));
// Reuse the slot or call hipFree(signal) only after the consumer finishes.
```

For `cuStreamWaitValue32(..., CU_STREAM_WAIT_VALUE_EQ)`, still allocate an 8-byte signal slot. Initialize and publish with 32-bit accesses and call `hipStreamWaitValue32(..., hipStreamWaitValueEq, UINT32_MAX)`. Pass `0xff` only to compare the low eight bits. [Producer and WAIT](porting/examples.hip) · [HIP WAIT][hip-memop]

<a id="d03"></a>

**D03 · Preserve cyclic CUDA GTE.** HIP full-mask GTE works for counters in one non-wrapping interval less than half the counter space apart. If a CPU-owned sequence can skip or wrap, evaluate the threshold on the CPU producer and latch the result in a dedicated slot for each waiter. The GPU waits for EQ(1).

```cpp
// U is uint32_t or uint64_t. Subtract at original width. A clear high bit means reached.
if (reached_cyclic(current, target))
    __atomic_store_n(signal, uint64_t{1}, __ATOMIC_RELEASE);
// GPU stream. signal is a private uint64_t slot initialized to 0.
HIP(hipStreamWaitValue64(s, signal, 1, hipStreamWaitValueEq, UINT64_MAX));
```

The CPU producer checks the current value at registration and on each update. Hold 1 until consumption finishes. If different threads register and update, use a common lock or equivalent protocol to avoid missed updates. The example sets `target=0` and jumps from `UINT64_MAX` to 1, allowing the consumer to proceed. At exactly half the space the comparison is false. Interpreting sequence numbers as time requires outstanding distances below half the space. A fixed GPU, NIC or external writer would have to participate in a different handoff. [Comparison and publication](porting/recipes.hpp) · [CUDA cyclic WAIT][cuda-memop]

## The original visibility problem in context

We started with FreeToken hybrid computing. The GPU produces data, writes ready and the CPU reads the data after seeing ready. This depends on publication of the data before notification becomes visible.

In independent eager tests on November 26, kernel → default WRITE with a 1 MiB mapped/coherent payload gave 300/300 mismatched snapshots for each of the 32- and 64-bit notifications on R9700 and 0/300 each on 5090. All data was correct after synchronization. An explicit event before notification passed. Disabling the system fence brought stale data back. The single 1 MiB D2H variant passed on both and is separate from historical multi-copy D2H and Graph protocols.

CUDA documents a stream-scoped fence before ordinary WRITE in the [WRITE flags][cuda-write-flags]. The reviewed HIP pages describe order after earlier commands finish without equivalent wording. Neither the mapping nor this experiment establishes which layer, if any, violated a HIP contract.

The application adopted an explicit handoff. See the [original article](case-studies/stream-memop/blog.md) and [memop analysis](memop_publication.md) for the library proposal and its closure. Firmware, driver and CLR responsibility remain open. The practical lesson is to state every guarantee the application relies on.

<a id="d01"></a>
<a id="d04"></a>

**D01 / D04 · Let the CPU consume data as soon as it sees ready.** When porting CUDA `producer → cuStreamWriteValue64(default)`, use CPU-readable, GPU-writable payload memory and a separate ready allocation. For this mapped/coherent example, record a system-release event between the final producer and notification in one HIP stream. Use a matching-width acquire load on the CPU.

```cpp
// Initialize once per in-flight slot. host_payload and gpu_alias share an allocation.
HIP(hipHostMalloc(&host_payload, bytes, hipHostMallocMapped | hipHostMallocCoherent));
HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu_alias), host_payload, 0));
HIP(hipExtMallocWithFlags(&signal, sizeof(uint64_t), hipMallocSignalMemory));
HIP(hipEventCreateWithFlags(&release, hipEventDisableTiming | hipEventReleaseToSystem));
auto* ready = static_cast<uint64_t*>(signal);
__atomic_store_n(ready, uint64_t{0}, __ATOMIC_RELEASE);

// Eager, same s. Epochs start at 1.
write_epoch<<<grid, block, 0, s>>>(gpu_alias, epoch);
HIP(hipGetLastError());
HIP(hipEventRecord(release, s));
HIP(hipStreamWriteValue64(s, ready, epoch, hipStreamWriteValueDefault));
// CPU reads host_payload after __atomic_load_n(ready, __ATOMIC_ACQUIRE) == epoch
```

For 32-bit notifications use `hipStreamWriteValue32` and 32-bit host atomics with the same 8-byte allocation. For D2H queue `hipMemcpyAsync(host_payload, device_src, bytes, hipMemcpyDeviceToHost, s)` before recording. Join cross-stream producers into the publication stream with explicit dependencies. Wait for CPU acknowledgement before overwriting data. Keep both allocations and the event until their last use finishes. Handle unsupported initialization directly. If blocking is acceptable, read after `hipStreamSynchronize(s)` at the handoff.

For repeated publication in a **Graph**, use `hipEventRecordWithFlags(release, s, hipEventRecordExternal)` during capture. In explicit construction use `hipGraphAddEventRecordNode` with producer → record → WRITE dependencies. Keep events and allocations alive across replays and give concurrent slots independent objects. A standalone `__threadfence_system()` in one thread cannot establish these dependencies. [Eager example](porting/examples.hip) · [Historical capture and explicit Graph program](case-studies/stream-memop/code/strict-kernel-event.cpp) · [HIP coherence guide](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html) · [HIP event flags](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html)

For a GPU-only execution dependency, record an event and wait in the other HIP stream as below. If the CPU must wait, call `hipEventSynchronize(release)` on the system-release event above to omit ready and polling. Create timing-enabled events for timing. [HIP coherence guide](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html)

```cpp
HIP(hipEventCreateWithFlags(&done, hipEventDisableTiming));
HIP(hipEventRecord(done, producer_stream));
HIP(hipStreamWaitEvent(consumer_stream, done, 0));
// Submit consumers in consumer_stream. Call hipEventDestroy(done) after the last use.
```

## Allocations, releases and device capabilities

<a id="d05"></a>

**D05 · Define when an asynchronous copy returns buffer ownership.** If CUDA passes ordinary malloc memory to `cudaMemcpyAsync` while the CPU continues working, use a persistent pinned staging buffer on HIP and queue transfers in a designated stream. This preserves CPU preparation → GPU use → CPU output access.

```cpp
unsigned char* stage;
HIP(hipHostMalloc(&stage, bytes, hipHostMallocDefault));
std::memcpy(stage, input, bytes);                 // input is immediately reusable
HIP(hipMemcpyAsync(device, stage, bytes, hipMemcpyHostToDevice, s));
// Queue the kernel that uses device in s.
HIP(hipMemcpyAsync(stage, device, bytes, hipMemcpyDeviceToHost, s));
// The CPU can do other work. The transfer still owns stage.
HIP(hipStreamSynchronize(s));
std::memcpy(output, stage, bytes);
HIP(hipHostFree(stage));
```

For pipelining, keep a staging buffer per slot. Record completion after the last transfer and wait only before reuse. For synchronous D2H use `hipMemcpy(output, device, bytes, hipMemcpyDeviceToHost)` after ensuring source production has completed. Pinned memory enables overlap. Actual overlap depends on hardware and workload. [Pinned/pageable comparison](lab/RESULTS.md) · [Pinned round trip](porting/examples.hip) · [CUDA synchronization][cuda-sync]

<a id="d11"></a>

**D11 · Free after the last consumer.** In these tests, ordinary Free waited differently for unrelated work depending on ordinary versus pooled allocation. On HIP devices with memory pools, preserve CUDA's `cudaMallocAsync → use → cudaFreeAsync` stream order.

```cpp
int pools;
HIP(hipDeviceGetAttribute(&pools, hipDeviceAttributeMemoryPoolsSupported, device_id));
if (pools) HIP(hipMallocAsync(&ptr, bytes, s));
else       HIP(hipMalloc(&ptr, bytes));
// Submit every use of ptr in s.
if (pools) HIP(hipFreeAsync(ptr, s));
else {
    HIP(hipStreamSynchronize(s));
    HIP(hipFree(ptr));
}
```

When another stream consumes the pointer, wait there for an allocation/production event. The freeing stream should then call `hipStreamWaitEvent` for the last consumer's completion event. All uses precede release. If CUDA relied on free as a device-wide barrier, call `hipDeviceSynchronize()` where full completion is needed. [Same-stream allocation and release](porting/examples.hip) · [Free test conditions](lab/ADDITIONAL_RESULTS.md) · [HIP stream-ordered allocator](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/stream_ordered_allocator.html)

<a id="d13"></a>

**D13 · Get an explicit device alias for direct GPU access to host memory.** The HIP equivalent of `cudaHostAlloc(..., cudaHostAllocMapped) + cudaHostGetDevicePointer` follows. For ordinary `malloc`, check the type even if `hipPointerGetAttributes` succeeds. With `hipMemoryTypeUnregistered`, a returned alias alone cannot establish accessibility.

```cpp
unsigned *host, *gpu;
HIP(hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocCoherent));
HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu), host, 0));
// Kernel uses gpu. CPU reads host after completion. Finish with hipHostFree(host).
```

For existing pageable input, use D05 staging with explicit H2D/D2H. Direct HMM/pageable access requires separate device, OS and memory qualification. Here we verified a GPU write followed by a CPU read through explicit mapping. [Mapped writeback](porting/examples.hip) · [Pointer attributes](lab/ADDITIONAL_RESULTS.md)

<a id="d08"></a>

**D08 · Omit an optional L1/shared cache hint on HIP.** For `cudaDeviceSetCacheConfig(cudaFuncCachePreferShared)`, the R9700 setter succeeded but the getter remained None. For data reuse between threads, declare LDS in the kernel and use a block barrier. All 64 threads in this example reach the barrier.

```cpp
__shared__ int tile[64];
const unsigned i = threadIdx.x;
tile[i] = int(i);
__syncthreads();
int neighbor = tile[(i + 1) % 64];
```

Keep shared accesses and barriers in a correct shared-memory kernel. Removing the cache hint requires no rewrite. The snippet expresses programmable reuse. We have no equivalent R9700 call here to enforce physical cache partitioning. Benchmark performance with the target kernel. [LDS kernel](porting/examples.hip) · [HIP device configuration](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html)

<a id="d12"></a>

**D12 · CUDA printf FIFO size affects logging strategy.** If the goal of `cudaDeviceSetLimit(cudaLimitPrintfFifoSize, bytes)` is to avoid losing diagnostics, first check HIP's corresponding status. Querying `hipLimitPrintfFifoSize` on R9700 returned `hipErrorUnsupportedLimit`. This concerns FIFO configuration only. Device printf support is a separate issue.

```cpp
size_t fifo;
auto rc = hipDeviceGetLimit(&fifo, hipLimitPrintfFifoSize);
if (rc == hipSuccess) rc = hipDeviceSetLimit(hipLimitPrintfFifoSize, requested_bytes);
if (rc == hipErrorUnsupportedLimit) {
    // Use application-owned structured records. The caller handled this expected error.
    (void)hipGetLastError();
} else {
    HIP(rc);
}
```

For one value per work item, allocate a `capacity * sizeof(unsigned)` device buffer. Write `if (id < capacity) records[id] = value;` with a globally unique `id`. After completion copy records back and format on the CPU. Count truncated records when work exceeds capacity. For complete logs, allocate for the upper bound or run in batches. This preserves content and capacity control. CUDA printf variadic formatting and output timing require separate handling. The example collects the first 7 records from 64 threads and checks the eighth sentinel. [Bounded logging and verification](porting/examples.hip)

<a id="d15"></a>

**D15 · Translate priorities by role.** If `cudaStreamCreateWithPriority(..., -5)` requests the highest available priority, use the highest level returned by the HIP device. Use `least` for background streams and default 0 for ordinary streams.

```cpp
int least, greatest;
HIP(hipDeviceGetStreamPriorityRange(&least, &greatest));
hipStream_t urgent;
HIP(hipStreamCreateWithPriority(&urgent, hipStreamNonBlocking, greatest));
// The owner reclaims urgent after submissions end.
```

Smaller numbers mean higher priority. We observed `[-5, 0]` on 5090 and `[-1, 1]` on R9700. Applications using six priorities must combine some levels here. Enforce strict ordering with event dependencies. Tests checked the priority of created streams. Scheduling latency requires separate measurement. [Creation and readback](porting/examples.hip) · [HIP stream priorities][hip-stream]

## Add semantic checks to the porting workflow

Official mappings identify a starting API. Follow up with these questions.

| Question | Verification |
|---|---|
| Does success mean submission or device completion? | Time the host, independently observe device completion and verify real data |
| Do parameters, types and units agree? | Inspect signatures, return types and boundary inputs. Keep IR/PTX where useful |
| Is a setting enforced, advisory or potentially ignored? | Check the contract, read back the value, then test acceptance and rejection |
| Do memory type, pointer and allocation origin matter? | Cover pinned/pageable, base/offset and ordinary/asynchronous allocations |
| Is a numerical difference permitted error, a special-value rule or an issue to investigate? | Separate ordinary operations from fast intrinsics and test actual ranges and extremes |
| Which devices and versions does the result cover? | Pin the toolchain and runtime identities. Record observations separately from public contracts |

CUDA-style APIs simplify porting. Once the call structure is in place, verify completion time, numerical boundaries, configuration effects and resource requirements. Application qualification tests help distinguish changes needed in calls, protocol assumptions, contract interpretation or the runtime itself.

## Resources and reproduction

- The 16 topics use [47 CUDA → HIP entries](api_pairs.csv), comprising 46 function mappings and one language qualifier. The broader HIPIFY 10.1 Runtime table lists 60 HIP names in Memory Management alone. [Official Runtime table][mapping-runtime]
- [Round one, D01–D08](lab/RESULTS.md) covers publication, WAIT, events, Async, warps, launch bounds and cache.
- [Round two, D09–D16](lab/ADDITIONAL_RESULTS.md) covers Memset, destruction, Free, limits, pointers, shared memory configuration, priority and fast division.
- [Compilable probes](lab/src/additional_lab.cpp), [build and run scripts](lab/scripts/run_suite.py) and [reproduction instructions](lab/REPRODUCE.md).
- [Round one raw results](lab/runs/20261126-initial/comparison.json) and [round two raw results](lab/runs/20261126-additional/comparison.json) with their respective [audit](lab/runs/20261126-initial/audit.json) and [audit](lab/runs/20261126-additional/audit.json).
- [Official source index](sources.md) and [round two page retrieval metadata](lab/runs/20261126-additional/official-docs.json).

November 26 tests measured original behavior. On December 3 we built and ran migration examples on R9700 with stock HIP and used native CUDA fast division on RTX 5090 as a reference. The Graph example draws on earlier independent verification. Wave64 and application throughput need target-specific measurements. Timings illustrate return behavior under the stated conditions. [Per-example results and reproduction commands](porting/README.md)

[mapping-runtime]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html
[cuda-fast-divide]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
[cuda-stream]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html
[hip-stream]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html
[cuda-sync]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html
[hip-memory]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html
[cuda-execution]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EXECUTION.html
[hip-enums]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[hip-language]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html
[hip-porting]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html
[cuda-memop]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html
[hip-memop]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[cuda-write-flags]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141
