# Why can the CPU still see stale data after the GPU signals? Investigating a HIP and CUDA handoff

**English** · [简体中文](blog.zh-CN.md)

> Update, 2026-11-05. The author closed library proposal #13877 without merging it. The [closing reply](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6646606759) confirms the decision to publish explicitly in the application under the current HIP contract. The open status below reflects November 4. Experimental results and technical recommendations stand.

2026-11-04 · Independent reproduction data collected 2026-10-27. Application status checked through 2026-11-04.

In FreeToken's hybrid CPU/GPU MoE inference, the GPU sends activations and routing data to the CPU. The CPU runs some experts and returns their outputs. The most dangerous failure can be silent. The handshake succeeds while the model uses the previous input.

We saw the GPU produce data and write `ready`. The CPU observed the current `ready`, read the input immediately and found old values. A standalone HIP/C++ program reproduced this without the model or PyTorch.

The matching RTX 5090/CUDA control showed no stale data. This article combines code, documentation and measurements to show which guarantees matter and how to hand off data on deployed ROCm. **Use available HIP APIs to establish explicit publication without depending on an unmerged library patch.**

The application fix [FreeToken #764](https://github.com/FlashML-org/FreeToken/pull/764) merged on 2026-11-03. At review time, library proposal [ROCm/rocm-systems #13877](https://github.com/ROCm/rocm-systems/pull/13877) remained open and unmerged. A reviewer questioned the API guarantees, the appropriate layer for a fix and its cost. These questions remain unresolved. The observations alone cannot establish a chip, driver or firmware defect.

## 1. Data must arrive before notification

The application reduces to this sequence.

```text
GPU: D2H(activation, expert_ids, weights)
     → WRITE(ready)

CPU: acquire-load(ready)
     → read inputs → compute experts → release-store(done)

GPU: WAIT(done) → read/copy CPU results → continue
```

Two addresses are involved, a business payload `payload` and a small signal `ready`. Once the CPU observes this round's notification, it should be able to read this round's data.

```mermaid
flowchart LR
    A[GPU writes current payload] --> B[System-scope publication before notification]
    B --> C[GPU updates ready]
    C --> D[CPU observes ready with acquire]
    D --> E[CPU reads current payload]
```

Execution order in a stream and the order in which a CPU sees data through another address require separate guarantees. An `acquire` constrains the receiver. It cannot supply missing publication on the sender. Neither can `volatile` replace device-side publication.

**A valid signal allocation leaves the publication of a separate payload unresolved.** Check notification address eligibility, CPU/GPU access to the payload, coherence and ordering between the two addresses individually.

## 2. A counterexample without a model, copy or Graph

To isolate D2H and Graph effects we used a reviewer's direct kernel scenario.

1. Allocate a payload accessible to both processors and a separate notification allocation.
2. Initialize the payload to `0xa5` each round to make stale data obvious.
3. Launch 256 blocks of 256 threads to write an epoch-dependent pattern.
4. Submit one default WRITE on the same non-default stream to signal the CPU.
5. Observe the epoch with acquire on the CPU, immediately copy the payload and check every word.
6. Synchronize the stream on the main thread **only after the CPU check**, then check again.

This case uses no application GPU fence, GPU WAIT or preceding `WRITE(done=0)`. An extra WRITE can change submission or publication timing. A passing test with it cannot replace a single-notification test.

The producer kernels perform the same work.

```cpp
// Sketch. See code/ for complete sources with timeouts and error handling.
__global__ void writeDataShader(uint32_t* output, size_t words, uint32_t epoch) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < words; i += size_t(gridDim.x) * blockDim.x) {
    output[i] = 0x80000001u ^ (epoch * 107u) ^ (uint32_t(i) * 13007u);
  }
}
```

On NVIDIA the CUDA runtime launches the kernel and the **CUDA Driver API** submits the notification.

```cpp
writeDataShader<<<256, 256, 0, stream>>>(payload_device, words, epoch);
RT(cudaGetLastError());
DR(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream),
                      reinterpret_cast<CUdeviceptr>(ready_device),
                      epoch, CU_STREAM_WRITE_VALUE_DEFAULT));
// Take the CPU snapshot before cudaStreamSynchronize.
```

The function is the driver entry `cuStreamWriteValue64`. There is no corresponding runtime call named `cudaStreamWriteValue64` in this example. The complete program initializes a compatible CUDA context and passes GPU-accessible device aliases.

On AMD the submission looks like this.

```cpp
hipLaunchKernelGGL(WriteDataShader, dim3(256), dim3(256), 0, stream,
                   payload_device, words, epoch);
MEMOP_CHECK(hipGetLastError());
MEMOP_CHECK(hipStreamWriteValue64(stream, ready_device, epoch,
                                 hipStreamWriteValueDefault));
// Take the CPU snapshot before hipStreamSynchronize as well.
```

HIP uses `hipHostMallocMapped | hipHostMallocCoherent` for the payload, obtains a device alias with `hipHostGetDevicePointer` and uses `hipExtMallocWithFlags(..., hipMallocSignalMemory)` for notification. CUDA uses valid mapped pinned allocations. We compare the logical protocol. Cache policy and physical memory properties can differ.

Both CPU observers follow this order. The complete version includes a timeout.

```cpp
while (__atomic_load_n(ready_host, __ATOMIC_ACQUIRE) != epoch) {
  // Check the timeout here in the full program. This shows observation order only.
}
std::memcpy(snapshot.data(), payload_host, bytes);
validate_every_word(snapshot, epoch);  // No prior stream sync. Derive the reference from the epoch.
```

Complete sources for [CUDA](code/cuda_memop_publication.cu) and [HIP kernel/WRITE/event](code/strict-kernel-event.cpp) are byte-identical to the historical tests. Check SHA256 offline.

## 3. Wrong at notification, correct after synchronization

These historical measurements came from two independent hosts. They were not rerun for this article.

| Item | NVIDIA control | AMD control |
|---|---|---|
| GPU | GeForce RTX 5090 / sm_120 | Radeon AI PRO R9700 / gfx1201 |
| Software | nvcc 13.0.88, libcudart 13.0.96, driver 615.71.09 | Pinned ROCm 10.1 foundation, stock HIP 7.16.26385 |
| Notification | Default CUDA driver WRITE32/64 | Default HIP WRITE32/64 |
| payload | mapped host memory | mapped coherent host memory |
| Baseline submission | Eager | Eager |

ROCm release and HIP component version are distinct. HIP 7.16 here belongs to ROCm 10.1. The standalone programs loaded no PyTorch. The evidence includes actual DSO paths and hashes.

Each width ran 250 rounds at 4 KiB, 2,000 at 1 MiB and 250 at 8 MiB, totaling 5,000 rounds across both widths.

| Protocol | Bad snapshots at CPU notification / rounds checked | Errors after stream sync | Timeouts |
|---|---:|---:|---:|
| RTX 5090 kernel → default WRITE | 0 / 5000 | 0 | 0 |
| R9700 kernel → default WRITE | 4991 / 5000 | 0 | 0 |
| R9700 kernel → system-release event → default WRITE | 0 / 5000 | 0 | 0 |

**One round contributes at most one snapshot error**, even if 100,000 words differ. The rates describe this deliberately constructed protocol test. They cannot estimate a GPU's general memory read error rate.

Here is the HIP log for 1 MiB with a 64-bit notification.

```text
IDENTITY hip=71626385 pci=0000:c3:00.0 arch=gfx1201 width=64 bytes=1048576 mode=eager ready=signal
MISMATCH epoch=1 wrong_words=76676
MISMATCH epoch=2 wrong_words=102188
RESULT {"width":64,"bytes":1048576,"iterations":2000,"checked":2000,"bad_before_sync":2000,"bad_after_sync":0,"bad_words":208712448,"timeout":0}
```

Adding the event gave zero `bad_before_sync` and `bad_after_sync` in 2,000 matching rounds. CUDA also gave zero for both. See [HIP without the event](evidence/hip/matrix-kernel-eager-none-64-1048576-2000.log), [HIP with the event](evidence/hip/matrix-kernel-eager-system-64-1048576-2000.log) and [CUDA](evidence/cuda/write64-1048576bytes.log).

Graphs preserved the difference. Across 15,000 rounds of HIP eager submission, native capture and explicit Graphs, 14,991 produced stale data without an event and 0/15,000 with one. A separate strict D2H → notification → CPU computation → return program ran 20,000 tasks in four submission modes. Without an event, 16,789 tasks had wrong CPU inputs and corresponding GPU outputs. With an event, both counts were zero. The input and output failures affected the same tasks. Counting 33,578 would double-count them.

CUDA's independent 5,000 rounds covered only an eager kernel producer. CUDA D2H and Graph modes remain outside this control. See the [data notes](evidence/README.md) for full grouping.

## 4. Similar names, different documented guarantees

The [CUDA 13.0 WRITE flags](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141) describe a fence before ordinary WRITE similar to `__threadfence_system()` with stream scope. The same passage excludes the no-barrier flag from v2.

This helps explain how a default notification can serve as a handoff point. Allocation, device aliases and access methods still matter. Arbitrary pointers, peripherals and concurrent protocols need their own checks.

The [HIP 10.1 stream memory operations guide](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html) marks these interfaces Beta. It says WRITE follows completion of earlier commands in the stream. The page reserves WRITE flags and provides no equivalent pre-notification publication statement. Similar names cannot transfer CUDA barrier options and guarantees.

| Guarantee | What the application must check |
|---|---|
| Execution order | Which stream operations precede this one? |
| Synchronization scope | Does it cover other agents such as the CPU? |
| Publication time | Is the data published before notification becomes visible? |
| Memory eligibility | Do payload and flag allow this CPU/GPU access pattern? |
| Graph retention | Does the required action execute on every replay? |

The paired result establishes a behavioral difference for the tested protocol. **It cannot by itself establish a HIP contract violation or identify a failing hardware component.** Applications still need a working solution whether the proposed library change is classified as an enhancement or a fix.

## 5. Why SYSTEM scope alone is insufficient

The WRITE helper in the [pinned device library source](https://github.com/ROCm/llvm-project/blob/d6f6cb691863e9258034ab48c1dfce21689d5606/amd/device-libs/opencl/src/misc/amdblit.cl#L805) contains this operation.

```cpp
atomic_store_explicit(ptrUlong, value,
                      memory_order_relaxed, memory_scope_all_svm_devices);
```

System scope and relaxed ordering coexist. Scope defines the observers covered. Ordering constrains which earlier writes they must see first. To evaluate this helper, also inspect the caller's barriers and dependencies.

Consider the notification kernel's **completion release**. If the CPU observes a `ready` store issued partway through the kernel, a release at kernel completion may occur too late for the CPU read. AQL controls support this hypothesis. They neither identify a unique cache level holding stale data nor establish that firmware ignored a requested guarantee.

This is why inserting an otherwise empty kernel running only `__threadfence_system()` leaves a question open. CUDA WRITE documents stream scope. A fence in one device thread requires an additional synchronization argument to cover other kernels, workgroups or SDMA producers.

## 6. Implementations with existing HIP

### A. Wait for an explicit host synchronization point

If the CPU can block, start with this simple baseline.

```cpp
HIP_CHECK(hipMemcpyAsync(host_payload, device_payload, bytes,
                        hipMemcpyDeviceToHost, stream));
HIP_CHECK(hipStreamSynchronize(stream));
consume_on_cpu(host_payload);  // Read after host synchronization.
```

Alternatively, record a suitable event and wait for it on the CPU. HIP's [coherence guide](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html) lists visibility at synchronization points and permits `hipEventReleaseToSystem` to request a system release. Use memory compatible with the synchronization method.

Blocking may reduce CPU/GPU overlap. In an MoE round trip, `hipStreamSynchronize` after the GPU has queued WAIT(done) but before the CPU computes done can deadlock. Place the baseline CPU read before queuing the GPU WAIT or reorganize dependencies.

### B. Record an explicit publication event between data and notification

To retain an asynchronous handshake and Graphs, we tested the following order locally.

```text
D2H or kernel produces payload
→ system-release event
→ WRITE(ready)
→ CPU acquire/read/compute
→ CPU release(done)
→ GPU WAIT(done)
```

Here are the key calls. The attached sources contain error-checking macros and the full program.

```cpp
hipEvent_t publication = nullptr;
HIP_CHECK(hipEventCreateWithFlags(
    &publication, hipEventDisableTiming | hipEventReleaseToSystem));

// Production or copying of the current payload is already queued in this stream.
HIP_CHECK(hipEventRecordWithFlags(publication, stream, hipEventRecordExternal));
HIP_CHECK(hipStreamWriteValue64(stream, ready, epoch, hipStreamWriteValueDefault));
```

The flags serve different purposes. `hipEventReleaseToSystem` requests system-scope publication when recording the event. `hipEventRecordExternal` retains an actual event-record node during capture for Graph replay. The [event documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html) describes this behavior. A successful `hipEventRecord` call alone cannot establish retention.

Keep events, buffers and notification parameters alive through replay and recapture. Avoid overlapping recordings to one event. Concurrent graphs or multiple in-flight tasks cannot always share one global event. FreeToken keeps an event per task. See the [pinned merge](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/kernel/csrc/cpu_moe/gpu_sync_hip.cpp#L247).

This approach expresses the desired API behavior and passed the current tests. Its coverage excludes arbitrary memory types, peer/NIC access, other GPUs and unrestricted concurrency. Default and device events also passed some controls. We cannot attribute the result to one particular cache instruction. Explicit system release communicates the required semantics.

### C. Publish inside the producer kernel

For small per-layer inputs and frequent handshakes, fuse copying and signaling. In FreeToken's KernelIO, threads in one block copy the inputs. **Every writing thread** performs a system fence, the block synchronizes and a designated thread updates the flag.

This publication excerpt comes from the [merged code](code/freetoken/gpu_sync_io.cu). It omits the input copy and cannot compile as a standalone kernel.

```cpp
// Omitted cooperative writes to io_x, io_ids and io_w within this block.
__threadfence_system();
__syncthreads();
if (threadIdx.x == 0) {
  *has_cpu = 1;
  *done = 0;
  __threadfence_system();
  *ready = task;
  __threadfence_system();
}
```

The writing threads participate in publication. A final fence in an arbitrary thread cannot substitute for their work. `__syncthreads()` covers one block. A multi-block protocol needs additional coordination.

KernelIO also combines small copies, skips tasks with no CPU routes and fuses reading and accumulating CPU output. Better speed cannot establish a free system fence or assign the same cost to copy or wait APIs. Verify actual data for each memory type, dtype, Graph path and handoff direction.

## 7. What landed in FreeToken

Merge `9cacd0896c9beb67d88c22a38be54236023b4605` uses several paths on AMD.

- Prefer existing KernelIO when BF16 conditions are met and the probe passes.
- When KernelIO is unavailable or FP16/FP32 use copies, use an appropriate copy/event/memop handoff. Eager can fall back to a host function without a memop handshake.
- Startup checks use the model's actual activation dtype and an **independent synchronous CPU reference**. They cover changing inputs, routing, empty CPU tasks and Hybrid accumulation.
- If BF16 KernelIO fails numerical checks, retry ordered copies. If Eager passes but Graph fails, all TP ranks disable decode graphs together. Eager failure or capture/runtime API errors abort startup.

Eager and Graph can agree while sharing the same incorrect handoff. The independent synchronous reference can catch that shared error.

A pre-merge [public test report](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6520510101) recorded ten failures in ten no-event numerical diagnostics on R9700. Event and KernelIO each passed all ten on both R9700 and W7900D. W7900D did not reproduce that no-event failure. Another tester collected these data separately from the 5,000 rounds above.

The same report measured a small three-layer FP8/BF16 workload with H2048/I768/E8/K4, batch 1, four CPU workers, Hybrid accumulation and one CPU expert per token. The table shows median latency across three processes.

| GPU | event＋copies＋memops | KernelIO |
|---|---:|---:|
| R9700 | 103.08 µs | 91.92 µs |
| W7900D | 112.56 µs | 94.74 µs |

These measurements compare specific I/O paths on a small workload. They cannot rank the cards generally or measure whole-model speedup against main. Historical model runs also showed unexplained tail stalls. Removing slow rounds would distort estimates of synchronization cost. See [historical-model](evidence/historical-model/timing-summary.json) for the three original summaries.

## 8. Why did only one AMD card reproduce the failure?

A passing run cannot guarantee portable behavior. Allocation properties, cache policies, execution paths, runtime and firmware can let a sequence without explicit publication appear correct on one card.

A later [public investigation](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6533314804) explored W7900D mapping policy and additional writeback during SYSTEM acquire, with controls. These explanations reflect the tester's stack. A unique physical cause remains unconfirmed. Choose publication semantics according to application requirements rather than guessing from a GPU model.

## 9. Reproduction and porting

This directory contains original C++ sources, raw logs, loaded library identities and offline check scripts. The [reproduction guide](reproduce.md) lists build and run commands and records exit codes, timeouts and DSOs separately. Failing controls return nonzero and must be reported as failures.

When porting a CPU/GPU handoff, I start with five checks.

1. **Trace data and notification end to end.** Check allocations, device aliases and system scope for both payload and flag.
2. **Establish a correct synchronous baseline** before optimizing with events or fused kernels.
3. **Publish before notification.** CPU `acquire` and a changed signal value cannot replace publication.
4. **Check capture and replay independently.** Verify changing payloads on every round in addition to node and notification counts. WAIT support cannot serve as a general batch or Graph capability query.
5. **Keep failures, timeouts and memory and library identities.** Capture gaps, publication errors, numerical differences, OOM and tail stalls require separate evidence.

Existing HIP synchronization APIs and a verified application protocol can provide a CPU/GPU handoff. When porting notifications, read the specific memory-ordering guarantees and validate the protocol beyond a passing run on one card.

---

Resources — [Official documentation and pinned source](references.md) · [Data scope, versions and SHA256](evidence/README.md) · [Original CUDA/HIP source](code/README.md)

This article adds no new GPU measurements or private discussions. The unmerged library candidate remains a proposal. Assess a production stack using its actual versions, memory configuration and fresh validation.
