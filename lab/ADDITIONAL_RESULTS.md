# Round two results · Eight cases independent of WRITE publication

**English** · [简体中文](ADDITIONAL_RESULTS.zh-CN.md)

On November 26, 2026 we expanded coverage without using stream WRITE/WAIT handshakes or repeating the payload→notification→CPU protocol.

We used **R9700 / stock HIP 7.16.26385, ROCm 10.1** and **RTX 5090 / CUDA 13.4.92** with identical experiment sources. Each side retains build commands, source snapshots, binaries and loaded DSO hashes. The results apply only to the tested configurations.

**Eight new topics, 30 experiment processes and 84 raw observations** across both platforms. Identity and log checks passed for 42 commands without process timeouts. [Round two archive](runs/20261126-additional/comparison.json) counts are separate from round one.

## Findings

| ID | Case | HIP / R9700 | CUDA / 5090 | Classification |
|---|---|---|---|---|
| D09 | `Memset` inside a device allocation | Waited at offsets 1/16 bytes, returned early at base | Returned early for all three | **Host blocking** |
| D10 | `StreamDestroy` with pending work | Waited about 25 ms for completion | Returned in about 3.5 µs with work pending | **Destruction timing** |
| D11 | `Free` for regular/async allocations and nullptr | Waited for regular only | Same | Matching control |
| D12 | printf FIFO limit | 215 / unsupported | Query and same-value set succeeded | **Capability** |
| D13 | Unregistered, pinned and device pointer attributes | Matching status and class, NULL unregistered alias | Matching status and class, original pointer as alias | Alias interpretation remains open |
| D14 | Launch over the dynamic shared memory limit | Set/read 1 KiB, launched at 2 KiB | Read 1 KiB, rejected 2 KiB | **Configuration enforcement** |
| D15 | Stream priority | `[-1,1]` | `[-5,0]` | **Device capability**. Both clamp requests. |
| D16 | `__fdividef(2^127,2^127)` | **1** | **0** | **Numerical special case** documented by CUDA |

The four clearest behavioral differences were D09, D10, D14 and D16. D12 and D15 describe capabilities. D11 and the main classification in D13 serve as controls.

## D09 · Pointer offsets can change when HIP Memset returns

We queued a bounded delay of about 30 ms on the default stream and filled 4,096 bytes. Each of three repeats queried the stream immediately, synchronized and checked every byte for `0xab`. The table gives median host durations. Cycle-based delay estimates are unsuitable for comparing machine speeds.

| Call | HIP host duration / stream on return | CUDA host duration / stream on return |
|---|---|---|
| `Memset(base, …)` | 9.03 µs / pending | 3.74 µs / pending |
| `Memset(base+1, …)` | **22.02 ms / complete** | **3.42 µs / pending** |
| `Memset(base+16, …)` | **22.03 ms / complete** | **3.47 µs / pending** |
| `MemsetAsync` at all three addresses | All early | All early |

The effect persisted at offset 16, so misalignment alone cannot explain it. All data checks passed.

**Porting impact.** A suballocator may return a pointer inside a larger allocation. A direct rename can cause the host to wait on earlier GPU work, reducing CPU/GPU overlap. Explicit Async avoided that block here. Preserve resource lifetimes and stream ordering.

CUDA describes [asynchronous host behavior][C-sync] for device memset. The [HIP function page][H-memory] leaves the base/offset distinction unclear. These measurements alone cannot establish a specification violation.

## D10 · Stream destruction returns at different stages of completion

We created and warmed up a nonblocking stream, queued a delay kernel, a data-writing kernel and a completion event, then timed `StreamDestroy`. The event only tracked queue completion. No memop publication protocol was involved.

- HIP took **25.22 ms**. The completion event was ready on return.
- CUDA took **3.51 µs**. The completion event was still pending.
- After waiting for the event, every word passed on both sides. We kept output alive and never reused a destroyed handle.

[CUDA documents immediate return with deferred cleanup][C-stream] and [HIP permits waiting][H-stream]. Use explicit synchronization when the host needs completion. For asynchronous reclamation, account for possible differences in destroy latency.

## D11 · Free behaved similarly for each allocation origin

The running kernel never accessed the object being freed. A separate allocation held its output until validation. This isolates implicit waiting without introducing use after free.

| Allocation and release | HIP | CUDA |
|---|---|---|
| Malloc → Free | 23.31 ms, independent work complete | 25.04 ms, complete |
| MallocAsync, confirm allocation → Free | Early, independent work pending | Early, pending |
| Free(nullptr) | Early | Early |

Allocation origin matters. Older claims that hipFree always synchronizes would misdescribe these matching controls.

## D12 · GetLimit support depends on the requested limit

Both backends queried stack and device-malloc heap limits and accepted their current values. The printf FIFO differed.

- HIP returned **215** for `hipDeviceGetLimit(..., hipLimitPrintfFifoSize)` and reported an unsupported limit on this architecture. We skipped the setter.
- CUDA reported **8,355,840 bytes** and read back the same value after setting it.

The [HIP limits interface][H-device] and [CUDA limits reference][C-device] define their own support. An enum name alone cannot establish availability. We neither ran device printf nor compared its buffer implementation.

## D13 · Matching pointer classes leave alias access unresolved

Both queries succeeded and primary types corresponded for null, ordinary malloc, mapped pinned memory, device allocations and interior device pointers. Ordinary malloc returned a NULL alias on HIP and the original pointer on CUDA.

We **did not** check pageable-memory access/HMM properties or try GPU access through that alias. The field alone cannot establish general malloc access. Read the [CUDA structure reference][C-pointer] alongside allocation, accessibility and platform conditions.

The raw label `alias_fields_not_a_contract_for_unregistered` was a conservative probe annotation. Current source uses `unregistered_alias_dereference_not_tested`. Original logs and source snapshots remain intact. The rename leaves measurements unchanged.

## D14 · Reading back a shared memory limit does not prove enforcement

The same kernel writes the first and last bytes of dynamic shared memory and should return 46.

1. Both setters accepted `MaxDynamicSharedMemorySize=1024` and both getters returned 1024.
2. Both launched with 512 bytes and returned 46.
3. At 2,048 bytes HIP returned 46. CUDA immediately returned **invalid argument / code 1** without launching.

The HIP getter’s 1 KiB value was insufficient to enforce a hard launch limit here. **This alone does not establish a HIP bug.** The [HIP enum reference][H-enums] warns that AMD may ignore some controls. The [CUDA setter][C-execution] defines the maximum requested dynamic shared memory.

This contract merits separate clarification from WRITE publication. The request remained within physical capacity and caused no GPU memory fault. The successful launch allocated 2 KiB normally.

## D15 · Query priority ranges on the target

HIP reported greatest −1 and least 1. CUDA reported greatest −5 and least 0. Both clamped out-of-range requests locally.

We queried, created and read back priorities. These capability ranges say nothing about preemption, scheduling order, throughput or the relative effectiveness of priority scheduling.

## D16 · Fast division can produce different special values

Device-buffer inputs prevented host or compile-time folding of the entire computation. We used `-O2` without global fast math, compared ordinary `/` and stored raw output bits.

| Input | HIP `__fdividef` | CUDA `__fdividef` | Ordinary `/` on both |
|---|---:|---:|---:|
| 1 / 3 | Same approximation | Same approximation | Same bits |
| **2^127 / 2^127** | **1** | **0** | **1** |
| 1 / 2^127 | `2^-127` | **0** | `2^-127` |
| infinity / 2^127 | infinity | NaN | infinity |

The [CUDA 13.0 fast intrinsic reference][C-math] specifies 0/NaN behavior in this large-divisor range, matching CUDA 13.4. **CUDA’s zero follows that rule. HIP’s closer agreement with ordinary division here cannot establish better accuracy across all fast math.**

When validating a port, account for ordinary versus approximate operations, argument range, subnormals and NaNs before requiring bitwise identity.

## Archive and verification

- [AMD manifest](runs/20261126-additional/amd/manifest-all.json) and [NVIDIA manifest](runs/20261126-additional/nvidia/manifest-all.json).
- [Observations in JSON](runs/20261126-additional/comparison.json), [CSV](runs/20261126-additional/comparison.csv) and [audit](runs/20261126-additional/audit.json).
- [Official source metadata](runs/20261126-additional/official-docs.json) gives URLs, fetch times and HTML hashes for 13 pages.
- [Additional mappings](runs/20261126-additional/new-api-pairs.json) bring the selection to 47 with 13 additions.
- [Reservation release](runs/20261126-additional/resource-release.json) and [NVIDIA state after release](runs/20261126-additional/nvidia-resource-release.log).

Add `--suite additional --only all` to the original runner. Use GPU, compiler and output arguments from [REPRODUCE.md](REPRODUCE.md) with a fresh output directory. Run `python3 scripts/summarize_additional.py runs/20261126-additional` for the CPU-only audit.

Runtimes, drivers and PRs stayed unchanged. We did not assign the findings directly to CLR. All resources were released.

[H-memory]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html
[H-stream]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html
[H-device]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html
[H-enums]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[C-sync]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html
[C-stream]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html
[C-device]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html
[C-pointer]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/structcudaPointerAttributes.html
[C-execution]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EXECUTION.html
[C-math]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
