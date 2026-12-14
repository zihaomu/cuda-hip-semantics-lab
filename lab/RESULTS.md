# Round one results · Eight API descriptions tested on hardware

**English** · [简体中文](RESULTS.zh-CN.md)

[Round two, D09–D16](ADDITIONAL_RESULTS.md) covers eight independent cases including Memset, resource destruction, allocators, kernel configuration and fast math. The counts below retain the original scope.

November 26, 2026. **Both platforms completed eight experiments.** We evaluated observed behavior independently of documentation differences and found both runtime differences and discrepancies between the manuals and installed implementations.

Download [comparison.json](runs/20261126-initial/comparison.json) or [CSV](runs/20261126-initial/comparison.csv) and check file identities and counts in [audit.json](runs/20261126-initial/audit.json).

## Environments and limits of the evidence

| Item | AMD | NVIDIA |
|---|---|---|
| GPU | R9700, gfx1201, warpSize=32 | RTX 5090, sm_120, warpSize=32 |
| PCI / UUID | `0000:e3:00.0` / `GPU-15e5401b77393a93` | `0000:81:00.0` / `GPU-5864d26e-25e9-041f-2901-2745fccf5e30` |
| Software | Pinned ROCm 10.1 foundation, HIP 7.16.26385 | CUDA 13.4.92, driver 615.71.09 |
| Compiler | AMD clang 24, LLVM `d6f6cb69…` | nvcc V13.4.92 |
| Runtime | Stock `libamdhip64.so.7`, SHA256 `6d1dbee8…` | `libcudart.so.13.4.92`, SHA256 `7fb00519…` and `libcuda.so.615.71.09`, `85a8cc8c…` |
| Records | [Main matrix](runs/20261126-initial/amd-formal/manifest-all.json) / [GTE recheck](runs/20261126-initial/amd-gte-confirm/manifest-D03.json) | [Main matrix](runs/20261126-initial/nvidia-remote/formal/manifest-all.json) / [GTE recheck](runs/20261126-initial/nvidia-remote/gte-confirm/manifest-D03.json) |

Each manifest gives full DSO hashes, loaded paths, source and binary hashes, commands and exit codes. The HIP library matched the foundation lock exactly. The SDK overlay contained build links only in the experiment directory. We did not independently reconstruct the installed CLR source commit and do not substitute an older worktree SHA.

Each platform ran 39 main processes plus 12 independent checks after correcting GTE labels. The audit covered 126 commands, including 102 experiment processes and 122 deduplicated observations. Six HIP-only flag combinations on CUDA were `not_applicable` and excluded from passes. No formal process or internal timeout occurred. Expected CUDA signature compile failures were counted separately.

The primary manual is CUDA 13.0. The on-site CUDA 13.4 results are separate from October 13.0. The remote clock lagged by about two minutes. Manifests use each host’s own time.

## D01 · Default WRITE differed after a kernel

We ran 300 rounds per configuration at both notification widths with 1 MiB. An independent CPU observer copied and checked each word immediately after ready. Only then did the submission thread synchronize the stream and check final data separately. There was no GPU reset WRITE or prefilling of the current expected payload.

| Producer → default WRITE | R9700 stale at notification | RTX 5090 stale at notification |
|---|---:|---:|
| Kernel, 32-bit signal | **300 / 300** | 0 / 300 |
| Kernel, 64-bit signal | **300 / 300** | 0 / 300 |
| Single D2H, 32-bit signal | 0 / 300 | 0 / 300 |
| Single D2H, 64-bit signal | 0 / 300 | 0 / 300 |

Every post-sync check passed. The D2H producer filled a device buffer in a kernel and copied 1 MiB once. The historical protocol used three D2Hs, different sizes or allocations, or graph execution. **This D2H variant passed while the direct-kernel counterexample persisted on stock HIP.**

AMD used explicitly mapped coherent host memory and an 8-byte signal allocation. CUDA used separate mapped host allocations and device aliases. Each arrangement was legal on its platform. Physical memory conditions may differ.

This observation establishes visibility behavior for the tested configuration. It cannot independently prove a HIP WRITE contract violation or isolate firmware, driver or CLR as the sole cause.

## D02 · WAIT masks changed both signature and completion

| EQ case, identical at both widths | HIP | CUDA |
|---|---|---|
| Memory=7, target=7, all bits | Natural completion | Natural completion |
| Memory=`0xA5000007`, target=7, HIP mask=`0xff` | **Natural completion** | Full-word EQ remained pending for 100 ms. Writing 7 released it. |

The shared five-argument WAIT probe compiled on HIP. CUDA rejected the extra mask as expected. Its runtime control used the actual full-word EQ.

Each platform used legal WAIT storage. We avoided managed and invalid notification addresses. HIP required an 8-byte signal allocation. The initial rejected 4,096-byte request counts only as a setup error.

## D03 · GTE wraparound confirmed at runtime

Both widths gave the same outcomes. `max` has all bits set and `half` has only the top bit set. “Wait” means no natural completion in the window. Writing the target from the CPU then allowed normal cleanup.

| current / target | HIP | CUDA |
|---|---|---|
| 8 / 7 | Completed | Completed |
| 6 / 7 | Wait | Wait |
| **0 / max** | **Wait** | **Completed** |
| **max / 0** | **Completed** | **Wait** |
| **half / 0** | **Completed** | **Wait** |
| max / max | Completed | Completed |

All 24 distinct observations across widths and platforms matched unsigned magnitude comparison on HIP and signed comparison of the wrapped difference on CUDA. The initial `equal-max` label error left GTE unchanged. We kept the logs and used the independently relabeled recheck for this table.

We recorded `natural_completion`, `diagnostic_unlock` and final cleanup separately. Bound the maximum outstanding distance for cyclic counters. At exactly half the range the order is ambiguous.

## D04 · Default event scope passed and disabling the fence reproduced stale data

`default` means **default release scope**. All events used `DisableTiming`. We did not directly test a timing event with flags=0.

| 1 MiB kernel → event → WRITE32 | R9700 stale / 300 | RTX 5090 stale / 300 |
|---|---:|---:|
| No event, from D01 | **300** | 0 |
| default scope | 0 | 0 |
| Explicit system release | 0 | N/A, no matching extension |
| Explicit device release | 0 | N/A, no matching extension |
| Disable system fence | **300** | N/A, no matching extension |

All applicable D2H event configurations also recorded 0/300. This producer gave no additional finding. The CPU observer read without first querying or synchronizing the event. The stream actually executed the event before signaling.

**This supports an event before notification under the stated memory conditions. The stock HIP default-scope control passed.** Device scope passed too, so the observations cannot identify the exact physical fence scope. Coarse-grained payloads and documentation conflicts across versions remain open.

## D05 · Async return depends on direction and size

We queued a bounded kernel of roughly 30 ms, timed the host memcpy call, queried the stream immediately and checked contents after synchronization. The table gives medians over three calls and the status observed on all three returns. All data checks passed. Cycle estimates provide a delay, not a calibrated benchmark.

| Transfer / host memory / size | HIP time, status at return | CUDA time, status at return |
|---|---|---|
| H2D / pageable / 4 KiB | 3.50 µs, pending | 3.96 µs, pending |
| H2D / pageable / 8 MiB | 22.27 ms, complete | 25.30 ms, pending |
| D2H / pageable / 4 KiB | 21.99 ms, complete | 25.03 ms, complete |
| D2H / pageable / 8 MiB | 25.00 ms, complete | 25.49 ms, complete |
| H2D / pinned / 4 KiB and 8 MiB | Microseconds, both pending | Microseconds, both pending |
| D2H / pinned / 4 KiB and 8 MiB | Microseconds, both pending | Microseconds, both pending |

**HIP returned before stream completion for 4 KiB pageable H2D.** The unpinned-memory wording cannot predict host completion across all sizes and directions. At 8 MiB the pageable H2D statuses differed. Even a long CUDA host call left work pending.

We did not modify the pageable source immediately after return or infer an internal staging implementation from timing or induced data corruption.

## D06 · Warp return types differ on two wave32 devices

| Observation | HIP / R9700 | CUDA / 5090 |
|---|---:|---:|
| warpSize | 32 | 32 |
| Ballot result size | **8 bytes** | **4 bytes** |
| Activemask result size | **8 bytes** | **4 bytes** |
| Even-lane ballot value | `0x55555555` | `0x55555555` |
| Lane 32, default shuffle(src=0) | 32 | 32 |
| Lane 32, explicit width=32 | 32 | 32 |

All 64 lane outputs followed the actual warpSize and subgroup rules. **Return types differed on wave32. Default shuffle grouping agreed.** The wave64 discussion relies on documentation and has no hardware measurements here.

## D07 · Compiled launch bounds show different units

The same `__launch_bounds__(256, 2/4)` produced the following metadata.

| Second argument | AMD LLVM IR | CUDA PTX |
|---:|---|---|
| 2 | `amdgpu-waves-per-eu="2"` | `.minnctapersm 2` |
| 4 | `amdgpu-waves-per-eu="4"` | `.minnctapersm 4` |

See [bounds.ll](runs/20261126-initial/amd-formal/bounds.ll) and [bounds.ptx](runs/20261126-initial/nvidia-remote/formal/bounds.ptx). GPU writes passed without the qualifier, with one argument and with each second argument. Within each platform this simple kernel’s reported register count stayed unchanged. We infer no performance difference or benefit.

Both the documentation and emitted code support the difference independently of benchmark noise.

## D08 · Cache configuration did not return the documented unsupported status

| Preference | HIP setter / next getter | CUDA setter / next getter |
|---|---|---|
| None | success / None | success / None |
| Shared | **success / None** | success / Shared |
| L1 | **success / None** | success / L1 |
| Equal | **success / None** | success / Equal |

Every numerical kernel passed. We restored the original preference. **The HIP page specifies `hipErrorNotSupported` but the stock package returned success.** Storing and retrieving preferences differed observably. The tested result contradicts a blanket claim that AMD always reports unsupported.

Successful calls do not establish physical cache repartitioning. Cache bandwidth was outside scope. Changes were local to the experiment context.

## Limits and next questions

- All runs were eager. Graph capture/replay, per-operation batch masks and parameter updates received no new qualification.
- We did not cover wave64, other AMD ASICs, Windows/PAL, managed-memory WAIT, noncoherent payloads or every buffer size.
- We retained the installed CUDA 13.4 SDK and labeled observations separately from CUDA 13.0 documentation.
- Default-scope and device events both passed. This cannot isolate physical fences, caches, drivers or CLR, or justify reopening a closed PR on its own.
- Useful documentation topics include D03 comparison boundaries, D05 direction and size, and D08 observed status. For D01 retain explicit application-side publication.

GPUs and shared reservations were [released](runs/20261126-initial/resource-release.json). The runs directory preserves early build failures, incorrect signal allocation and the old WAIT timeout outside the formal counts.
