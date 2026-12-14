# Eight API comparisons from the official documentation

**English** · [简体中文](semantic_cases.zh-CN.md)

This page covers D01–D08. [Round two, D09–D16](lab/ADDITIONAL_RESULTS.md) extends the tests to memory, lifetime, configuration and numerical behavior independent of WRITE publication.

The [README](README.md) lists versions and the [CSV](api_pairs.csv) lists mappings. Each comparison distinguishes documented facts, inferences and open questions. A wording difference alone cannot establish an implementation bug.

Hardware update, 2026-11-26. We designed and ran separate probes for each category. See [lab/RESULTS.md](lab/RESULTS.md). The actual R9700/HIP 7.16.26385 and RTX 5090/CUDA 13.4.92 tests are labeled separately from the CUDA 13.0 documentation baseline.

## D01 — WRITE, execution completion and publication to the CPU

**Mapping** — `cuStreamWriteValue32/64` → `hipStreamWriteValue32/64`.

CUDA [WRITE flags][C2] specify a stream-scoped memory fence before ordinary WRITE. The legacy no-memory-barrier flag relaxes this and is unavailable in v2. HIP's [WRITE page][H1] describes execution after prior commands finish, with flags reserved or currently ignored. [HIP 7.17][H2] uses similar wording.

**Implication** — Publication guarantees differ in the text. Stream order and mapped names alone cannot establish that a CPU observing notification can immediately read earlier data. HIP may still provide that behavior. See the [memop analysis](memop_publication.md) for the argument and historical limits.

With 1 MiB kernel → default WRITE, both 32- and 64-bit snapshots mismatched in 300/300 trials each on R9700 and 0/300 each on 5090. All were correct after synchronization. The single D2H variant had 0/600 mismatches on each platform and is separate from historical multi-copy D2H and Graph protocols.

## D02 — WAIT adds a mask and changes eligible addresses

**Mapping** — `cuStreamWaitValue32/64` → `hipStreamWaitValue32/64`.

HIP [WAIT][H1] adds a mask defaulting to all bits and requires wait memory allocated with `hipMallocSignalMemory`. CUDA [WAIT][C1] has no separate mask. It uses a device address, requires the device pointer for registered host memory and excludes managed memory.

With memory `0xA5000007` and target `7`, HIP EQ with `mask=0xff` compares the low bits. CUDA EQ(value=7) compares the entire word. At both widths, HIP completed naturally. CUDA remained pending until a diagnostic write of 7 allowed cleanup. Only HIP compiled the extra mask argument.

**Implication** — Give shared notification structures backend-specific allocators and address conversions. A HIP mask cannot serve as CUDA flags. GPU accessibility alone is insufficient for HIP WAIT. Check WRITE eligibility independently.

## D03 — GTE and wrapping sequence numbers

CUDA [WAIT][C1] defines the default condition as a nonnegative signed interpretation of a fixed-width difference, a cyclic GTE. HIP [WAIT][H1] compares a masked value with the target without the same cyclic explanation.

Consider 32-bit `current=0`, `target=0xffffffff` and an all-bits mask.

```text
CUDA wraps the difference to 1. Signed 1 is nonnegative, so the condition holds.
Ordinary unsigned reading of the HIP formula gives 0 >= 0xffffffff, which is false.
```

**Updated evidence** — The draft inferred this from formulas. Tests at both widths now confirm differences at `0/max`, `max/0` and half-range boundaries. All 24 platform/width observations matched these two formulas. Diagnostic releases were excluded from natural completions. Check other versions, Graph/batch use and ASICs separately.

For generation-based notifications, define wraparound and maximum outstanding distance. Ordinary `>=` cannot stand in for cyclic comparison. Define epoch reuse for EQ as well.

<a id="d04"></a>

## D04 — HIP event scope extensions and conflicting defaults

**Mapping** — `cudaEventCreateWithFlags` → `hipEventCreateWithFlags`.

[HIP flags][H4] include `hipEventReleaseToSystem`, `hipEventReleaseToDevice` and `hipEventDisableSystemFence`. The first two are documented no-ops on CUDA platforms. Use the specific flags listed in [CUDA event documentation][C5].

Two descriptions in the same HIP 7.16 documentation set need clarification.

| Official HIP page | Description |
|---|---|
| [Coherence control][H3] | A recorded event defaults to device scope. System scope can be selected explicitly |
| [Event management][H5] / [Global definitions][H4] | A flag disables the system fence, with visibility risks for hosts and other devices |

**Default-event behavior across versions remains open.** In our mapped+coherent kernel test, default scope, explicit system and device events each had 0/300 errors. Disabling the system fence gave 300/300. All used DisableTiming. We tested neither zero flags nor coarse-grained payloads. Passing results cannot identify precise physical scope. Consult the version's implementation or maintainers. When designing explicit publication, request system release at creation and check actual execution, capture retention and lifetime.

HIP's [coherence guide][H3] distinguishes fine- and coarse-grained memory. Pinned, mapped and coherent describe different properties. Read the default host allocation table with its footnotes, flags and environment settings.

## D05 — MemcpyAsync and host blocking

**Mapping** — `cudaMemcpyAsync` → `hipMemcpyAsync`.

For pageable host transfers, CUDA's [API synchronization behavior][C3] allows host synchronization or staging. The [hipMemcpyAsync documentation][H6] describes synchronous execution for unpinned memory and recommends `hipHostMalloc` for asynchronous transfers.

**These descriptions allow different behavior.** They predict neither guaranteed CUDA asynchrony nor slower HIP. Pinned transfers still require a publication and handoff protocol. Use suitable host allocations, keep both buffers alive and define when the CPU may read the result.

Both 4 KiB pageable H2D calls returned in microseconds while the stream was pending. At 8 MiB, HIP was complete on return and CUDA remained pending. Both pageable D2H calls waited. The unpinned HIP description alone cannot guarantee completion at host return for every size and direction. See raw lab timings and data checks.

## D06 — Ballot, shuffle and mask widths

HIP [language extensions][H7] use 64-bit ballot and active masks. CUDA [warp votes][C4-vote] use 32 bits. Participation mask types for `__ballot_sync` also differ. A 32-bit variable can lose upper HIP bits. Match popcount and shift widths as well.

Both shuffle interfaces default to **`warpSize`**. CUDA uses 32 lanes while HIP AMD targets may use 32 or 64. Actual grouping can change. R9700 cannot stand in for CDNA. See [HIP shuffle][H7-shuffle], [CUDA shuffle][C4-shuffle] and the [AMD porting guide][H8].

For a logical 32-lane subgroup, specify the width and construct a legal mask for actual participants. `0xffffffff` is insufficient as a universal full-warp mask. Both tested cards used wave32. HIP ballot/activemask types were 8 bytes and CUDA types 4. Default shuffle grouping matched. Wave64 remains untested.

## D07 — Launch bounds use different units for the second argument

This is a language qualifier. CUDA [Launch Bounds][C4-launch] specifies a minimum number of resident blocks per SM. The AMD [porting guide][H8-launch] calls for conversion to minimum warps per execution unit, depending on CU/WGP configuration and warpSize.

`__launch_bounds__(256, 2)` may impose different occupancy constraints. This can affect register allocation, spilling and performance. It concerns resource usage rather than memory visibility. Start with the first argument's maximum threads per block and tune the second for the target.

For values 2/4, AMD LLVM IR contained `amdgpu-waves-per-eu=2/4` and CUDA PTX contained `.minnctapersm 2/4`. GPU writeback was correct for all four variants. The simple kernel establishes no performance result.

## D08 — Cache configuration on AMD

**Mapping** — `cudaDeviceSetCacheConfig` → `hipDeviceSetCacheConfig`.

HIP [Device management][H9] documents the L1/shared configuration API as unsupported on AMD and returning `hipErrorNotSupported`. The [CUDA equivalent][C6] expresses a preference subject to hardware limits. It may have no effect on fixed-partition CUDA devices.

**Hardware results differ from the documented status.** All four stock HIP setters returned success and the getter always reported None. On the 5090 the setters succeeded and the getter reflected all four requests. This establishes a documentation discrepancy and observable state difference. Actual hardware repartitioning remains unproven. The ignored-setting note near `hipDeviceGetCacheConfig` cannot specify the setter's return value.

## Applying these findings to another port

Start with the [official mappings](api_mapping.md). Check parameter types and units, eligible memory, execution completion, publication scope, Graph/capture support, capabilities and errors, then version conditions. Finally use realistic input and output tests to check the application's requirements on the actual configuration.

The documentation reviewed here gives no basis for claiming that ROCm lacks CPU/GPU synchronization. Name conversion leaves important conditions unresolved. Some are explicit differences, others involve unequal guarantees or documentation that needs clarification.

[H1]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H2]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H3]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html
[H4]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[H5]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html
[H6]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html
[H7]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#warp-vote-and-ballot-functions
[H7-shuffle]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#warp-shuffle-functions
[H8]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html#warpsize
[H8-launch]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html#porting-from-cuda-launch-bounds
[H9]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html
[C1]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html
[C2]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141
[C3]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html
[C4-vote]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#warp-vote-functions
[C4-shuffle]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#warp-shuffle-functions
[C4-launch]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#launch-bounds
[C5]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html
[C6]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html
