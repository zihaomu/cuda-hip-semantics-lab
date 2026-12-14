# Documentation and public sources

**English** · [简体中文](references.zh-CN.md)

Reviewed November 4, 2026. Versioned pages describe contracts at that time. [official-sources.json](evidence/docs/official-sources.json) contains fetch times, HTML hashes and short excerpts. Full pages are outside this bundle.

## Official API documentation

1. [CUDA 13.0 CUstreamWriteValue_flags](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141) describes a “memory fence before the write” with system-fence-like behavior scoped to the stream. It also excludes the no-barrier flag for v2. Consult flags alongside the modern WRITE summary.
2. [CUDA 13.0 Stream Memory Operations](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html) covers pointers, memory, capabilities and scheduling restrictions. The scheduler may miss dependencies expressed only by memop handshakes.
3. [HIP 10.1 Stream memory operations](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html) describes completion of preceding commands for WRITE, requires signal memory for WAIT and lists the individual WAIT query. It omits a comparable publication statement before default WRITE.
4. [HIP 10.1 Coherence control](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html) covers legal memory, host synchronization and system-release events. Flags and environment can influence default allocations. The example explicitly requests mapped and coherent memory.
5. [HIP 10.1 Event management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html) describes preserving an external event node during capture with `hipEventRecordExternal`. Account for record order and event lifetime.

These differences support a conservative port without proving a violation at a particular layer. We also used actual I/O tests and the merged application implementation.

## Pinned code

6. [FreeToken merge](https://github.com/FlashML-org/FreeToken/commit/9cacd0896c9beb67d88c22a38be54236023b4605) for PR #764 on November 3, 2026.
7. [GpuSync HIP publish/wait](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/kernel/csrc/cpu_moe/gpu_sync_hip.cpp#L247) covers per-task events, external recording, reset/ready WRITE and native versus explicit nodes.
8. [KernelIO publish/combine](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/kernel/csrc/cpu_moe/gpu_sync_io.cu#L20) covers writer participation in system fences, single-block handoff, skipping empty tasks and fused accumulation.
9. [Startup numerical checks and fallback](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/moe/cpu_executor.py#L345) compare activation types against a synchronous CPU reference and handle KernelIO retries, graph numerical failures and API errors.
10. [Device WRITE helper at LLVM `d6f6cb69`](https://github.com/ROCm/llvm-project/blob/d6f6cb691863e9258034ab48c1dfce21689d5606/amd/device-libs/opencl/src/misc/amdblit.cl#L805) uses a relaxed all-SVM-device-scope store. Evaluate it with its caller dependencies.
11. [HSA packet release fields at rocm-systems `02d6cbc7`](https://github.com/ROCm/rocm-systems/blob/02d6cbc71114d691b674a444a948d5d0d705c3a8/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa.h#L2924) place dispatch release after kernel completion but before packet completion. Publication before an in-kernel notification store has different timing.

This bundle includes the merged FreeToken snapshot and Apache-2.0 license. [provenance.json](evidence/provenance.json) records sources for the independent counterexamples.

## Public experiments and reviews

12. [#764 and merge notes](https://github.com/FlashML-org/FreeToken/pull/764) describe KernelIO first with an ordered-copy fallback. Application acceptance was separate from the library proposal.
13. [Independent RTX 5090 run](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6435423373) includes public code and results for 5,000 direct-kernel rounds at two widths and three sizes.
14. [R9700/W7900D and NVIDIA application tests](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6520510101) cover other testers’ qualification runs and layer latency, separate from the local logs.
15. [W7900D versus R9700 follow-up](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6533314804) explains mapping, caches and firmware operations from the reporter’s perspective. We have not established a unique cause independently.
16. [Library proposal #13877](https://github.com/ROCm/rocm-systems/pull/13877) was open and unmerged at review, with head `65467398df1f6781507dda33227d8f4cf078a2c7`. The article assumes no accepted library patch.
17. [Three model approaches](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6443439345) compares correctness and performance with all slow rounds. It establishes neither a deployed CLR fix nor a stable model speedup.

The bundle preserves PR state metadata, public comment and review links, and body hashes for historical lookup. It excludes private messages and full review text. Conclusions stay within code, documentation and public evidence.
