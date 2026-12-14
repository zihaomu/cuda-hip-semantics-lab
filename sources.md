# Official sources and review scope

**English** · [简体中文](sources.zh-CN.md)

Reviewed 2026-11-26. API interpretations use official AMD and NVIDIA materials. The [memop analysis](memop_publication.md) covers historical applications and PR records.

Baselines are HIP `docs-10.1.0` (shown as HIP 7.16.0), HIPIFY `docs-10.1.0` and CUDA archive `13.0.0`. Only the memop page was rechecked for HIP 7.17 in ROCm 10.2. Full API and runtime qualification remain outside that check. Floating `latest` and `develop` URLs are excluded as contract baselines.

## Mapping sources

| ID | Official source | Use |
|---|---|---|
| M0 | [CUDA to HIP API Function Comparison](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/api_syntax.html) | Syntax overview and complete HIPIFY table index |
| M1 | [HIPIFY Runtime API table](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html) | Runtime mappings in the CSV |
| M2 | [HIPIFY Driver API table](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html) | Memops, legacy/v2 entry points and Graph mappings |
| M3 | [HIPIFY Device API table](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html) | Ballot, shuffle and fence names |

## HIP

| ID | Official source | What to look for |
|---|---|---|
| H1 | [HIP 7.16 Stream memory operations](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html) | Search for `hipStreamWriteValue64`, `mask`, `hipMallocSignalMemory` and `hipStreamWaitValueGte` |
| H2 | [HIP 7.17 Stream memory operations](https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/stream_memory_operations.html) | Check the wording discussed in D01 |
| H3 | [Coherence control](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html) | Allocation flags, environment footnotes, visibility table and event scope |
| H4 | [Global enum and defines](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html) | `hipEventReleaseToSystem`, `hipEventDisableSystemFence` and CUDA platform notes |
| H5 | [Event management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html) | Event creation, system fence risks and external capture |
| H6 | [Memory management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html) | Unpinned `hipMemcpyAsync`, `hipHostMalloc` and `hipHostAlloc` |
| H7 | [HIP C++ language extensions](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) | Ballot result width, shuffle arguments and fence scope |
| H8 | [Porting CUDA code to HIP](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html) | warpSize and conversion of the second launch-bounds argument |
| H9 | [Device management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html) | AMD support and status for `hipDeviceSetCacheConfig` |

## CUDA 13.0

| ID | Official source | What to look for |
|---|---|---|
| C1 | [Driver Stream Memory Operations](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html) | WRITE flags, cyclic WAIT, address and managed-memory restrictions, scheduler dependencies |
| C2 | [Driver types / WRITE flags](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141) | Fence before ordinary WRITE and legacy no-barrier/v2 conditions |
| C3 | [API synchronization behavior](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html) | Possible host blocking or staging with pageable memory |
| C4 | [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) | `warp-vote-functions`, `warp-shuffle-functions`, `launch-bounds` and `memory-fence-functions` |
| C5 | [Runtime Event Management](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html) | Event creation, recording, waiting and CUDA flags |
| C6 | [Runtime Device Management](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html) | `cudaDeviceSetCacheConfig` preferences and hardware limits |

## Evidence and limitations

[official-sources.json](evidence/official-sources.json) records 19 successful fetches with original and final URLs, UTC, HTTP status, title, HTML size, SHA256 and short excerpts. Full manuals are excluded. An HTML hash fingerprints a retrieval. It cannot reconstruct a page offline and may change with navigation or site builds.

The first 33 function mappings in [api_pairs.csv](api_pairs.csv) come from M1/M2/M3. The language qualifier `__launch_bounds__` comes from H8. Round two added 13 official function pairs for 47 entries total. Contract reviews vary in depth. The two lab reports define the scope and findings for D01–D16.

[Round two's 13 additional pages](lab/runs/20261126-additional/official-docs.json) cover streams, kernel configuration, CUDA pointer structures and fast math. Fast division uses the pinned CUDA 13.0 manual and the actual 13.4 toolchain. We retain the HIP enum warning that some controls may be ignored and CUDA's special-value notes. Differences permitted by the contract are distinguished from bugs.

Two points remain open.

1. H3's default event scope is difficult to reconcile with H4/H5 on default and disabled system fences. No single sentence establishes implementation behavior across versions.
2. H1's GTE wording differs from C1's cyclic formula. The draft inferred behavior from the formulas. Later [lab tests](lab/RESULTS.md) checked wraparound on the selected R9700/HIP 7.16 and 5090/CUDA 13.4 only.

The initial documentation review involved no GPU operations. Later experiments and actual DSO identities are stored separately in the [lab](lab/README.md). No runtime was modified or PR updated or reopened. The historical article and its original checksum manifest remain available in Git history.
