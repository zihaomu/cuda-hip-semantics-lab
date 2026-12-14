# CUDA and HIP findings by API

**English** · [简体中文](behavior_and_contract.zh-CN.md)

The HIPIFY 10.1 catalog covers **13 tables and 9,795 entries**. **5,858 entries** name a HIP counterpart. The **260 findings** below cover **252 function mappings** and **8 enum values** with measured differences or documented evidence. [Original catalog](official_rows.csv)

## Hardware and software

| Platform | GPU | GPU driver | Runtime and toolchain |
|---|---|---|---|
| AMD | AMD Radeon AI PRO R9700 (gfx1201) | Linux `amdgpu` kernel module `7.1.9.31600000` | ROCm 10.1.0, HIP 7.16.26385 |
| NVIDIA | NVIDIA GeForce RTX 5090 (compute capability 12.0) | NVIDIA driver `615.71.09` | CUDA Toolkit 13.4.92 |

The full audit used the R9700 at PCI `0000:43:00.0`. D01–D16 used the same model at `0000:e3:00.0`. Contract findings mainly use the ROCm 10.1 HIP manuals and CUDA 13.0 manuals. The versions above identify the runs. [AMD environment](results/foundation.json) · [NVIDIA environment](results/nvidia-environment.txt) · [Earlier tests](../lab/RESULTS.md)

## Coverage

- **Paired tests** covered 546 mappings. **189** showed differences counted here, including numerical differences within tolerance.
- **Documentation and contracts** identified **103** mappings. Of these, **32** also differed in execution, giving **260 distinct entries**. Findings include API restrictions, permitted numerical variation and behavior requiring porting changes.
- **Awaiting review** — 5,242 mappings lack both paired runtime results and individual contract findings. [Open entries](pending_behavior.csv)

Catalog counts include functions, types, enums and macros. Entry numbers refer to the original catalog rows. [CSV](behavior_and_contract.csv) · [Counting rules](README.md)

## Browse by family

| API family | Entries |
|---|---:|
| [CUDA Runtime](#cuda-runtime) | 12 |
| [CUDA Driver](#cuda-driver) | 4 |
| [cuComplex](#cucomplex) | 4 |
| [CUDA Device](#cuda-device) | 159 |
| [NVRTC and HIPRTC](#nvrtc-and-hiprtc) | 4 |
| [cuFile](#cufile) | 5 |
| [cuBLAS](#cublas) | 5 |
| [cuSOLVER](#cusolver) | 51 |
| [cuRAND](#curand) | 9 |
| [cuFFT](#cufft) | 7 |

## CUDA Runtime

### 5 · `cudaDeviceGetCacheConfig` → `hipDeviceGetCacheConfig`

- **Observed difference** D08. HIP always reported None on this device. CUDA reflected the selected preference.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1gd9bf5eae6d464de05aa3840df9f5deeb) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html#_CPPv423hipDeviceGetCacheConfigP14hipFuncCache_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#device-management)

### 17 · `cudaDeviceSetCacheConfig` → `hipDeviceSetCacheConfig`

- **Observed difference** D08. After setting the preference, the two getters returned different values.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g6c9cc78ca80490386cf593b4baa35a15) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html#_CPPv423hipDeviceSetCacheConfig14hipFuncCache_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#device-management)

### 32 · `cudaSetDeviceFlags` → `hipSetDeviceFlags`

- **Documentation and contract** HIP silently ignores LmemResizeToMax. CUDA 13.0 deprecates the flag because retaining local memory is now mandatory.
- **Porting advice** Remove dependencies on this flag changing allocation policy at runtime. The documentation alone does not establish a difference in measured memory use.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g69e73c7dda3fc05306ae7c811a690fac) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html#_CPPv417hipSetDeviceFlagsj) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#device-management)

### 44 · `cudaStreamBeginCaptureToGraph` → `hipStreamBeginCaptureToGraph`

- **Documentation and contract** CUDA accepts an optional edge-data array for dependencies. HIP 10.1 requires nullptr for dependencyData.
- **Porting advice** Pass a null pointer for ordinary dependencies. If you rely on special edge semantics, express the required ordering with explicit nodes before capture.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g52d4a730019358ef25b721f959543f23) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/graph_management.html#_CPPv428hipStreamBeginCaptureToGraph11hipStream_t10hipGraph_tPK14hipGraphNode_tPK16hipGraphEdgeData6size_t20hipStreamCaptureMode) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#stream-management)

### 49 · `cudaStreamDestroy` → `hipStreamDestroy`

- **Observed difference** D10. HIP waited for the busy stream to finish. CUDA returned before the completion event was ready.
- **Documentation and contract** CUDA documents an immediate return with work in flight. HIP permits waiting, which we observed here.
- **Porting advice** For a nonblocking foreground thread, transfer ownership to a retirement ticket and reclaim resources after completion.
- **Evidence and sources** [ADDITIONAL_RESULTS.md](../lab/ADDITIONAL_RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1gfda584f1788ca983cb21c5f4d2033a62) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html#_CPPv416hipStreamDestroy11hipStream_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#stream-management)

### 87 · `cudaFuncSetAttribute` → `hipFuncSetAttribute`

- **Observed difference** D14. After setting the dynamic shared memory limit to 1,024 bytes, CUDA rejected a 2,048-byte launch and HIP accepted it.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [ADDITIONAL_RESULTS.md](../lab/ADDITIONAL_RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EXECUTION.html#group__CUDART__EXECUTION_1g317e77d2657abf915fd9ed03e75f3eb0) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/execution_control.html#_CPPv419hipFuncSetAttributePKv16hipFuncAttributei) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#execution-control)

### 103 · `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` → `hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`

- **Documentation and contract** CUDA provides a flag to disable the caching override where caching affects occupancy. HIP currently ignores flags.
- **Porting advice** Query and measure occupancy again on HIP with the actual block size and dynamic LDS. Avoid relying on CUDA’s cache override.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__HIGHLEVEL.html#group__CUDART__HIGHLEVEL_1g603b86b20b37823253ff89fe8688ba83) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/occupancy.html#_CPPv453hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlagsPiPKvi6size_tj) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#occupancy)

### 160 · `cudaMemcpyAsync` → `hipMemcpyAsync`

- **Observed difference** D05. When the 8 MiB pageable host-to-device copy returned, CUDA still had work in flight and HIP had completed it.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html#group__CUDART__MEMORY_1g85073372f776b4c4d5f89f7124b7bf79) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv414hipMemcpyAsyncPvPKv6size_t13hipMemcpyKind11hipStream_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#memory-management)

### 161 · `cudaMemcpyBatchAsync` → `hipMemcpyBatchAsync`

- **Documentation and contract** CUDA defines per-group copy attributes through attrs, attrsIdxs and numAttrs. HIP 10.1 lists all three as unsupported. This finding concerns the parameter contract.
- **Porting advice** If ordering attributes such as source access order matter, use explicitly ordered hipMemcpyAsync calls and keep each source alive.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html#group__CUDART__MEMORY_1g6126baf5d881835091c59e48890d6854) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv419hipMemcpyBatchAsyncPPvPPvP6size_t6size_tP19hipMemcpyAttributesP6size_t6size_tP6size_t11hipStream_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#memory-management)

### 169 · `cudaMemset` → `hipMemset`

- **Observed difference** D09. For offsets of 1 and 16 bytes on the default stream, completion status at host return differed.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [ADDITIONAL_RESULTS.md](../lab/ADDITIONAL_RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html#group__CUDART__MEMORY_1gf7338650f7683c51ee26aadc6973c63a) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv49hipMemsetPvi6size_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#memory-management)

### 201 · `cudaPointerGetAttributes` → `hipPointerGetAttributes`

- **Observed difference** D13. The alias fields differed for a normal malloc address. The aliases were not dereferenced.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [ADDITIONAL_RESULTS.md](../lab/ADDITIONAL_RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__UNIFIED.html#group__CUDART__UNIFIED_1gd89830e17d399c064a2f3c3fa8bb4390) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv423hipPointerGetAttributesP21hipPointerAttribute_tPKv) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#unified-addressing)

### 344 · `cudaGraphExecUpdate` → `hipGraphExecUpdate`

- **Documentation and contract** CUDA writes the update result to a resultInfo structure. HIP uses two outputs, hErrorNode_out and updateResult_out.
- **Porting advice** Adapt diagnostics to each backend and read the fields it supplies.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1g34c8e1e6118aa68fc715250dfd93c1c4) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/graph_management.html#_CPPv418hipGraphExecUpdate14hipGraphExec_t10hipGraph_tP14hipGraphNode_tP24hipGraphExecUpdateResult) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#graph-management)


## CUDA Driver

### 3706 · `cuStreamWaitValue32` → `hipStreamWaitValue32`

- **Observed difference** D02/D03. Full-mask GTE differed across counter wraparound. We also tested EQ with a mask.
- **Documentation and contract** CUDA cyclic GTE uses a wrapped difference. HIP documents a masked comparison and provides an extra mask parameter. Both 32-bit and 64-bit cases were tested.
- **Porting advice** Use an all-ones mask for full-word EQ. For cyclic counters, preserve the sign of the wrapped difference or redesign the producer protocol.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g629856339de7bc6606047385addbb398) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv420hipStreamWaitValue3211hipStream_tPv8uint32_tj8uint32_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)

### 3708 · `cuStreamWaitValue64` → `hipStreamWaitValue64`

- **Observed difference** D02/D03. Full-mask GTE differed across counter wraparound. We also tested EQ with a mask.
- **Documentation and contract** CUDA cyclic GTE uses a wrapped difference. HIP documents a masked comparison and provides an extra mask parameter. Both 32-bit and 64-bit cases were tested.
- **Porting advice** Use an all-ones mask for full-word EQ. For cyclic counters, preserve the sign of the wrapped difference or redesign the producer protocol.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g6910c1258c5f15aa5d699f0fd60d6933) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv420hipStreamWaitValue6411hipStream_tPv8uint64_tj8uint64_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)

### 3710 · `cuStreamWriteValue32` → `hipStreamWriteValue32`

- **Observed difference** D01. After a kernel and default WRITE, the 1 MiB snapshot before synchronization was stale in 300/300 HIP trials and 0/300 CUDA trials.
- **Documentation and contract** CUDA documents a stream-scoped fence before a default WRITE signals completion. The reviewed HIP page describes completion of preceding work. With the tested payload, CPU visibility at notification differed.
- **Porting advice** Follow D01/D04. Use an explicit system-scope release on the same stream and a separate signal slot.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g091455366d56dc2f1f69726aafa369b0) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv421hipStreamWriteValue3211hipStream_tPv8uint32_tj) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)

### 3712 · `cuStreamWriteValue64` → `hipStreamWriteValue64`

- **Observed difference** D01. After a kernel and default WRITE, the 1 MiB snapshot before synchronization was stale in 300/300 HIP trials and 0/300 CUDA trials.
- **Documentation and contract** CUDA documents a stream-scoped fence before a default WRITE signals completion. The reviewed HIP page describes completion of preceding work. With the tested payload, CPU visibility at notification differed.
- **Porting advice** Follow D01/D04. Use an explicit system-scope release on the same stream and a separate signal slot.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1gc8af1e8b96d7561840affd5217dd6830) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv421hipStreamWriteValue6411hipStream_tPv8uint64_tj) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)


## cuComplex

### 4011 · `cuCabs` → `hipCabs`

- **Observed difference** Of 14 inputs, 11 matched bit for bit, 0 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [complex_results.csv](complex_results.csv) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#complex-operations) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)

### 4012 · `cuCabsf` → `hipCabsf`

- **Observed difference** Of 14 inputs, 9 matched bit for bit, 2 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [complex_results.csv](complex_results.csv) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#complex-operations) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)

### 4015 · `cuCdiv` → `hipCdiv`

- **Observed difference** Of 196 inputs, 121 matched bit for bit, 33 differed only in NaN encoding and 42 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [complex_results.csv](complex_results.csv) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#basic-arithmetic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)

### 4016 · `cuCdivf` → `hipCdivf`

- **Observed difference** Of 196 inputs, 24 matched bit for bit, 144 differed only in NaN encoding and 28 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [complex_results.csv](complex_results.csv) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#basic-arithmetic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)


## CUDA Device

### 4035 · `__activemask` → `__activemask`

- **Observed difference** D06. The return type occupied 8 bytes on HIP and 4 bytes on CUDA.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4037 · `__all_sync` → `__all_sync`

- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4039 · `__any_sync` → `__any_sync`

- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4043 · `__ballot_sync` → `__ballot_sync`

- **Observed difference** D06. The return type occupied 8 bytes on HIP and 4 bytes on CUDA.
- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4081 · `__cosf` → `__cosf`

- **Observed difference** Of 36 inputs, 24 matched bit for bit, 4 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__cosff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4131 · `__exp10f` → `__exp10f`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 2 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv48__exp10ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4132 · `__expf` → `__expf`

- **Observed difference** Of 36 inputs, 29 matched bit for bit, 2 differed only in NaN encoding and 5 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__expff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4141 · `__fdividef` → `__fdividef`

- **Observed difference** Of 1,296 inputs, 1,012 matched bit for bit, 148 differed only in NaN encoding and 136 had other differences.
- **Documentation and contract** CUDA specifies special results for very large finite divisors. Native HIP fast division produced different results at these boundaries.
- **Porting advice** Use ordinary division or a compatibility function for this range. See D16.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv410__fdividefff) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4197 · `__frsqrt_rn` → `__frsqrt_rn`

- **Observed difference** Of 36 inputs, 17 matched bit for bit, 17 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv411__frsqrt_rnf) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4199 · `__fsqrt_rn` → `__fsqrt_rn`

- **Observed difference** Of 36 inputs, 17 matched bit for bit, 18 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv410__fsqrt_rnf) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4216 · `__hadd2_sat` → `__hadd2_sat`

- **Observed difference** Of 1,156 inputs, 1,020 matched bit for bit, 0 differed only in NaN encoding and 136 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hadd2_satK7__half2K7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4218 · `__hadd_sat` → `__hadd_sat`

- **Observed difference** Of 1,156 inputs, 1,021 matched bit for bit, 0 differed only in NaN encoding and 135 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hadd_satK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4223 · `__half2int_rd` → `__half2int_rd`

- **Observed difference** Of 27 identically encoded inputs, 7 converted differently. Across all 63,488 finite half patterns, CUDA differed from the rounding reference 0 times, native HIP 24,576 times and HIP via float 0 times.
- **Porting advice** For finite half to signed int32, use __float2int_rd(__half2float(h)). All 63,488 finite inputs matched CUDA and an independent rounding reference.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [rounding-cuda](results/rounding-cuda/manifest.json) · [rounding-hip](results/rounding-hip/manifest.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2int_rdK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4224 · `__half2int_rn` → `__half2int_rn`

- **Observed difference** Of 27 identically encoded inputs, 4 converted differently. Across all 63,488 finite half patterns, CUDA differed from the rounding reference 0 times, native HIP 11,264 times and HIP via float 0 times.
- **Porting advice** For finite half to signed int32, use __float2int_rn(__half2float(h)). All 63,488 finite inputs matched CUDA and an independent rounding reference.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [rounding-cuda](results/rounding-cuda/manifest.json) · [rounding-hip](results/rounding-hip/manifest.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2int_rnK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4225 · `__half2int_ru` → `__half2int_ru`

- **Observed difference** Of 27 identically encoded inputs, 8 converted differently. Across all 63,488 finite half patterns, CUDA differed from the rounding reference 0 times, native HIP 24,576 times and HIP via float 0 times.
- **Porting advice** For finite half to signed int32, use __float2int_ru(__half2float(h)). All 63,488 finite inputs matched CUDA and an independent rounding reference.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [rounding-cuda](results/rounding-cuda/manifest.json) · [rounding-hip](results/rounding-hip/manifest.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2int_ruK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4227 · `__half2ll_rd` → `__half2ll_rd`

- **Observed difference** Of 27 identically encoded inputs, 7 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__half2ll_rdK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4228 · `__half2ll_rn` → `__half2ll_rn`

- **Observed difference** Of 27 identically encoded inputs, 4 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__half2ll_rnK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4229 · `__half2ll_ru` → `__half2ll_ru`

- **Observed difference** Of 27 identically encoded inputs, 8 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__half2ll_ruK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4231 · `__half2short_rd` → `__half2short_rd`

- **Observed difference** Of 27 identically encoded inputs, 7 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__half2short_rdK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4232 · `__half2short_rn` → `__half2short_rn`

- **Observed difference** Of 27 identically encoded inputs, 4 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__half2short_rnK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4233 · `__half2short_ru` → `__half2short_ru`

- **Observed difference** Of 27 identically encoded inputs, 8 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__half2short_ruK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4237 · `__half2uint_rn` → `__half2uint_rn`

- **Observed difference** Of 27 identically encoded inputs, 4 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__half2uint_rnK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4238 · `__half2uint_ru` → `__half2uint_ru`

- **Observed difference** Of 27 identically encoded inputs, 15 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__half2uint_ruK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4241 · `__half2ull_rn` → `__half2ull_rn`

- **Observed difference** Of 27 identically encoded inputs, 4 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2ull_rnK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4242 · `__half2ull_ru` → `__half2ull_ru`

- **Observed difference** Of 27 identically encoded inputs, 15 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2ull_ruK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4245 · `__half2ushort_rn` → `__half2ushort_rn`

- **Observed difference** Of 27 identically encoded inputs, 4 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv416__half2ushort_rnK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4246 · `__half2ushort_ru` → `__half2ushort_ru`

- **Observed difference** Of 27 identically encoded inputs, 15 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv416__half2ushort_ruK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4275 · `__hfma2_sat` → `__hfma2_sat`

- **Observed difference** Of 1,156 inputs, 940 matched bit for bit, 0 differed only in NaN encoding and 216 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hfma2_satK7__half2K7__half2K7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4277 · `__hfma_sat` → `__hfma_sat`

- **Observed difference** Of 1,156 inputs, 948 matched bit for bit, 0 differed only in NaN encoding and 208 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hfma_satK6__halfK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4298 · `__hisinf` → `__hisinf`

- **Observed difference** Of 65,536 inputs, 65,535 matched bit for bit, 0 differed only in NaN encoding and 1 had other differences.
- **Documentation and contract** CUDA specifies −1 for negative infinity and 1 for positive infinity. The tested HIP implementation returned 1 for both.
- **Porting advice** Test != 0 for a Boolean result. Use cuda_half_isinf when the sign matters.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv48__hisinfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4313 · `__hmax` → `__hmax`

- **Observed difference** Of 1,156 inputs, 1,155 matched bit for bit, 0 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv46__hmaxK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4316 · `__hmax_nan` → `__hmax_nan`

- **Observed difference** Of 1,156 inputs, 1,023 matched bit for bit, 132 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv410__hmax_nanK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4317 · `__hmin` → `__hmin`

- **Observed difference** Of 1,156 inputs, 1,155 matched bit for bit, 0 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv46__hminK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4320 · `__hmin_nan` → `__hmin_nan`

- **Observed difference** Of 1,156 inputs, 1,023 matched bit for bit, 132 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv410__hmin_nanK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4324 · `__hmul2_sat` → `__hmul2_sat`

- **Observed difference** Of 1,156 inputs, 928 matched bit for bit, 0 differed only in NaN encoding and 228 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hmul2_satK7__half2K7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4326 · `__hmul_sat` → `__hmul_sat`

- **Observed difference** Of 1,156 inputs, 928 matched bit for bit, 0 differed only in NaN encoding and 228 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hmul_satK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4338 · `__hsub2_sat` → `__hsub2_sat`

- **Observed difference** Of 1,156 inputs, 1,020 matched bit for bit, 0 differed only in NaN encoding and 136 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hsub2_satK7__half2K7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4340 · `__hsub_sat` → `__hsub_sat`

- **Observed difference** Of 1,156 inputs, 1,021 matched bit for bit, 0 differed only in NaN encoding and 135 had other differences.
- **Documentation and contract** CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.
- **Porting advice** For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hsub_satK6__halfK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4350 · `__int2half_rd` → `__int2half_rd`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__int2half_rdKi) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4352 · `__int2half_ru` → `__int2half_ru`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__int2half_ruKi) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4353 · `__int2half_rz` → `__int2half_rz`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__int2half_rzKi) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4379 · `__ll2half_rd` → `__ll2half_rd`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__ll2half_rdKx) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4381 · `__ll2half_ru` → `__ll2half_ru`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__ll2half_ruKx) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4382 · `__ll2half_rz` → `__ll2half_rz`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__ll2half_rzKx) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4383 · `__log10f` → `__log10f`

- **Observed difference** Of 36 inputs, 10 matched bit for bit, 18 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv48__log10ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4384 · `__log2f` → `__log2f`

- **Observed difference** Of 36 inputs, 10 matched bit for bit, 17 differed only in NaN encoding and 9 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv47__log2ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4385 · `__logf` → `__logf`

- **Observed difference** Of 36 inputs, 11 matched bit for bit, 18 differed only in NaN encoding and 7 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__logff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4395 · `__match_all_sync` → `__match_all_sync`

- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4396 · `__match_any_sync` → `__match_any_sync`

- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4493 · `__powf` → `__powf`

- **Observed difference** Of 1,296 inputs, 455 matched bit for bit, 374 differed only in NaN encoding and 467 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__powfff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4500 · `__saturatef` → `__saturatef`

- **Observed difference** Of 36 inputs, 33 matched bit for bit, 0 differed only in NaN encoding and 3 had other differences.
- **Documentation and contract** CUDA specifies +0 for NaN and nonpositive inputs. The tested HIP implementation preserved quiet NaN and the sign of −0.
- **Porting advice** For CUDA boundary behavior, use cuda_saturate from portable_semantics.hpp.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv411__saturateff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4503 · `__shfl_down_sync` → `__shfl_down_sync`

- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4504 · `__shfl_sync` → `__shfl_sync`

- **Control** D06. Default grouping and explicit width=32 gave the same result on the tested wave32 device.
- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [RESULTS.md](../lab/RESULTS.md) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4506 · `__shfl_up_sync` → `__shfl_up_sync`

- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4508 · `__shfl_xor_sync` → `__shfl_xor_sync`

- **Documentation and contract** These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.
- **Porting advice** Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4513 · `__short2half_rd` → `__short2half_rd`

- **Observed difference** Of 27 identically encoded inputs, 1 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__short2half_rdKs) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4515 · `__short2half_ru` → `__short2half_ru`

- **Observed difference** Of 27 identically encoded inputs, 1 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__short2half_ruKs) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4523 · `__sinf` → `__sinf`

- **Observed difference** Of 36 inputs, 9 matched bit for bit, 4 differed only in NaN encoding and 23 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__sinff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4532 · `__tanf` → `__tanf`

- **Observed difference** Of 36 inputs, 11 matched bit for bit, 4 differed only in NaN encoding and 21 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__tanff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4547 · `__uint2half_rd` → `__uint2half_rd`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__uint2half_rdKj) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4549 · `__uint2half_ru` → `__uint2half_ru`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__uint2half_ruKj) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4550 · `__uint2half_rz` → `__uint2half_rz`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__uint2half_rzKj) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4564 · `__ull2half_rd` → `__ull2half_rd`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__ull2half_rdKy) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4566 · `__ull2half_ru` → `__ull2half_ru`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__ull2half_ruKy) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4567 · `__ull2half_rz` → `__ull2half_rz`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__ull2half_rzKy) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4579 · `__ushort2half_ru` → `__ushort2half_ru`

- **Observed difference** Of 27 identically encoded inputs, 2 converted differently.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [conversion_results.csv](conversion_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv416__ushort2half_ruKt) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4666 · `acos` → `acos`

- **Observed difference** Of 36 inputs, 15 matched bit for bit, 20 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44acosd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4667 · `acosf` → `acosf`

- **Observed difference** Of 36 inputs, 13 matched bit for bit, 20 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45acosff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4668 · `acosh` → `acosh`

- **Observed difference** Of 36 inputs, 8 matched bit for bit, 24 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45acoshd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4669 · `acoshf` → `acoshf`

- **Observed difference** Of 36 inputs, 7 matched bit for bit, 26 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46acoshff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4671 · `asinf` → `asinf`

- **Observed difference** Of 36 inputs, 14 matched bit for bit, 20 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45asinff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4672 · `asinh` → `asinh`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 0 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45asinhd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4673 · `asinhf` → `asinhf`

- **Observed difference** Of 36 inputs, 26 matched bit for bit, 2 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46asinhff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4674 · `atan` → `atan`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 0 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44atand) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4675 · `atan2` → `atan2`

- **Observed difference** Of 1,296 inputs, 1,142 matched bit for bit, 140 differed only in NaN encoding and 14 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45atan2dd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4676 · `atan2f` → `atan2f`

- **Observed difference** Of 1,296 inputs, 1,012 matched bit for bit, 140 differed only in NaN encoding and 144 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46atan2fff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4677 · `atanf` → `atanf`

- **Observed difference** Of 36 inputs, 26 matched bit for bit, 2 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45atanff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4678 · `atanh` → `atanh`

- **Observed difference** Of 36 inputs, 34 matched bit for bit, 0 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45atanhd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4701 · `cbrtf` → `cbrtf`

- **Observed difference** Of 36 inputs, 32 matched bit for bit, 2 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45cbrtff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4708 · `cos` → `cos`

- **Observed difference** Of 36 inputs, 33 matched bit for bit, 1 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43cosd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4709 · `cosf` → `cosf`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 4 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44cosff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4710 · `cosh` → `cosh`

- **Observed difference** Of 36 inputs, 33 matched bit for bit, 1 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44coshd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4711 · `coshf` → `coshf`

- **Observed difference** Of 36 inputs, 26 matched bit for bit, 2 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45coshff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4712 · `cospi` → `cospi`

- **Observed difference** Of 36 inputs, 31 matched bit for bit, 3 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45cospid) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4714 · `cyl_bessel_i0` → `cyl_bessel_i0`

- **Observed difference** Of 36 inputs, 33 matched bit for bit, 1 differed only in NaN encoding and 2 had other differences.
- **Documentation and contract** The HIP 10.1 math guide lists these four functions as unsupported. HIPIFY maps them by name. All four compiled and ran with the installed HIP package. We checked −1, 0, 1 and 2 against an independent series expansion.
- **Porting advice** Check compilation and numerical results on every target backend. Choose tolerances for the input range your application uses.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv413cyl_bessel_i0d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4715 · `cyl_bessel_i0f` → `cyl_bessel_i0f`

- **Observed difference** Of 36 inputs, 32 matched bit for bit, 2 differed only in NaN encoding and 2 had other differences.
- **Documentation and contract** The HIP 10.1 math guide lists these four functions as unsupported. HIPIFY maps them by name. All four compiled and ran with the installed HIP package. We checked −1, 0, 1 and 2 against an independent series expansion.
- **Porting advice** Check compilation and numerical results on every target backend. Choose tolerances for the input range your application uses.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv414cyl_bessel_i0ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4716 · `cyl_bessel_i1` → `cyl_bessel_i1`

- **Observed difference** Of 36 inputs, 30 matched bit for bit, 0 differed only in NaN encoding and 6 had other differences.
- **Documentation and contract** The HIP 10.1 math guide lists these four functions as unsupported. HIPIFY maps them by name. All four compiled and ran with the installed HIP package. We checked −1, 0, 1 and 2 against an independent series expansion.
- **Porting advice** Check compilation and numerical results on every target backend. Choose tolerances for the input range your application uses.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv413cyl_bessel_i1d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4717 · `cyl_bessel_i1f` → `cyl_bessel_i1f`

- **Observed difference** Of 36 inputs, 30 matched bit for bit, 2 differed only in NaN encoding and 4 had other differences.
- **Documentation and contract** The HIP 10.1 math guide lists these four functions as unsupported. HIPIFY maps them by name. All four compiled and ran with the installed HIP package. We checked −1, 0, 1 and 2 against an independent series expansion.
- **Porting advice** Check compilation and numerical results on every target backend. Choose tolerances for the input range your application uses.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv414cyl_bessel_i1ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4718 · `erf` → `erf`

- **Observed difference** Of 36 inputs, 30 matched bit for bit, 2 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43erfd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4719 · `erfc` → `erfc`

- **Observed difference** Of 36 inputs, 30 matched bit for bit, 0 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44erfcd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4720 · `erfcf` → `erfcf`

- **Observed difference** Of 36 inputs, 29 matched bit for bit, 2 differed only in NaN encoding and 5 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45erfcff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4721 · `erfcinv` → `erfcinv`

- **Observed difference** Of 36 inputs, 6 matched bit for bit, 24 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv47erfcinvd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4722 · `erfcinvf` → `erfcinvf`

- **Observed difference** Of 36 inputs, 8 matched bit for bit, 24 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv48erfcinvff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4723 · `erfcx` → `erfcx`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 1 differed only in NaN encoding and 7 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45erfcxd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4724 · `erfcxf` → `erfcxf`

- **Observed difference** Of 36 inputs, 26 matched bit for bit, 2 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46erfcxff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4725 · `erff` → `erff`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 2 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44erfff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4726 · `erfinv` → `erfinv`

- **Observed difference** Of 36 inputs, 19 matched bit for bit, 9 differed only in NaN encoding and 8 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46erfinvd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4727 · `erfinvf` → `erfinvf`

- **Observed difference** Of 36 inputs, 12 matched bit for bit, 20 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47erfinvff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4730 · `exp10f` → `exp10f`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 2 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46exp10ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4732 · `exp2f` → `exp2f`

- **Observed difference** Of 36 inputs, 29 matched bit for bit, 2 differed only in NaN encoding and 5 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45exp2ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4733 · `expf` → `expf`

- **Observed difference** Of 36 inputs, 25 matched bit for bit, 2 differed only in NaN encoding and 9 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44expff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4734 · `expm1` → `expm1`

- **Observed difference** Of 36 inputs, 35 matched bit for bit, 0 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45expm1d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4735 · `expm1f` → `expm1f`

- **Observed difference** Of 36 inputs, 31 matched bit for bit, 2 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46expm1ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4758 · `h2cos` → `h2cos`

- **Observed difference** Of 65,536 inputs, 58,890 matched bit for bit, 2,044 differed only in NaN encoding and 4,602 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2cosK7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4759 · `h2exp` → `h2exp`

- **Observed difference** Of 65,536 inputs, 63,486 matched bit for bit, 2,046 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2expK7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4760 · `h2exp10` → `h2exp10`

- **Observed difference** Of 65,536 inputs, 63,488 matched bit for bit, 2,046 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv47h2exp10K7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4763 · `h2log` → `h2log`

- **Observed difference** Of 65,536 inputs, 2 matched bit for bit, 65,528 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2logK7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4764 · `h2log10` → `h2log10`

- **Observed difference** Of 65,536 inputs, 2 matched bit for bit, 65,530 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv47h2log10K7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4769 · `h2sin` → `h2sin`

- **Observed difference** Of 65,536 inputs, 59,016 matched bit for bit, 2,048 differed only in NaN encoding and 4,472 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2sinK7__half2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4775 · `hcos` → `hcos`

- **Observed difference** Of 65,536 inputs, 58,890 matched bit for bit, 2,044 differed only in NaN encoding and 4,602 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hcosK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4776 · `hexp` → `hexp`

- **Observed difference** Of 65,536 inputs, 63,490 matched bit for bit, 2,044 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hexpK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4777 · `hexp10` → `hexp10`

- **Observed difference** Of 65,536 inputs, 63,491 matched bit for bit, 2,044 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv46hexp10K6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4780 · `hlog` → `hlog`

- **Observed difference** Of 65,536 inputs, 31,745 matched bit for bit, 33,788 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hlogK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4781 · `hlog10` → `hlog10`

- **Observed difference** Of 65,536 inputs, 31,746 matched bit for bit, 33,788 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv46hlog10K6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4786 · `hsin` → `hsin`

- **Observed difference** Of 65,536 inputs, 59,018 matched bit for bit, 2,046 differed only in NaN encoding and 4,472 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [half_results.csv](half_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hsinK6__half) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4791 · `hypot` → `hypot`

- **Observed difference** Of 1,296 inputs, 1,037 matched bit for bit, 67 differed only in NaN encoding and 192 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45hypotdd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4792 · `hypotf` → `hypotf`

- **Observed difference** Of 1,296 inputs, 1,160 matched bit for bit, 132 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46hypotfff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4800 · `j0` → `j0`

- **Observed difference** Of 36 inputs, 6 matched bit for bit, 2 differed only in NaN encoding and 28 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42j0d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4801 · `j0f` → `j0f`

- **Observed difference** Of 36 inputs, 10 matched bit for bit, 2 differed only in NaN encoding and 24 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43j0ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4802 · `j1` → `j1`

- **Observed difference** Of 36 inputs, 21 matched bit for bit, 2 differed only in NaN encoding and 13 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42j1d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4803 · `j1f` → `j1f`

- **Observed difference** Of 36 inputs, 19 matched bit for bit, 2 differed only in NaN encoding and 15 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43j1ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4809 · `lgamma` → `lgamma`

- **Observed difference** Of 36 inputs, 33 matched bit for bit, 1 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46lgammad) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4810 · `lgammaf` → `lgammaf`

- **Observed difference** Of 36 inputs, 28 matched bit for bit, 2 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47lgammaff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4819 · `log10` → `log10`

- **Observed difference** Of 36 inputs, 17 matched bit for bit, 16 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45log10d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4820 · `log10f` → `log10f`

- **Observed difference** Of 36 inputs, 12 matched bit for bit, 18 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46log10ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4821 · `log1p` → `log1p`

- **Observed difference** Of 36 inputs, 23 matched bit for bit, 9 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45log1pd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4822 · `log1pf` → `log1pf`

- **Observed difference** Of 36 inputs, 22 matched bit for bit, 11 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46log1pff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4823 · `log2` → `log2`

- **Observed difference** Of 36 inputs, 18 matched bit for bit, 16 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44log2d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4824 · `log2f` → `log2f`

- **Observed difference** Of 36 inputs, 15 matched bit for bit, 18 differed only in NaN encoding and 3 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45log2ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4827 · `logf` → `logf`

- **Observed difference** Of 36 inputs, 14 matched bit for bit, 18 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44logff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4906 · `norm3d` → `norm3d`

- **Observed difference** Of 1,296 inputs, 1,036 matched bit for bit, 184 differed only in NaN encoding and 76 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46norm3dddd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4907 · `norm3df` → `norm3df`

- **Observed difference** Of 1,296 inputs, 1,072 matched bit for bit, 184 differed only in NaN encoding and 40 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47norm3dffff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4910 · `normcdf` → `normcdf`

- **Observed difference** Of 36 inputs, 31 matched bit for bit, 0 differed only in NaN encoding and 5 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv47normcdfd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4911 · `normcdff` → `normcdff`

- **Observed difference** Of 36 inputs, 32 matched bit for bit, 2 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv48normcdfff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4912 · `normcdfinv` → `normcdfinv`

- **Observed difference** Of 36 inputs, 3 matched bit for bit, 27 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv410normcdfinvd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4913 · `normcdfinvf` → `normcdfinvf`

- **Observed difference** Of 36 inputs, 4 matched bit for bit, 27 differed only in NaN encoding and 5 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv411normcdfinvff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4916 · `powf` → `powf`

- **Observed difference** Of 1,296 inputs, 890 matched bit for bit, 374 differed only in NaN encoding and 32 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44powfff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4918 · `rcbrtf` → `rcbrtf`

- **Observed difference** Of 36 inputs, 32 matched bit for bit, 2 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46rcbrtff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4923 · `rhypot` → `rhypot`

- **Observed difference** Of 1,296 inputs, 1,080 matched bit for bit, 132 differed only in NaN encoding and 84 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46rhypotdd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4924 · `rhypotf` → `rhypotf`

- **Observed difference** Of 1,296 inputs, 988 matched bit for bit, 132 differed only in NaN encoding and 176 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47rhypotfff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4928 · `rnorm3d` → `rnorm3d`

- **Observed difference** Of 1,296 inputs, 1,072 matched bit for bit, 184 differed only in NaN encoding and 40 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv47rnorm3dddd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4929 · `rnorm3df` → `rnorm3df`

- **Observed difference** Of 1,296 inputs, 940 matched bit for bit, 184 differed only in NaN encoding and 172 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv48rnorm3dffff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4935 · `rsqrt` → `rsqrt`

- **Observed difference** Of 36 inputs, 34 matched bit for bit, 0 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45rsqrtd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4936 · `rsqrtf` → `rsqrtf`

- **Observed difference** Of 36 inputs, 12 matched bit for bit, 18 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46rsqrtff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4943 · `sin` → `sin`

- **Observed difference** Of 36 inputs, 30 matched bit for bit, 2 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43sind) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4948 · `sinf` → `sinf`

- **Observed difference** Of 36 inputs, 26 matched bit for bit, 4 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44sinff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4949 · `sinh` → `sinh`

- **Observed difference** Of 36 inputs, 34 matched bit for bit, 0 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44sinhd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4950 · `sinhf` → `sinhf`

- **Observed difference** Of 36 inputs, 30 matched bit for bit, 2 differed only in NaN encoding and 4 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45sinhff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4951 · `sinpi` → `sinpi`

- **Observed difference** Of 36 inputs, 32 matched bit for bit, 2 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45sinpid) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4955 · `tan` → `tan`

- **Observed difference** Of 36 inputs, 22 matched bit for bit, 2 differed only in NaN encoding and 12 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43tand) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4956 · `tanf` → `tanf`

- **Observed difference** Of 36 inputs, 26 matched bit for bit, 4 differed only in NaN encoding and 6 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44tanff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4957 · `tanh` → `tanh`

- **Observed difference** Of 36 inputs, 34 matched bit for bit, 0 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44tanhd) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4958 · `tanhf` → `tanhf`

- **Observed difference** Of 36 inputs, 32 matched bit for bit, 2 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45tanhff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4959 · `tgamma` → `tgamma`

- **Observed difference** Of 36 inputs, 25 matched bit for bit, 10 differed only in NaN encoding and 1 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46tgammad) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4960 · `tgammaf` → `tgammaf`

- **Observed difference** Of 36 inputs, 24 matched bit for bit, 10 differed only in NaN encoding and 2 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47tgammaff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4970 · `y0` → `y0`

- **Observed difference** Of 36 inputs, 7 matched bit for bit, 18 differed only in NaN encoding and 11 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42y0d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4971 · `y0f` → `y0f`

- **Observed difference** Of 36 inputs, 7 matched bit for bit, 18 differed only in NaN encoding and 11 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43y0ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4972 · `y1` → `y1`

- **Observed difference** Of 36 inputs, 8 matched bit for bit, 18 differed only in NaN encoding and 10 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42y1d) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4973 · `y1f` → `y1f`

- **Observed difference** Of 36 inputs, 11 matched bit for bit, 18 differed only in NaN encoding and 7 had other differences.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [math_results.csv](math_results.csv) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43y1ff) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)


## NVRTC and HIPRTC

### 5119 · `nvrtcGetCUBIN` → `hiprtcGetBitcode`

- **Observed difference** The same kernel source produced ELF on CUDA and LLVM bitcode on HIP. The archive lists targets and compiler flags.
- **Documentation and contract** HIPIFY maps two CUDA binary APIs to hipRTC bitcode APIs. With -fgpu-rdc, HIP produces LLVM bitcode. CUDA CUBIN for an sm target is device machine code.
- **Porting advice** Use the normal GetCode path to load an AMD module. Choose GetBitcode for further LLVM IR linking.
- **Evidence and sources** [runtime-cuda.json](results/runtime-cuda.json) · [runtime-hip.json](results/runtime-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv413nvrtcGetCUBIN12nvrtcProgramPc) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_rtc.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)

### 5120 · `nvrtcGetCUBINSize` → `hiprtcGetBitcodeSize`

- **Documentation and contract** HIPIFY maps two CUDA binary APIs to hipRTC bitcode APIs. With -fgpu-rdc, HIP produces LLVM bitcode. CUDA CUBIN for an sm target is device machine code.
- **Porting advice** Use the normal GetCode path to load an AMD module. Choose GetBitcode for further LLVM IR linking.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv417nvrtcGetCUBINSize12nvrtcProgramP6size_t) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/runtime_compilation.html#_CPPv420hiprtcGetBitcodeSize13hiprtcProgramP6size_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)

### 5133 · `nvrtcGetPTX` → `hiprtcGetCode`

- **Observed difference** The same kernel source produced PTX on CUDA and ELF on HIP. The archive lists targets and compiler flags.
- **Documentation and contract** NVRTC emits PTX text. The normal hipRTC GetCode path emits a loadable AMD code object. Each size query describes its own output buffer.
- **Porting advice** Include backend, architecture, compiler options and format in cache keys. Use hiprtcGetCodeSize and hiprtcGetCode and store the full binary length.
- **Evidence and sources** [runtime-cuda.json](results/runtime-cuda.json) · [runtime-hip.json](results/runtime-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv411nvrtcGetPTX12nvrtcProgramPc) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/runtime_compilation.html#_CPPv413hiprtcGetCode13hiprtcProgramPc) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)

### 5134 · `nvrtcGetPTXSize` → `hiprtcGetCodeSize`

- **Documentation and contract** NVRTC emits PTX text. The normal hipRTC GetCode path emits a loadable AMD code object. Each size query describes its own output buffer.
- **Porting advice** Include backend, architecture, compiler options and format in cache keys. Use hiprtcGetCodeSize and hiprtcGetCode and store the full binary length.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv415nvrtcGetPTXSize12nvrtcProgramP6size_t) · [HIP documentation](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/runtime_compilation.html#_CPPv417hiprtcGetCodeSize13hiprtcProgramP6size_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)


## cuFile

### 5321 · `cuFileDriverClose` → `hipFileDriverClose`

- **Documentation and contract** The hipFile compatibility guide warns that open/close side effects and counts can differ. HIPIFY maps two CUDA Close names to one HIP entry point.
- **Porting advice** Assign explicit ownership and pair each open with a close. Reference counts may differ across backends.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/hipFile-cuFile-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5322 · `cuFileDriverClose_v2` → `hipFileDriverClose`

- **Documentation and contract** The hipFile compatibility guide warns that open/close side effects and counts can differ. HIPIFY maps two CUDA Close names to one HIP entry point.
- **Porting advice** Assign explicit ownership and pair each open with a close. Reference counts may differ across backends.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/hipFile-cuFile-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5325 · `cuFileDriverOpen` → `hipFileDriverOpen`

- **Documentation and contract** The hipFile compatibility guide warns that open/close side effects and counts can differ. HIPIFY maps two CUDA Close names to one HIP entry point.
- **Porting advice** Assign explicit ownership and pair each open with a close. Reference counts may differ across backends.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/hipFile-cuFile-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5346 · `cuFileRead` → `hipFileRead`

- **Documentation and contract** The NVIDIA GDS reference lists host or device memory. The HIP 10.1 synchronous I/O page describes a GPU buffer. Host-buffer I/O was not tested.
- **Porting advice** For GPU-direct transfers, use a GPU buffer supported by the target backend. Use host APIs for ordinary host file I/O.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html#cufileread) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/api-synchronous-io.html#_CPPv411hipFileRead15hipFileHandle_tPv6size_t6hoff_t6hoff_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5360 · `cuFileWrite` → `hipFileWrite`

- **Documentation and contract** The NVIDIA GDS reference lists host or device memory. The HIP 10.1 synchronous I/O page describes a GPU buffer. Host-buffer I/O was not tested.
- **Porting advice** For GPU-direct transfers, use a GPU buffer supported by the target backend. Use host APIs for ordinary host file I/O.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html#cufilewrite) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/api-synchronous-io.html#_CPPv412hipFileWrite15hipFileHandle_tPKv6size_t6hoff_t6hoff_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)


## cuBLAS

### 6625 · `cublasIdamax_v2` → `hipblasIdamax`

- **Observed difference** Across six inputs, values or indices differed for nan_first. No cases differed only in NaN encoding.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6629 · `cublasIdamin_v2` → `hipblasIdamin`

- **Observed difference** Across six inputs, values or indices differed for nan_first. No cases differed only in NaN encoding.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6633 · `cublasIsamax_v2` → `hipblasIsamax`

- **Observed difference** Across six inputs, values or indices differed for nan_first. No cases differed only in NaN encoding.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6637 · `cublasIsamin_v2` → `hipblasIsamin`

- **Observed difference** Across six inputs, values or indices differed for nan_first. No cases differed only in NaN encoding.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6675 · `cublasSnrm2_v2` → `hipblasSnrm2`

- **Observed difference** Across six inputs, values or indices differed for ties. Only NaN encoding differed for nan_first and nan_last.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)


## cuSOLVER

### 8402 · `cusolverDnCCgels` → `hipsolverDnCCgels`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8404 · `cusolverDnCCgesv` → `hipsolverDnCCgesv`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8423 · `cusolverDnCgesvd_bufferSize` → `hipsolverDnCgesvd_bufferSize`

- **Documentation and contract** rocSOLVER workspace size depends on jobu and jobv. These compatibility APIs omit both, so HIP must take the maximum across several queries.
- **Porting advice** Query again on HIP. If memory is tight, use the regular hipSOLVER API that accepts the actual jobu and jobv.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8424 · `cusolverDnCgesvdaStridedBatched` → `hipsolverDnCgesvdaStridedBatched`

- **Documentation and contract** The compatibility guide says rocSOLVER does not use the hRnrmF output for these batched SVD operations.
- **Porting advice** Compute the required residual norm from the output matrices.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8430 · `cusolverDnCgetrf` → `hipsolverDnCgetrf`

- **Documentation and contract** These compatibility APIs omit lwork. The rocSOLVER path must query the workspace size again inside the call.
- **Porting advice** When tuning, compare the regular hipSOLVER API with explicit workspace size and retain per-device query results.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8432 · `cusolverDnCgetrs` → `hipsolverDnCgetrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8453 · `cusolverDnCpotrfBatched` → `hipsolverDnCpotrfBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8457 · `cusolverDnCpotrs` → `hipsolverDnCpotrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8458 · `cusolverDnCpotrsBatched` → `hipsolverDnCpotrsBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8481 · `cusolverDnDDgels` → `hipsolverDnDDgels`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8483 · `cusolverDnDDgesv` → `hipsolverDnDDgesv`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8506 · `cusolverDnDgesvd_bufferSize` → `hipsolverDnDgesvd_bufferSize`

- **Documentation and contract** rocSOLVER workspace size depends on jobu and jobv. These compatibility APIs omit both, so HIP must take the maximum across several queries.
- **Porting advice** Query again on HIP. If memory is tight, use the regular hipSOLVER API that accepts the actual jobu and jobv.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8507 · `cusolverDnDgesvdaStridedBatched` → `hipsolverDnDgesvdaStridedBatched`

- **Documentation and contract** The compatibility guide says rocSOLVER does not use the hRnrmF output for these batched SVD operations.
- **Porting advice** Compute the required residual norm from the output matrices.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8513 · `cusolverDnDgetrf` → `hipsolverDnDgetrf`

- **Documentation and contract** These compatibility APIs omit lwork. The rocSOLVER path must query the workspace size again inside the call.
- **Porting advice** When tuning, compare the regular hipSOLVER API with explicit workspace size and retain per-device query results.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8515 · `cusolverDnDgetrs` → `hipsolverDnDgetrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8530 · `cusolverDnDpotrfBatched` → `hipsolverDnDpotrfBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8534 · `cusolverDnDpotrs` → `hipsolverDnDpotrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8535 · `cusolverDnDpotrsBatched` → `hipsolverDnDpotrsBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8612 · `cusolverDnSSgels` → `hipsolverDnSSgels`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8614 · `cusolverDnSSgesv` → `hipsolverDnSSgesv`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8634 · `cusolverDnSgesvd_bufferSize` → `hipsolverDnSgesvd_bufferSize`

- **Documentation and contract** rocSOLVER workspace size depends on jobu and jobv. These compatibility APIs omit both, so HIP must take the maximum across several queries.
- **Porting advice** Query again on HIP. If memory is tight, use the regular hipSOLVER API that accepts the actual jobu and jobv.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8635 · `cusolverDnSgesvdaStridedBatched` → `hipsolverDnSgesvdaStridedBatched`

- **Documentation and contract** The compatibility guide says rocSOLVER does not use the hRnrmF output for these batched SVD operations.
- **Porting advice** Compute the required residual norm from the output matrices.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8641 · `cusolverDnSgetrf` → `hipsolverDnSgetrf`

- **Documentation and contract** These compatibility APIs omit lwork. The rocSOLVER path must query the workspace size again inside the call.
- **Porting advice** When tuning, compare the regular hipSOLVER API with explicit workspace size and retain per-device query results.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8643 · `cusolverDnSgetrs` → `hipsolverDnSgetrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8658 · `cusolverDnSpotrfBatched` → `hipsolverDnSpotrfBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8662 · `cusolverDnSpotrs` → `hipsolverDnSpotrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8663 · `cusolverDnSpotrsBatched` → `hipsolverDnSpotrsBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8750 · `cusolverDnZZgels` → `hipsolverDnZZgels`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8752 · `cusolverDnZZgesv` → `hipsolverDnZZgesv`

- **Documentation and contract** The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.
- **Porting advice** Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8759 · `cusolverDnZgesvd_bufferSize` → `hipsolverDnZgesvd_bufferSize`

- **Documentation and contract** rocSOLVER workspace size depends on jobu and jobv. These compatibility APIs omit both, so HIP must take the maximum across several queries.
- **Porting advice** Query again on HIP. If memory is tight, use the regular hipSOLVER API that accepts the actual jobu and jobv.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8760 · `cusolverDnZgesvdaStridedBatched` → `hipsolverDnZgesvdaStridedBatched`

- **Documentation and contract** The compatibility guide says rocSOLVER does not use the hRnrmF output for these batched SVD operations.
- **Porting advice** Compute the required residual norm from the output matrices.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8766 · `cusolverDnZgetrf` → `hipsolverDnZgetrf`

- **Documentation and contract** These compatibility APIs omit lwork. The rocSOLVER path must query the workspace size again inside the call.
- **Porting advice** When tuning, compare the regular hipSOLVER API with explicit workspace size and retain per-device query results.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8768 · `cusolverDnZgetrs` → `hipsolverDnZgetrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8789 · `cusolverDnZpotrfBatched` → `hipsolverDnZpotrfBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8793 · `cusolverDnZpotrs` → `hipsolverDnZpotrs`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8794 · `cusolverDnZpotrsBatched` → `hipsolverDnZpotrsBatched`

- **Documentation and contract** These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.
- **Porting advice** Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8830 · `cusolverRfBatchAnalyze` → `hipsolverRfBatchAnalyze`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8831 · `cusolverRfBatchRefactor` → `hipsolverRfBatchRefactor`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8832 · `cusolverRfBatchResetValues` → `hipsolverRfBatchResetValues`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8833 · `cusolverRfBatchSetupHost` → `hipsolverRfBatchSetupHost`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8834 · `cusolverRfBatchSolve` → `hipsolverRfBatchSolve`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8835 · `cusolverRfBatchZeroPivot` → `hipsolverRfBatchZeroPivot`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8847 · `cusolverRfSetAlgs` → `hipsolverRfSetAlgs`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8848 · `cusolverRfSetMatrixFormat` → `hipsolverRfSetMatrixFormat`

- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8849 · `cusolverRfSetNumericProperties` → `hipsolverRfSetNumericProperties`

- **Observed difference** With a new valid Rf handle, CUDA succeeded. The rocSOLVER backend returned HIPSOLVER_STATUS_NOT_SUPPORTED (7).
- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8850 · `cusolverRfSetResetValuesFastMode` → `hipsolverRfSetResetValuesFastMode`

- **Observed difference** With a new valid Rf handle, CUDA succeeded. The rocSOLVER backend returned HIPSOLVER_STATUS_NOT_SUPPORTED (7).
- **Documentation and contract** The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.
- **Porting advice** Select the solver path from actual backend status codes. Check support before enabling batched refactorization.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8909 · `cusolverSpDcsrlsvchol` → `hipsolverSpDcsrlsvchol`

- **Documentation and contract** For these Cholesky calls with reorder=1, the AMD guide specifies AMD ordering in place of CUDA’s RCM ordering.
- **Porting advice** If a specific permutation matters, generate and apply it explicitly in the application. Check residuals in regression tests.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8910 · `cusolverSpDcsrlsvcholHost` → `hipsolverSpDcsrlsvcholHost`

- **Documentation and contract** For these Cholesky calls with reorder=1, the AMD guide specifies AMD ordering in place of CUDA’s RCM ordering.
- **Porting advice** If a specific permutation matters, generate and apply it explicitly in the application. Check residuals in regression tests.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8952 · `cusolverSpScsrlsvchol` → `hipsolverSpScsrlsvchol`

- **Documentation and contract** For these Cholesky calls with reorder=1, the AMD guide specifies AMD ordering in place of CUDA’s RCM ordering.
- **Porting advice** If a specific permutation matters, generate and apply it explicitly in the application. Check residuals in regression tests.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8953 · `cusolverSpScsrlsvcholHost` → `hipsolverSpScsrlsvcholHost`

- **Documentation and contract** For these Cholesky calls with reorder=1, the AMD guide specifies AMD ordering in place of CUDA’s RCM ordering.
- **Porting advice** If a specific permutation matters, generate and apply it explicitly in the application. Check residuals in regression tests.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8955 · `cusolverSpScsrlsvqr` → `hipsolverSpScsrlsvqr`

- **Documentation and contract** AMD documents that this single-precision sparse QR path converts the matrix to dense form and does not support reordering.
- **Porting advice** Budget O(n²) storage for conversion to dense form. For large sparse problems, use a backend with a sparse implementation.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)


## cuRAND

### 9049 · `CURAND_RNG_PSEUDO_MRG32K3A` → `HIPRAND_RNG_PSEUDO_MRG32K3A`

- **Observed difference** Each GPU reproduced its own sequence. Across GPUs, 1,024 of 1,024 raw words differed.
- **Documentation and contract** The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.
- **Porting advice** For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP documentation](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9050 · `CURAND_RNG_PSEUDO_MT19937` → `HIPRAND_RNG_PSEUDO_MT19937`

- **Observed difference** Each GPU reproduced its own sequence. Across GPUs, 1,016 of 1,024 raw words differed.
- **Documentation and contract** The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.
- **Porting advice** For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP documentation](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9051 · `CURAND_RNG_PSEUDO_MTGP32` → `HIPRAND_RNG_PSEUDO_MTGP32`

- **Observed difference** Each GPU reproduced its own sequence. Across GPUs, 1,024 of 1,024 raw words differed.
- **Documentation and contract** The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.
- **Porting advice** For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP documentation](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9052 · `CURAND_RNG_PSEUDO_PHILOX4_32_10` → `HIPRAND_RNG_PSEUDO_PHILOX4_32_10`

- **Observed difference** Each GPU reproduced its own sequence. Across GPUs, 1,020 of 1,024 raw words differed.
- **Documentation and contract** The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.
- **Porting advice** For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP documentation](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9053 · `CURAND_RNG_PSEUDO_XORWOW` → `HIPRAND_RNG_PSEUDO_XORWOW`

- **Observed difference** Each GPU reproduced its own sequence. Across GPUs, 1,024 of 1,024 raw words differed.
- **Documentation and contract** The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.
- **Porting advice** For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP documentation](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9055 · `CURAND_RNG_QUASI_SCRAMBLED_SOBOL32` → `HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL32`

- **Observed difference** Each GPU reproduced its own sequence. Across GPUs, 1,024 of 1,024 raw words differed.
- **Documentation and contract** The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.
- **Porting advice** For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP documentation](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9056 · `CURAND_RNG_QUASI_SCRAMBLED_SOBOL64` → `HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64`

- **Observed difference** Each GPU reproduced its own sequence. Across GPUs, 1,024 of 1,024 raw words differed.
- **Documentation and contract** The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.
- **Porting advice** For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.
- **Evidence and sources** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP documentation](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9126 · `curandGenerate` → `hiprandGenerate`

- **Observed difference** XORWOW/IMPLICIT: 1024/1024 mismatches. XORWOW/LEGACY: 1024/1024 mismatches. PHILOX4_32_10/IMPLICIT: 1020/1024 mismatches. PHILOX4_32_10/LEGACY: 1020/1024 mismatches
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [runtime-cuda.json](results/runtime-cuda.json) · [runtime-hip.json](results/runtime-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/group__HOST.html#group__HOST_1gf18b3cbdf0b7d9e2335bada92610adac) · [HIP documentation](https://rocm.docs.amd.com/projects/hipRAND/en/docs-10.1.0/api-reference/cpp-api.html#_CPPv415hiprandGenerate18hiprandGenerator_tPj6size_t) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#host-api-functions)

### 9143 · `curandMakeMTGP32KernelState` → `hiprandMakeMTGP32KernelState`

- **Documentation and contract** hipRAND requires k to be initialized with the same params on cuRAND. The rocRAND backend ignores k.
- **Porting advice** For dual-backend code, initialize the parameters as cuRAND requires. Skip this step only on a rocRAND-only path.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/curand/group__DEVICE.html#group__DEVICE_1g2d977a17c05439b938bc570ee1335313) · [HIP documentation](https://rocm.docs.amd.com/projects/hipRAND/en/docs-10.1.0/api-reference/cpp-api.html#_CPPv428hiprandMakeMTGP32KernelStateP20hiprandStateMtgp32_tA_20mtgp32_params_fast_tP22mtgp32_kernel_params_tiy) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#host-api-functions)


## cuFFT

### 9247 · `CUFFT_XT_FORMAT_1D_INPUT_SHUFFLED` → `HIPFFT_XT_FORMAT_1D_INPUT_SHUFFLED`

- **Documentation and contract** cuFFT describes this pre-shuffled subformat for certain multi-GPU 1D FFTs. hipFFT explicitly lists it as unimplemented on rocFFT.
- **Porting advice** Remove the dependency on this pre-shuffle. Rebuild the distribution using a supported descriptor and layout, then validate the output.
- **Evidence and sources** [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv4N17hipfftXtSubFormat34HIPFFT_XT_FORMAT_1D_INPUT_SHUFFLEDE) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-data-types)

### 9352 · `cufftExecC2C` → `hipfftExecC2C`

- **Observed difference** Both backends passed an independent DFT check on 6 1D transforms. Output bits differed on 6 transforms.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#cufftexecc2c-and-cufftexecz2z) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecC2C12hipfftHandleP13hipfftComplexP13hipfftComplexi) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9353 · `cufftExecC2R` → `hipfftExecC2R`

- **Observed difference** Both backends passed an independent DFT check on 3 1D transforms. Output bits differed on 3 transforms.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#cufftexecc2r-and-cufftexecz2d) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecC2R12hipfftHandleP13hipfftComplexP10hipfftReal) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9354 · `cufftExecD2Z` → `hipfftExecD2Z`

- **Observed difference** Both backends passed an independent DFT check on 3 1D transforms. Output bits differed on 3 transforms.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#c.cufftExecD2Z) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecD2Z12hipfftHandleP16hipfftDoubleRealP19hipfftDoubleComplex) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9355 · `cufftExecR2C` → `hipfftExecR2C`

- **Observed difference** Both backends passed an independent DFT check on 3 1D transforms. Output bits differed on 3 transforms.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#cufftexecr2c-and-cufftexecd2z) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecR2C12hipfftHandleP10hipfftRealP13hipfftComplex) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9356 · `cufftExecZ2D` → `hipfftExecZ2D`

- **Observed difference** Both backends passed an independent DFT check on 3 1D transforms. Output bits differed on 3 transforms.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#c.cufftExecZ2D) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecZ2D12hipfftHandleP19hipfftDoubleComplexP16hipfftDoubleReal) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9357 · `cufftExecZ2Z` → `hipfftExecZ2Z`

- **Observed difference** Both backends passed an independent DFT check on 6 1D transforms. Output bits differed on 6 transforms.
- **Porting advice** Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.
- **Evidence and sources** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA documentation](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#c.cufftExecZ2Z) · [HIP documentation](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecZ2Z12hipfftHandleP19hipfftDoubleComplexP19hipfftDoubleComplexi) · [HIPIFY mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)
