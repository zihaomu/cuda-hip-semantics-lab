# Finding the right API and comparing its guarantees

**English** · [简体中文](api_mapping.zh-CN.md)

See the [guide](README.md) for versions and review dates. This review covers synchronization, memory handoffs and device code. It does not certify equivalence across all APIs.

We selected 47 mappings for 16 experiments, adding 13 in the second round. For scale, counting rows with both names filled in, the HIPIFY 10.1 Runtime table has 60 mappings in Memory Management alone and 87 in Graph Management. See the [official Runtime table][M1].

See the [independent experiments](lab/ADDITIONAL_RESULTS.md) for results on Memset, StreamDestroy, MallocAsync, DeviceGet/SetLimit, PointerGetAttributes, FuncGet/SetAttribute, priority and `__fdividef`.

## Official indexes

| Lookup | Official source | What it tells you |
|---|---|---|
| HIP/CUDA syntax | [AMD API Function Comparison][M0] | Syntax examples and links to HIPIFY |
| `cuda*` Runtime calls | [HIPIFY Runtime][M1] | Names, introduction versions and support flags |
| `cu*` Driver calls | [HIPIFY Driver][M2] | Driver-to-HIP mappings |
| Device built-ins | [HIPIFY Device][M3] | Intrinsic names. Check types and hardware widths separately. |

Introduction versions refer to API or HIP components. They do not establish that every ROCm package, OS, backend and device implements every use.

## Selected mappings

The [CSV](api_pairs.csv) lists individual names, `_v2` aliases and source links from the official tables.

| CUDA | HIP | Layer and checks |
|---|---|---|
| `cuStreamWriteValue32/64` and `_v2` | `hipStreamWriteValue32/64` | Driver. Default fence, flags and valid notification addresses (D01) |
| `cuStreamWaitValue32/64` and `_v2` | `hipStreamWaitValue32/64` | Driver. Masks, signal memory and comparisons (D02/D03) |
| `cuStreamBatchMemOp` and `_v2` | `hipStreamBatchMemOp` | Driver. Operations, flags and capabilities |
| `cuGraphAddBatchMemOpNode` | `hipGraphAddBatchMemOpNode` | Explicit graph node. Node support alone does not establish capture support for every call. |
| `cuGraphBatchMemOpNodeGetParams` | `hipGraphBatchMemOpNodeGetParams` | Reading parameters and ownership of returned pointers |
| `cuGraphBatchMemOpNodeSetParams` | `hipGraphBatchMemOpNodeSetParams` | Updating the original graph |
| `cuGraphExecBatchMemOpNodeSetParams` | `hipGraphExecBatchMemOpNodeSetParams` | Updating the instance. Check update restrictions separately. |
| `cudaMalloc` / `cudaFree` | `hipMalloc` / `hipFree` | Runtime. We make no claim of different release semantics here. |
| `cudaMallocHost` | `hipHostMalloc` | Pinned host memory. Check coherence and flags. |
| `cudaHostAlloc` | `hipHostAlloc` | Literal mapping in the selected HIPIFY table |
| `cudaHostGetDevicePointer` | `hipHostGetDevicePointer` | Obtain the GPU address. Host and device addresses may differ. |
| `cudaMemcpyAsync` | `hipMemcpyAsync` | Async calls can block the CPU (D05). |
| `cudaDeviceSynchronize` / `cudaStreamSynchronize` | `hipDeviceSynchronize` / `hipStreamSynchronize` | Explicit host waits go beyond enqueuing work. |
| `cudaStreamWaitEvent` | `hipStreamWaitEvent` | Dependency on a stream. The host need not wait. |
| `cudaEventCreateWithFlags` | `hipEventCreateWithFlags` | Additional HIP scope flags (D04) |
| `cudaEventRecord` / `cudaEventRecordWithFlags` | `hipEventRecord` / `hipEventRecordWithFlags` | See the event documentation for recording and capture conditions. |
| `cudaEventSynchronize` | `hipEventSynchronize` | Event wait. Check HIP creation flags too. |
| `cudaDeviceSetCacheConfig` / `cudaFuncSetCacheConfig` | `hipDeviceSetCacheConfig` / `hipFuncSetCacheConfig` | Hardware configurability varies. D08 tests only the device-level calls. |
| `__ballot_sync` / `__activemask` | Same names | Device built-ins. Check result width (D06). |
| `__shfl_sync` | Same name | Device built-in. Participation mask and subgroup width (D06) |
| `__threadfence_system` | Same name | Orders the calling thread’s memory accesses. It does not automatically fence a stream. |
| `__launch_bounds__` | Same name | **Language qualifier** outside the Runtime API. Check the units of the second argument (D07). |

Function sources are [M1][M1], [M2][M2] and [M3][M3]. The qualifier comes from AMD’s [porting guide][H8].

## Two common mistakes

Compare `cuStreamWriteValue64` with `hipStreamWriteValue64`. The former belongs to the **CUDA Driver API**. A matching prefix would give a fictitious Runtime name.

Both `cuStreamWriteValue64` and `cuStreamWriteValue64_v2` map to the same HIP name. Renaming alone loses the CUDA entry point version. Check allowed flags and applicable capability attributes separately.

## What the platforms share

Both support stream and device waits and require synchronization for CPU/GPU data sharing. D01 does not imply that ROCm lacks synchronization. On both platforms `__threadfence_system()` by itself provides no rendezvous for all threads. See [HIP fences][H7] and [CUDA memory fences][C4].

Graph node mappings and native capture support require separate checks. We did not retest the earlier 7.14 capture gap or combine the historical capture fix with the visibility question.

[M0]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/api_syntax.html
[M1]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html
[M2]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html
[M3]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html
[H7]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#memory-fence-instructions
[H8]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html#porting-from-cuda-launch-bounds
[C4]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#memory-fence-functions
