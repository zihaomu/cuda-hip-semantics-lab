# CUDA 与 HIP 逐条差异清单

[English](behavior_and_contract.md) · **简体中文**

本次核对了 HIPIFY 10.1 官方目录的 **13 张表、9,795 条记录**，其中 **5,858 条**列有 HIP 对应名称。清单收录了 **260 条**有实测差异或文档依据的记录，涉及 **252 个函数映射**和 **8 个枚举取值**。[逐条原始目录](official_rows.csv)

## 实测机器与软件版本

| 平台 | 实测 GPU | GPU 驱动 | 运行库与工具链 |
|---|---|---|---|
| AMD | AMD Radeon AI PRO R9700（gfx1201） | Linux `amdgpu` 内核模块 `7.1.9.31600000` | ROCm 10.1.0，HIP 7.16.26385 |
| NVIDIA | NVIDIA GeForce RTX 5090（计算能力 12.0） | NVIDIA 驱动 `615.71.09` | CUDA Toolkit 13.4.92 |

全目录实验使用 PCI `0000:43:00.0` 的 R9700，早期 D01–D16 实验使用同型号的 `0000:e3:00.0`。文档结论主要依据 ROCm 10.1 的 HIP 手册和 CUDA 13.0 手册，表中版本用于复核运行结果。[AMD 环境记录](results/foundation.json) · [NVIDIA 环境记录](results/nvidia-environment.txt) · [早期实验环境](../lab/RESULTS.zh-CN.md)

## 多少条出现差异

- **双端实测**覆盖 546 条映射，其中 **189 条**出现本清单统计的运行差异，包含容差内的数值差异。
- **文档与契约**发现涉及 **103 条**，其中 **32 条**也有运行差异，两组去重后为 **260 条**。这些数字按映射条目计数，结论包括接口限制、允许的数值差异及需要调整移植代码的行为。
- **待核对**的映射有 5,242 条，目前缺少双端运行或逐项契约结论。[待核对清单](pending_behavior.csv)

目录计数包括函数、类型、枚举和宏。以下条目标题中的编号沿用官方表的全目录行号。[CSV 版](behavior_and_contract.zh-CN.csv) · [完整统计口径](README.zh-CN.md)

## 分类导航

| API 类别 | 条目数 |
|---|---:|
| [CUDA Runtime](#cuda-runtime) | 12 |
| [CUDA Driver](#cuda-driver) | 4 |
| [cuComplex](#cucomplex) | 4 |
| [CUDA Device](#cuda-device) | 159 |
| [NVRTC 与 HIPRTC](#nvrtc-与-hiprtc) | 4 |
| [cuFile](#cufile) | 5 |
| [cuBLAS](#cublas) | 5 |
| [cuSOLVER](#cusolver) | 51 |
| [cuRAND](#curand) | 9 |
| [cuFFT](#cufft) | 7 |

## CUDA Runtime

### 5 · `cudaDeviceGetCacheConfig` → `hipDeviceGetCacheConfig`

- **实测差异** D08：本机 HIP 始终报告 None，CUDA 反映设置的偏好。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1gd9bf5eae6d464de05aa3840df9f5deeb) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html#_CPPv423hipDeviceGetCacheConfigP14hipFuncCache_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#device-management)

### 17 · `cudaDeviceSetCacheConfig` → `hipDeviceSetCacheConfig`

- **实测差异** D08：设置偏好后两端 getter 不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g6c9cc78ca80490386cf593b4baa35a15) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html#_CPPv423hipDeviceSetCacheConfig14hipFuncCache_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#device-management)

### 32 · `cudaSetDeviceFlags` → `hipSetDeviceFlags`

- **文档与契约** HIP 将 LmemResizeToMax 记为静默忽略；CUDA 13.0 记为弃用，保留本地内存大小的行为已是不可关闭的默认行为。
- **移植建议** 移植时移除对该标志动态改变分配策略的依赖；此文案差异不等于两端测到了不同的显存用量。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html#group__CUDART__DEVICE_1g69e73c7dda3fc05306ae7c811a690fac) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html#_CPPv417hipSetDeviceFlagsj) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#device-management)

### 44 · `cudaStreamBeginCaptureToGraph` → `hipStreamBeginCaptureToGraph`

- **文档与契约** CUDA 接受用于每个依赖的可选 edge-data 数组；HIP 10.1 要求 dependencyData 传 nullptr。
- **移植建议** 普通依赖使用空指针。依赖非默认边语义时，先重构为有明确先后关系的节点再 capture。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g52d4a730019358ef25b721f959543f23) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/graph_management.html#_CPPv428hipStreamBeginCaptureToGraph11hipStream_t10hipGraph_tPK14hipGraphNode_tPK16hipGraphEdgeData6size_t20hipStreamCaptureMode) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#stream-management)

### 49 · `cudaStreamDestroy` → `hipStreamDestroy`

- **实测差异** D10：忙 stream 销毁时 HIP 等到完成，CUDA 在完成事件就绪前返回。
- **文档与契约** CUDA 对有在途工作的 stream 描述为立即返回；HIP 文档允许等待，本机观察到了等待。
- **移植建议** 需要非阻塞前台时转交 ticket，完成后回收。
- **证据与来源** [ADDITIONAL_RESULTS.zh-CN.md](../lab/ADDITIONAL_RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1gfda584f1788ca983cb21c5f4d2033a62) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html#_CPPv416hipStreamDestroy11hipStream_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#stream-management)

### 87 · `cudaFuncSetAttribute` → `hipFuncSetAttribute`

- **实测差异** D14：设置动态共享内存上限 1024 后，请求 2048 的后续 launch 在两端接受状态不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [ADDITIONAL_RESULTS.zh-CN.md](../lab/ADDITIONAL_RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EXECUTION.html#group__CUDART__EXECUTION_1g317e77d2657abf915fd9ed03e75f3eb0) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/execution_control.html#_CPPv419hipFuncSetAttributePKv16hipFuncAttributei) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#execution-control)

### 103 · `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` → `hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`

- **文档与契约** CUDA 文档定义在缓存影响 occupancy 的平台上禁用 caching override 的 flag；HIP 将 flags 描述为目前忽略。
- **移植建议** 在 HIP 上用真实 block 大小和动态 LDS 重新查询、测量。不要把 CUDA cache override 当作可移植的控制。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__HIGHLEVEL.html#group__CUDART__HIGHLEVEL_1g603b86b20b37823253ff89fe8688ba83) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/occupancy.html#_CPPv453hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlagsPiPKvi6size_tj) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#occupancy)

### 160 · `cudaMemcpyAsync` → `hipMemcpyAsync`

- **实测差异** D05：8 MiB pageable H2D 返回时 CUDA 尚未完成，HIP 已完成。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html#group__CUDART__MEMORY_1g85073372f776b4c4d5f89f7124b7bf79) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv414hipMemcpyAsyncPvPKv6size_t13hipMemcpyKind11hipStream_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#memory-management)

### 161 · `cudaMemcpyBatchAsync` → `hipMemcpyBatchAsync`

- **文档与契约** CUDA 为 attrs/attrsIdxs/numAttrs 规定逐组拷贝属性；HIP 10.1 明列这三个参数目前未支持。此条是参数契约核对。
- **移植建议** 原程序依赖 source-access-order 等属性时，分解为显式有序的 hipMemcpyAsync 并保证源的生命周期。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html#group__CUDART__MEMORY_1g6126baf5d881835091c59e48890d6854) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv419hipMemcpyBatchAsyncPPvPPvP6size_t6size_tP19hipMemcpyAttributesP6size_t6size_tP6size_t11hipStream_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#memory-management)

### 169 · `cudaMemset` → `hipMemset`

- **实测差异** D09：同一默认 stream 中，子指针偏移 1、16 时两端 host 返回状态不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [ADDITIONAL_RESULTS.zh-CN.md](../lab/ADDITIONAL_RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html#group__CUDART__MEMORY_1gf7338650f7683c51ee26aadc6973c63a) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv49hipMemsetPvi6size_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#memory-management)

### 201 · `cudaPointerGetAttributes` → `hipPointerGetAttributes`

- **实测差异** D13：普通 malloc 地址的 alias 字段有差异，未解引用。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [ADDITIONAL_RESULTS.zh-CN.md](../lab/ADDITIONAL_RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__UNIFIED.html#group__CUDART__UNIFIED_1gd89830e17d399c064a2f3c3fa8bb4390) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html#_CPPv423hipPointerGetAttributesP21hipPointerAttribute_tPKv) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#unified-addressing)

### 344 · `cudaGraphExecUpdate` → `hipGraphExecUpdate`

- **文档与契约** CUDA 使用 resultInfo 结构，HIP 以 hErrorNode_out 和 updateResult_out 两个独立输出参数报告更新结果。
- **移植建议** 为两端分别实现错误信息适配，读取各自提供的字段。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1g34c8e1e6118aa68fc715250dfd93c1c4) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/graph_management.html#_CPPv418hipGraphExecUpdate14hipGraphExec_t10hipGraph_tP14hipGraphNode_tP24hipGraphExecUpdateResult) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html#graph-management)


## CUDA Driver

### 3706 · `cuStreamWaitValue32` → `hipStreamWaitValue32`

- **实测差异** D02/D03：全位 GTE 的序号跨零比较不同，亦测了 EQ mask。
- **文档与契约** CUDA cyclic GTE 按回绕差值，HIP 文档列出带掩码的比较，HIP 还有独立 mask 参数。32/64 两宽度已测。
- **移植建议** 全字 EQ 使用全位 mask。循环序号需要保留差值符号语义，或重写生产者协议。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g629856339de7bc6606047385addbb398) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv420hipStreamWaitValue3211hipStream_tPv8uint32_tj8uint32_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)

### 3708 · `cuStreamWaitValue64` → `hipStreamWaitValue64`

- **实测差异** D02/D03：全位 GTE 的序号跨零比较不同，亦测了 EQ mask。
- **文档与契约** CUDA cyclic GTE 按回绕差值，HIP 文档列出带掩码的比较，HIP 还有独立 mask 参数。32/64 两宽度已测。
- **移植建议** 全字 EQ 使用全位 mask。循环序号需要保留差值符号语义，或重写生产者协议。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g6910c1258c5f15aa5d699f0fd60d6933) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv420hipStreamWaitValue6411hipStream_tPv8uint64_tj8uint64_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)

### 3710 · `cuStreamWriteValue32` → `hipStreamWriteValue32`

- **实测差异** D01：kernel→默认 WRITE 的 1 MiB 预同步快照，HIP 300/300 旧，CUDA 0/300。
- **文档与契约** CUDA 默认 WRITE 有通知前 stream 范围 fence 的文字；核对的 HIP 页讲前序执行完成。原实验在特定 payload 上看到通知与 CPU 数据可见性差异。
- **移植建议** 参考既有 D01/D04：同 stream 明确系统 release 和独立信号槽。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1g091455366d56dc2f1f69726aafa369b0) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv421hipStreamWriteValue3211hipStream_tPv8uint32_tj) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)

### 3712 · `cuStreamWriteValue64` → `hipStreamWriteValue64`

- **实测差异** D01：kernel→默认 WRITE 的 1 MiB 预同步快照，HIP 300/300 旧，CUDA 0/300。
- **文档与契约** CUDA 默认 WRITE 有通知前 stream 范围 fence 的文字；核对的 HIP 页讲前序执行完成。原实验在特定 payload 上看到通知与 CPU 数据可见性差异。
- **移植建议** 参考既有 D01/D04：同 stream 明确系统 release 和独立信号槽。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html#group__CUDA__MEMOP_1gc8af1e8b96d7561840affd5217dd6830) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html#_CPPv421hipStreamWriteValue6411hipStream_tPv8uint64_tj) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html#stream-memory-operations)


## cuComplex

### 4011 · `cuCabs` → `hipCabs`

- **实测差异** 复数 API，14 组输入：完整位型相同 11，仅 NaN 编码不同 0，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [complex_results.csv](complex_results.csv) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#complex-operations) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)

### 4012 · `cuCabsf` → `hipCabsf`

- **实测差异** 复数 API，14 组输入：完整位型相同 9，仅 NaN 编码不同 2，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [complex_results.csv](complex_results.csv) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#complex-operations) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)

### 4015 · `cuCdiv` → `hipCdiv`

- **实测差异** 复数 API，196 组输入：完整位型相同 121，仅 NaN 编码不同 33，其余不同 42。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [complex_results.csv](complex_results.csv) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#basic-arithmetic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)

### 4016 · `cuCdivf` → `hipCdivf`

- **实测差异** 复数 API，196 组输入：完整位型相同 24，仅 NaN 编码不同 144，其余不同 28。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [complex_results.csv](complex_results.csv) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/complex_math_api.html#basic-arithmetic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuComplex_API_supported_by_HIP.html#cucomplex-api-functions)


## CUDA Device

### 4035 · `__activemask` → `__activemask`

- **实测差异** D06：HIP 返回宽度 8 字节，CUDA 为 4 字节。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4037 · `__all_sync` → `__all_sync`

- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4039 · `__any_sync` → `__any_sync`

- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4043 · `__ballot_sync` → `__ballot_sync`

- **实测差异** D06：HIP 返回宽度 8 字节，CUDA 为 4 字节。
- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4081 · `__cosf` → `__cosf`

- **实测差异** 36 个输入，位型相同 24，仅 NaN 编码不同 4，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__cosff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4131 · `__exp10f` → `__exp10f`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 2，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv48__exp10ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4132 · `__expf` → `__expf`

- **实测差异** 36 个输入，位型相同 29，仅 NaN 编码不同 2，其余不同 5。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__expff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4141 · `__fdividef` → `__fdividef`

- **实测差异** 1296 个输入，位型相同 1012，仅 NaN 编码不同 148，其余不同 136。
- **文档与契约** CUDA 规定极大有限分母区间的特例，原生 HIP 快速除法在这组边界上给出不同结果。
- **移植建议** 选择普通除法或针对该区间的兼容函数，见既有 D16。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv410__fdividefff) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4197 · `__frsqrt_rn` → `__frsqrt_rn`

- **实测差异** 36 个输入，位型相同 17，仅 NaN 编码不同 17，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv411__frsqrt_rnf) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4199 · `__fsqrt_rn` → `__fsqrt_rn`

- **实测差异** 36 个输入，位型相同 17，仅 NaN 编码不同 18，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv410__fsqrt_rnf) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4216 · `__hadd2_sat` → `__hadd2_sat`

- **实测差异** 1156 个输入，位型相同 1020，仅 NaN 编码不同 0，其余不同 136。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hadd2_satK7__half2K7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4218 · `__hadd_sat` → `__hadd_sat`

- **实测差异** 1156 个输入，位型相同 1021，仅 NaN 编码不同 0，其余不同 135。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hadd_satK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4223 · `__half2int_rd` → `__half2int_rd`

- **实测差异** 27 个相同编码的源操作数，其中 7 个转换结果不同。 全部 63488 个有限 half 位型：对独立舍入参考，CUDA 偏差 0，HIP 原生偏差 24576，HIP 经精确扩展为 float 再按模式转换偏差 0。
- **移植建议** 有限 half 转 32 位 int：用 __float2int_rd(__half2float(h))。全部 63488 个有限位型已对照 CUDA 与独立舍入参考。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [rounding-cuda](results/rounding-cuda/manifest.json) · [rounding-hip](results/rounding-hip/manifest.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2int_rdK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4224 · `__half2int_rn` → `__half2int_rn`

- **实测差异** 27 个相同编码的源操作数，其中 4 个转换结果不同。 全部 63488 个有限 half 位型：对独立舍入参考，CUDA 偏差 0，HIP 原生偏差 11264，HIP 经精确扩展为 float 再按模式转换偏差 0。
- **移植建议** 有限 half 转 32 位 int：用 __float2int_rn(__half2float(h))。全部 63488 个有限位型已对照 CUDA 与独立舍入参考。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [rounding-cuda](results/rounding-cuda/manifest.json) · [rounding-hip](results/rounding-hip/manifest.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2int_rnK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4225 · `__half2int_ru` → `__half2int_ru`

- **实测差异** 27 个相同编码的源操作数，其中 8 个转换结果不同。 全部 63488 个有限 half 位型：对独立舍入参考，CUDA 偏差 0，HIP 原生偏差 24576，HIP 经精确扩展为 float 再按模式转换偏差 0。
- **移植建议** 有限 half 转 32 位 int：用 __float2int_ru(__half2float(h))。全部 63488 个有限位型已对照 CUDA 与独立舍入参考。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [rounding-cuda](results/rounding-cuda/manifest.json) · [rounding-hip](results/rounding-hip/manifest.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2int_ruK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4227 · `__half2ll_rd` → `__half2ll_rd`

- **实测差异** 27 个相同编码的源操作数，其中 7 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__half2ll_rdK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4228 · `__half2ll_rn` → `__half2ll_rn`

- **实测差异** 27 个相同编码的源操作数，其中 4 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__half2ll_rnK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4229 · `__half2ll_ru` → `__half2ll_ru`

- **实测差异** 27 个相同编码的源操作数，其中 8 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__half2ll_ruK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4231 · `__half2short_rd` → `__half2short_rd`

- **实测差异** 27 个相同编码的源操作数，其中 7 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__half2short_rdK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4232 · `__half2short_rn` → `__half2short_rn`

- **实测差异** 27 个相同编码的源操作数，其中 4 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__half2short_rnK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4233 · `__half2short_ru` → `__half2short_ru`

- **实测差异** 27 个相同编码的源操作数，其中 8 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__half2short_ruK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4237 · `__half2uint_rn` → `__half2uint_rn`

- **实测差异** 27 个相同编码的源操作数，其中 4 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__half2uint_rnK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4238 · `__half2uint_ru` → `__half2uint_ru`

- **实测差异** 27 个相同编码的源操作数，其中 15 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__half2uint_ruK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4241 · `__half2ull_rn` → `__half2ull_rn`

- **实测差异** 27 个相同编码的源操作数，其中 4 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2ull_rnK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4242 · `__half2ull_ru` → `__half2ull_ru`

- **实测差异** 27 个相同编码的源操作数，其中 15 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__half2ull_ruK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4245 · `__half2ushort_rn` → `__half2ushort_rn`

- **实测差异** 27 个相同编码的源操作数，其中 4 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv416__half2ushort_rnK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4246 · `__half2ushort_ru` → `__half2ushort_ru`

- **实测差异** 27 个相同编码的源操作数，其中 15 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv416__half2ushort_ruK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4275 · `__hfma2_sat` → `__hfma2_sat`

- **实测差异** 1156 个输入，位型相同 940，仅 NaN 编码不同 0，其余不同 216。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hfma2_satK7__half2K7__half2K7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4277 · `__hfma_sat` → `__hfma_sat`

- **实测差异** 1156 个输入，位型相同 948，仅 NaN 编码不同 0，其余不同 208。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hfma_satK6__halfK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4298 · `__hisinf` → `__hisinf`

- **实测差异** 65536 个输入，位型相同 65535，仅 NaN 编码不同 0，其余不同 1。
- **文档与契约** CUDA 的 half 判无穷函数约定 -∞ 返回 -1、+∞ 返回 1。实测 HIP 对二者都返回 1。
- **移植建议** 只判真假用 !=0；若代码依赖符号，用 cuda_half_isinf。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv48__hisinfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4313 · `__hmax` → `__hmax`

- **实测差异** 1156 个输入，位型相同 1155，仅 NaN 编码不同 0，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv46__hmaxK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4316 · `__hmax_nan` → `__hmax_nan`

- **实测差异** 1156 个输入，位型相同 1023，仅 NaN 编码不同 132，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv410__hmax_nanK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4317 · `__hmin` → `__hmin`

- **实测差异** 1156 个输入，位型相同 1155，仅 NaN 编码不同 0，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv46__hminK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4320 · `__hmin_nan` → `__hmin_nan`

- **实测差异** 1156 个输入，位型相同 1023，仅 NaN 编码不同 132，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__COMPARISON.html#_CPPv410__hmin_nanK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4324 · `__hmul2_sat` → `__hmul2_sat`

- **实测差异** 1156 个输入，位型相同 928，仅 NaN 编码不同 0，其余不同 228。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hmul2_satK7__half2K7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4326 · `__hmul_sat` → `__hmul_sat`

- **实测差异** 1156 个输入，位型相同 928，仅 NaN 编码不同 0，其余不同 228。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hmul_satK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4338 · `__hsub2_sat` → `__hsub2_sat`

- **实测差异** 1156 个输入，位型相同 1020，仅 NaN 编码不同 0，其余不同 136。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__ARITHMETIC.html#_CPPv411__hsub2_satK7__half2K7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4340 · `__hsub_sat` → `__hsub_sat`

- **实测差异** 1156 个输入，位型相同 1021，仅 NaN 编码不同 0，其余不同 135。
- **文档与契约** CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。
- **移植建议** 若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__ARITHMETIC.html#_CPPv410__hsub_satK6__halfK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4350 · `__int2half_rd` → `__int2half_rd`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__int2half_rdKi) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4352 · `__int2half_ru` → `__int2half_ru`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__int2half_ruKi) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4353 · `__int2half_rz` → `__int2half_rz`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__int2half_rzKi) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4379 · `__ll2half_rd` → `__ll2half_rd`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__ll2half_rdKx) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4381 · `__ll2half_ru` → `__ll2half_ru`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__ll2half_ruKx) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4382 · `__ll2half_rz` → `__ll2half_rz`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv412__ll2half_rzKx) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4383 · `__log10f` → `__log10f`

- **实测差异** 36 个输入，位型相同 10，仅 NaN 编码不同 18，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv48__log10ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4384 · `__log2f` → `__log2f`

- **实测差异** 36 个输入，位型相同 10，仅 NaN 编码不同 17，其余不同 9。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv47__log2ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4385 · `__logf` → `__logf`

- **实测差异** 36 个输入，位型相同 11，仅 NaN 编码不同 18，其余不同 7。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__logff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4395 · `__match_all_sync` → `__match_all_sync`

- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4396 · `__match_any_sync` → `__match_any_sync`

- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4493 · `__powf` → `__powf`

- **实测差异** 1296 个输入，位型相同 455，仅 NaN 编码不同 374，其余不同 467。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__powfff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4500 · `__saturatef` → `__saturatef`

- **实测差异** 36 个输入，位型相同 33，仅 NaN 编码不同 0，其余不同 3。
- **文档与契约** CUDA 明确 NaN 及非正数产生 +0。所测 HIP 对 quiet NaN 保留 NaN，-0 也保留符号。
- **移植建议** 需要该 CUDA 边界时用 portable_semantics.hpp 中 cuda_saturate。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv411__saturateff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4503 · `__shfl_down_sync` → `__shfl_down_sync`

- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4504 · `__shfl_sync` → `__shfl_sync`

- **实测对照** D06：wave32 实机的默认分组和显式 width=32 相同。
- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [RESULTS.zh-CN.md](../lab/RESULTS.zh-CN.md) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4506 · `__shfl_up_sync` → `__shfl_up_sync`

- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4508 · `__shfl_xor_sync` → `__shfl_xor_sync`

- **文档与契约** 这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。
- **移植建议** 使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4513 · `__short2half_rd` → `__short2half_rd`

- **实测差异** 27 个相同编码的源操作数，其中 1 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__short2half_rdKs) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4515 · `__short2half_ru` → `__short2half_ru`

- **实测差异** 27 个相同编码的源操作数，其中 1 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv415__short2half_ruKs) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4523 · `__sinf` → `__sinf`

- **实测差异** 36 个输入，位型相同 9，仅 NaN 编码不同 4，其余不同 23。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__sinff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4532 · `__tanf` → `__tanf`

- **实测差异** 36 个输入，位型相同 11，仅 NaN 编码不同 4，其余不同 21。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html#_CPPv46__tanff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#floating-point-intrinsics) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4547 · `__uint2half_rd` → `__uint2half_rd`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__uint2half_rdKj) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4549 · `__uint2half_ru` → `__uint2half_ru`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__uint2half_ruKj) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4550 · `__uint2half_rz` → `__uint2half_rz`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv414__uint2half_rzKj) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4564 · `__ull2half_rd` → `__ull2half_rd`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__ull2half_rdKy) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4566 · `__ull2half_ru` → `__ull2half_ru`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__ull2half_ruKy) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4567 · `__ull2half_rz` → `__ull2half_rz`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv413__ull2half_rzKy) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4579 · `__ushort2half_ru` → `__ushort2half_ru`

- **实测差异** 27 个相同编码的源操作数，其中 2 个转换结果不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [conversion_results.csv](conversion_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html#_CPPv416__ushort2half_ruKt) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4666 · `acos` → `acos`

- **实测差异** 36 个输入，位型相同 15，仅 NaN 编码不同 20，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44acosd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4667 · `acosf` → `acosf`

- **实测差异** 36 个输入，位型相同 13，仅 NaN 编码不同 20，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45acosff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4668 · `acosh` → `acosh`

- **实测差异** 36 个输入，位型相同 8，仅 NaN 编码不同 24，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45acoshd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4669 · `acoshf` → `acoshf`

- **实测差异** 36 个输入，位型相同 7，仅 NaN 编码不同 26，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46acoshff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4671 · `asinf` → `asinf`

- **实测差异** 36 个输入，位型相同 14，仅 NaN 编码不同 20，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45asinff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4672 · `asinh` → `asinh`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 0，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45asinhd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4673 · `asinhf` → `asinhf`

- **实测差异** 36 个输入，位型相同 26，仅 NaN 编码不同 2，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46asinhff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4674 · `atan` → `atan`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 0，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44atand) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4675 · `atan2` → `atan2`

- **实测差异** 1296 个输入，位型相同 1142，仅 NaN 编码不同 140，其余不同 14。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45atan2dd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4676 · `atan2f` → `atan2f`

- **实测差异** 1296 个输入，位型相同 1012，仅 NaN 编码不同 140，其余不同 144。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46atan2fff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4677 · `atanf` → `atanf`

- **实测差异** 36 个输入，位型相同 26，仅 NaN 编码不同 2，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45atanff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4678 · `atanh` → `atanh`

- **实测差异** 36 个输入，位型相同 34，仅 NaN 编码不同 0，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45atanhd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4701 · `cbrtf` → `cbrtf`

- **实测差异** 36 个输入，位型相同 32，仅 NaN 编码不同 2，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45cbrtff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4708 · `cos` → `cos`

- **实测差异** 36 个输入，位型相同 33，仅 NaN 编码不同 1，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43cosd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4709 · `cosf` → `cosf`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 4，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44cosff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4710 · `cosh` → `cosh`

- **实测差异** 36 个输入，位型相同 33，仅 NaN 编码不同 1，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44coshd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4711 · `coshf` → `coshf`

- **实测差异** 36 个输入，位型相同 26，仅 NaN 编码不同 2，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45coshff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4712 · `cospi` → `cospi`

- **实测差异** 36 个输入，位型相同 31，仅 NaN 编码不同 3，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45cospid) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4714 · `cyl_bessel_i0` → `cyl_bessel_i0`

- **实测差异** 36 个输入，位型相同 33，仅 NaN 编码不同 1，其余不同 2。
- **文档与契约** HIP 10.1 math guide 在 Unsupported 表列出这四项，HIPIFY 给出同名映射；原包 HIP 编译、GPU 执行成功。在 -1、0、1、2 上另与独立级数对照。
- **移植建议** 需要这些函数时，给每个目标后端加编译和数值资格测试，按应用输入范围制定容差。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv413cyl_bessel_i0d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4715 · `cyl_bessel_i0f` → `cyl_bessel_i0f`

- **实测差异** 36 个输入，位型相同 32，仅 NaN 编码不同 2，其余不同 2。
- **文档与契约** HIP 10.1 math guide 在 Unsupported 表列出这四项，HIPIFY 给出同名映射；原包 HIP 编译、GPU 执行成功。在 -1、0、1、2 上另与独立级数对照。
- **移植建议** 需要这些函数时，给每个目标后端加编译和数值资格测试，按应用输入范围制定容差。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv414cyl_bessel_i0ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4716 · `cyl_bessel_i1` → `cyl_bessel_i1`

- **实测差异** 36 个输入，位型相同 30，仅 NaN 编码不同 0，其余不同 6。
- **文档与契约** HIP 10.1 math guide 在 Unsupported 表列出这四项，HIPIFY 给出同名映射；原包 HIP 编译、GPU 执行成功。在 -1、0、1、2 上另与独立级数对照。
- **移植建议** 需要这些函数时，给每个目标后端加编译和数值资格测试，按应用输入范围制定容差。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv413cyl_bessel_i1d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4717 · `cyl_bessel_i1f` → `cyl_bessel_i1f`

- **实测差异** 36 个输入，位型相同 30，仅 NaN 编码不同 2，其余不同 4。
- **文档与契约** HIP 10.1 math guide 在 Unsupported 表列出这四项，HIPIFY 给出同名映射；原包 HIP 编译、GPU 执行成功。在 -1、0、1、2 上另与独立级数对照。
- **移植建议** 需要这些函数时，给每个目标后端加编译和数值资格测试，按应用输入范围制定容差。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv414cyl_bessel_i1ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4718 · `erf` → `erf`

- **实测差异** 36 个输入，位型相同 30，仅 NaN 编码不同 2，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43erfd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4719 · `erfc` → `erfc`

- **实测差异** 36 个输入，位型相同 30，仅 NaN 编码不同 0，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44erfcd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4720 · `erfcf` → `erfcf`

- **实测差异** 36 个输入，位型相同 29，仅 NaN 编码不同 2，其余不同 5。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45erfcff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4721 · `erfcinv` → `erfcinv`

- **实测差异** 36 个输入，位型相同 6，仅 NaN 编码不同 24，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv47erfcinvd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4722 · `erfcinvf` → `erfcinvf`

- **实测差异** 36 个输入，位型相同 8，仅 NaN 编码不同 24，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv48erfcinvff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4723 · `erfcx` → `erfcx`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 1，其余不同 7。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45erfcxd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4724 · `erfcxf` → `erfcxf`

- **实测差异** 36 个输入，位型相同 26，仅 NaN 编码不同 2，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46erfcxff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4725 · `erff` → `erff`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 2，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44erfff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4726 · `erfinv` → `erfinv`

- **实测差异** 36 个输入，位型相同 19，仅 NaN 编码不同 9，其余不同 8。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46erfinvd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4727 · `erfinvf` → `erfinvf`

- **实测差异** 36 个输入，位型相同 12，仅 NaN 编码不同 20，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47erfinvff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4730 · `exp10f` → `exp10f`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 2，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46exp10ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4732 · `exp2f` → `exp2f`

- **实测差异** 36 个输入，位型相同 29，仅 NaN 编码不同 2，其余不同 5。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45exp2ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4733 · `expf` → `expf`

- **实测差异** 36 个输入，位型相同 25，仅 NaN 编码不同 2，其余不同 9。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44expff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4734 · `expm1` → `expm1`

- **实测差异** 36 个输入，位型相同 35，仅 NaN 编码不同 0，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45expm1d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4735 · `expm1f` → `expm1f`

- **实测差异** 36 个输入，位型相同 31，仅 NaN 编码不同 2，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46expm1ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4758 · `h2cos` → `h2cos`

- **实测差异** 65536 个输入，位型相同 58890，仅 NaN 编码不同 2044，其余不同 4602。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2cosK7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4759 · `h2exp` → `h2exp`

- **实测差异** 65536 个输入，位型相同 63486，仅 NaN 编码不同 2046，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2expK7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4760 · `h2exp10` → `h2exp10`

- **实测差异** 65536 个输入，位型相同 63488，仅 NaN 编码不同 2046，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv47h2exp10K7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4763 · `h2log` → `h2log`

- **实测差异** 65536 个输入，位型相同 2，仅 NaN 编码不同 65528，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2logK7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4764 · `h2log10` → `h2log10`

- **实测差异** 65536 个输入，位型相同 2，仅 NaN 编码不同 65530，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv47h2log10K7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4769 · `h2sin` → `h2sin`

- **实测差异** 65536 个输入，位型相同 59016，仅 NaN 编码不同 2048，其余不同 4472。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF2__FUNCTIONS.html#_CPPv45h2sinK7__half2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4775 · `hcos` → `hcos`

- **实测差异** 65536 个输入，位型相同 58890，仅 NaN 编码不同 2044，其余不同 4602。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hcosK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4776 · `hexp` → `hexp`

- **实测差异** 65536 个输入，位型相同 63490，仅 NaN 编码不同 2044，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hexpK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4777 · `hexp10` → `hexp10`

- **实测差异** 65536 个输入，位型相同 63491，仅 NaN 编码不同 2044，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv46hexp10K6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4780 · `hlog` → `hlog`

- **实测差异** 65536 个输入，位型相同 31745，仅 NaN 编码不同 33788，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hlogK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4781 · `hlog10` → `hlog10`

- **实测差异** 65536 个输入，位型相同 31746，仅 NaN 编码不同 33788，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv46hlog10K6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4786 · `hsin` → `hsin`

- **实测差异** 65536 个输入，位型相同 59018，仅 NaN 编码不同 2046，其余不同 4472。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [half_results.csv](half_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__FUNCTIONS.html#_CPPv44hsinK6__half) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4791 · `hypot` → `hypot`

- **实测差异** 1296 个输入，位型相同 1037，仅 NaN 编码不同 67，其余不同 192。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45hypotdd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4792 · `hypotf` → `hypotf`

- **实测差异** 1296 个输入，位型相同 1160，仅 NaN 编码不同 132，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46hypotfff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4800 · `j0` → `j0`

- **实测差异** 36 个输入，位型相同 6，仅 NaN 编码不同 2，其余不同 28。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42j0d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4801 · `j0f` → `j0f`

- **实测差异** 36 个输入，位型相同 10，仅 NaN 编码不同 2，其余不同 24。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43j0ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4802 · `j1` → `j1`

- **实测差异** 36 个输入，位型相同 21，仅 NaN 编码不同 2，其余不同 13。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42j1d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4803 · `j1f` → `j1f`

- **实测差异** 36 个输入，位型相同 19，仅 NaN 编码不同 2，其余不同 15。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43j1ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4809 · `lgamma` → `lgamma`

- **实测差异** 36 个输入，位型相同 33，仅 NaN 编码不同 1，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46lgammad) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4810 · `lgammaf` → `lgammaf`

- **实测差异** 36 个输入，位型相同 28，仅 NaN 编码不同 2，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47lgammaff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4819 · `log10` → `log10`

- **实测差异** 36 个输入，位型相同 17，仅 NaN 编码不同 16，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45log10d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4820 · `log10f` → `log10f`

- **实测差异** 36 个输入，位型相同 12，仅 NaN 编码不同 18，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46log10ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4821 · `log1p` → `log1p`

- **实测差异** 36 个输入，位型相同 23，仅 NaN 编码不同 9，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45log1pd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4822 · `log1pf` → `log1pf`

- **实测差异** 36 个输入，位型相同 22，仅 NaN 编码不同 11，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46log1pff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4823 · `log2` → `log2`

- **实测差异** 36 个输入，位型相同 18，仅 NaN 编码不同 16，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44log2d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4824 · `log2f` → `log2f`

- **实测差异** 36 个输入，位型相同 15，仅 NaN 编码不同 18，其余不同 3。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45log2ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4827 · `logf` → `logf`

- **实测差异** 36 个输入，位型相同 14，仅 NaN 编码不同 18，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44logff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#exponential-and-logarithmic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4906 · `norm3d` → `norm3d`

- **实测差异** 1296 个输入，位型相同 1036，仅 NaN 编码不同 184，其余不同 76。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46norm3dddd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4907 · `norm3df` → `norm3df`

- **实测差异** 1296 个输入，位型相同 1072，仅 NaN 编码不同 184，其余不同 40。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47norm3dffff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4910 · `normcdf` → `normcdf`

- **实测差异** 36 个输入，位型相同 31，仅 NaN 编码不同 0，其余不同 5。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv47normcdfd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4911 · `normcdff` → `normcdff`

- **实测差异** 36 个输入，位型相同 32，仅 NaN 编码不同 2，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv48normcdfff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4912 · `normcdfinv` → `normcdfinv`

- **实测差异** 36 个输入，位型相同 3，仅 NaN 编码不同 27，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv410normcdfinvd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4913 · `normcdfinvf` → `normcdfinvf`

- **实测差异** 36 个输入，位型相同 4，仅 NaN 编码不同 27，其余不同 5。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv411normcdfinvff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4916 · `powf` → `powf`

- **实测差异** 1296 个输入，位型相同 890，仅 NaN 编码不同 374，其余不同 32。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44powfff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4918 · `rcbrtf` → `rcbrtf`

- **实测差异** 36 个输入，位型相同 32，仅 NaN 编码不同 2，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46rcbrtff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4923 · `rhypot` → `rhypot`

- **实测差异** 1296 个输入，位型相同 1080，仅 NaN 编码不同 132，其余不同 84。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46rhypotdd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4924 · `rhypotf` → `rhypotf`

- **实测差异** 1296 个输入，位型相同 988，仅 NaN 编码不同 132，其余不同 176。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47rhypotfff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4928 · `rnorm3d` → `rnorm3d`

- **实测差异** 1296 个输入，位型相同 1072，仅 NaN 编码不同 184，其余不同 40。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv47rnorm3dddd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4929 · `rnorm3df` → `rnorm3df`

- **实测差异** 1296 个输入，位型相同 940，仅 NaN 编码不同 184，其余不同 172。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv48rnorm3dffff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#hypotenuse-and-norm) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4935 · `rsqrt` → `rsqrt`

- **实测差异** 36 个输入，位型相同 34，仅 NaN 编码不同 0，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45rsqrtd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4936 · `rsqrtf` → `rsqrtf`

- **实测差异** 36 个输入，位型相同 12，仅 NaN 编码不同 18，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv46rsqrtff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#power-and-root) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4943 · `sin` → `sin`

- **实测差异** 36 个输入，位型相同 30，仅 NaN 编码不同 2，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43sind) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4948 · `sinf` → `sinf`

- **实测差异** 36 个输入，位型相同 26，仅 NaN 编码不同 4，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44sinff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4949 · `sinh` → `sinh`

- **实测差异** 36 个输入，位型相同 34，仅 NaN 编码不同 0，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44sinhd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4950 · `sinhf` → `sinhf`

- **实测差异** 36 个输入，位型相同 30，仅 NaN 编码不同 2，其余不同 4。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45sinhff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4951 · `sinpi` → `sinpi`

- **实测差异** 36 个输入，位型相同 32，仅 NaN 编码不同 2，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv45sinpid) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4955 · `tan` → `tan`

- **实测差异** 36 个输入，位型相同 22，仅 NaN 编码不同 2，其余不同 12。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv43tand) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4956 · `tanf` → `tanf`

- **实测差异** 36 个输入，位型相同 26，仅 NaN 编码不同 4，其余不同 6。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv44tanff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4957 · `tanh` → `tanh`

- **实测差异** 36 个输入，位型相同 34，仅 NaN 编码不同 0，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv44tanhd) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4958 · `tanhf` → `tanhf`

- **实测差异** 36 个输入，位型相同 32，仅 NaN 编码不同 2，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv45tanhff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#trigonometric-and-hyperbolic) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4959 · `tgamma` → `tgamma`

- **实测差异** 36 个输入，位型相同 25，仅 NaN 编码不同 10，其余不同 1。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv46tgammad) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4960 · `tgammaf` → `tgammaf`

- **实测差异** 36 个输入，位型相同 24，仅 NaN 编码不同 10，其余不同 2。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv47tgammaff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#error-and-gamma) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4970 · `y0` → `y0`

- **实测差异** 36 个输入，位型相同 7，仅 NaN 编码不同 18，其余不同 11。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42y0d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4971 · `y0f` → `y0f`

- **实测差异** 36 个输入，位型相同 7，仅 NaN 编码不同 18，其余不同 11。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43y0ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4972 · `y1` → `y1`

- **实测差异** 36 个输入，位型相同 8，仅 NaN 编码不同 18，其余不同 10。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__DOUBLE.html#_CPPv42y1d) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)

### 4973 · `y1f` → `y1f`

- **实测差异** 36 个输入，位型相同 11，仅 NaN 编码不同 18，其余不同 7。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [math_results.csv](math_results.csv) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html#_CPPv43y1ff) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#no-c-std-implementation) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html#device-functions)


## NVRTC 与 HIPRTC

### 5119 · `nvrtcGetCUBIN` → `hiprtcGetBitcode`

- **实测差异** 同一 kernel 源码；CUDA ELF，HIP LLVM-BC。编译目标和选项见原始记录。
- **文档与契约** HIPIFY 将这两个 CUDA binary 接口映射到 hipRTC 的 bitcode 接口；HIP 的 -fgpu-rdc 产生 LLVM bitcode，CUDA sm 目标的 CUBIN 是设备二进制。
- **移植建议** 需要可装载的 AMD 模块就走普通 GetCode；要继续链接 LLVM IR 才用 GetBitcode。
- **证据与来源** [runtime-cuda.json](results/runtime-cuda.json) · [runtime-hip.json](results/runtime-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv413nvrtcGetCUBIN12nvrtcProgramPc) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_rtc.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)

### 5120 · `nvrtcGetCUBINSize` → `hiprtcGetBitcodeSize`

- **文档与契约** HIPIFY 将这两个 CUDA binary 接口映射到 hipRTC 的 bitcode 接口；HIP 的 -fgpu-rdc 产生 LLVM bitcode，CUDA sm 目标的 CUBIN 是设备二进制。
- **移植建议** 需要可装载的 AMD 模块就走普通 GetCode；要继续链接 LLVM IR 才用 GetBitcode。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv417nvrtcGetCUBINSize12nvrtcProgramP6size_t) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/runtime_compilation.html#_CPPv420hiprtcGetBitcodeSize13hiprtcProgramP6size_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)

### 5133 · `nvrtcGetPTX` → `hiprtcGetCode`

- **实测差异** 同一 kernel 源码；CUDA PTX，HIP ELF。编译目标和选项见原始记录。
- **文档与契约** NVRTC 的 PTX 路径产生文本；普通 hipRTC GetCode 路径产生可装载的 AMD code object。大小查询分别描述各自的缓冲区。
- **移植建议** 缓存键包含后端、架构、编译选项与格式。HIP 用 hiprtcGetCodeSize/hiprtcGetCode，按二进制长度保存。
- **证据与来源** [runtime-cuda.json](results/runtime-cuda.json) · [runtime-hip.json](results/runtime-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv411nvrtcGetPTX12nvrtcProgramPc) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/runtime_compilation.html#_CPPv413hiprtcGetCode13hiprtcProgramPc) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)

### 5134 · `nvrtcGetPTXSize` → `hiprtcGetCodeSize`

- **文档与契约** NVRTC 的 PTX 路径产生文本；普通 hipRTC GetCode 路径产生可装载的 AMD code object。大小查询分别描述各自的缓冲区。
- **移植建议** 缓存键包含后端、架构、编译选项与格式。HIP 用 hiprtcGetCodeSize/hiprtcGetCode，按二进制长度保存。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html#_CPPv415nvrtcGetPTXSize12nvrtcProgramP6size_t) · [HIP 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/runtime_compilation.html#_CPPv417hiprtcGetCodeSize13hiprtcProgramP6size_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_RTC_API_supported_by_HIP.html#rtc-api-functions)


## cuFile

### 5321 · `cuFileDriverClose` → `hipFileDriverClose`

- **文档与契约** hipFile 的兼容指南提示 open/close 的副作用和计数可能不同；CUDA Close 两个名称在 HIPIFY 中指向同一入口。
- **移植建议** 显式管理库的所有者和成对关闭，避免跨两个后端推断相同引用计数。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/hipFile-cuFile-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5322 · `cuFileDriverClose_v2` → `hipFileDriverClose`

- **文档与契约** hipFile 的兼容指南提示 open/close 的副作用和计数可能不同；CUDA Close 两个名称在 HIPIFY 中指向同一入口。
- **移植建议** 显式管理库的所有者和成对关闭，避免跨两个后端推断相同引用计数。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/hipFile-cuFile-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5325 · `cuFileDriverOpen` → `hipFileDriverOpen`

- **文档与契约** hipFile 的兼容指南提示 open/close 的副作用和计数可能不同；CUDA Close 两个名称在 HIPIFY 中指向同一入口。
- **移植建议** 显式管理库的所有者和成对关闭，避免跨两个后端推断相同引用计数。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/hipFile-cuFile-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5346 · `cuFileRead` → `hipFileRead`

- **文档与契约** 所核对的 NVIDIA GDS 独立产品参考列出 host 或 device memory；HIP 10.1 的同步 I/O 函数页将缓冲区描述为 GPU buffer。尚未用 host 缓冲区作 I/O 对照。
- **移植建议** 双后端的 GPU 直通路径使用各自支持的 GPU buffer。普通主机文件 I/O 使用主机接口。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html#cufileread) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/api-synchronous-io.html#_CPPv411hipFileRead15hipFileHandle_tPv6size_t6hoff_t6hoff_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)

### 5360 · `cuFileWrite` → `hipFileWrite`

- **文档与契约** 所核对的 NVIDIA GDS 独立产品参考列出 host 或 device memory；HIP 10.1 的同步 I/O 函数页将缓冲区描述为 GPU buffer。尚未用 host 缓冲区作 I/O 对照。
- **移植建议** 双后端的 GPU 直通路径使用各自支持的 GPU buffer。普通主机文件 I/O 使用主机接口。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html#cufilewrite) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/api-synchronous-io.html#_CPPv412hipFileWrite15hipFileHandle_tPKv6size_t6hoff_t6hoff_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/cuFile_API_supported_by_HIP.html#cufile-functions)


## cuBLAS

### 6625 · `cublasIdamax_v2` → `hipblasIdamax`

- **实测差异** 6 组输入；数值/索引不同 ['nan_first']，仅 NaN 编码不同 []。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6629 · `cublasIdamin_v2` → `hipblasIdamin`

- **实测差异** 6 组输入；数值/索引不同 ['nan_first']，仅 NaN 编码不同 []。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6633 · `cublasIsamax_v2` → `hipblasIsamax`

- **实测差异** 6 组输入；数值/索引不同 ['nan_first']，仅 NaN 编码不同 []。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6637 · `cublasIsamin_v2` → `hipblasIsamin`

- **实测差异** 6 组输入；数值/索引不同 ['nan_first']，仅 NaN 编码不同 []。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)

### 6675 · `cublasSnrm2_v2` → `hipblasSnrm2`

- **实测差异** 6 组输入；数值/索引不同 ['ties']，仅 NaN 编码不同 ['nan_first', 'nan_last']。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [blas-cuda.json](results/blas-cuda.json) · [blas-hip.json](results/blas-hip.json) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUBLAS_API_supported_by_HIP.html#cublas-level-1-function-reference)


## cuSOLVER

### 8402 · `cusolverDnCCgels` → `hipsolverDnCCgels`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8404 · `cusolverDnCCgesv` → `hipsolverDnCCgesv`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8423 · `cusolverDnCgesvd_bufferSize` → `hipsolverDnCgesvd_bufferSize`

- **文档与契约** rocSOLVER 的空间需求依赖 jobu/jobv，兼容入口没有这两个参数，HIP 需取多组请求的最大值。
- **移植建议** 在 HIP 上重新查询。若分配紧张，可改用带实际 jobu/jobv 的 hipSOLVER 常规入口。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8424 · `cusolverDnCgesvdaStridedBatched` → `hipsolverDnCgesvdaStridedBatched`

- **文档与契约** 兼容指南说明 rocSOLVER 不使用这组 batched SVD 的 hRnrmF 输出。
- **移植建议** 使用输出矩阵自行计算所需的残差范数。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8430 · `cusolverDnCgetrf` → `hipsolverDnCgetrf`

- **文档与契约** 这组兼容入口没有 lwork，rocSOLVER 路径要在调用内再次查询空间大小。
- **移植建议** 调优时比较可显式传工作区大小的 hipSOLVER 常规 API，保留每设备查询结果。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8432 · `cusolverDnCgetrs` → `hipsolverDnCgetrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8453 · `cusolverDnCpotrfBatched` → `hipsolverDnCpotrfBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8457 · `cusolverDnCpotrs` → `hipsolverDnCpotrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8458 · `cusolverDnCpotrsBatched` → `hipsolverDnCpotrsBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8481 · `cusolverDnDDgels` → `hipsolverDnDDgels`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8483 · `cusolverDnDDgesv` → `hipsolverDnDDgesv`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8506 · `cusolverDnDgesvd_bufferSize` → `hipsolverDnDgesvd_bufferSize`

- **文档与契约** rocSOLVER 的空间需求依赖 jobu/jobv，兼容入口没有这两个参数，HIP 需取多组请求的最大值。
- **移植建议** 在 HIP 上重新查询。若分配紧张，可改用带实际 jobu/jobv 的 hipSOLVER 常规入口。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8507 · `cusolverDnDgesvdaStridedBatched` → `hipsolverDnDgesvdaStridedBatched`

- **文档与契约** 兼容指南说明 rocSOLVER 不使用这组 batched SVD 的 hRnrmF 输出。
- **移植建议** 使用输出矩阵自行计算所需的残差范数。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8513 · `cusolverDnDgetrf` → `hipsolverDnDgetrf`

- **文档与契约** 这组兼容入口没有 lwork，rocSOLVER 路径要在调用内再次查询空间大小。
- **移植建议** 调优时比较可显式传工作区大小的 hipSOLVER 常规 API，保留每设备查询结果。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8515 · `cusolverDnDgetrs` → `hipsolverDnDgetrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8530 · `cusolverDnDpotrfBatched` → `hipsolverDnDpotrfBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8534 · `cusolverDnDpotrs` → `hipsolverDnDpotrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8535 · `cusolverDnDpotrsBatched` → `hipsolverDnDpotrsBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8612 · `cusolverDnSSgels` → `hipsolverDnSSgels`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8614 · `cusolverDnSSgesv` → `hipsolverDnSSgesv`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8634 · `cusolverDnSgesvd_bufferSize` → `hipsolverDnSgesvd_bufferSize`

- **文档与契约** rocSOLVER 的空间需求依赖 jobu/jobv，兼容入口没有这两个参数，HIP 需取多组请求的最大值。
- **移植建议** 在 HIP 上重新查询。若分配紧张，可改用带实际 jobu/jobv 的 hipSOLVER 常规入口。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8635 · `cusolverDnSgesvdaStridedBatched` → `hipsolverDnSgesvdaStridedBatched`

- **文档与契约** 兼容指南说明 rocSOLVER 不使用这组 batched SVD 的 hRnrmF 输出。
- **移植建议** 使用输出矩阵自行计算所需的残差范数。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8641 · `cusolverDnSgetrf` → `hipsolverDnSgetrf`

- **文档与契约** 这组兼容入口没有 lwork，rocSOLVER 路径要在调用内再次查询空间大小。
- **移植建议** 调优时比较可显式传工作区大小的 hipSOLVER 常规 API，保留每设备查询结果。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8643 · `cusolverDnSgetrs` → `hipsolverDnSgetrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8658 · `cusolverDnSpotrfBatched` → `hipsolverDnSpotrfBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8662 · `cusolverDnSpotrs` → `hipsolverDnSpotrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8663 · `cusolverDnSpotrsBatched` → `hipsolverDnSpotrsBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8750 · `cusolverDnZZgels` → `hipsolverDnZZgels`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8752 · `cusolverDnZZgesv` → `hipsolverDnZZgesv`

- **文档与契约** 对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。
- **移植建议** 不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8759 · `cusolverDnZgesvd_bufferSize` → `hipsolverDnZgesvd_bufferSize`

- **文档与契约** rocSOLVER 的空间需求依赖 jobu/jobv，兼容入口没有这两个参数，HIP 需取多组请求的最大值。
- **移植建议** 在 HIP 上重新查询。若分配紧张，可改用带实际 jobu/jobv 的 hipSOLVER 常规入口。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8760 · `cusolverDnZgesvdaStridedBatched` → `hipsolverDnZgesvdaStridedBatched`

- **文档与契约** 兼容指南说明 rocSOLVER 不使用这组 batched SVD 的 hRnrmF 输出。
- **移植建议** 使用输出矩阵自行计算所需的残差范数。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#arguments-not-referenced-by-rocsolver) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8766 · `cusolverDnZgetrf` → `hipsolverDnZgetrf`

- **文档与契约** 这组兼容入口没有 lwork，rocSOLVER 路径要在调用内再次查询空间大小。
- **移植建议** 调优时比较可显式传工作区大小的 hipSOLVER 常规 API，保留每设备查询结果。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8768 · `cusolverDnZgetrs` → `hipsolverDnZgetrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8789 · `cusolverDnZpotrfBatched` → `hipsolverDnZpotrfBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8793 · `cusolverDnZpotrs` → `hipsolverDnZpotrs`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8794 · `cusolverDnZpotrsBatched` → `hipsolverDnZpotrsBatched`

- **文档与契约** 这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。
- **移植建议** 评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#performance-implications-of-the-hipsolverdn-api) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8830 · `cusolverRfBatchAnalyze` → `hipsolverRfBatchAnalyze`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8831 · `cusolverRfBatchRefactor` → `hipsolverRfBatchRefactor`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8832 · `cusolverRfBatchResetValues` → `hipsolverRfBatchResetValues`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8833 · `cusolverRfBatchSetupHost` → `hipsolverRfBatchSetupHost`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8834 · `cusolverRfBatchSolve` → `hipsolverRfBatchSolve`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8835 · `cusolverRfBatchZeroPivot` → `hipsolverRfBatchZeroPivot`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8847 · `cusolverRfSetAlgs` → `hipsolverRfSetAlgs`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8848 · `cusolverRfSetMatrixFormat` → `hipsolverRfSetMatrixFormat`

- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8849 · `cusolverRfSetNumericProperties` → `hipsolverRfSetNumericProperties`

- **实测差异** 新建有效 Rf handle，CUDA 调用成功；rocSOLVER 后端返回 HIPSOLVER_STATUS_NOT_SUPPORTED (7)。
- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8850 · `cusolverRfSetResetValuesFastMode` → `hipsolverRfSetResetValuesFastMode`

- **实测差异** 新建有效 Rf handle，CUDA 调用成功；rocSOLVER 后端返回 HIPSOLVER_STATUS_NOT_SUPPORTED (7)。
- **文档与契约** hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。
- **移植建议** 按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8909 · `cusolverSpDcsrlsvchol` → `hipsolverSpDcsrlsvchol`

- **文档与契约** AMD 兼容指南说明该组 Cholesky API 在 reorder=1 时使用 AMD 排序代替 CUDA 所要求的 RCM。
- **移植建议** 依赖指定排列时，在应用中显式生成并应用所需的排列，数值回归检查残差。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8910 · `cusolverSpDcsrlsvcholHost` → `hipsolverSpDcsrlsvcholHost`

- **文档与契约** AMD 兼容指南说明该组 Cholesky API 在 reorder=1 时使用 AMD 排序代替 CUDA 所要求的 RCM。
- **移植建议** 依赖指定排列时，在应用中显式生成并应用所需的排列，数值回归检查残差。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8952 · `cusolverSpScsrlsvchol` → `hipsolverSpScsrlsvchol`

- **文档与契约** AMD 兼容指南说明该组 Cholesky API 在 reorder=1 时使用 AMD 排序代替 CUDA 所要求的 RCM。
- **移植建议** 依赖指定排列时，在应用中显式生成并应用所需的排列，数值回归检查残差。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8953 · `cusolverSpScsrlsvcholHost` → `hipsolverSpScsrlsvcholHost`

- **文档与契约** AMD 兼容指南说明该组 Cholesky API 在 reorder=1 时使用 AMD 排序代替 CUDA 所要求的 RCM。
- **移植建议** 依赖指定排列时，在应用中显式生成并应用所需的排列，数值回归检查残差。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)

### 8955 · `cusolverSpScsrlsvqr` → `hipsolverSpScsrlsvqr`

- **文档与契约** AMD 说明这个单精度稀疏 QR 路径会转为稠密矩阵，且不支持重新排序。
- **移植建议** 估算稠密化的 O(n²) 空间；大规模稀疏问题选用有相应稀疏实现的路径。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#unsupported-methods) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUSOLVER_API_supported_by_HIP.html#cusolver-function-reference)


## cuRAND

### 9049 · `CURAND_RNG_PSEUDO_MRG32K3A` → `HIPRAND_RNG_PSEUDO_MRG32K3A`

- **实测差异** 生成器端到端：两端各自重复一致；1024 个原始字中 1024 个不同。
- **文档与契约** rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。
- **移植建议** 精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP 文档](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9050 · `CURAND_RNG_PSEUDO_MT19937` → `HIPRAND_RNG_PSEUDO_MT19937`

- **实测差异** 生成器端到端：两端各自重复一致；1024 个原始字中 1016 个不同。
- **文档与契约** rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。
- **移植建议** 精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP 文档](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9051 · `CURAND_RNG_PSEUDO_MTGP32` → `HIPRAND_RNG_PSEUDO_MTGP32`

- **实测差异** 生成器端到端：两端各自重复一致；1024 个原始字中 1024 个不同。
- **文档与契约** rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。
- **移植建议** 精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP 文档](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9052 · `CURAND_RNG_PSEUDO_PHILOX4_32_10` → `HIPRAND_RNG_PSEUDO_PHILOX4_32_10`

- **实测差异** 生成器端到端：两端各自重复一致；1024 个原始字中 1020 个不同。
- **文档与契约** rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。
- **移植建议** 精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP 文档](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9053 · `CURAND_RNG_PSEUDO_XORWOW` → `HIPRAND_RNG_PSEUDO_XORWOW`

- **实测差异** 生成器端到端：两端各自重复一致；1024 个原始字中 1024 个不同。
- **文档与契约** rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。
- **移植建议** 精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP 文档](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9055 · `CURAND_RNG_QUASI_SCRAMBLED_SOBOL32` → `HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL32`

- **实测差异** 生成器端到端：两端各自重复一致；1024 个原始字中 1024 个不同。
- **文档与契约** rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。
- **移植建议** 精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP 文档](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9056 · `CURAND_RNG_QUASI_SCRAMBLED_SOBOL64` → `HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64`

- **实测差异** 生成器端到端：两端各自重复一致；1024 个原始字中 1024 个不同。
- **文档与契约** rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。
- **移植建议** 精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。
- **证据与来源** [library-cuda.json](results/library-cuda.json) · [library-hip.json](results/library-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html) · [HIP 文档](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#curand-data-types)

### 9126 · `curandGenerate` → `hiprandGenerate`

- **实测差异** XORWOW/IMPLICIT: 1024/1024 不同；XORWOW/LEGACY: 1024/1024 不同；PHILOX4_32_10/IMPLICIT: 1020/1024 不同；PHILOX4_32_10/LEGACY: 1020/1024 不同
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [runtime-cuda.json](results/runtime-cuda.json) · [runtime-hip.json](results/runtime-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/group__HOST.html#group__HOST_1gf18b3cbdf0b7d9e2335bada92610adac) · [HIP 文档](https://rocm.docs.amd.com/projects/hipRAND/en/docs-10.1.0/api-reference/cpp-api.html#_CPPv415hiprandGenerate18hiprandGenerator_tPj6size_t) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#host-api-functions)

### 9143 · `curandMakeMTGP32KernelState` → `hiprandMakeMTGP32KernelState`

- **文档与契约** hipRAND 明确区分后端：cuRAND 路径需要用同一组 params 初始化 k，rocRAND 路径忽略 k。
- **移植建议** 双后端程序在调用前按 cuRAND 要求初始化参数。仅在锁定 rocRAND 后端的路径上省略。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/curand/group__DEVICE.html#group__DEVICE_1g2d977a17c05439b938bc570ee1335313) · [HIP 文档](https://rocm.docs.amd.com/projects/hipRAND/en/docs-10.1.0/api-reference/cpp-api.html#_CPPv428hiprandMakeMTGP32KernelStateP20hiprandStateMtgp32_tA_20mtgp32_params_fast_tP22mtgp32_kernel_params_tiy) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CURAND_API_supported_by_HIP.html#host-api-functions)


## cuFFT

### 9247 · `CUFFT_XT_FORMAT_1D_INPUT_SHUFFLED` → `HIPFFT_XT_FORMAT_1D_INPUT_SHUFFLED`

- **文档与契约** cuFFT 文档为多 GPU 的特定一维 FFT 描述这种预重排子格式；hipFFT 文档明确 rocFFT 后端未实现该子格式。
- **移植建议** 去掉对这项预重排的依赖，按目标后端支持的 descriptor/布局重建数据分布并验证输出。
- **证据与来源** [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv4N17hipfftXtSubFormat34HIPFFT_XT_FORMAT_1D_INPUT_SHUFFLEDE) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-data-types)

### 9352 · `cufftExecC2C` → `hipfftExecC2C`

- **实测差异** 6 组 1D 变换，两端均通过独立 DFT 数值对照，6 组输出缓冲区位型不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#cufftexecc2c-and-cufftexecz2z) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecC2C12hipfftHandleP13hipfftComplexP13hipfftComplexi) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9353 · `cufftExecC2R` → `hipfftExecC2R`

- **实测差异** 3 组 1D 变换，两端均通过独立 DFT 数值对照，3 组输出缓冲区位型不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#cufftexecc2r-and-cufftexecz2d) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecC2R12hipfftHandleP13hipfftComplexP10hipfftReal) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9354 · `cufftExecD2Z` → `hipfftExecD2Z`

- **实测差异** 3 组 1D 变换，两端均通过独立 DFT 数值对照，3 组输出缓冲区位型不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#c.cufftExecD2Z) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecD2Z12hipfftHandleP16hipfftDoubleRealP19hipfftDoubleComplex) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9355 · `cufftExecR2C` → `hipfftExecR2C`

- **实测差异** 3 组 1D 变换，两端均通过独立 DFT 数值对照，3 组输出缓冲区位型不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#cufftexecr2c-and-cufftexecd2z) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecR2C12hipfftHandleP10hipfftRealP13hipfftComplex) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9356 · `cufftExecZ2D` → `hipfftExecZ2D`

- **实测差异** 3 组 1D 变换，两端均通过独立 DFT 数值对照，3 组输出缓冲区位型不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#c.cufftExecZ2D) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecZ2D12hipfftHandleP19hipfftDoubleComplexP16hipfftDoubleReal) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)

### 9357 · `cufftExecZ2Z` → `hipfftExecZ2Z`

- **实测差异** 6 组 1D 变换，两端均通过独立 DFT 数值对照，6 组输出缓冲区位型不同。
- **移植建议** 保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。
- **证据与来源** [transform-cuda.json](results/transform-cuda.json) · [transform-hip.json](results/transform-hip.json) · [CUDA 文档](https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html#c.cufftExecZ2Z) · [HIP 文档](https://rocm.docs.amd.com/projects/hipFFT/en/docs-10.1.0/reference/hipfft-api-usage.html#_CPPv413hipfftExecZ2Z12hipfftHandleP19hipfftDoubleComplexP19hipfftDoubleComplexi) · [HIPIFY 映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUFFT_API_supported_by_HIP.html#cufft-api-functions)
