# 官方对应关系：先找对接口，再比较保证

[English](api_mapping.md) · **简体中文**

版本和核对日期见[入口](README.zh-CN.md)。以下关注同步、内存交接和设备端移植；不是全 API 的语义等价认证。

本文为 16 个实验主题从官方资料中选取 47 条对应记录，其中 13 条在第二轮加入。作为规模参照，按 CUDA 和 HIP 名称栏均有值的行统计，HIPIFY 10.1 Runtime 表仅 Memory Management 一节就有 60 条，Graph Management 一节有 87 条。[官方 Runtime 表][M1]。

新增的 Memset、StreamDestroy、MallocAsync、DeviceGet/SetLimit、PointerGetAttributes、FuncGet/SetAttribute、priority 以及 `__fdividef` 的实际结果见[独立场景报告](lab/ADDITIONAL_RESULTS.zh-CN.md)。

## 官方完整入口

| 查什么 | 官方来源 | 能说明什么 |
|---|---|---|
| HIP/CUDA 语法对应概览 | [AMD API Function Comparison][M0] | 语法示例，进一步指向 HIPIFY |
| `cuda*` Runtime 函数 | [HIPIFY Runtime 表][M1] | 对应名称、引入版本及支持标记 |
| `cu*` Driver 函数 | [HIPIFY Driver 表][M2] | Driver 名称到 HIP 的对应 |
| 设备内建函数 | [HIPIFY Device 表][M3] | intrinsic 对应，不意味着类型和硬件宽度相同 |

表里的 API 引入版本是 API/HIP 组件版本信息，不能据此推断每个 ROCm 发行包、操作系统、后端和设备都已实现全部用法。

## 本次重点对应

下面的函数行按官方映射表整理；具体每个名称、`_v2` 别名和链接保存在 [CSV](api_pairs.csv)。

| CUDA | HIP | 接口层 / 需要进一步检查 |
|---|---|---|
| `cuStreamWriteValue32/64` 及 `_v2` | `hipStreamWriteValue32/64` | Driver 映射；默认 fence、flags、合法通知地址；D01 |
| `cuStreamWaitValue32/64` 及 `_v2` | `hipStreamWaitValue32/64` | Driver 映射；mask、signal memory、比较规则；D02/D03 |
| `cuStreamBatchMemOp` 及 `_v2` | `hipStreamBatchMemOp` | Driver 映射；逐项操作、flags、能力 |
| `cuGraphAddBatchMemOpNode` | `hipGraphAddBatchMemOpNode` | 显式 Graph 节点；支持节点不自动证明所有调用可 capture |
| `cuGraphBatchMemOpNodeGetParams` | `hipGraphBatchMemOpNodeGetParams` | 参数读取及返回指针所有权 |
| `cuGraphBatchMemOpNodeSetParams` | `hipGraphBatchMemOpNodeSetParams` | 修改原 graph 参数 |
| `cuGraphExecBatchMemOpNodeSetParams` | `hipGraphExecBatchMemOpNodeSetParams` | 修改实例参数；另查更新限制 |
| `cudaMalloc` / `cudaFree` | `hipMalloc` / `hipFree` | Runtime 映射；这里不主张两者存在释放语义差异 |
| `cudaMallocHost` | `hipHostMalloc` | pinned host 分配；还要检查 coherence 和 flags |
| `cudaHostAlloc` | `hipHostAlloc` | 这是所选 HIPIFY 表的逐字对应，不擅自写成另一函数 |
| `cudaHostGetDevicePointer` | `hipHostGetDevicePointer` | 获取 GPU 使用的地址；不能普遍假定 host/device 指针相同 |
| `cudaMemcpyAsync` | `hipMemcpyAsync` | Async 不等于对 CPU 一律不阻塞；D05 |
| `cudaDeviceSynchronize` / `cudaStreamSynchronize` | `hipDeviceSynchronize` / `hipStreamSynchronize` | 明确的 host 等待；不要和仅 GPU 排队混为一谈 |
| `cudaStreamWaitEvent` | `hipStreamWaitEvent` | stream 依赖；不要替换成 host 等待理解 |
| `cudaEventCreateWithFlags` | `hipEventCreateWithFlags` | HIP 额外 scope flags；D04 |
| `cudaEventRecord` / `cudaEventRecordWithFlags` | `hipEventRecord` / `hipEventRecordWithFlags` | 记录与 capture 的条件另查事件文档 |
| `cudaEventSynchronize` | `hipEventSynchronize` | 等待事件；HIP 文档还需核对创建 flags |
| `cudaDeviceSetCacheConfig` / `cudaFuncSetCacheConfig` | `hipDeviceSetCacheConfig` / `hipFuncSetCacheConfig` | 名称存在与硬件能否配置是两件事；D08 只核对 device 版本 |
| `__ballot_sync` / `__activemask` | 同名 | Device 内建函数；结果位宽；D06 |
| `__shfl_sync` | 同名 | Device 内建函数；参与 mask 和 subgroup 宽度；D06 |
| `__threadfence_system` | 同名 | Device 内建函数；调用线程的内存访问顺序，不自动升级为 stream fence |
| `__launch_bounds__` | 同名 | **语言限定符，不是 Runtime API**；第二参数单位；D07 |

函数对应来源：[M1][M1]、[M2][M2]、[M3][M3]。最后一项来源是 AMD [porting guide][H8]。

## 两个容易误写的点

这次 memop 应比较 `cuStreamWriteValue64` 与 `hipStreamWriteValue64`。前者属于 **CUDA Driver API**；不能为了前缀好看写出一个假定的 CUDA Runtime 对应接口。

`cuStreamWriteValue64` 和 `cuStreamWriteValue64_v2` 都映射到同一 HIP 名称。这样的多对一映射意味着仅替换函数名会丢失 CUDA 入口版本的信息；还要查 flags 是否允许、能力属性是否适用。对应表本身没有为这些细节做等价证明。

## 本轮保留的共同点

CUDA 与 HIP 都提供等待 stream/device 的接口，也都要求 CPU/GPU 共享数据有正确同步。不能从 D01 推导出“ROCm 没有同步机制”。两边的 `__threadfence_system()` 也都不是所有线程自动 rendezvous 的屏障。参见 [HIP fence 说明][H7]、[CUDA memory fence 说明][C4]。

Graph 的节点名称对应与 native capture 能力是两个问题。本轮没有重新验证早期 7.14 的 capture 缺口，也没有把历史 capture 修复和发布可见性问题合并成一个结论。

[M0]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/api_syntax.html
[M1]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html
[M2]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html
[M3]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html
[H7]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#memory-fence-instructions
[H8]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html#porting-from-cuda-launch-bounds
[C4]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#memory-fence-functions
