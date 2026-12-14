# 官方来源与核对范围

[English](sources.md) · **简体中文**

检索日期：2026-11-26。以下只把 AMD/NVIDIA 官方资料作为 API 语义依据；历史应用和 PR 记录另见[memop 专题](memop_publication.zh-CN.md)。

主版本固定为 HIP `docs-10.1.0`（页面显示 HIP 7.16.0）、HIPIFY `docs-10.1.0` 与 CUDA archive `13.0.0`。ROCm 10.2 的 HIP 7.17 只复核了 memop 页面，不代表对它做了全套 API 或 runtime 资格验证。这里没有使用浮动 `latest` / `develop` 链接作为固定合同。

## 映射入口

| ID | 官方来源 | 本轮用途 |
|---|---|---|
| M0 | [CUDA to HIP API Function Comparison](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/api_syntax.html) | 语法概览及 HIPIFY 完整表入口 |
| M1 | [HIPIFY Runtime API table](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html) | CSV 中 Runtime 行的逐项对应 |
| M2 | [HIPIFY Driver API table](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html) | memop、旧入口/v2 及 Graph 对应 |
| M3 | [HIPIFY Device API table](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html) | ballot、shuffle、fence 名称对应 |

## HIP

| ID | 官方来源 | 定位内容 |
|---|---|---|
| H1 | [HIP 7.16 Stream memory operations](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html) | 搜索 `hipStreamWriteValue64`、`mask`、`hipMallocSignalMemory`、`hipStreamWaitValueGte` |
| H2 | [HIP 7.17 Stream memory operations](https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/stream_memory_operations.html) | 核对 D01 所述文案是否相同 |
| H3 | [Coherence control](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html) | 分配 flags/环境变量脚注；同步可见性表；event scope |
| H4 | [Global enum and defines](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html) | `hipEventReleaseToSystem`、`hipEventDisableSystemFence` 及 CUDA 平台说明 |
| H5 | [Event management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html) | event 创建 flags、关闭 system fence 的风险、external capture |
| H6 | [Memory management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html) | `hipMemcpyAsync` 的未 pinned 情况、`hipHostMalloc` / `hipHostAlloc` |
| H7 | [HIP C++ language extensions](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html) | ballot 返回宽度、shuffle 参数、fence 作用范围 |
| H8 | [Porting CUDA code to HIP](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html) | warpSize 与 launch-bounds 第二参数换算 |
| H9 | [Device management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html) | `hipDeviceSetCacheConfig` 的 AMD 不支持及返回值 |

## CUDA 13.0

| ID | 官方来源 | 定位内容 |
|---|---|---|
| C1 | [Driver Stream Memory Operations](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html) | WRITE 指向 flags；WAIT 循环比较；地址/managed 限制；调度依赖提醒 |
| C2 | [Driver types / WRITE flags](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141) | 普通 WRITE 的通知前 fence 与旧 no-barrier / v2 条件 |
| C3 | [API synchronization behavior](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html) | Async 对 pageable host memory 的可能阻塞/staging |
| C4 | [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) | `warp-vote-functions`、`warp-shuffle-functions`、`launch-bounds`、`memory-fence-functions` 小节 |
| C5 | [Runtime Event Management](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html) | 创建、记录和等待 event；CUDA 自身的 flags |
| C6 | [Runtime Device Management](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html) | `cudaDeviceSetCacheConfig` 的偏好与硬件限制 |

## 证据保存与边界

[official-sources.json](evidence/official-sources.json)记录 19 次成功获取页面的 URL、最终 URL、UTC、HTTP 状态、标题、HTML 大小、SHA256 及必要的短摘录。没有随目录转载整页官方文档。HTML hash 是本次获取内容的指纹；它本身不能离线重建页面，导航或网站构建变化也会改变 hash。

[api_pairs.csv](api_pairs.csv)首轮 33 条函数映射来自 M1/M2/M3 的对应单元格，另有 `__launch_bounds__` 来自 H8 的语言移植说明。第二轮又按官方表增加 13 条函数对应，总计 47 条；名称对应不表示每项都完成了全部契约审计。D01–D16 的实验范围和结论分别在 lab 的两份报告中说明。

第二轮的 [13 页获取信息](lab/runs/20261126-additional/official-docs.json)补充了 stream、kernel 配置、CUDA pointer struct、快速数学等资料。其中 CUDA 快速除法的固定文档为 13.0；实测工具链仍为 13.4，版本不混写。结果特别保留 HIP 枚举关于部分控制可被忽略的警告，以及 CUDA 快速除法的特殊值说明，没有据此把允许的差别描述为 bug。

两个需要保留、不能强行写成定论的问题：

1. H3 的默认 event scope 描述，与 H4/H5 关于 system-fence 默认/关闭行为的描述存在张力。不能选择其中一句就宣布所有版本的默认实现行为。
2. H1 的 GTE 文本与 C1 的循环比较公式不同。初稿只有公式推演；后续 [lab](lab/RESULTS.zh-CN.md) 已在选定 R9700/HIP 7.16 和 5090/CUDA 13.4 上完成回绕边界实测，不能外推其他版本和后端。

最初的文档核对阶段没有 GPU 操作；后续实验和实际 DSO 身份独立存放在 [lab](lab/README.zh-CN.md)。没有改动运行库、没有更新或重新打开 PR。旧博客和原版 SHA256 清单可从 Git 历史查阅。
