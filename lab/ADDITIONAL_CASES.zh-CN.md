# 第二轮：与 WRITE 发布独立的场景

[English](ADDITIONAL_CASES.md) · **简体中文**

2026-11-26。按用户要求扩展 API 领域，本轮不运行 WRITE/WAIT 握手，也不重复第一轮 publication 协议。

| 编号 | 场景 | 观察与判定 |
|---|---|---|
| D09 | `Memset` 基址、偏移 1/16 字节，及 Async 对照 | 排入有界延迟后调用；计 host 返回时机、stream 状态并逐字节校验，区分 API 名称与指针条件 |
| D10 | 销毁仍有任务的 stream | 计 destroy 耗时、独立完成 event 状态；保留输出直到任务结束，不使用已销毁的 stream handle |
| D11 | Free 普通/异步分配、nullptr 对照 | 被释放对象不被在途 kernel 使用，观察是否等待另一段合法任务；不通过 use-after-free 制造差异 |
| D12 | stack、printf FIFO、device heap limits | 查询、同值设置和再查询，记录原始错误；区分能力差异和行为 bug |
| D13 | pageable/pinned/device/offset/null 指针属性 | 比较返回状态及类型；unregistered 情况下未规定的 alias 字段不作为违约证据 |
| D14 | kernel 动态 shared-memory 上限 | 设置 1 KiB 后查属性，发射 512 B/2 KiB 配置；记录合法执行或错误，执行时检查真实内容 |
| D15 | stream priority 查询及越界截断 | 查询范围，再测端点、0、越界值；范围属于设备能力，不能外推全部硬件 |
| D16 | `__fdividef` 与普通除法 | 从 device buffer 读取输入，比较一般输入、极大有限分母和 infinity；记录原始位型，不把 fast intrinsic 当正确舍入除法 |

## 官方入口

- [HIP 内存接口](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html)、[CUDA 内存接口](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html)。
- [HIP stream](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html)、[CUDA stream](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html)。
- [HIP device limits](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html)、[CUDA device limits](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html)。
- [CUDA 13.0 快速数学说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html)：后续已找到固定版本入口；实际编译为 CUDA 13.4，不混写版本。

实现为 [additional_lab.cpp](src/additional_lab.cpp)。复用基础身份检查与分配工具，但新的入口不运行旧 publication 用例。命令采用 `scripts/run_suite.py --suite additional ... --only all`，保存新的源快照和独立输出目录。主机、GPU、库及进程隔离要求与第一轮一致。

进度：两端已完成，见 [ADDITIONAL_RESULTS.zh-CN.md](ADDITIONAL_RESULTS.zh-CN.md)。八组候选并非八个 bug，也不是八组全部不同；原始相同结果和适用条件同样保留。
