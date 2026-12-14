# 第二轮结果：八个与 WRITE 发布独立的 API 场景

[English](ADDITIONAL_RESULTS.md) · **简体中文**

2026-11-26。按用户要求扩展范围，本轮不执行 stream WRITE/WAIT 握手，不重复原来的 payload→通知→CPU 协议。

环境仍是 **R9700 / 原包 HIP 7.16.26385、ROCm 10.1** 与 **RTX 5090 / CUDA 13.4.92**。两端实验源码相同，编译命令、源码快照、二进制和加载 DSO hash 分别保存。不能外推到所有 AMD/NVIDIA GPU 或版本。

共完成 **8 个新实验方向、两端合计 30 个实验进程、84 行原始观察**；42 条命令的身份/日志审计通过，无进程超时。独立存放在 [runs/20261126-additional](runs/20261126-additional/comparison.json)，没有混入第一轮计数。

## 找到了什么

| 编号 | 新场景 | HIP / R9700 实测 | CUDA / 5090 实测 | 分类 |
|---|---|---|---|---|
| D09 | device allocation 内部偏移地址的 `Memset` | 偏移 1/16 字节时等待前序工作；基址提前返回 | 三种地址都提前返回 | **host 阻塞行为差异** |
| D10 | `StreamDestroy` 时仍有工作在执行 | 等待约 25 ms，完成后返回 | 约 3.5 µs 返回，工作尚未完成 | **资源销毁时机差异** |
| D11 | 普通/异步分配的 `Free`、nullptr | 普通分配等待；异步分配及 nullptr 不等待 | 相同 | 本轮未发现该主行为不同 |
| D12 | printf FIFO limit 查询 | 返回 215 / 不支持 | 成功，可查询并同值设置 | **能力范围差异** |
| D13 | unregistered/pinned/device 指针属性 | 主类型与状态对应；unregistered alias 为 NULL | 主类型与状态对应；unregistered alias 为原指针 | alias 观察保留，适用条件待进一步核对 |
| D14 | 设置 kernel 动态 shared 上限后越过该值发射 | setter/getter 显示 1 KiB，但 2 KiB 发射仍成功 | getter 显示 1 KiB，2 KiB 发射被拒绝 | **配置/发射校验行为差异** |
| D15 | stream priority 范围 | 本卡范围为 `[-1,1]` | 本卡范围为 `[-5,0]` | **设备能力差异**；两端都截断越界请求 |
| D16 | `__fdividef(2^127,2^127)` | **1** | **0** | **数值特殊情况差异**；CUDA 有明确文档依据 |

因此，最明确新增的四类行为差异是 D09、D10、D14、D16；D12、D15 属于能力范围，不能混称为 bug。D11 与 D13 的主返回类型检查也作为对照保留。

## D09：同一个 Memset，指针是不是分配基址会改变 HIP 的 host 行为

先在默认 stream 排约 30 ms 的有界延迟，再填充 4096 字节。每组重复三次，立即查询 stream，最后同步检查每个字节都是 `0xab`。下面是 API host 耗时中位数；延迟由 clock cycles 估计，不是两机器性能跑分。

| 调用 | HIP host 耗时 / 返回时状态 | CUDA host 耗时 / 返回时状态 |
|---|---|---|
| `Memset(base, …)` | 9.03 µs / 未完成 | 3.74 µs / 未完成 |
| `Memset(base+1, …)` | **22.02 ms / 已完成** | **3.42 µs / 未完成** |
| `Memset(base+16, …)` | **22.03 ms / 已完成** | **3.47 µs / 未完成** |
| 对应三个地址的 `MemsetAsync` | 都提前返回 | 都提前返回 |

16 字节偏移仍然触发，因此不能简单解释为只在未对齐地址出现。所有数据检查正确。

**意义**：子分配器拿到的可能是大 allocation 内的偏移地址。把 CUDA 的用法只改名为 HIP，host 线程可能突然等待先前的 GPU 工作，破坏原有 CPU/GPU 重叠。显式 Async 对照在本轮避开了这个阻塞，但仍须保持资源生命周期和正确 stream 顺序。

CUDA 对 device-memory memset 的 host 异步行为有[同步说明][C-sync]；[HIP 对应函数页][H-memory]没有充分展开这个基址/偏移区别。这里报告的是已测实现行为，不宣称 HIP 的额外阻塞必然违反规范。

## D10：Destroy 不一定代表两端相同的 host 完成点

创建 nonblocking stream，预热后排入延迟 kernel、实际写数据 kernel 和完成 event，然后计 `StreamDestroy`。event 只用来观察该队列完成状态，不涉及旧的 memop 发布协议。

- HIP：destroy 用时 **25.22 ms**，返回后完成 event 已就绪。
- CUDA：destroy 用时 **3.51 µs**，返回后完成 event 仍未就绪。
- 随后分别等完成 event，数据均逐字正确；没有再次使用已销毁的 stream handle，也没有提早释放输出缓冲区。

这是[CUDA 明确描述立即返回、延迟回收][C-stream]，而 [HIP 允许等待][H-stream]的一个实际体现。需要 host 等待完成时，应建立明确同步；需要异步资源释放时，也不能假设 HIP destroy 与 CUDA 有相同等待成本。

## D11：普通 Free 与异步分配的 Free——这次没有找到两端主行为差异

被释放的对象不被在途 kernel 使用；另一个输出 allocation 保持存活并做数值校验。这样测的是 Free 的隐式等待，没有制造 use-after-free。

| 分配来源 / 释放调用 | HIP | CUDA |
|---|---|---|
| 普通 Malloc → 普通 Free | 23.31 ms，返回时另一段工作已完成 | 25.04 ms，已完成 |
| MallocAsync，先确认分配完成 → 普通 Free | 提前返回，另一段工作未完成 | 提前返回，未完成 |
| Free(nullptr) | 提前返回 | 提前返回 |

不能拿旧版本“hipFree 总是隐式同步”的概括代替当前分配来源条件。此项作为一致性对照，不算新差异。

## D12：同名 GetLimit，并不支持全部相同的 limit

stack 和 device-malloc heap 两端都能查询并同值设置。printf FIFO 的结果不同：

- HIP：`hipDeviceGetLimit(..., hipLimitPrintfFifoSize)` 返回 **215**，文本为该架构不支持该 limit；没有继续执行设置。
- CUDA：对应查询成功，本次报告 **8,355,840 字节**；同值设置后仍可读回。

这是[设备 limits 接口][H-device]的支持范围差异。[CUDA 对应页][C-device]单独定义其 limits；不能从枚举名称存在推断实现支持全部选项。本轮没有执行设备 printf，也没有比较 printf 的实际缓冲区实现。

## D13：指针属性——主类型一致，alias 还不能直接推成通用能力

null、普通 malloc、mapped pinned、device allocation 及其偏移指针，两端查询都返回成功，主类型也对应。普通 malloc 的 alias 字段有可观察区别：HIP 为 NULL，CUDA 为原指针。

但本轮**没有**进一步核对 pageable-memory access/HMM 属性并执行该地址的 GPU 访问，所以不把这个字段差异直接包装成“CUDA 可任意访问 malloc、HIP 不行”的结论。[CUDA struct 文档][C-pointer]需要结合分配、设备可访问性及平台条件阅读。

原日志中的 `alias_fields_not_a_contract_for_unregistered` 是探针的保守标注，不是已经查证的官方规范结论；当前源码已将这个元数据字段改名为 `unregistered_alias_dereference_not_tested`，原始运行日志和源码快照未改写。数值观察本身不受这个注释字段影响。

## D14：getter 更新，不等于设置的 shared-memory 上限被同样强制执行

同源 kernel 使用动态 shared memory，实际写首尾字节，最终应输出 46。

1. 两端 setter 都接受 `MaxDynamicSharedMemorySize=1024`，随后 getter 都返回 1024。
2. 发射 512 字节配置，两端成功并输出 46。
3. 发射 2048 字节配置，HIP 成功并输出 46；CUDA 立即返回 **invalid argument / code 1**，未执行该次发射。

这说明在本机 HIP 上，不能把 getter 的 1 KiB 值当成 CUDA 那样已验证的发射硬上限。**它现在不能直接定为 HIP bug**：[HIP 枚举文档][H-enums]明确警告 AMD 上部分这些控制会被忽略；[CUDA 对应 setter][C-execution]定义的是请求的最大动态 shared-memory 大小。

这是适合进一步独立澄清契约的候选，但与 WRITE 发布问题无关。没有越过 GPU 的物理 shared-memory 容量，也没有发生 GPU 内存故障；若运行了 kernel，其请求的 2 KiB 仍由正常发射机制分配。

## D15：priority 的范围要查询，不能硬编码另一家的数值

HIP 查询为最高 -1、最低 1，CUDA 本卡为最高 -5、最低 0。两端对越界请求都截断到本卡范围。

这属于设备/后端能力和数字范围差异。本轮只查询、创建并读回 priority，没有测抢占、任务调度顺序或吞吐，所以不声称 5090 的优先级调度一定更有效。

## D16：同名快速数学 intrinsic，可能连特殊值结果都不同

输入从 device buffer 读取，避免整段计算在 host 或编译期折叠；编译为 `-O2`，没有开启全局 fast-math。除了快速 intrinsic，还对照正常 `/`，保存原始结果位型。

| 输入 | HIP `__fdividef` | CUDA `__fdividef` | 两端普通 `/` |
|---|---:|---:|---:|
| 1 / 3 | 相同的近似值 | 相同的近似值 | 同样位型 |
| **2^127 / 2^127** | **1** | **0** | **1** |
| 1 / 2^127 | `2^-127` | **0** | `2^-127` |
| infinity / 2^127 | infinity | NaN | infinity |

CUDA 的 [13.0 快速 intrinsic 文档][C-math]明确列出了这个极大分母区间的 0/NaN 特殊行为，本轮 13.4 观察吻合。因此**不能把 CUDA 的 0 当成数学计算 bug，也不能因 HIP 在这几个输入更接近普通除法，就推断 HIP 在所有快速数学场景都更准确。**

这条非常适合解释“名称对应不等于数值边界完全一样”：代码移植和结果校验需要区分普通运算、快速近似、参数范围、subnormal 和 NaN，而不是盲目要求所有输入逐位相同。

## 保存和复核

- [AMD manifest](runs/20261126-additional/amd/manifest-all.json)、[NVIDIA manifest](runs/20261126-additional/nvidia/manifest-all.json)。
- [逐行观察 JSON](runs/20261126-additional/comparison.json)、[CSV](runs/20261126-additional/comparison.csv)、[审计](runs/20261126-additional/audit.json)。
- [官方网页获取信息](runs/20261126-additional/official-docs.json)：13 页的实际 URL、时间和 HTML hash，不转载整页。
- [新增名称映射](runs/20261126-additional/new-api-pairs.json)：官方表中新增 13 条，总对应记录增至 47。
- [GPU 预约释放记录](runs/20261126-additional/resource-release.json)、[NVIDIA 释放后状态](runs/20261126-additional/nvidia-resource-release.log)。

运行入口：原 runner 增加 `--suite additional --only all`；其他 GPU/编译器/输出参数与 [REPRODUCE.zh-CN.md](REPRODUCE.zh-CN.md) 一致，必须使用新的输出目录。CPU-only 审计为 `python3 scripts/summarize_additional.py runs/20261126-additional`。

本轮没有修改运行库、驱动或 PR，也没有把这些新发现直接归因给 CLR。资源已释放。

[H-memory]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html
[H-stream]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html
[H-device]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html
[H-enums]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[C-sync]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html
[C-stream]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html
[C-device]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html
[C-pointer]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/structcudaPointerAttributes.html
[C-execution]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EXECUTION.html
[C-math]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
