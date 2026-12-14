# 第一轮结果：八类描述与实际行为对照

[English](RESULTS.md) · **简体中文**

后续已扩展到与 WRITE 发布独立的八组新场景，见[第二轮 D09–D16](ADDITIONAL_RESULTS.zh-CN.md)：Memset、资源销毁、allocator、kernel 配置、快速数学等。下面保持第一轮的原始范围和计数。

2026-11-26。**两端均完成八类实验；没有把文档里的不同预先当成实测不同。** 本轮既确认了实际差异，也发现了官方文案与当前实现不一致的地方。

机器可读结果：[comparison.json](runs/20261126-initial/comparison.json) / [CSV](runs/20261126-initial/comparison.csv)；字节身份及计数审计：[audit.json](runs/20261126-initial/audit.json)。

## 环境与证据范围

| 项目 | AMD | NVIDIA |
|---|---|---|
| GPU | R9700，gfx1201，warpSize=32 | RTX 5090，sm_120，warpSize=32 |
| PCI / UUID | `0000:e3:00.0` / `GPU-15e5401b77393a93` | `0000:81:00.0` / `GPU-5864d26e-25e9-041f-2901-2745fccf5e30` |
| 软件 | 固定 ROCm 10.1 foundation，HIP 7.16.26385 | CUDA 13.4.92，driver 615.71.09 |
| 编译器 | AMD clang 24，LLVM `d6f6cb69…` | nvcc V13.4.92 |
| 运行库 | 原包 `libamdhip64.so.7`，SHA256 `6d1dbee8…` | `libcudart.so.13.4.92`，SHA256 `7fb00519…`；`libcuda.so.615.71.09`，`85a8cc8c…` |
| 原始记录 | [完整矩阵](runs/20261126-initial/amd-formal/manifest-all.json) / [GTE 复核](runs/20261126-initial/amd-gte-confirm/manifest-D03.json) | [完整矩阵](runs/20261126-initial/nvidia-remote/formal/manifest-all.json) / [GTE 复核](runs/20261126-initial/nvidia-remote/gte-confirm/manifest-D03.json) |

全长 DSO hash、实际加载路径、源码/二进制 hash、每条命令和退出码在 manifest 中。HIP DSO 与 foundation 锁定值完全一致，未使用库补丁；SDK overlay 只有实验目录内的编译链接。已安装 HIP 包的 CLR 源码 commit 未由本实验独立重建确认，不用旧 worktree SHA 冒充它。

主矩阵每端 39 个实验进程；更正 GTE 结果标签后，每端再独立复核 12 个进程。共审计 126 条命令，其中 102 个实验进程，形成 122 行去重后的正式观察记录。CUDA 的六个 HIP 专用 event flag 配置明确标为 `not_applicable`，没有算作通过。正式矩阵无进程或内部超时；预期不能编译的 CUDA 签名探针另外计数。

上一级主要文档对照为 CUDA 13.0；这里是现场 CUDA 13.4，不能覆盖或改写十月的 13.0 结果。远端时钟落后本机约两分钟，manifest 保留各自主机时间。

## D01：默认 WRITE 发布——kernel 场景确认实际不同

两种通知宽度、1 MiB payload、每组 300 轮。独立 CPU observer 在看到 ready 后立即复制快照并逐字检查，然后才由提交线程同步 stream，另查最终数据。没有 GPU reset WRITE；没有把本轮期望值预填到共享 payload。

| producer → 默认 WRITE | R9700 通知时旧数据 | RTX 5090 通知时旧数据 |
|---|---:|---:|
| kernel，32 位通知 | **300 / 300** | 0 / 300 |
| kernel，64 位通知 | **300 / 300** | 0 / 300 |
| 单次 D2H，32 位通知 | 0 / 300 | 0 / 300 |
| 单次 D2H，64 位通知 | 0 / 300 | 0 / 300 |

全部组同步后的错误均为零。这里的 D2H producer 是 kernel 先填 device buffer，再执行一次 1 MiB D2H；不能将它等同于历史三次 D2H、不同大小/分配或 Graph 协议。**本轮没有重现这个 D2H 变体的失败，但 kernel 反例在当前原包 HIP 上仍然存在。**

AMD payload 为显式 mapped+coherent host memory，通知为 8 字节 signal allocation；CUDA 分别使用独立的 mapped host allocations 和 device aliases。采用各自合法的分配，不声称两台机器的物理内存条件完全相同。

这是特定配置上的可见性行为证据；它仍不独立证明 HIP 违反了公共 WRITE 契约，也不唯一定位固件、驱动或 CLR。

## D02：mask——签名和实际条件都确认不同

| EQ 用例，两种宽度结果相同 | HIP | CUDA |
|---|---|---|
| 内存=7，目标=7，全位比较 | 自然完成 | 自然完成 |
| 内存=`0xA5000007`，目标=7；HIP mask=`0xff` | **自然完成** | 全字 EQ 在 100 ms 窗口内未完成，写入 7 解锁后收尾 |

同源五参数 WAIT 编译探针：HIP 成功；CUDA 因额外 mask 参数不能编译，这是预期结果。CUDA 运行对照没有伪造一个 mask API，而是使用其全字 EQ。

本轮遵循各自合法的等待分配，没有对 managed/非法通知地址执行 WAIT。HIP 准备阶段还确认，signal memory 分配必须为 8 字节；最初分配 4096 字节被拒绝的记录只作准备错误保留，不计入正式功能结论。

## D03：GTE——回绕差异从文档推演变成实测

32 位、64 位结果一致；`max` 表示该宽度全位 1，`half` 是最高位。表中“等待”均指观察窗口内未自然完成，CPU 诊断写入 target 后已正常收尾。

| current / target | HIP | CUDA |
|---|---|---|
| 8 / 7 | 自然完成 | 自然完成 |
| 6 / 7 | 等待 | 等待 |
| **0 / max** | **等待** | **自然完成** |
| **max / 0** | **自然完成** | **等待** |
| **half / 0** | **自然完成** | **等待** |
| max / max | 自然完成 | 自然完成 |

24 条去重后的宽度/平台观察，与 HIP 普通无符号比较解读、CUDA 差值回绕后有符号比较全部吻合。初轮 `equal-max` 只存在 case 标签错误，未改变 GTE 操作本身；原日志保留，正式 D03 表采用标签修正后的独立复核。

这不是把诊断解锁算作通过：`natural_completion`、`diagnostic_unlock` 和最终收尾分别记录。循环序号协议仍需限制最大在途距离；半区间边界不能当成一般无歧义的计数顺序。

## D04：event——默认 scope 对照通过，关闭 fence 则重现旧数据

这里 `default` 指**默认 release scope**：所有 event 都带 `DisableTiming`，没有直接测试创建 flags 完全为 0 的 timing event。

| 1 MiB kernel → event → WRITE32 | R9700 旧数据 / 300 | RTX 5090 旧数据 / 300 |
|---|---:|---:|
| 无 event，引用 D01 | **300** | 0 |
| default scope | 0 | 0 |
| 显式 system release | 0 | 不适用，无同名扩展 |
| 显式 device release | 0 | 不适用，无同名扩展 |
| disable system fence | **300** | 不适用，无同名扩展 |

本轮 D2H 变体的所有 event 配置也均为 0/300；未在这个 producer 上制造额外结论。CPU observer 没有调用 event query/synchronize 后才读 payload，event 是提交在通知前的真正操作。

**这支持当前明确内存条件下的通知前 event 交接方案，并反驳“这个原包 HIP 的默认 scope 对照一定失败”的说法。** device-scope 对照也通过，说明仅凭此结果不能反向推断所用 fence 的精确底层 scope。没有测试 coarse-grained payload，也没有解决全部版本的默认 scope 文档冲突。

## D05：Async——大小和方向决定观察，不能按厂商一刀切

先排一个约 30 ms 的有界 kernel，再调用 memcpy；计 API 的 host 用时，立即查询 stream，最后同步检查实际内容。下表是三次 host 用时的中位数；“未完/已完”是三次返回时的 stream 状态，全部数据检查正确。延迟按时钟周期估算，不作为精确 30 ms 或跨机器速度比较。

| 传输 / host memory / 大小 | HIP API 用时，返回时 | CUDA API 用时，返回时 |
|---|---|---|
| H2D / pageable / 4 KiB | 3.50 µs，未完 | 3.96 µs，未完 |
| H2D / pageable / 8 MiB | 22.27 ms，已完 | 25.30 ms，未完 |
| D2H / pageable / 4 KiB | 21.99 ms，已完 | 25.03 ms，已完 |
| D2H / pageable / 8 MiB | 25.00 ms，已完 | 25.49 ms，已完 |
| H2D / pinned / 4 KiB、8 MiB | 微秒级，均未完 | 微秒级，均未完 |
| D2H / pinned / 4 KiB、8 MiB | 微秒级，均未完 | 微秒级，均未完 |

**HIP 的 4 KiB pageable H2D 没有表现为等待 stream 完成后才返回。** 因此不能把 HIP 页面中的未 pinned 同步说明提升成所有尺寸/方向的实际 host 完成保证。8 MiB pageable H2D 的返回时 stream 状态在这两端又不同；CUDA 的长 host 用时也不能等同于设备传输已完成。

这里没有测 pageable 源在 API 返回后立即修改的安全性；没有用延迟和数据错误去冒险推断隐式 staging 的内部实现。

## D06：warp——类型不同确认；本机没有 wave64 实测

| 观察 | HIP / R9700 | CUDA / 5090 |
|---|---:|---:|
| warpSize | 32 | 32 |
| ballot 返回类型大小 | **8 字节** | **4 字节** |
| activemask 返回类型大小 | **8 字节** | **4 字节** |
| 偶数 lane ballot 的数值 | `0x55555555` | `0x55555555` |
| lane32 默认 shuffle(src=0) | 32 | 32 |
| lane32 显式 width=32 | 32 | 32 |

64 个 lane 写回均符合实际 warpSize 和子组规则。**类型差异已在两个 wave32 设备上确认；默认 shuffle 分组在本轮没有差异。** wave64 后果继续作为官方硬件范围说明，不能伪装成本轮实测。

## D07：launch bounds——编译产物直接确认单位不同

同源 `__launch_bounds__(256, 2/4)` 的编译结果：

| 第二参数 | AMD LLVM IR | CUDA PTX |
|---:|---|---|
| 2 | `amdgpu-waves-per-eu="2"` | `.minnctapersm 2` |
| 4 | `amdgpu-waves-per-eu="4"` | `.minnctapersm 4` |

原始文件：[bounds.ll](runs/20261126-initial/amd-formal/bounds.ll)、[bounds.ptx](runs/20261126-initial/nvidia-remote/formal/bounds.ptx)。无 qualifier、只带第一参数和两个第二参数变体的 GPU 写回均正确。简单 kernel 在各自平台内部未因这些变体改变所报告的寄存器数；没有据此宣称性能差异或收益。

这条语义差异有文档和当前编译产物两层依据，不依赖单次 benchmark 的噪声。

## D08：cache config——文档的“不支持返回码”没有在本机出现

| 设置偏好 | HIP setter / 随后 getter | CUDA setter / 随后 getter |
|---|---|---|
| None | success / None | success / None |
| Shared | **success / None** | success / Shared |
| L1 | **success / None** | success / L1 |
| Equal | **success / None** | success / Equal |

各组数值 kernel 正确，原偏好已恢复。**所核对 HIP 页面写 `hipErrorNotSupported`，当前原包却返回 success。** 可以说这两端保存/查询偏好的可观察行为不同，且该 HIP 文案与本机结果不符；不能继续把“AMD 一定返回不支持”作为已验证结论。

setter/getter 成功不证明实际硬件 cache 分区发生了变化，本轮也没有测缓存带宽。相关 API 只作用于本实验 context，没有调整其他业务进程。

## 未覆盖与后续方向

- 本轮都是 eager，没有新增 Graph capture/replay、batch 每项 mask 或参数更新资格。
- 未测 wave64 GPU、其他 AMD ASIC、Windows/PAL、managed-memory WAIT、非 coherent payload 或全部 buffer 大小。
- CUDA 13.4 与主文档 13.0 不同；本轮不重装历史 SDK。各版本契约和实测分别标注。
- 默认 scope/device event 均通过，不能据此唯一确定物理 fence、缓存、driver 或 CLR 根因；也不自动要求重新打开已关闭 PR。
- 首先有价值的是把 D03 的实际比较边界、D05 的分方向/大小行为、D08 的文档/实现偏差整理成精准的文档讨论；D01 的应用交接继续使用已有显式发布方案。

GPU 与共享预约已释放，见[释放记录](runs/20261126-initial/resource-release.json)。初始失败编译、错误通知分配和旧 WAIT 探针超时均原样保留在 runs，未混入正式通过或差异计数。
