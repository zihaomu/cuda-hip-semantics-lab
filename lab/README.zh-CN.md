# HIP / CUDA API 语义对照实验室

[English](README.md) · **简体中文**

2026-11-26 开始。目标是把上一级的八项文档描述变成可复核实验，并据结果修订结论。**运行结果只属于记录的 GPU、编译器、运行库及内存条件，不把“未观察到失败”写成公共 API 保证。**

**第二轮已完成：[ADDITIONAL_RESULTS.zh-CN.md](ADDITIONAL_RESULTS.zh-CN.md)**。新增 D09–D16 八组独立 API 场景，不执行 WRITE/WAIT 握手；实际发现偏移 Memset、忙 stream 销毁、动态 shared 上限校验、快速除法的差异，另保留能力与相同结果对照。

**第一轮已完成：[RESULTS.zh-CN.md](RESULTS.zh-CN.md)**。两端均覆盖 D01–D08，正式矩阵无超时；确认 kernel 发布、WAIT mask/GTE、类型及编译属性差异，并修正了 D05/D08 的实际行为预期。GPU 与共享预约已释放。

本机 AMD 使用公共 ROCm 10.1 foundation launcher；不使用宿主 ROCm。远端通过已配置的 `nvidia-5090x2` SSH 入口使用一张 RTX 5090。只使用空闲卡，不停止其他任务，不修改 SDK、驱动或系统配置。实际身份、命令、退出码和加载 DSO hash 随运行保存。

## 八个实验

| 实验 | 要验证什么 | 方法 / 观察量 | 判定边界 |
|---|---|---|---|
| D01 | 默认 WRITE 的通知前发布 | 无 reset WRITE；kernel→WRITE 和 kernel→D2H→WRITE；32/64 位；CPU 在通知时复制快照，逐字比较，再另查同步后结果 | 不能用末尾同步修复之前的快照；两边使用各自合法通知分配 |
| D02 | WAIT mask 与合法通知地址 | signal/mapped 通知上的正向 EQ；HIP 部分 mask；CUDA 全字 EQ 阻塞对照；另用签名探针比较参数个数 | 不对明确不支持的 managed/非 signal 地址发可能挂起的 WAIT；负向能力由文档/签名记录 |
| D03 | GTE 回绕与半区间 | 普通增序、回绕、跨半区间的 32/64 位 WAIT；GPU 写 completion，CPU 限时观察 | 阻塞用一个会同时满足两边公式的值解锁，明确记录解锁，不能算自然通过 |
| D04 | event flags 的发布与默认行为 | 与 D01 同协议，对比无 event、default、system、device、disable-system-fence；逐字验证输入 | CUDA 没有同名扩展时记为不适用；event 不是靠 host query 才执行 |
| D05 | MemcpyAsync 的 host 返回时机 | 先排一个有界延迟 kernel，再做 H2D/D2H；pageable/pinned；计 API host 耗时并查询 stream 是否完成，最后检查内容 | 延迟只用于判定是否等待，不作为跨机器带宽比较；触页/预热分开 |
| D06 | ballot 结果类型与 shuffle 宽度 | 编译类型检查及 GPU 写回 warpSize、active mask、ballot mask、默认/显式 32-lane shuffle | R9700 与 5090 都可能为 wave32；不能据此否定 wave64 文档 |
| D07 | launch-bounds 第二参数 | 同源 qualifier 变体；保存 AMD LLVM IR/属性和 CUDA PTX；运行结果及 function attributes | 编译器属性比单次速度更直接；不把 block 数和 wave 数混为一谈 |
| D08 | cache-config 能力与返回值 | get/set 各偏好、逐条记录原始错误码/文本，成功时运行数值检查并恢复原设置 | 只改变本实验进程的 context；不支持与成功但无效分开 |

WAIT 内部观察窗口和进程总超时双重限制；所有解锁结果单独标注。禁止启用 `GPU_STREAMOPS_CP_WAIT=1`。不对别人的进程或容器发信号。

## 文件和进展

- [PLAN.zh-CN.md](PLAN.zh-CN.md)：可重复运行的矩阵和成功/失败定义。
- [PROGRESS.zh-CN.md](PROGRESS.zh-CN.md)：执行记录、实际环境和发现；持续更新。
- [REPRODUCE.zh-CN.md](REPRODUCE.zh-CN.md)：两端构建/运行入口及 CPU-only 审计。
- `src/`：跨平台探针及编译语义探针。
- `scripts/`：构建、进程超时、DSO 身份和结果整理。
- `runs/`：每次构建和运行的原始日志、JSON 及 hash。
- [RESULTS.zh-CN.md](RESULTS.zh-CN.md)：已完成的对照和未覆盖范围，严格区分文档差异与实测差异。
- [ADDITIONAL_CASES.zh-CN.md](ADDITIONAL_CASES.zh-CN.md) / [ADDITIONAL_RESULTS.zh-CN.md](ADDITIONAL_RESULTS.zh-CN.md)：第二轮设计与结果。

父级初始文档核对快照保留为 `evidence/verification-docs-only-20261126.json`；实际 GPU 证据以各轮 manifest 和审计为准。
