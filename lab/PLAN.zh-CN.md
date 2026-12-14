# 实验计划与判定规则

[English](PLAN.md) · **简体中文**

## 环境选择

AMD 使用 `/home/zihaomu/zihaomu_workspace/rocm10-launch.sh` 选择固定 foundation image。PCI、UUID、KFD ordinal 分开记录，以程序实际查到的 PCI 和预期 PCI 一致作为启动 GPU 工作的前提。共享预约仅在当前无活动 owner 时占用，结束时仅释放自己的记录。

NVIDIA 使用单一 GPU UUID，SSH 远端独立目录，不接触其他实验目录。检查远端适用的 AGENTS.md、设备利用率和计算进程后再运行。远端时钟可能与本机存在偏差，事件按各自主机时间记录。

本轮现场发现远端安装 CUDA 13.4，而上一级主要引用 CUDA 13.0 文档；结果必须明确标注 13.4，不能冒充十月的 13.0 数据。涉及变更时再核对相应版本文档。

## 初始有界矩阵

1. D01：两个 producer × 两个通知宽度；1 MiB payload、每组 300 轮；有独立 system-release event 参考。先确认实际能力和最小正向样例。
2. D02：32/64 位 full-word EQ 正向；HIP 低位 mask EQ 与 CUDA full-word EQ 负向。对照的阻塞只等 100 ms，随后写入相同目标并完成回收。
3. D03：两宽度 × 普通序号、回绕 0/max、逆回绕 max/0、半区间边界。每组独立进程；自然完成与被解锁分开。
4. D04：kernel 和 D2H × event flags；与 D01 使用同样 pattern、地址类型和观察方法。首轮采用 32 位通知、1 MiB、300 轮，必要时再扩大。
5. D05：H2D/D2H × pageable/pinned × 4 KiB/8 MiB；预热后重复 3 次，记录原始 host 返回时长、返回时 stream 状态和最终数据校验。先排 30 ms 延迟，进程最长 15 秒。
6. D06：默认及显式 32-lane shuffle、ballot/active mask 类型与内容；两边实际运行，编译探针另记录返回类型大小。
7. D07：不带 qualifier、单参数、第二参数 2、第二参数 4。保留 LLVM IR/PTX 和编译输出；对每个 kernel 查询 function attributes 并检查写回数据。
8. D08：None/Shared/L1/Equal 的 get/set 结果，原始 enum 数值随 API 输出；不假定两个平台的数值等价。

## 结果分类

- `completed_correct`：实验正常完成、目标输入/输出校验正确；不代表所有硬件或规范保证。
- `observed_stale`：通知时快照不符；同步后结果另列，不能覆盖之前失败。
- `blocked_then_released`：WAIT 在观察窗口内未完成，诊断解锁后完成；不是自然通过。
- `api_error`：保留 API 原始码；不支持与其他错误分别解释。
- `timeout`：进程退出码 124 或内部超时；不能算正确。
- `not_applicable`：平台没有相同 flags/参数或探针不适用；必须给出理由。
- `compile_evidence`：签名、类型、LLVM IR/PTX 等编译证据，不伪装成运行时实验。

实验 runner 保存源码和二进制 SHA256，运行进程在存活时导出 `/proc/self/maps` 涉及的 HIP/ROCr/CUDA DSO 路径和文件 hash。所有正式子进程均有总超时；CPU responder/observer 使用停止标志并 join，内部超时直接退出该实验进程，避免在析构中再次无限同步。
