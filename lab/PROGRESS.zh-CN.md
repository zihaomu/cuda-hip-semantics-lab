# 执行记录

[English](PROGRESS.md) · **简体中文**

## 2026-11-26：开始环境核对

- 用户授权在本机 AMD 与远端 RTX 5090 上开展八类 API 对照实验。
- 本机读取父级 AGENTS.md：新 AMD 实验采用固定 ROCm 10.1 foundation；不用宿主 ROCm；排除 GPU3。
- 17:07 CST 初始快照：PCI 03 已有大任务，23/43 已有 FreeToken TP2；63/83/c3/e3 无计算负载，a3 有少量占用。此前 GPU5 预约记录已 released。不会停止任何既有任务。
- 远端 SSH 入口 `nvidia-5090x2` 可达：两张 RTX 5090 均 0% / 16 MiB，无 compute app。计划只选 GPU0 UUID `GPU-5864d26e-25e9-041f-2901-2745fccf5e30`。
- 远端编译器实际为 `/usr/local/cuda-13.4/bin/nvcc`，V13.4.92；driver 615.71.09。结果将与历史 CUDA 13.0 数据分开。
- 已建立八个实验的设计和判定规则；源码与运行结果尚在准备，当前没有新通过结论。

## 首轮探针资格与修正

- AMD pip SDK 的 hipcc 继承了旧 `ROCM_PATH`，且 package 没有无版本 `libamdhip64.so` 开发链接。只在实验输出下建立 SDK symlink overlay，并显式选择 package bitcode；没有修改 SDK 或实际加载库。
- HIP signal memory 的分配要求恰好 8 字节。最初将通知分配为 4096 字节被 API 拒绝，已按这一条件修正；该准备错误不计为 memop 功能失败。
- CUDA 13.4 的 `cudaDeviceProp` 已不提供本探针原本使用的 clockRate 字段，改为属性查询；MemcpyAsync 的重载用显式参数适配。
- 旧 CUDA smoke 中负向 WAIT 未在所有可能同步的 API 前启动 responder，出现进程超时。已停止自己的 r1 runner、回收唯一 r1 孤儿进程；这些用例不进入正式比较。修正版先预热 completion kernel，再启动独立 CPU responder，CUDA r2 的 WAIT 矩阵正常回收。
- 试跑已看到：两张目标卡都是 32 lane，但 HIP ballot/activemask 类型 8 字节、CUDA 4 字节；AMD LLVM IR 保留 waves-per-eu=2/4，CUDA PTX 保留 min-blocks-per-SM 条目。
- 试跑还提示两处需要正式复核：HIP 小 pageable H2D 返回时 stream 未完成；HIP cache setter 返回 success 且 getter 始终报告 None。二者与简单照抄文档预期不一致，将保留实际返回值，不能预先宣布文档所述差异已经验证。

## 正式矩阵完成与收尾

- 两端同源主矩阵各 39 个进程完成；GTE 元数据标签修正后各复核 12 个进程。审计合计 126 条命令、102 个实验进程、122 行去重观察，正式矩阵没有超时。
- D01：直接 kernel 的 32/64 位通知在 HIP 各 300/300 旧数据，CUDA 各 0/300；同步后均正确。本轮单次 1 MiB D2H 变体两端均 0/600，与历史协议分别记录。
- D02/D03：部分 mask 只在 HIP 自然满足；GTE 32/64 位回绕及半区间边界实际不同，所有解锁单独记录。
- D04：mapped+coherent kernel 下，HIP 默认 scope/system/device event 均通过，关闭 system fence 为 300/300 旧数据。这里所有 event 禁用 timing，未测 coarse-grained 或 flags=0 event。
- D05：4 KiB pageable H2D 两端都提前返回；8 MiB H2D 返回时 HIP stream 已完成、CUDA 未完成。结果按大小/方向保留，没有总结成厂商一律同步/异步。
- D06/D07：两个 wave32 设备确认 64/32 位返回类型差异；LLVM IR 与 PTX 直接确认 launch-bounds 第二参数单位不同。
- D08：HIP setter 实际 success、getter 始终 None，与该版本文档的不支持返回码不符；CUDA getter 反映偏好。没有据此声称硬件 cache 分区实际发生变化。
- HIP DSO SHA256 与固定 foundation lock 一致；所有正式源快照、二进制、日志和加载 DSO hash 已保存，原始失败尝试未混入正式结果。
- 共享 GPU 预约 09:19:49 UTC 已释放；本机实验卡回到约 60.9 MB 显存。远端后续检查两卡均 0% / 16 MiB，无本实验残留进程、无 compute app。没有停止其他任务，也没有调整驱动、SDK 或 PR。
- [RESULTS.zh-CN.md](RESULTS.zh-CN.md) 与上级八项描述已同步修正；旧博客及历史证据包保持不变。

## 第二轮：按用户要求扩展独立 API 领域

- 新增 D09–D16，未执行 WRITE/WAIT 握手；两端相同实验源码，30 个实验进程、84 行观察，42 条命令审计通过，无超时。
- 发现独立行为差异：偏移 Memset 的 host 阻塞、忙 stream 销毁的等待、动态 shared 上限的发射校验、快速除法的大分母特殊值。
- `__fdividef(2^127,2^127)`：HIP 为 1，CUDA 为 0；CUDA 特殊情况文档可解释其结果，不能当作计算 bug。HIP 对部分 kernel 属性可忽略也有明确警告，不把 D14 强行归成规范违规。
- printf FIFO limit、priority 范围为能力差异；普通/异步 Free 观察到主行为一致；指针的主类型对应，alias 访问资格继续保留边界，不把未执行的 dereference 推成结论。
- 新增 13 条官方映射，总计 47；另获取 13 页官方资料的固定 URL、时间和 hash。
- 原始 D13 的保守元数据字段名不够准确，仅在当前源码中更名，运行快照和日志保持原字节；该字段不作为规范证据。
- AMD 共享预约已释放、实验卡回到约 61 MB；5090 两卡均 0% / 16 MiB，无 compute app。其他业务未停止，SDK/驱动/运行库及 PR 未改动。
- 完整结果在 [ADDITIONAL_RESULTS.zh-CN.md](ADDITIONAL_RESULTS.zh-CN.md)。
