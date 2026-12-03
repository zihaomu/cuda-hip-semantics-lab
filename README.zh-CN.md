# CUDA–HIP Semantics Lab

[English](README.md) · **简体中文**

跨 CUDA 与 HIP 移植时，同一个 API 名称对应怎样的运行行为？本项目对照两家的接口文档，在 AMD 和 NVIDIA GPU 上运行相同用例，并记录经过验证的 HIP 写法。

**[阅读 260 条逐条差异清单](full_audit/behavior_and_contract.md)** · [下载 CSV](full_audit/behavior_and_contract.csv) · [查全部 9,795 条官方记录](full_audit/all_entries.csv) · [阅读中文博客](blog.zh-CN.md)

例如，精确可表示的 FP16 数值 `1.5` 传给 `__half2int_rn`，本次 RTX 5090 返回 `2`，R9700 返回 `1`。HIP 设备代码写成 `__float2int_rn(__half2float(h))` 后，全部 63,488 个有限 FP16 位型均与 CUDA 及独立的最近偶数舍入参考一致。[CUDA 原始结果](full_audit/results/rounding-cuda/manifest.json) · [HIP 原生与替代写法](full_audit/results/rounding-hip/manifest.json)

## 覆盖范围

HIPIFY 10.1 官方目录的 13 张表共有 9,795 条记录，5,858 条给出了 HIP 对应名称。546 条有双端运行证据，其中 189 条观察到了运行差异。103 条有具体文档或契约发现，和前者重叠 32 条。两组去重后共 **260 条，涉及 252 个函数映射和 8 个枚举取值**。运行差异包括容差内的浮点结果、返回状态、同步时机和编译产物格式。另有 5,242 条映射仍缺少双端运行或逐项契约结论。[统计口径](full_audit/README.md) · [待核对条目](full_audit/pending_behavior.csv)

| 实测 GPU | 驱动 | SDK |
|---|---|---|
| AMD Radeon AI PRO R9700，gfx1201 | Linux `amdgpu` 7.1.9.31600000 | ROCm 10.1.0，HIP 7.16.26385 |
| NVIDIA GeForce RTX 5090，sm_120 | NVIDIA 615.71.09 | CUDA Toolkit 13.4.92 |

主要文档对照为 ROCm 10.1 的 HIP 手册和 CUDA 13.0 手册。逐条记录给出实际输入、配置或出处，实测结论适用于相应的软件与硬件组合。[AMD 实验环境](full_audit/results/foundation.json) · [NVIDIA 实验环境](full_audit/results/nvidia-environment.txt)

## 从哪里开始

| 想做的事 | 入口 |
|---|---|
| 根据 CUDA API 名称找差异、HIP 写法和原始证据 | [逐条清单](full_audit/behavior_and_contract.md) |
| 用可编译的 HIP 示例移植 stream、event、warp 和数值操作 | [16 个移植案例](porting/README.md) |
| 查看同步发布、WAIT、拷贝和资源释放的同源实验 | [第一轮对照](lab/RESULTS.md) · [第二轮对照](lab/ADDITIONAL_RESULTS.md) |
| 追溯 FreeToken 的 CPU/GPU 通知与内存可见性案例 | [历史案例、源代码与日志](case-studies/stream-memop/README.md) |
| 核对最初的接口选例与官方出处 | [映射导读](study-guide.zh-CN.md) · [来源](sources.md) |

## 复核归档

从仓库根目录运行以下命令。需要 Python 3.10 或更高版本，可在没有 GPU 的机器上核对目录、结果与文件散列。

```bash
python3 full_audit/verify.py
```

从原始位型重算比较结果以及在单张 AMD 或 NVIDIA GPU 上复跑 FP16 舍入的方法见[复现说明](full_audit/REPRODUCE.md)。公开归档中的环境记录保留镜像摘要；历史命令中的本地路径和 PCI 地址用于标识原实验。上游代码快照的来源与许可见[案例说明](case-studies/stream-memop/code/README.md)。
