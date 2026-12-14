# CUDA–HIP Semantics Lab

[English](README.md) · **简体中文**

跨 CUDA 与 HIP 移植时，同一个 API 名称对应怎样的运行行为？本项目对照两家的接口文档，在 AMD 和 NVIDIA GPU 上运行相同用例，并记录经过验证的 HIP 写法。

**[在线体验交互实验室](https://zihaomu.github.io/cuda-hip-semantics-lab/zh/)** · [English](https://zihaomu.github.io/cuda-hip-semantics-lab/en/) · [观看一分钟演示](ui/demo.mp4) · [使用说明](ui/README.zh-CN.md)

先看同一个 `1.5` 如何得到两个整数，再试试替代写法。页面还可以对照掩码位宽、流销毁、共享内存和随机序列，检索[全部 260 条发现](https://zihaomu.github.io/cuda-hip-semantics-lab/zh/#index)。下载仓库后用浏览器打开 [ui/index.html](ui/index.html) 即可离线体验，无需 GPU。

![相同的 FP16 输入 1.5 在 RTX 5090 上得到 2，在 R9700 上得到 1](ui/preview.png)

**[阅读 260 条逐条差异清单](full_audit/behavior_and_contract.zh-CN.md)** · [下载 CSV](full_audit/behavior_and_contract.zh-CN.csv) · [查全部 9,795 条官方记录](full_audit/all_entries.zh-CN.csv) · [阅读中文博客](blog.zh-CN.md)

例如，精确可表示的 FP16 数值 `1.5` 传给 `__half2int_rn`，本次 RTX 5090 返回 `2`，R9700 返回 `1`。HIP 设备代码写成 `__float2int_rn(__half2float(h))` 后，全部 63,488 个有限 FP16 位型均与 CUDA 及独立的最近偶数舍入参考一致。[CUDA 原始结果](full_audit/results/rounding-cuda/manifest.json) · [HIP 原生与替代写法](full_audit/results/rounding-hip/manifest.json)

## 覆盖范围

HIPIFY 10.1 官方目录的 13 张表共有 9,795 条记录，5,858 条给出了 HIP 对应名称。

| 证据类型 | 条目数 |
|---|---:|
| 在两个平台上都做了实测 | 546 |
| 在实测配置上观察到运行差异 | 189 |
| 发现具体的文档或契约差异 | 103 |
| 同时属于以上两类差异 | 32 |
| **去重后的差异清单** | **260** |

这 260 条涉及 **252 个函数映射和 8 个枚举取值**。运行差异包括容差内的浮点结果、返回状态、同步时机和编译产物格式。另有 5,242 条映射仍缺少双端运行或逐项契约结论。[统计口径](full_audit/README.zh-CN.md) · [待核对条目](full_audit/pending_behavior.csv)

| 实测 GPU | 驱动 | SDK |
|---|---|---|
| AMD Radeon AI PRO R9700，gfx1201 | Linux `amdgpu` 7.1.9.31600000 | ROCm 10.1.0，HIP 7.16.26385 |
| NVIDIA GeForce RTX 5090，sm_120 | NVIDIA 615.71.09 | CUDA Toolkit 13.4.92 |

主要文档对照为 ROCm 10.1 的 HIP 手册和 CUDA 13.0 手册。逐条记录给出实际输入、配置或出处，实测结论适用于相应的软件与硬件组合。[AMD 实验环境](full_audit/results/foundation.json) · [NVIDIA 实验环境](full_audit/results/nvidia-environment.txt)

## 从哪里开始

每份指南、报告和文章的标题下方都可以切换语言。英文文件使用基础文件名，中文文档和含说明文字的中文 CSV 使用 `.zh-CN` 后缀。两版共用 API 名称、行号、原始结果和源代码。

| 想做的事 | 入口 |
|---|---|
| 根据 CUDA API 名称找差异、HIP 写法和原始证据 | [逐条清单](full_audit/behavior_and_contract.zh-CN.md) · [契约核对](full_audit/reviewed_contracts.zh-CN.csv) |
| 用可编译的 HIP 示例移植 stream、event、warp 和数值操作 | [16 个移植案例](porting/README.zh-CN.md) |
| 查看同步发布、WAIT、拷贝和资源释放的同源实验 | [实验指南](lab/README.zh-CN.md) · [第一轮对照](lab/RESULTS.zh-CN.md) · [第二轮对照](lab/ADDITIONAL_RESULTS.zh-CN.md) |
| 追溯 FreeToken 的 CPU/GPU 通知与内存可见性案例 | [历史案例、源代码与日志](case-studies/stream-memop/README.zh-CN.md) · [发布保证](memop_publication.zh-CN.md) |
| 核对最初的接口选例与官方出处 | [学习指南](study-guide.zh-CN.md) · [API 映射](api_mapping.zh-CN.md) · [来源](sources.zh-CN.md) |

## 复核归档

从仓库根目录运行以下命令。需要 Python 3.10 或更高版本，可在没有 GPU 的机器上核对目录、结果与文件散列。

```bash
python3 full_audit/verify.py
```

从原始位型重算比较结果以及在单张 AMD 或 NVIDIA GPU 上复跑 FP16 舍入的方法见[复现说明](full_audit/REPRODUCE.zh-CN.md)。公开归档中的环境记录保留镜像摘要；历史命令中的本地路径和 PCI 地址用于标识原实验。上游代码快照的来源与许可见[案例说明](case-studies/stream-memop/code/README.zh-CN.md)。
