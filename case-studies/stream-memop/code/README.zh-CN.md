# 代码来源与用途

[English](README.md) · **简体中文**

| 文件 | 状态与用途 |
|---|---|
| [cuda_memop_publication.cu](cuda_memop_publication.cu) | 2026-10-27在RTX5090实测的原始源码，字节一致；Eager，WRITE32/64，单次通知，无应用fence |
| [strict-kernel-event.cpp](strict-kernel-event.cpp) | 同日stock HIP实测原始源码；支持直接kernel、单次WRITE、event控制和Graph模式 |
| [strict-d2h-event.cpp](strict-d2h-event.cpp) | 同日stock HIP严格往返原始源码；单任务、无GPU reset WRITE，检查真实CPU输入/GPU输出 |
| [freetoken/gpu_sync_hip.cpp](freetoken/gpu_sync_hip.cpp) | 合并commit `9cacd0896c9beb67d88c22a38be54236023b4605` 的原文件，展示event所有权及memop捕获路径 |
| [freetoken/gpu_sync_io.cu](freetoken/gpu_sync_io.cu) | 同一commit原文件，展示融合publish/combine；通过FreeToken兼容层用于CUDA/HIP |

前三个是独立程序，构建入口见 [reproduce.zh-CN.md](../reproduce.zh-CN.md)。HIP kernel程序构建时定义 `HIP_MEMOP_PUBLICATION_STANDALONE=1`，因此不依赖Catch2。末尾的隐藏Catch注册属于原始文件，未用于独立程序。

FreeToken快照依赖完整项目的头文件及构建，**不是另外两个可独立编译的demo**。仓库入口固定到 [合并commit](https://github.com/FlashML-org/FreeToken/tree/9cacd0896c9beb67d88c22a38be54236023b4605)，许可保留为 [Apache-2.0](freetoken/LICENSE)。其他原始文件保留各自已有的许可声明；未给原本无许可证头的实验文件追加统一许可或更改其hash。

所有文件的复制来源和SHA256见 [provenance.json](../evidence/provenance.json)。正文中的短代码块是解释调用顺序的片段，错误检查宏、内存分配、超时和回收以完整源码为准。
