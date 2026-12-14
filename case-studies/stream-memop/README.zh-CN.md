# HIP/CUDA CPU–GPU 数据交接博客材料

[English](README.md) · **简体中文**

2026-11-05：[库PR已关闭，未合入](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6646606759)；正文已追加日期明确的更新，历史状态JSON保留不变。

正文：[GPU 已经通知，CPU 为什么还读到旧数据？](blog.zh-CN.md)

文章面向需要把 CUDA CPU/GPU 通知协议移植到 HIP 的开发者。包含双方完整反例代码、原始日志、文档差异、现有 HIP 的三种交接写法，以及已合并的 FreeToken 实践。正文可作为发布稿；完整历史数据与复现操作放在附录，避免正文被调查过程淹没。

| 文件/目录 | 用途 |
|---|---|
| [blog.zh-CN.md](blog.zh-CN.md) | 博客正文，含原始日志片段、代码和 Mermaid 图 |
| [reproduce.zh-CN.md](reproduce.zh-CN.md) | Linux 上的编译、单卡运行、Graph 范围和退出码说明 |
| [references.zh-CN.md](references.zh-CN.md) | 官方文档、固定 commit 源码和公开讨论索引 |
| [code/](code/README.zh-CN.md) | 保持字节不变的 CUDA/HIP 原始实测程序，以及 FreeToken 合并代码快照 |
| [evidence/](evidence/README.zh-CN.md) | 原始结果、DSO 身份、merge/review 状态及可核对数据 |
| [scripts/verify_evidence.py](scripts/verify_evidence.py) | 标准库离线数据/源码完整性审计，不使用 GPU |
| [scripts/build.py](scripts/build.py) | 编译附带反例，记录命令、源码和二进制 hash |
| [scripts/run.py](scripts/run.py) | 显式选择单卡运行，保留失败、超时和实际加载库 hash |

核对本包：

```bash
cd case-studies/stream-memop
python3 scripts/verify_evidence.py
```

本文写作于2026-11-04；核心独立实验来自2026-10-27。FreeToken #764 合并时间为2026-11-03，固定源码为 `9cacd0896c9beb67d88c22a38be54236023b4605`。#13877 在核对时仍 open/未合入；文章采用当前库补丁未被接受的前提，不依赖该补丁提供生产保证。

材料整理由历史代码和原始结果完成，未新增 GPU 实验。新打包的 build/run 脚本与历史 runner 不是同一文件；它们的检查范围见 `evidence/material-validation.json`。读者的新运行将写入自己的 `build/` 和 `runs/`，不会替换历史 `evidence/`。

原始代码分别保留既有许可，FreeToken 快照附带 Apache-2.0 LICENSE；不把整包材料重新声明为统一许可证。正式发布时请保留来源、版本和计数单位。全文没有引用私人沟通记录。
