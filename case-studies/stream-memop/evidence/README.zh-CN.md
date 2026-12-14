# 数据范围、计数与来源

[English](README.md) · **简体中文**

本目录保留2026-10-27独立实验的原始日志，以及2026-11-04核对的公开状态。没有新增GPU测量。CUDA与HIP的逻辑协议一致，分配分别满足各自平台要求，不声称物理缓存属性相同。

## Eager直接kernel对照

每个表格单元表示“通知时有错误的CPU快照数”；一个快照包含很多错误word，也只算一次。所有同步后错误均为0。


| 位宽 | payload字节数 | 每组轮数 | CUDA错误快照 | HIP无event | HIP system event |
|---:|---:|---:|---:|---:|---:|
| 32 | 4096 | 250 | 0 | 250 | 0 |
| 32 | 1048576 | 2000 | 0 | 1991 | 0 |
| 32 | 8388608 | 250 | 0 | 250 | 0 |
| 64 | 4096 | 250 | 0 | 250 | 0 |
| 64 | 1048576 | 2000 | 0 | 2000 | 0 |
| 64 | 8388608 | 250 | 0 | 250 | 0 |

合计：CUDA 0/5000；HIP无event 4991/5000；HIP system event 0/5000。

## HIP正式主矩阵

| producer | 提交方式 | event | 进程数 | 已检查轮数 | 含错误的快照/任务 |
|---|---|---|---:|---:|---:|
| kernel | eager | none | 6 | 5000 | 4991 |
| kernel | eager | system | 6 | 5000 | 0 |
| kernel | capture | none | 6 | 5000 | 5000 |
| kernel | capture | system | 6 | 5000 | 0 |
| kernel | graph | none | 6 | 5000 | 5000 |
| kernel | graph | system | 6 | 5000 | 0 |
| d2h | eager | none | 1 | 5000 | 1789 |
| d2h | eager | system | 1 | 5000 | 0 |
| d2h | capture-native | none | 1 | 5000 | 5000 |
| d2h | capture-native | system | 1 | 5000 | 0 |
| d2h | capture-explicit | none | 1 | 5000 | 5000 |
| d2h | capture-explicit | system | 1 | 5000 | 0 |
| d2h | explicit | none | 1 | 5000 | 5000 |
| d2h | explicit | system | 1 | 5000 | 0 |

kernel合计：无event 14991/15000，有event 0/15000。D2H合计：无event 16789/20000任务，有event 0/20000；错误输入和对应GPU输出属于同一批任务，不能相加。D2H每任务为544字节，不能与kernel的1 MiB等尺寸混淆。

主矩阵44进程，另外保留smoke-r2 8进程、controls 8进程，共60个正式进程，均完成且无超时/诊断解锁。历史audit另提及初始被占用检查打断的3个smoke，不混入正式汇总。控制组中default/device event也出现通过，因此这些结果不能唯一识别某条cache指令。

## 软硬件与实际库身份

- CUDA：RTX5090 / sm_120，PCI `0000:E1:00.0`，nvcc13.0.88、libcudart13.0.96、driver615.71.09。驱动报告的CUDA能力13.4不是编译器/运行库版本。
- HIP：R9700 / gfx1201，PCI `0000:c3:00.0`，锁定ROCm10.1 foundation、HIP7.16.26385、Clang24。ROCm发行与HIP组件版本分开记录。
- AMD镜像：`sha256:a79c374ab2bc93c0e4358da6c7bda5cb84cf1308e8aff74fc99fc95c511cbd03`。
- 两边都是原生C++反例，不加载PyTorch。

| DSO | 历史记录SHA256 |
|---|---|
| CUDA libcuda.so.615.71.09 | `85a8cc8cf00419ceb295ec62c481d05b4cdbdab10f25c5375d6d24bdbe00b4d9` |
| CUDA libcudart.so.13.0.96 | `96c42e418cec19054186b9429c321603cc190bf26a18104e19408117a2a817b0` |
| stock HIP libamdhip64.so.7 | `6d1dbee8cb3ad924e4c1bca7734e22f2c93026eb3bc871a7f64a916778d55e36` |
| stock ROCr libhsa-runtime64.so.1 | `12d49db16881b9505629192231d5b3971e9030b26a326fc2c003e92da7de0c44` |

原始runner记录实际加载路径与hash。DSO和二进制未在博客包分发；离线脚本核对源码、日志和记录一致性，不冒充本轮重新hash远端NVIDIA驱动或重跑硬件。CUDA源码和二进制在最初收包时核对，DSO文件当时未包含在回传包里；细节见 `cuda/original-audit.json`。

## 应用合并与其他测试者报告

FreeToken #764于2026-11-03合入，merge commit `9cacd0896c9beb67d88c22a38be54236023b4605`。库PR #13877在核对时open/未合入，公开head仍为65467398df。未合并PR的 `merge_commit_sha` 可能是GitHub生成的测试合并对象，不能单凭该字段声称已合并。

10-30的W7900D/R9700数值、层延迟和固件分析来自公开报告，见 [references.zh-CN.md](../references.zh-CN.md)。本包不包含那一轮原始日志，未当作本地独立复核数据。W7900D没有复现，不等于默认HIP通知拥有普遍发布保证。

`historical-model/` 保留10-27三轮汇总，卡为另一张R9700、PCI `0000:a3:00.0`。它包含stock路径、未合入私有release及同源重建对照，不是本包stock主矩阵的另一套同对象结果。32K存在未定位停顿；慢轮保留，未证明release稳定模型提速，不能和不同模型/缓存的10-30报告混算。

## 离线核对

```bash
python3 scripts/verify_evidence.py
```

核对复制源码hash、CUDA六组日志/manifest、HIP六十组日志/退出码/超时/DSO记录，生成 `verified-summary.json`。返回0表示证据自洽，不把无event旧数据控制记成通过。来源为 `provenance.json`；本轮脚本检查范围见 `material-validation.json`。
