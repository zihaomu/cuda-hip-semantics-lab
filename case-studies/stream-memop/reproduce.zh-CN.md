# 编译与复现

[English](reproduce.md) · **简体中文**

这些程序是 Linux/x86_64 实验材料，使用 Linux process maps、POSIX 进程超时和 GCC/Clang 原子操作。本文没有声称 Windows/PAL 或其他平台可以直接运行本包。

源码与2026-10-27实测文件一致，新打包脚本负责重新编译及保存新结果。脚本不会下载 SDK、覆盖运行库或自动选择空闲 GPU；使用自己目标环境中的编译器，并显式指定一张卡。原始结果仍在 `evidence/`，新的结果进入 `runs/`。

## 先做不需要 GPU 的核对

```bash
python3 scripts/verify_evidence.py
python3 scripts/build.py --help
python3 scripts/run.py --help
```

离线审计成功表示源码 hash、日志和历史结果一致，**不是说无 event 的旧数据控制组通过**。

## NVIDIA：原始 RTX5090 对照

已测环境为 nvcc13.0.88、libcudart13.0.96、driver615.71.09，原程序严格检查GPU名称包含5090。用同一类GPU复现：

```bash
export CUDA_VISIBLE_DEVICES='<one target GPU UUID>'
export CUDA_LAUNCH_BLOCKING=0

python3 scripts/build.py cuda --compiler /usr/local/cuda-13.0/bin/nvcc \
  --arch sm_120 \
  --cuda-stub-dir /usr/local/cuda-13.0/targets/x86_64-linux/lib/stubs

# 先做小检查：64位通知、1 MiB、64轮。
python3 scripts/run.py cuda --width 64 --iterations 64 --bytes 1048576

# 再复现两宽度 × 三payload尺寸的历史矩阵，共5000轮。
python3 scripts/run.py cuda --historical-matrix
```

`--cuda-stub-dir` 只参与链接，不能加入运行时 `LD_LIBRARY_PATH`。实际执行需要真实驱动 `libcuda`。没有此目录时，使用实际SDK布局中的stubs，或在系统已有可链接驱动库时省略该参数。

程序把 `cudaStream_t` 转换给兼容context中的CUDA Driver API WRITE。通知和payload是独立mapped pinned allocation。程序故意不在GPU端增加应用fence，也不插入GPU reset WRITE。

如果目标是4090或其他GPU，应在**副本**中明确修改GPU guard，并选择对应的 `sm_*`；这会改变源码hash，新结果须重新记录。不能把现有5090数据标成4090结果。当前CUDA程序只验证Eager kernel→WRITE；本包没有CUDA D2H/Graph独立矩阵。

## AMD：直接 kernel 与严格 D2H

历史环境为锁定ROCm10.1 foundation的stock HIP7.16.26385、R9700/gfx1201。普通SDK安装：

```bash
export HIP_VISIBLE_DEVICES='<one target HIP GPU UUID>'
export MEMOP_EXPECTED_PCI='<matching PCI address, e.g. 0000:c3:00.0>'
export HIP_LAUNCH_BLOCKING=0
export GPU_STREAMOPS_CP_WAIT=0

python3 scripts/build.py hip --compiler /path/to/the/intended/hipcc --arch gfx1201

# 默认只运行Eager：相同二进制分别不加event、加入system-release event。
python3 scripts/run.py hip --width 64 --iterations 64 --bytes 1048576

# 补严格的单次WRITE ready/done往返，CPU输入和GPU输出都检查。
python3 scripts/run.py hip --width 64 --iterations 64 --d2h
```

请替换占位符。历史HIP卡的UUID为 `GPU-ba542171283f7073`、PCI为 `0000:c3:00.0`；这些是历史身份，不要求读者选择同一编号。程序自己校验可见GPU数量和实际PCI。

如果使用Python打包SDK布局，可以让脚本建立局部Clang布局别名：

```bash
BLOG_HIP_SDK=/path/to/site-packages/_rocm_sdk_core
python3 scripts/build.py hip --sdk-root "$BLOG_HIP_SDK" --arch gfx1201
```

这只在本目录 `build/hip/sdk-shim` 创建别名，不改SDK。仍需使用该SDK的正常运行环境及依赖搜索路径。原始精确编译命令在 [build.json](evidence/hip/build.json)，编译器和发行库身份在 [build-environment.json](evidence/hip/build-environment.json)。新二进制的hash可能因工具链、路径或构建不同而变化，脚本会记录实际值。

### 已知ROCr Graph配置才运行Graph矩阵

```bash
python3 scripts/run.py hip --historical-matrix --graphs --rocr-graph-profile --d2h
```

这个选项显式选择已知的ROCr实验配置，并设置 `GPU_ENABLE_PAL=0`；它**不是公共能力查询**。不要在不明后端/PAL上用实际batch调用试探支持。`hipDeviceAttributeCanUseStreamWaitValue` 只声明单项WAIT能力，不能代替batch、capture或Graph能力。旧版本可能无法原生捕获memop；成功返回也要核对节点和真实数据。

完整矩阵为36组kernel测试（3提交模式×2宽度×3尺寸×2种event选择）加8组D2H（4模式×2种event选择），共44个进程。历史正式资格另外有8组smoke及8组控制，均保存在材料中。

原生kernel程序支持：

```text
hip_kernel_publication WIDTH ITERATIONS BYTES MODE mapped|signal none|system|device|default
MODE: eager, batch, capture, capture-batch, graph
```

博客runner默认使用signal通知内存，只选择Eager，Graph选项额外选择capture/graph。`device/default` 控制可直接调用原程序，但它们通过不能用于唯一归因某一条cache操作。

严格D2H程序支持：

```text
hip_d2h_publication MODE 1 ITERATIONS coherent none|release-event|device-event|default-event
MODE: eager, capture-native, capture-explicit, explicit
```

本包只统计单任务、无GPU前置reset WRITE的协议；CPU主线程为每轮重新置位done。

## 如何看结果

| 状态 | 含义 |
|---|---|
| `NO_MISMATCH` / native exit0 | 完成全部轮数，当前测试未见旧数据 |
| `OBSERVED_MISMATCH` / native exit1 | CPU快照或对应结果错误；故意构造的无event控制也保留此状态 |
| `ERROR` / native exit2等 | setup、API、编译/运行条件等错误；不能算通过 |
| `SKIP` / CUDA native exit77 | 所需操作不支持；不能算通过 |
| `TIMEOUT` / native exit124或外层杀进程 | 等待超时，或者触发诊断解锁；不能算通过 |

runner会保存所有case，最后只要有一组不是 `NO_MISMATCH` 就返回非零。因此在受影响R9700上，无event控制导致runner非零是预期的诊断结果，不能修改为“成功”来做绿色统计。

每组包含完整命令、退出码、原始log、实际DSO路径及SHA256和相关环境变量。新的库路径会改变实验对象，不能仅凭 `hipRuntimeGetVersion()` 报出的版本号称它是发行原版。

## 为什么程序最后仍有 stream synchronize

程序先等CPU完成快照及校验，再同步stream。这个同步不会修复已经保存的CPU快照；它用于验证最终结果、保证下一轮重用payload时没有并发写，并完成资源回收。把同步提前到CPU观察之前，会改变被测试的协议。

主线程在CPU确认前不会开始下一轮；通知使用递增epoch而不是一个反复复用的布尔值，payload每轮变化。CPU和外层进程都有超时。D2H中的诊断解锁只用于回收，不会把该轮记为通过。

**不要让 `HIP_LAUNCH_BLOCKING=1` / `CUDA_LAUNCH_BLOCKING=1` 或额外同步意外改变观察时机。** 同样，不在本profile中启用 `GPU_STREAMOPS_CP_WAIT=1`。
