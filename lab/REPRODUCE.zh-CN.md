# 重复运行

[English](REPRODUCE.md) · **简体中文**

先确认设备空闲及共享预约，选择唯一 PCI/UUID。以下是本次使用的入口；重复执行要更换 `--out`，runner 拒绝覆盖既有日志。实际命令也保存在 manifest。

## AMD

```bash
cd /home/zihaomu/zihaomu_workspace/rocm-systems_workspace/doc/hip_cuda_api_semantics/lab
HIP_VISIBLE_DEVICES=4 /home/zihaomu/zihaomu_workspace/rocm10-launch.sh \
  python -u scripts/run_suite.py \
    --backend hip --compiler /opt/venv/bin/hipcc --arch gfx1201 \
    --pci 0000:e3:00.0 --out runs/my-new-run/amd --only all
```

这里 4 是 **KFD discovery ordinal**，对应 PCI `0000:e3:00.0`，不是 PCI 排序的 SMI index；后者为 7。程序实际 PCI 不符会在任何测试 kernel 运行前退出。

公共 launcher 核对固定 image/profile。pip SDK 若缺少编译发现路径和无版本开发链接，runner 只在输出目录下建立 `sdk/` symlink overlay；实际加载库仍为锁定 package。不要修改宿主 SDK 或用另一个 HIP runtime 冒充这个环境。

## NVIDIA

将本 lab 的 `src/`、`scripts/` 复制到远端自己的新目录，再在远端执行：

```bash
cd /home/zihaomu/hip-cuda-api-semantics-lab-20261126
CUDA_VISIBLE_DEVICES=GPU-5864d26e-25e9-041f-2901-2745fccf5e30 \
LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 \
python3 -u scripts/run_suite.py \
  --backend cuda --compiler /usr/local/cuda-13.4/bin/nvcc --arch sm_120 \
  --pci 0000:81:00.0 --out runs/my-new-run --only all
```

实际 SSH 入口为 `nvidia-5090x2`。不是使用十月归档的 CUDA 13.0 二进制；不要混用结果版本。

`--only D03` 可单独复核 WAIT 比较；支持 D01–D08 的逗号分隔选择。`--only smoke` 将发布轮数减为 10，并减少部分配置，不能替代正式矩阵。

## 不用 GPU 的结果审计

```bash
python3 scripts/summarize.py runs/20261126-initial
```

审计检查四个正式 manifest 的源码快照、二进制和全部日志 hash，比较两端同源性，分开统计自然 WAIT 与解锁，以及解析 LLVM IR / PTX。它不运行 GPU，也不能把单机观察升级为跨硬件规范保证。

每个进程最长 30 秒；WAIT 在提交前启动 CPU responder 并预热 completion kernel，100 ms 后诊断解锁，再保留 2 秒回收窗口；publication 的 CPU observer 也有停止标记和超时。runner 收到 SIGTERM 时会清理自己的子进程组。不得设置 `GPU_STREAMOPS_CP_WAIT=1`。
