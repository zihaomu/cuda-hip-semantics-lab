# CUDA 用户的 HIP 移植示例

[English](README.md) · **简体中文**

选一行与你的 CUDA 调用吻合的用法。第一列跳到博客里的 HIP 代码，最后一列说明本次实际验证了哪一部分。12 月 3 日验证使用原包 R9700 / ROCm 10.1 / HIP 7.16.26385。快速除法另有 RTX 5090 / CUDA 13.4.92 原生参照。11 月 26 日两端原始 API 的测量可在[第一轮](../lab/RESULTS.zh-CN.md)与[第二轮](../lab/ADDITIONAL_RESULTS.zh-CN.md)核对。

| CUDA 用法 | HIP 中保留这一行为的做法 | 验证范围 |
|---|---|---|
| [D01 · 默认 WRITE 发布数据](../blog.zh-CN.md#d01) | 同 stream 的 producer → system-release event → signal WRITE，CPU acquire 读 ready 后消费 | 本次 eager WRITE64 逐字检查 32 轮 × 1 MiB，错误 0；此前有独立 CPU observer 的 WRITE32 和历史 Graph 验证 |
| [D02 · 全字相等 WAIT](../blog.zh-CN.md#d02) | 用 8 字节 signal allocation，匹配通知宽度，EQ 传全位 mask | 本次 WAIT64 后续 kernel 写回正确；此前还测了 32 位和局部掩码对照 |
| [D03 · 按回绕序号等待](../blog.zh-CN.md#d03) | CPU 拥有序号时，按无符号差值最高位判定，锁存阈值到独占信号，stream 等 EQ(1) | 检查 32/64 位正反回绕，在 64 位序号从 max 跳到 1 时完成阈值 0 的消费；外部设备 producer 需另建协议 |
| [D04 · event 的使用者与范围](../blog.zh-CN.md#d04) | GPU 等 GPU 用 record/wait；向 CPU 发布指定 release scope；capture 要保留 event 节点 | 本次 eager 显式 system release；Graph 引用既有程序与记录 |
| [D05 · 异步传输并复用 host buffer](../blog.zh-CN.md#d05) | pinned staging 加同 stream 拷贝，完成后再复用 | pinned H2D、D2H 往返，CPU 检查有效区和两端哨兵 |
| [D06 · warp32 ballot / shuffle](../blog.zh-CN.md#d06) | 64 位参与 mask，按逻辑 32-lane 组提取 ballot，shuffle 显式传 width 32 | 64 个线程，两个逻辑组使用不同谓词，逐 lane 检查 ballot、active、popcount 和广播。实际 wave32 |
| [D07 · launch bounds](../blog.zh-CN.md#d07) | 先保留线程上限；按目标配置换算/调第二参数，查询实际 kernel 的理论驻留 | 单参数 kernel 运行正确，64 线程配置查询为 32 个 active blocks/MP；此前保存了双参数的 LLVM IR 和 PTX |
| [D08 · CachePreferShared](../blog.zh-CN.md#d08) | 可选偏好省去；需要组内复用时显式使用 shared/LDS 与 block 屏障 | kernel 读取其他 lane 填入的 LDS 数据；硬件缓存分区和吞吐没有对应测量 |
| [D09 · 对设备子缓冲区做 Memset](../blog.zh-CN.md#d09) | 在原 stream 用 hipMemsetAsync 指定原字节数 | 偏移 16、填充 4096 字节、两端各 16 个保护字节均正确；此前另测默认 stream 的 host 返回状态 |
| [D10 · 忙 stream 的异步回收](../blog.zh-CN.md#d10) | retire 转交独占句柄，主循环 collect，退出时 drain | 首次 collect 为 NotReady，回收后读到 GPU 写入的 71 |
| [D11 · 最后一次使用后 Free](../blog.zh-CN.md#d11) | 支持池时在同 stream 分配和释放；跨 stream 显式建立依赖 | 本机走内存池分支，D2H 完成后检查全部字节；无池分支和多 stream 为移植说明 |
| [D12 · 控制 printf FIFO 容量](../blog.zh-CN.md#d12) | 处理 UnsupportedLimit；可预分配有界记录，由 host 格式化 | 查询返回 215；读取 7 条记录，第 8 个哨兵未动。原生 printf 格式与顺序另行处理 |
| [D13 · host 指针的 device alias](../blog.zh-CN.md#d13) | 显式 mapped 分配 + hipHostGetDevicePointer；普通 pageable 输入可走 staging | 经 alias 写入，CPU 读回；未测试任意 malloc 地址的 GPU 解引用 |
| [D14 · 强制动态 shared-memory 上限](../blog.zh-CN.md#d14) | setter 检查错误，统一 launcher 再检查应用上限 | 上限 1024，512 字节输出 46；2048 被应用拒绝，输出保持哨兵值 |
| [D15 · 高、中、低优先级](../blog.zh-CN.md#d15) | 查询本机 greatest/least，按角色建流，顺序要求用 event | 三个角色创建和读回符合本机范围 [-1, 1]；未测调度抢占或延迟 |
| [D16 · 快速除法的数值边界](../blog.zh-CN.md#d16) | 普通商用 `/`；依赖 CUDA 极大分母特例时用 fast_divide_large_y | 56 组同源输入，39 组位型相同，17 组均为 NaN 但位型不同 |

## 编译和复现

下载本目录中的 [examples.hip](examples.hip)、[recipes.hpp](recipes.hpp)、[divide_probe.cu](divide_probe.cu)、[divide.hpp](divide.hpp) 与 [verify.py](verify.py)。前两份是独立的 HIP 示例，后两份数值源码对同一组输入分别执行 HIP 迁移函数和 CUDA 原生 intrinsic。标准 Linux HIP SDK 可以直接构建示例。下面的 GPU 序号、架构与 PCI 地址应替换成自己机器的实际值，程序会在启动 kernel 前核验单卡及 PCI。

```bash
hipcc -std=c++17 -O2 -pthread --offload-arch=gfx1201 examples.hip -o hip-examples
HIP_VISIBLE_DEVICES=1 timeout 35s ./hip-examples 0000:43:00.0
```

本工作区的打包 SDK 使用以下命令。输出目录须为新目录。两台机器分别执行，之后把 CUDA 的输出目录复制到对照机器。

```bash
# R9700，在本目录内
HIP_VISIBLE_DEVICES=1 /home/zihaomu/zihaomu_workspace/rocm10-launch.sh \
  python -u verify.py hip /opt/venv/bin/hipcc gfx1201 0000:43:00.0 my-hip

# RTX 5090，在已复制本目录源码的机器上
CUDA_VISIBLE_DEVICES=GPU-5864d26e-25e9-041f-2901-2745fccf5e30 \
LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 \
  python3 verify.py cuda /usr/local/cuda-13.4/bin/nvcc sm_120 0000:81:00.0 my-cuda

# 汇总两边的原始结果。除 NaN 外逐位比较，也会区分 +0 和 -0。
python3 compare_divide.py my-hip/divide_probe.log my-cuda/divide_probe.log
```

完整 HIP 程序中的 `HIP(call)`、`require(...)` 在错误时退出，适合独立复现。集成服务时，将错误返回给资源所有者并安排回收。WAIT 示例先启动可独立推进的 CPU 生产者，执行脚本给整个进程设置 35 秒超时。移植函数的单槽所有权、收敛分组和 kernel 输入尺寸都标在代码与对应段落里。

## 本次证据

- [R9700 输出](results/hip/examples.log)、[构建命令、库与源码 SHA256](results/hip/manifest.json)及[运行环境记录](results/foundation.json)。
- [RTX 5090 输入与位型输出](results/cuda/divide_probe.log)、[命令与 DSO SHA256](results/cuda/manifest.json)、[R9700 对应位型](results/hip/divide_probe.log)和[逐项比较汇总](results/divide-comparison.json)。
- HIP 第一次构建遇到 pip SDK 缺少未版本化的链接名，链接阶段退出。复现脚本随后在临时目录为同一 DSO 建立链接，正式构建与运行成功。[第一次构建日志](results/hip-sdk-link-attempt/build-divide_probe.log)
