# CUDA 与 HIP：接口映射之外的语义差异

[English](blog.md) · **简体中文**

2026-12-03 移植示例版 · 差异对照采集于 11 月 26 日，示例验证见文末

把 CUDA 程序移植到 HIP，最容易看见的变化往往是名字：头文件换成 `hip/hip_runtime.h`，`cudaMalloc` 换成 `hipMalloc`，stream、event 和 kernel 的调用形式也很熟悉。AMD 的 HIPIFY 还提供了[官方 API 对应表][mapping-runtime]，帮助开发者完成这一步。

这些工具解决了大量实际工作。但接口名称能够对应、代码能够编译，只能回答移植过程中的一部分问题。

函数返回时，GPU 是否已经完成任务？setter 返回成功后，限制会不会在发射时被强制检查？同名的快速数学函数，在相同输入下会不会得到相同的特殊值？这些问题都需要继续查契约、看条件、做验证。

我们在一张 Radeon AI PRO R9700 和一张 GeForce RTX 5090 上，针对这些问题设计了两轮、16 个主题的最小实验。实际结果表明：**CUDA 与 HIP 的名称映射，不能被直接当成全部可观察行为等价的证明。** 其中有文档明确允许的差异、有设备能力不同，也有需要进一步澄清的文档与实现边界。

## 我们比较了什么

后续核查覆盖 HIPIFY 10.1 的 13 张官方表。举一个和同步无关、只需一行代码的例子：对精确可表示的 half 值 `1.5`，`__half2int_rn(h)` 在 RTX 5090 上返回 `2`，在 R9700 上返回 `1`。如果程序需要 ties-to-even，在 HIP 设备端可以写 `__float2int_rn(__half2float(h))`。half 能精确扩展成 float。这种写法在所有 63,488 个有限 half 位型上都与原生 CUDA 和独立整数舍入参考一致。[舍入实验与全部接口对照](full_audit/README.zh-CN.md)

| 项目 | AMD 环境 | NVIDIA 环境 |
|---|---|---|
| GPU | Radeon AI PRO R9700，gfx1201 | GeForce RTX 5090，sm_120 |
| 软件栈 | ROCm 10.1，HIP 7.16.26385 | CUDA Toolkit 13.4.92 |
| 编译器 | AMD clang 24 | nvcc 13.4.92 |
| 运行方式 | 隔离环境中的原包 HIP，无候选库补丁 | 单卡隔离选择，CUDA Driver + Runtime |
| 本轮实际 warpSize | 32 | 32 |

本文的数值和行为观察属于这两个环境。引用的官方资料主要固定到 HIP `docs-10.1.0` 与 CUDA `archive/13.0.0`；**文档版本和实际 CUDA 13.4 工具链分别标注**，不把这组实验称为所有版本或“最新主线”的统一结论。

实验保留了命令、源码快照、二进制 SHA256、实际加载的 HIP/CUDA DSO 路径及 hash，以及原始退出码。我们还检查最终数据，避免只靠 API 返回成功或一段计时就宣布通过。完整材料见[第一轮报告](lab/RESULTS.zh-CN.md)、[第二轮报告](lab/ADDITIONAL_RESULTS.zh-CN.md)及[复现入口](lab/REPRODUCE.zh-CN.md)。

从 CUDA 迁移时，可以按案例编号找代码。下文的 `HIP(call)` 会检查返回码，调用失败时停止示例。文中节选沿用完整程序的变量名。读者可以先编译示例，再把对应片段放进自己的 stream、分配器或 kernel 提交路径。[16 项移植索引与运行命令](porting/README.zh-CN.md) · [HIP 完整程序](porting/examples.hip) · [可复用函数](porting/recipes.hpp)

## 同名的快速除法，可以分别得到 1 和 0

先看一个与 stream 通知、CPU/GPU 内存交接都无关的例子：

```cpp
__global__ void probe(const float* x, const float* y,
                      float* fast_result, float* ordinary_result) {
    fast_result[0] = __fdividef(x[0], y[0]);
    ordinary_result[0] = x[0] / y[0];
}
```

`__fdividef` 在两边同名，执行快速近似除法。为了避免用编译期常量替代实际设备计算，输入从 device buffer 读取。我们没有开启全局 fast-math，并用普通 `/` 作为同一 kernel 内的对照。

| 输入 | HIP 的 `__fdividef` | CUDA 的 `__fdividef` | 本轮两端普通 `/` |
|---|---:|---:|---:|
| `1 / 3` | 相同位型 | 相同位型 | 相同位型 |
| **`2^127 / 2^127`** | **1** | **0** | **1** |
| `1 / 2^127` | `2^-127` | **0** | `2^-127` |
| `infinity / 2^127` | infinity | NaN | infinity |

如果只按实数除法理解，第二行的 0 很容易被判断成错误。但 [CUDA 的快速 intrinsic 文档][cuda-fast-divide]明确列出了极大分母区间的特殊行为：当有限分子对应的分母绝对值落在 `2^126` 与 `2^128` 之间时，这个快速函数可以给出这里观察到的 0；无限分子的相关情况则为 NaN。

因此，这个实验不能被包装成 CUDA 的计算 bug。它展示的是：**同名快速函数的数值边界不能靠普通算术直觉补全。** HIP 在这些输入上与普通除法相同，也不证明 HIP 在全部快速数学函数和输入范围上都更准确。

对移植者来说，数值资格检查应该包含输入范围、极值、subnormal 和 NaN，区分普通运算与快速 intrinsic。两端结果不同之后，应先判断这种不同是否在各自的契约范围内，再讨论容差、替代实现或修复。

这比只测几个处于正常范围的小数，更容易发现应用原本没有写明的假设。

<a id="d16"></a>

**D16 · 移植时先选数值目标。** 如果算法需要普通浮点商，例如输入的量纲决定了 `2^127 / 2^127` 应得到 1，两端都用 `float q = x / y;`，并固定编译选项，本例使用 `-O2`、关闭全局 fast-math。若 CUDA 基准有意依赖快速除法在极大有限分母上的行为，则 HIP 端可以这样写（设备代码）。

```cpp
#include <hip/hip_runtime.h>
#include "divide.hpp"
__global__ void divide_one(const float* x, const float* y, float* out) {
    out[0] = fast_divide_large_y(x[0], y[0]);  // 对应 CUDA 的 __fdividef(x[0], y[0])
}
```

这个函数用 binary32 位型判断严格区间 `2^126 < |y| < +∞`。分子有限时用两输入的符号位异或生成带符号的零；分子无限或为 NaN 时返回 NaN；其他分母交给 HIP 的快速除法。若调用方读取 NaN 的 payload，或要求整个输入域逐位一致，还需要另外定义数值策略。移植测试同时放入了恰好等于下界的值和它的下一个可表示值。与 5090 的原生结果对照，56 项中 39 项位型相同（包括有符号零），其余 17 项两端都为 NaN，位型不同。[HIP 函数](porting/divide.hpp) · [CUDA 原生 intrinsic 与 HIP 共用的输入](porting/divide_probe.cu) · [CUDA 数学文档][cuda-fast-divide]

## 都叫 StreamDestroy，host 等待行为却不同

再看生命周期接口：

```cpp
// 两个后端中各自对应的操作
cudaStreamDestroy(cuda_stream);
hipStreamDestroy(hip_stream);
```

表面上，它们都在销毁一个 stream。我们在各自的 nonblocking stream 中，先排一个约 30 ms 的有界延迟 kernel，再排真实数据写入和完成 event，然后计 destroy 的 host 用时。event 在这里仅用于观察任务完成状态，不参与任何 memop 通知协议。

| 本轮观察 | HIP / R9700 | CUDA / RTX 5090 |
|---|---:|---:|
| destroy 的 host 用时 | **25.22 ms** | **3.51 µs** |
| destroy 返回后，完成 event 是否就绪 | 是 | 否 |
| 随后等任务完成，检查实际输出 | 正确 | 正确 |

这组 destroy 是一次独立场景观察，预先排入的延迟用于区分“等待”与“提前返回”。实际时长受 GPU 时钟等条件影响，不能把这张表当成延迟分布或两个 destroy 实现的纯调用开销跑分。

两边的官方说明也不同：[CUDA][cuda-stream]描述 stream 中仍有工作时立即返回，资源在工作完成后回收；[HIP][hip-stream]允许等待队列中的命令完成后再销毁。本轮观察分别落在这些描述范围内。

这会影响应用结构。依赖异步销毁维持 CPU/GPU 重叠的程序，迁移后可能多出 host 等待；把 destroy 返回误当作通用完成条件，又可能在 CUDA 上过早处理依赖资源。

如果应用需要“此处 host 必须等工作完成”，就应建立明确的同步条件。若需要低延迟的资源回收，也应单独验证相应版本和后端的生命周期行为。仅替换函数名前缀，无法替应用回答这些问题。

<a id="d10"></a>

**D10 · 前台放弃 stream 的所有权，但 CPU 要继续做事。** 把 CUDA 中“提交最后一项工作，随即 `cudaStreamDestroy(s)`”拆成两个调用。HIP 端在最后一次提交后记录 event，把 stream 和 event 交给一个待回收对象；主循环可继续处理其他工作。

```cpp
RetiredStream ticket;
HIP(retire(s, ticket));                  // 成功后 s 被清空，保留 ticket 和缓冲区
// 在后续主循环迭代中执行；NotReady 就保留 ticket，继续做其他工作。
if (ticket.done) {
    auto rc = collect(ticket);
    if (rc != hipErrorNotReady) HIP(rc);
}
// ……
// 仅在应用退出、必须收回所有资源时等待仍在途的 ticket。
if (ticket.done) HIP(collect(ticket, /*drain=*/true));
```

这适用于普通、独占、结束提交的 stream，由同一设备的 host 所有者管理。多个在途 stream 应各有一个 ticket，连同相关 buffer 的所有者保存到完成。关键路径省掉了对在途 GPU 工作的显式等待，event 的创建和提交仍有开销。若原意就是等到结果可用，直接 `HIP(hipStreamSynchronize(s)); HIP(hipStreamDestroy(s));` 更简单。[完整的 retire / collect 实现](porting/recipes.hpp) · [HIP stream 生命周期][hip-stream]

## Memset 的指针只是加了一个偏移，host 行为也会变化

这个例子来自更普通的内存填充。假设应用先分配一块 device memory，再把其中一段交给子分配器或临时缓冲区：

```cpp
// 分别在 CUDA 与 HIP 程序中执行
cudaMemset(static_cast<unsigned char*>(cuda_base) + 16, 0xab, 4096);
hipMemset(static_cast<unsigned char*>(hip_base) + 16, 0xab, 4096);
```

我们在默认 stream 中先排有界延迟，再调用 Memset；分别测试基址、偏移 1 字节和偏移 16 字节。每组重复三次，记录 API host 耗时和返回时的 stream 状态，最后逐字节检查填充内容。

| 地址与接口 | HIP：host 用时中位数 / 返回时状态 | CUDA：host 用时中位数 / 返回时状态 |
|---|---|---|
| `Memset(base, …)` | 9.03 µs / 未完成 | 3.74 µs / 未完成 |
| `Memset(base+1, …)` | **22.02 ms / 已完成** | **3.42 µs / 未完成** |
| `Memset(base+16, …)` | **22.03 ms / 已完成** | **3.47 µs / 未完成** |
| 对应地址的 `MemsetAsync` | 都提前返回 | 都提前返回 |

所有数据检查都正确。差异出现在 host 是否等待了前序工作。16 字节偏移的结果也说明，单用“起始地址未对齐”不足以解释这组观察。

[CUDA 的同步行为说明][cuda-sync]区分 device-memory memset 与 host memory 等条件。[HIP 对应函数页][hip-memory]没有把这里观察到的基址与内部偏移行为充分展开。我们把它作为当前实现的可观察差异保留，不直接断言额外阻塞违反了 HIP 规范。

对使用内存池、子分配器或 tensor view 的程序，这类差异尤其值得检查：应用往往不掌握底层分配的原始基址，却可能承担由指针条件引入的等待。某次运行的数据完全正确，也不代表原来的并行结构保持不变。

本轮显式 Async 对照避开了这组阻塞；使用它时，应用仍需维护正确的 stream 顺序和缓冲区生命周期。

<a id="d09"></a>

**D09 · 保留子缓冲区字节和原来的 stream 顺序。** 对上例的普通 device allocation，CUDA 原调用使用默认 stream，HIP 可写成下面一行。若调用方已把所有依赖放进一个显式 stream，就传那个 stream。

```cpp
HIP(hipMemsetAsync(static_cast<unsigned char*>(base) + 16, 0xab, 4096, 0));
```

要求 `base` 至少有 `16 + 4096` 个有效字节。最后一个参数按程序原有的默认 stream 模式选择，使用 per-thread default stream 的程序需保留该模式。之后在同一 stream 排入消费者即可；跨 stream 用 event 建立依赖；CPU 读取或回收前等待最后一次使用完成。示例还检查了填充范围左右各 16 字节的哨兵值。[完整的偏移清零与拷回](porting/examples.hip) · [HIP memory API][hip-memory]

## setter 成功、getter 读回，也不一定意味着同样的校验

许多程序会设置 kernel 属性，再通过 getter 确认配置。这看起来比仅检查返回码更稳妥，但还需要核对属性究竟如何约束后续操作。

我们对一个使用动态 shared memory 的 kernel，分别执行：

```cpp
cudaFuncSetAttribute(cuda_kernel,
                     cudaFuncAttributeMaxDynamicSharedMemorySize, 1024);

hipFuncSetAttribute(hip_kernel,
                    hipFuncAttributeMaxDynamicSharedMemorySize, 1024);
```

两边 setter 都成功，getter 都报告 1024 字节。随后分别请求 512 字节和 2048 字节动态 shared memory：

| 操作 | HIP / R9700 | CUDA / RTX 5090 |
|---|---|---|
| 发射 512 字节配置 | 成功，输出正确 | 成功，输出正确 |
| 发射 2048 字节配置 | **成功，输出正确** | **发射被拒绝，invalid argument** |

成功运行的 kernel 会写 shared memory 的首尾字节，再把结果写回；没有只检查节点数或 API 返回码。2048 字节也没有越过所测 GPU 的物理 shared-memory 容量。

[CUDA 文档][cuda-execution]将该属性描述为请求的最大动态 shared-memory 大小。[HIP 这组枚举的文档][hip-enums]则包含 AMD 上部分提示与控制可能被忽略的警告。这个警告也是为什么我们没有把上述观察直接定性为 HIP bug。

它对移植者的提醒更具体：**配置成功、配置值可读回，与某个后续非法配置一定被拒绝，是不同层面的行为。** 如果应用依赖某个属性充当强制边界，就需要验证这个边界，或在应用提交路径中明确检查，而不能只验证 setter/getter。

<a id="d14"></a>

**D14 · 把应用要求的上限放到实际提交入口。** CUDA 的调用方如果依赖“超过 1 KiB 就拒绝”，应让所有 HIP 发射点经过同一个 launcher。保留 setter 及其错误检查，特别是在确实需要申请设备资源时。下面的 1 KiB 是这个 kernel 的应用配置。

```cpp
constexpr unsigned shared_cap = 1024;
// ... 初始化时以 shared_cap 调用 hipFuncSetAttribute ...
hipError_t launch_shared(hipStream_t s, unsigned* out, size_t bytes) {
    if (bytes < 2 || bytes > shared_cap) return hipErrorInvalidValue;
    sample_shared<<<1, 1, bytes, s>>>(out, static_cast<unsigned>(bytes));
    return hipGetLastError();
}
```

下界 2 来自这个 kernel 要分别写首尾字节。合法请求仍受设备实际资源限制，调用方还要在完成点检查异步执行错误。可变配置应随 kernel 和设备保存，同样用于校验 Graph 节点创建和更新。示例先验证 512 字节得到 46，再验证 2048 字节被拒绝且输出哨兵未动。[完整的发射入口](porting/recipes.hpp) · [调用与断言](porting/examples.hip)

## 更小的类型和单位差异，同样会进入程序逻辑

前面的例子涉及 host 时机、数值和配置。还有一些变化更直接地体现在类型和参数单位上。

| 对应项 | 文档与本轮证据 | 移植时需要注意 |
|---|---|---|
| `__ballot_sync`、`__activemask` | 两张卡实际都是 wave32，但 HIP 返回类型为 **8 字节**、CUDA 为 **4 字节** | 使用匹配的 mask 类型、位移和 popcount |
| `__shfl_sync` 的默认 width | 两边默认都是 `warpSize`；本轮两张卡分组行为相同 | 不能由 wave32 结果推断 wave64；也不能把所有 AMD 都当成 wave64 |
| `__launch_bounds__(256, 2)` 的第二参数 | AMD LLVM IR 为 `waves-per-eu=2`，CUDA PTX 为 `minnctapersm 2` | 一边是每 execution unit 的 warp 数，一边是每 SM 的 block 数 |

ballot 类型与 shuffle 条件可对照 [HIP 语言扩展][hip-language]。launch-bounds 的换算要求在 AMD [移植指南][hip-porting]中有明确说明；本轮也保留了对应的 [LLVM IR](lab/runs/20261126-initial/amd-formal/bounds.ll) 和 [PTX](lab/runs/20261126-initial/nvidia-remote/formal/bounds.ptx)。

这些差异不意味着简单 kernel 一定产生错误。我们测试的 launch-bounds 变体输出都正确，也没有因为这个小 kernel 的寄存器数不变，就声称属性对复杂 kernel 没有性能影响。这里能确认的是单位和表示，成本需要另外测量。

<a id="d06"></a>

**D06 · 保留 CUDA 的 32-lane 投票与广播。** CUDA 代码 `__ballot_sync(0xffffffffu, pred)`、`__shfl_sync(0xffffffffu, value, 0)` 常配合每 32 个线程一份的掩码使用。下面是 HIP 针对**一维 block、完整且收敛的 32-lane 分组**的实现。

```cpp
const unsigned long long participants = __activemask();
const unsigned base = (threadIdx.x % warpSize) & ~31u;
const auto wave_votes = __ballot_sync(participants, pred);
const unsigned votes32 = static_cast<unsigned>(wave_votes >> base);
const unsigned count = __popc(votes32);
const auto first = __shfl_sync(participants, value, 0, 32);
```

在 wave64 上，后半组先移位再取低 32 位；在 wave32 上，移位量为零。算法如果确实要整 wave 的投票，则保留 64 位结果，使用 `__popcll(wave_votes)`。CUDA 源码若使用部分参与掩码，移植时要把原逻辑成员映射到相应的物理 lane，并让掩码点名的线程执行同一调用，shuffle 的源 lane 也须参与。上例覆盖完整分组，实机验证范围为 wave32。[vote32 函数](porting/recipes.hpp) · [HIP warp 内建函数][hip-language]

<a id="d07"></a>

**D07 · 保留正确的 launch 上限，然后调 occupancy。** 从 CUDA 的 `__launch_bounds__(256, 2)` 起步时，功能移植可以先写单参数版本。kernel 仍限制每个 block 的最大线程数，第二个参数原本表达的调优目标要在 AMD 目标上另行设定。

```cpp
__global__ __launch_bounds__(256) void group_example(/* 原 kernel 参数 */);
// 实际 block 为 64、动态 LDS 为 0 时，查询该编译产物的理论驻留 block 数。
int blocks;
HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, group_example, 64, 0));
```

确实需要移植原调优提示时，AMD 指南按目标配置给出换算，例如 **WGP 模式、wave32** 下，`(2 * 256) / (32 * 4) = 4`，可从 `__launch_bounds__(256, 4)` 开始测。CU 模式使用指南给出的另一公式。查询时传真实 block 大小和动态 LDS，最后用真实 kernel 的吞吐、寄存器与溢出情况决定。不同架构的实际并发度仍由资源和调度决定。[完整 kernel 和 occupancy 查询](porting/examples.hip) · [AMD 移植指南][hip-porting]

## 同样叫“等待到大于等于”，回绕时也要核对

API 的比较规则本身也可能影响协议。CUDA Driver 的 `cuStreamWaitValue*` 与 HIP 的 `hipStreamWaitValue*` 有官方对应，但并非参数和边界全部相同。

HIP 有独立 mask 参数；[CUDA WAIT][cuda-memop]则没有这个参数。我们用 `current=0xA5000007`、`target=7` 测 EQ：HIP 取低 8 位后自然满足，CUDA 全字 EQ 仍等待。后者在诊断改写为 7 后才收尾，不能把解锁后的完成算成原条件自然满足。

GTE 的回绕规则更容易被应用忽略。[CUDA 文档][cuda-memop]明确采用差值回绕后再作有符号判断的循环比较；[HIP 页面][hip-memop]展示掩码后的大小比较。本轮 32 位和 64 位观察一致：

| current / target，max 为该宽度全位 1 | HIP | CUDA |
|---|---|---|
| `8 / 7` | 自然完成 | 自然完成 |
| `6 / 7` | 等待 | 等待 |
| **`0 / max`** | **等待** | **自然完成** |
| **`max / 0`** | **自然完成** | **等待** |

这里的等待指观察窗口内未完成，之后都通过独立 CPU responder 解锁并回收。原始结果分别记录自然完成、诊断解锁和最终收尾。

对于循环序号，普通无符号 `>=` 与循环 GTE 不能随意互换。协议要写明回绕和最大在途距离。这是与通知前数据发布不同的一类正确性问题，添加一个 fence 不能替应用修正比较算法。

<a id="d02"></a>

**D02 · CUDA 的整字相等用 HIP 的全位 EQ。** 单独申请一个信号槽，生产者和等待者使用同一位宽。下面的 API 需要设备支持 stream WAIT，可通过 `hipDeviceAttributeCanUseStreamWaitValue` 查询。生产者须能独立推进，持有值直到消费者确认，尤其要避免覆盖掉尚未观察到的 EQ 值。

```cpp
void* signal;
HIP(hipExtMallocWithFlags(&signal, sizeof(uint64_t), hipMallocSignalMemory));
__atomic_store_n(static_cast<uint64_t*>(signal), uint64_t{0}, __ATOMIC_RELEASE);
// 先启动独立生产者，由它发布 target，再排入可能等待的操作。
HIP(hipStreamWaitValue64(s, signal, target, hipStreamWaitValueEq, UINT64_MAX));
// 消费者完成后才允许复用槽或 hipFree(signal)。
```

对应 `cuStreamWaitValue32(..., CU_STREAM_WAIT_VALUE_EQ)` 时仍分配 8 字节信号槽，通过 32 位访问初始化和发布，调用 `hipStreamWaitValue32(..., hipStreamWaitValueEq, UINT32_MAX)`。只比较低 8 位时才显式传 `0xff`。[完整的 producer 与 WAIT](porting/examples.hip) · [HIP WAIT][hip-memop]

<a id="d03"></a>

**D03 · CUDA 的循环 GTE 要保留比较规则。** 若两计数处于同一不回绕区间，且差距小于半个计数空间，可直接使用 HIP 的全位 GTE。如果主机拥有序号、可能跳号和回绕，可把“是否达到阈值”交给 CPU 生产者，把判断结果锁存在每个等待者独占的信号槽，GPU 只等 EQ(1)。

```cpp
// U 是 uint32_t 或 uint64_t。减法在原宽度回绕，最高位为 0 即达到。
if (reached_cyclic(current, target))
    __atomic_store_n(signal, uint64_t{1}, __ATOMIC_RELEASE);
// GPU stream，signal 为已初始化为 0 的独占 uint64_t 信号槽
HIP(hipStreamWaitValue64(s, signal, 1, hipStreamWaitValueEq, UINT64_MAX));
```

同一个 CPU 生产者在注册等待时检查一次当前值，随后每次更新都检查，达到后一直保留 1 至消费者完成。若注册与更新来自不同线程，需要用同一把锁或等价协议防止漏掉更新。例子用 `target=0`，从 `UINT64_MAX` 跳到 1，验证消费者能继续。半空间处的比较判为未达到；把序号解释为时间先后还要求在途距离小于半空间。若原计数由无法改动的 GPU、NIC 或外部设备写入，则这个 CPU 生产者方案不适用，需要该生产者参与新的交接协议。[比较与发布实现](porting/recipes.hpp) · [CUDA WAIT 的循环比较][cuda-memop]

## 原来的通知可见性问题，只是更大图景中的一个案例

我们的调查起点是 FreeToken 的 CPU/GPU 混合计算：GPU 先生产数据，再写 ready；CPU 看到 ready 后读取数据。这个用法要求的不只是通知变量可见，还包括通知前的数据已经按需要发布。

在 11 月 26 日的独立 eager 实验中，1 MiB mapped/coherent payload 的 kernel→默认 WRITE，R9700 的 32/64 位通知各有 300/300 次快照不符，5090 对照各为 0/300；同步后数据均正确。通知前加入明确 event 操作的对照通过，关闭 system fence 的对照又出现旧数据。此次单次 1 MiB D2H 变体两端都通过，不能与历史多次 D2H 或 Graph 协议混写。

CUDA 对正常 WRITE 的前置 stream 范围 fence，在 [WRITE flags 文档][cuda-write-flags]中有说明；所核对的 HIP 对应页描述前序命令执行完成后的顺序，没有给出同等表述。名称映射与实验差异，仍不足以单独证明某层违反已有 HIP 契约。

应用最终采用了显式交接方案。库层提案的讨论和关闭记录保留在[原博客](case-studies/stream-memop/blog.zh-CN.md)与[memop 专题](memop_publication.zh-CN.md)。本文不重新判定固件、driver 或 CLR 的唯一责任，而是把这个经历放回更一般的移植问题：应用依赖的保证，需要明确写出来。

<a id="d01"></a>
<a id="d04"></a>

**D01 / D04 · 保留“CPU 看到 ready 即可消费数据”。** 从 CUDA 的 `producer → cuStreamWriteValue64(default)` 迁移，先把 payload 放在 CPU 可读、GPU 可写的内存，把 ready 放在独立 signal allocation。对下例的 mapped/coherent payload，在同一 HIP stream 的最后一个 producer 和通知之间记录带 system release 的 event。CPU 端按相同位宽 acquire 读通知。

```cpp
// 每个在途槽初始化一次。host_payload / gpu_alias 指向同一分配。
HIP(hipHostMalloc(&host_payload, bytes, hipHostMallocMapped | hipHostMallocCoherent));
HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu_alias), host_payload, 0));
HIP(hipExtMallocWithFlags(&signal, sizeof(uint64_t), hipMallocSignalMemory));
HIP(hipEventCreateWithFlags(&release, hipEventDisableTiming | hipEventReleaseToSystem));
auto* ready = static_cast<uint64_t*>(signal);
__atomic_store_n(ready, uint64_t{0}, __ATOMIC_RELEASE);

// Eager，同一 s；epoch 从 1 开始
write_epoch<<<grid, block, 0, s>>>(gpu_alias, epoch);
HIP(hipGetLastError());
HIP(hipEventRecord(release, s));
HIP(hipStreamWriteValue64(s, ready, epoch, hipStreamWriteValueDefault));
// CPU：__atomic_load_n(ready, __ATOMIC_ACQUIRE) == epoch 后读取 host_payload
```

32 位通知换成 `hipStreamWriteValue32` 和 32 位 host 原子读写，分配仍为 8 字节。若 producer 是 D2H，把同 stream 的 `hipMemcpyAsync(host_payload, device_src, bytes, hipMemcpyDeviceToHost, s)` 放在 record 前。跨 stream 的 producer 先用显式依赖汇入发布 stream。生产者等 CPU 消费确认再覆盖数据；保留 event 和两个分配直到最后一次使用完成。初始化若因目标不支持而失败，直接处理错误，能容许 host 等待时也可在交接点 `hipStreamSynchronize(s)` 后读取。

原代码若在 **Graph** 中反复发布，capture 里把上面的 record 改为 `hipEventRecordWithFlags(release, s, hipEventRecordExternal)`；显式构图用 `hipGraphAddEventRecordNode`，其依赖边为 producer → record → WRITE。event 和分配必须跨 replay 存活，并发的槽各有自己的对象。单独在某个线程插入 `__threadfence_system()` 不能建立这些跨 producer 的依赖。[本次 eager 完整示例](porting/examples.hip) · [含 capture 和显式 Graph 的历史完整程序](case-studies/stream-memop/code/strict-kernel-event.cpp) · [HIP coherence 指南](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html) · [HIP event flags](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html)

如果 CUDA event 只表达 GPU stream 之间的执行依赖，HIP 可以直接记录 event 并让另一个 stream 等待，如下所示。若 CPU 本身需要等数据完成，使用上面的 system-release event 并调用 `hipEventSynchronize(release)`，就可以省去 ready 和轮询。需要用 event 计时时，应创建启用 timing 的 event。[HIP coherence 指南](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html)

```cpp
HIP(hipEventCreateWithFlags(&done, hipEventDisableTiming));
HIP(hipEventRecord(done, producer_stream));
HIP(hipStreamWaitEvent(consumer_stream, done, 0));
// 在 consumer_stream 提交消费工作，最后一次使用完成后 hipEventDestroy(done)。
```

## 分配、释放与设备能力，CUDA 代码如何落在 HIP 上

<a id="d05"></a>

**D05 · 异步拷贝需要在明确的时间点把 buffer 交还给调用方。** 若 CUDA 源码把普通 malloc 指针传给 `cudaMemcpyAsync`，同时希望 CPU 继续做事，HIP 端可长期分配 pinned staging buffer，让拷贝在指定 stream 上排队。下面保留“CPU 准备输入 → GPU 使用 → CPU 读取输出”的顺序。

```cpp
unsigned char* stage;
HIP(hipHostMalloc(&stage, bytes, hipHostMallocDefault));
std::memcpy(stage, input, bytes);                 // input 可立即复用
HIP(hipMemcpyAsync(device, stage, bytes, hipMemcpyHostToDevice, s));
// 排入使用 device 的 kernel，仍在 s 上
HIP(hipMemcpyAsync(stage, device, bytes, hipMemcpyDeviceToHost, s));
// CPU 可处理其他任务；此时 stage 仍归这次传输所有
HIP(hipStreamSynchronize(s));
std::memcpy(output, stage, bytes);
HIP(hipHostFree(stage));
```

流水线可为每个在途槽保留一份 staging，并在该槽的最后一次传输后记录完成 event，准备复用时才等待。若调用方只要同步 D2H，直接 `hipMemcpy(output, device, bytes, hipMemcpyDeviceToHost)`，同时确保源数据的生产工作已经完成。pinned 内存使重叠成为可能，实际重叠还取决于目标设备和任务。[实测 pinned/pageable 对照](lab/RESULTS.zh-CN.md) · [完整的 pinned 往返](porting/examples.hip) · [CUDA 同步行为][cuda-sync]

<a id="d11"></a>

**D11 · 把释放排在最后一个使用者之后。** 在本轮两端，普通分配和池分配的普通 Free 对无关工作表现出不同的等待行为。CUDA 的 `cudaMallocAsync → use → cudaFreeAsync` 可以在支持内存池的 HIP 设备上保留同一 stream 的次序。

```cpp
int pools;
HIP(hipDeviceGetAttribute(&pools, hipDeviceAttributeMemoryPoolsSupported, device_id));
if (pools) HIP(hipMallocAsync(&ptr, bytes, s));
else       HIP(hipMalloc(&ptr, bytes));
// 在 s 中提交所有使用 ptr 的操作
if (pools) HIP(hipFreeAsync(ptr, s));
else {
    HIP(hipStreamSynchronize(s));
    HIP(hipFree(ptr));
}
```

若另一个 stream 消费该指针，消费者先等待分配/生产完成 event，释放所在 stream 再用 `hipStreamWaitEvent` 等待最后一个消费者的完成 event。所有使用都要先于释放。若 CUDA 原代码把 free 当成全设备同步点，应在真正要求全设备完成的位置显式调用 `hipDeviceSynchronize()`。[同 stream 的完整分配与释放](porting/examples.hip) · [两端 Free 的对照条件](lab/ADDITIONAL_RESULTS.zh-CN.md) · [HIP 流顺序分配器](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/stream_ordered_allocator.html)

<a id="d13"></a>

**D13 · CPU 指针要让 GPU 直接访问，就显式取得 device alias。** 对应 CUDA 的 `cudaHostAlloc(..., cudaHostAllocMapped) + cudaHostGetDevicePointer`，HIP 端如下。普通 `malloc` 指针做 `hipPointerGetAttributes` 即使成功，仍须看类型；发现 `hipMemoryTypeUnregistered` 时不要据返回的 alias 猜测可访问性。

```cpp
unsigned *host, *gpu;
HIP(hipHostMalloc(&host, bytes, hipHostMallocMapped | hipHostMallocCoherent));
HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&gpu), host, 0));
// kernel 使用 gpu，CPU 使用 host。在相应完成点之后读 host，最后 hipHostFree(host)。
```

已有 pageable 输入若不能更换分配方式，可采用 D05 的 staging 加显式 H2D/D2H。确实依赖 HMM/pageable direct access 的应用需单独验证设备、操作系统和内存条件。这里实际验证了显式映射后的 GPU 写与 CPU 读。[完整的 mapped 写回](porting/examples.hip) · [两端指针属性对照](lab/ADDITIONAL_RESULTS.zh-CN.md)

<a id="d08"></a>

**D08 · CUDA 的 L1/shared 偏好只用于优化时，可以在 HIP 路径省去这个 hint。** 对 `cudaDeviceSetCacheConfig(cudaFuncCachePreferShared)`，R9700 上的对应 setter 返回成功，getter 仍报告 None。若 kernel 需要的是线程间数据复用，直接在 kernel 中声明 LDS，用 block 屏障建立读写顺序。下面是一个启动 64 个线程的 block 的片段，所有线程都经过屏障。

```cpp
__shared__ int tile[64];
const unsigned i = threadIdx.x;
tile[i] = int(i);
__syncthreads();
int neighbor = tile[(i + 1) % 64];
```

已有正确的 shared-memory kernel 可以直接保留它的 shared 访问与屏障；为了省掉 cache hint，并不需要重写 kernel。上述写法表达了可编程的数据复用。若业务要求实际改变硬件 cache 分区，本文没有可提供这一控制的 R9700 等价调用，性能要按目标 kernel 重新测。[实测 LDS kernel](porting/examples.hip) · [HIP 设备配置](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html)

<a id="d12"></a>

**D12 · CUDA 的 printf FIFO 大小影响日志策略。** 调用 `cudaDeviceSetLimit(cudaLimitPrintfFifoSize, bytes)` 若是为了避免丢失诊断信息，先在 HIP 检查对应 limit 的错误码。R9700 查询 `hipLimitPrintfFifoSize` 得到 `hipErrorUnsupportedLimit`。这个返回值只涉及 FIFO 配置，device printf 本身是另一个问题。

```cpp
size_t fifo;
auto rc = hipDeviceGetLimit(&fifo, hipLimitPrintfFifoSize);
if (rc == hipSuccess) rc = hipDeviceSetLimit(hipLimitPrintfFifoSize, requested_bytes);
if (rc == hipErrorUnsupportedLimit) {
    // 改用应用分配的结构化记录；调用方已经处理了这个预期错误。
    (void)hipGetLastError();
} else {
    HIP(rc);
}
```

例如每个工作项只记录一个值时，分配 `capacity * sizeof(unsigned)` 字节的 device buffer，kernel 写 `if (id < capacity) records[id] = value;`，其中 `id` 为全局唯一索引。GPU 完成后把记录拷回，由 CPU 格式化；工作项个数超过容量时可计算截去多少条。若要求完整日志，先按上界分配或分批执行。此法保留记录内容和容量控制；CUDA printf 的变参格式化和输出时序另需实现。本次例子收集 64 个线程中的前 7 条，并检查第 8 个哨兵未被覆盖。[完整的有界记录和校验](porting/examples.hip)

<a id="d15"></a>

**D15 · 把优先级按角色翻译。** CUDA 源码若用 `cudaStreamCreateWithPriority(..., -5)` 表达“可选的最高优先级”，应传 HIP 设备返回的最高档。需要低优先级后台流时传 `least`，普通流可用默认值 0。

```cpp
int least, greatest;
HIP(hipDeviceGetStreamPriorityRange(&least, &greatest));
hipStream_t urgent;
HIP(hipStreamCreateWithPriority(&urgent, hipStreamNonBlocking, greatest));
// 结束提交后由所有者回收 urgent
```

返回值数值越小优先级越高。本轮 5090 为 `[-5, 0]`，R9700 为 `[-1, 1]`。需要六个不同等级的应用，在这张 R9700 上须合并部分等级；业务若要求严格先后，用 event 依赖建立顺序。实测对照检查了实际创建出来的优先级，调度延迟另需验证。[创建与读回示例](porting/examples.hip) · [HIP stream 优先级][hip-stream]

## 把语义检查放进移植流程

官方映射表适合回答“应该从哪个接口开始移植”。后面还可以补上几个明确的问题：

| 需要回答的问题 | 可以怎样验证 |
|---|---|
| 返回成功意味着提交完成，还是设备操作完成？ | 记录 host 用时，独立观察设备完成状态，再校验真实数据 |
| 参数、类型和单位是否一致？ | 检查签名、返回类型、边界输入，必要时保留 IR/PTX |
| setter 是强制限制，还是提示或可能被忽略的控制？ | 查属性契约；读回配置之后，再验证相关操作的接受/拒绝行为 |
| 内存种类、指针条件或分配来源是否影响行为？ | 分别覆盖 pinned/pageable、基址/偏移、普通/异步分配 |
| 数值差异属于允许误差、特殊值规则，还是需要排查的问题？ | 将普通运算与快速 intrinsic 分开，覆盖实际输入范围与极值 |
| 结论能适用于哪些设备和软件版本？ | 固定工具链和运行库身份，把本机实测与公共契约分别记录 |

对本文覆盖的例子，可以作出具体判断：CUDA 风格的接口确实减少了移植工作，但调用形式保留下来以后，完成时机、数值边界、配置作用和资源条件仍要逐项核对。把这些条件放进应用的资格测试，才能知道需要修改的是调用方式、协议假设、文档理解，还是运行库本身。

## 资料与复现

- 本文为 16 个实验主题选取了 [47 条 CUDA → HIP 对应记录](api_pairs.csv)，涵盖 46 条函数映射和 1 条语言限定符对应关系。官方清单更广，仅 HIPIFY 10.1 Runtime 表的 Memory Management 一节就有 60 行列出 HIP 对应名称。[官方 Runtime 表][mapping-runtime]
- [第一轮 D01–D08](lab/RESULTS.zh-CN.md)：发布、WAIT、event、Async、warp、launch bounds、cache。
- [第二轮 D09–D16](lab/ADDITIONAL_RESULTS.zh-CN.md)：Memset、资源销毁、Free、limits、指针、shared 配置、priority、快速除法。
- [可编译探针](lab/src/additional_lab.cpp)、[构建与运行脚本](lab/scripts/run_suite.py)、[复现步骤](lab/REPRODUCE.zh-CN.md)。
- [第一轮原始结果](lab/runs/20261126-initial/comparison.json)与[第二轮原始结果](lab/runs/20261126-additional/comparison.json)，以及各自的 [audit](lab/runs/20261126-initial/audit.json) / [audit](lab/runs/20261126-additional/audit.json)。
- [官方资料索引](sources.zh-CN.md)及[第二轮官方页面获取信息](lab/runs/20261126-additional/official-docs.json)。

11 月 26 日的实验测量原始行为。12 月 3 日又在原包 HIP 的 R9700 上编译并运行了迁移示例，在 RTX 5090 上运行了原生 CUDA 快速除法作参照。Graph 的示例引用此前的独立验证，wave64 和应用吞吐仍需在对应目标上测量。正文中的时间只用于说明相应条件下的返回行为。[移植示例逐项结果与复现命令](porting/README.zh-CN.md)

[mapping-runtime]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Runtime_API_functions_supported_by_HIP.html
[cuda-fast-divide]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html
[cuda-stream]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html
[hip-stream]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html
[cuda-sync]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html
[hip-memory]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html
[cuda-execution]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EXECUTION.html
[hip-enums]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[hip-language]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html
[hip-porting]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html
[cuda-memop]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html
[hip-memop]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[cuda-write-flags]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141
