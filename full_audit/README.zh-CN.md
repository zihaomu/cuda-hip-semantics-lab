# CUDA 与 HIP 全目录对照

[English](README.md) · **简体中文**

**HIPIFY 10.1 的 13 张 CUDA→HIP 官方表共 9,795 行，5,858 行给出 HIP 名称。** 逐行对照后，546 行有双端执行证据，其中 189 行在记录的条件下出现了数值、返回结果、执行时序或产物格式差异。另有 103 行整理了可定位到具体接口和条件的文档或契约发现，两组重叠 32 行。按 API 类别阅读 **[260 条逐条差异清单（Markdown）](behavior_and_contract.zh-CN.md)**，或用 [CSV 版](behavior_and_contract.zh-CN.csv) 筛选接口、结论、移植建议和证据。[HIPIFY 官方目录](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/hip_supported_apis.html)

**全目录筛查已经完成，逐项行为验证仍有缺口。** 在 5,858 条有名称映射的记录中，5,242 条尚无双端行为结果或逐条核实的契约结论。这里同时包含可调用函数、类型、枚举和宏。仅看两端 host 编译器能无歧义解析的 2,386 条函数声明，仍有 2,257 条落入这个范围。每一条都能在[待核对条目](pending_behavior.csv)中按 API 族和章节查到。

## 从哪里读

| 想回答的问题 | 文件 | 怎么看 |
|---|---|---|
| 这个名字有没有官方映射，具体是哪一种证据？ | [9,795 行总表](all_entries.zh-CN.csv) | 按 `family`、`cuda` 或 `hip` 筛选。保留每条源表、版本与支持标记，以及两端说明、声明位置和结论。 |
| 双端实测时具体发生了什么？ | [逐次证据索引](runtime_evidence.zh-CN.csv) | `level` 标明数值、序列、编译、能力、NaN 编码或对照一致。一条映射可能有多组实验。 |
| 厂商具体写了什么，移植时要怎么做？ | [103 行契约核对](reviewed_contracts.zh-CN.csv) | `conclusion` 和 `porting` 配套，两个来源列可回到手册或官方映射。部分条目有独立实机结果。 |
| 想检查声明、枚举、ABI 或设备属性 | [2,316 行广义差异索引](difference_index.zh-CN.csv) | 包含声明变化、编码差异、设备属性、文档发现和行为差异。过滤 `primary=execution_difference` 可单取 189 行。 |
| 说明的措辞或主题有哪些待判读之处？ | [文档复核线索](doc_review_queue.csv) | 1,002 行两侧段落的主题标签不同。定位原文后才能判断是否影响程序。 |
| 怎么复算，运行的究竟是哪套库？ | [复现方法](REPRODUCE.zh-CN.md)、[汇总](summary.json)、[归档校验](verification.json) | 各实验记录 PCI、编译选项、实际 DSO 路径与散列，原始设备输出保存在 `results/`。 |

## 几个会改变代码写法的例子

### 1. 半精度转整数时，舍入方向可以改变整数结果

`__half2int_rn` 对 half 值 `1.5` 的结果在 5090 上是 `2`，在 R9700 上是 `1`。这里没有近似输入问题，`1.5` 在两边的 FP16 原始位型都是 `0x3e00`。NVIDIA 将 `rn` 定义为“取最近值，正好居中时取偶数”。首先对 120 条标量转换映射各跑 27 个输入用例。两端设备实际收到的 3,240 个源位型逐项相同，30 条映射共出现 142 个不同输出。[CUDA 半精度转换规范](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html) · [AMD 名称映射](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html) · [逐项结果与输入位型](conversion_results.csv)

再枚举全部 **63,488 个有限 FP16 位型**，仅测试 signed 32 位 int 目标。表中为偏离独立数学参考的输入个数，参考逐个计算 floor、ties-to-even、ceil 或 trunc。零包含两个符号。NaN 和无穷未进入整数转换。

| 方向 | 原生 CUDA | 原生 HIP | HIP 精确扩展成 float 后选择同一方向 |
|---|---:|---:|---:|
| `rd` 向下 | 0 | 24,576 | 0 |
| `rn` 最近偶数 | 0 | 11,264 | 0 |
| `ru` 向上 | 0 | 24,576 | 0 |
| `rz` 向零 | 0 | 0 | 0 |

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// 有限 half 转有符号 32 位整数，正好居中时取偶数。
__device__ int round_half_to_even(__half h) {
    return __float2int_rn(__half2float(h));
}
```

每个有限 half 都可精确表示为 float。其余三种方向只需将末尾转换换成 `__float2int_rd`、`__float2int_ru` 或 `__float2int_rz`。这四条写法分别与 CUDA 在整个有限输入域上一致。其他目标整数宽度、整数转 half 方向和非有限值在表中另列，不能沿用这组计数。[CUDA 原始结果](results/rounding-cuda/manifest.json) · [HIP 原生与替代结果](results/rounding-hip/manifest.json)

### 2. 复数绝对值可能把一个有限结果算成无穷

cuComplex 的 26 条记录包含 3 个类型和 23 个函数。这 23 个函数全部运行过，3 个类型均比较了布局。对单精度复数 `(2^100, 2^99)` 求绝对值，精确结果约为 `1.4173e30`，在 float 范围内。5090 的 `cuCabsf` 返回有限值 `0x718f1bbd`，R9700 的 `hipCabsf` 返回 `+∞`。复数除法也有同类边界，零除以一个两个分量都很小的非零复数可得到零，亦可能得到 NaN。当应用需要覆盖很大的动态范围时，可以把这两个有限输入直接放入数值回归，并用高精度参考校验。两端的普通加法对照 `(1+2i)+(-3+4i)=-2+6i` 通过。[复数结果与位型](complex_results.csv) · [设备端用例](complex_kernel.in)

### 3. 相同 seed 和算法名称不足以逐字重建训练输入

以普通 Philox 为例，两端使用相同 seed，在各自机器上用新建 generator 重跑得到完全相同的序列。比较两台机器的前 1,024 个原始输出，前 4 个相同，之后 1,020 个不同。九种生成器的独立测试中，普通 Sobol32 和 Sobol64 各 1,024 个字均相同，加扰 Sobol32 和 Sobol64 则各有 1,024 个字不同。伪随机组固定 legacy ordering，Sobol 组使用二维及 quasi 默认顺序。需要跨后端逐字复现实验时，可以保存输入随机字，或固定自有的生成算法、计数器分配及输出排列。只需要统计分布时，应按分布指标检验；这里没有测随机质量。[rocRAND 的 cuRAND 兼容范围](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [CUDA 原始序列](results/library-cuda.json) · [HIP 原始序列](results/library-hip.json)

### 4. 能编译、能创建 handle，具体操作仍可能返回“不支持”

在两端新建有效的 Rf handle 后，`cusolverRfSetResetValuesFastMode(OFF)`、`cusolverRfSetNumericProperties(0,0)` 均成功。相应的 hipSOLVER 调用均返回 `HIPSOLVER_STATUS_NOT_SUPPORTED`，与 AMD 对 rocSOLVER 后端的兼容说明一致。程序应检查这两个 setter 的状态，再决定是否依赖其参数。另一个容易遗漏的例子是 `cudaMemcpyBatchAsync` 的拷贝属性。HIP 10.1 手册明确列出三个属性参数尚未支持。需要控制源缓冲区访问顺序时，需把顺序和源的生命周期写进 HIP 路径。[hipSOLVER 兼容指南](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIP 内存接口](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html) · [逐接口契约](reviewed_contracts.zh-CN.csv)

### 5. 对照表里的“取代码”可能返回不同种类的文件

对同一段 kernel，NVRTC 的 `nvrtcGetPTX` 产生 PTX 文本，通常的 HIPRTC `hiprtcGetCode` 产生 ELF code object。另一条官方映射将 `nvrtcGetCUBIN` 对应到 `hiprtcGetBitcode`。运行时 CUDA 的 sm_120 产物是 ELF，HIP 使用 `-fgpu-rdc` 得到 LLVM bitcode。缓存需要区分后端、编译目标、选项和产物格式。要取可加载 AMD 模块时应走普通 GetCode 路径，本次实验检验的是返回缓冲区格式。[NVRTC 文档](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html) · [HIPRTC 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_rtc.html) · [CUDA 实测](results/runtime-cuda.json) · [HIP 实测](results/runtime-hip.json)

### 其他可复查的边界和对照

| 场景 | 双端观察和迁移含义 |
|---|---|
| `__hisinf`、`__saturatef`、packed min/max | 所有 65,536 种 half 输入中，`__hisinf` 仅对负无穷不同，CUDA 返回 `-1`，HIP 返回 `1`。只判断真值可写 `!=0`。需要返回符号，或需要 CUDA 对 NaN 和有符号零的饱和语义时，可直接采用[HIP 设备函数](portable_semantics.hpp)。四个替代入口均已逐位对照[原生 CUDA 输出](results/recipe-check.json)。 |
| BLAS 归约索引 | 对 `[NaN,3,1,2]`，FP32/64 的 CUDA amin/amax 分别返回 3/2，HIP 均返回 1，索引从 1 开始。普通有限输入两端通过独立参考。应用若允许 NaN，应明确选取或过滤规则。[CUDA 数组与结果](results/blas-cuda.json) · [HIP 结果](results/blas-hip.json) |
| 1D FFT、稀疏向量 | 六种 FFT 在长度 7、8、17 上共 24 组，均通过独立 DFT 容差检查，每组至少有一个元素的位型不同。有序和乱序唯一索引下，FP32 稀疏 Gather、Scatter 和 Axpby 两端逐元素等于独立参考。[CUDA 结果](results/transform-cuda.json) · [HIP 结果](results/transform-hip.json) |
| 文档与交付库之间 | HIP 10.1 的数学指南将四个 `cyl_bessel_i0/i1` 单双精度入口列为 unsupported，实机 HIP 四个都能编译和执行，在 −1、0、1、2 上同独立级数参考吻合。记录这个版本的能力，仍应按部署版本做资格验证。[AMD 数学指南](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [32 个参考检查](results/bessel-oracle.json) |
| Graph 更新 | 这套 CUDA 头文件的 `cudaGraphExecUpdate` 接受 3 个参数，将结果写入 result-info 结构。HIP 接受 4 个参数，分别返回错误节点和更新结果。要移植失败诊断，应分别读取两边实际提供的字段。[CUDA Graph](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__GRAPH.html) · [HIP Graph](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/graph_management.html) |
| CUB 目标宏 | 检查了 11 条有映射的宏。设备端 `CUB_PTX_ARCH` 为 1200、`HIPCUB_ARCH` 为 1。所测包的 `HIPCUB_WARP_THREADS` 展开引用未声明的 rocPRIM 符号，在该 kernel 中换成 `warpSize` 返回 32，与 5090 的原生宏一致。需要模板常量时另行核对编译期约束。[HIP 编译诊断](results/cub-hip/build.log) · [HIP 实测](results/cub-hip/manifest.json) · [CUDA 实测](results/cub-cuda/manifest.json) |

## 13 张官方表的覆盖

“有双端运行”按官方行号去重，包含查询功能的枚举输入。“出现行为差异”使用前述 189 行口径。“文档核对发现”包括有明确条件的后端支持、参数和结果解释，以及手册与交付库之间的差别。在某个库里发现 0 项，仅说明目前这一列没有证据。

| 官方表 | 总行 | 有 HIP 名称 | 有双端运行 | 出现行为差异 | 文档核对发现 |
|---|---:|---:|---:|---:|---:|
| Runtime | 1,704 | 1,095 | 105 | 7 | 6 |
| Driver | 2,303 | 1,325 | 4 | 4 | 4 |
| cuComplex | 26 | 26 | 23 | 4 | 0 |
| Device | 1,060 | 731 | 377 | 151 | 24 |
| RTC | 49 | 28 | 2 | 2 | 4 |
| cuFile | 220 | 169 | 0 | 0 | 5 |
| cuBLAS | 2,013 | 949 | 11 | 5 | 0 |
| cuSPARSE | 872 | 690 | 3 | 0 | 0 |
| cuSOLVER | 778 | 346 | 2 | 2 | 51 |
| cuRAND | 151 | 117 | 10 | 8 | 8 |
| cuFFT | 291 | 197 | 8 | 6 | 1 |
| cuTENSOR | 258 | 174 | 0 | 0 | 0 |
| CUB | 70 | 11 | 1 | 0 | 0 |
| **合计** | **9,795** | **5,858** | **546** | **189** | **103** |

## 计数与边界

- 官方目录按“表族 + CUDA 名称”逐行保留，含别名、宏、枚举、类型及已移除项。3,937 行的 HIP 名称栏为空，表示该目录未给直接名称。已填写名称的记录中，29 行带版本相关的 U 标记，28 行带实验标记，2 行有 HIP 移除版本。原 47 条选例中 46 个函数能回连，另一个 `__launch_bounds__` 是语言限定符，仍保存在[原实验](../lab/RESULTS.zh-CN.md)。cuDNN、NCCL 等单独产品不在这 13 张表的分母内。
- 对照了 391 页官方手册，在两端均找到符号或参考表定位的有 1,525 行。将名称和空白归一化后，1,493 行段落措辞不同，32 行相同。另扫描 399 个 AMD 和 435 个 NVIDIA SDK 头文件，两端均定位到附属注释的有 1,382 行，其中 1,216 行措辞不同。网页或头文件至少有一种可做双端文字比较的共 2,273 行。段落长度、例子、参数命名均会造成文字差异，这些数字仅描述文本覆盖。人工核对结论单列在契约表中。
- 能双端编译量取至少一种声明属性的有 4,613 行。36 行函数参数个数不同，1,651 行返回值或形参的粗粒度类型形态不同，325 行常量编码不同，56 行具体类型的大小或对齐不同，另有 4 行一侧是不完整类型。维度重叠。例如把 C++ 的有类型句柄映射到 `void*` 会改变原型形态。跨后端保存参数、句柄和二进制协议时，应显式转换名称或字段。
- 实机对照包含 R9700/gfx1201、ROCm 10.1 / HIP 7.16.26385，以及 RTX 5090/sm_120、CUDA Toolkit 13.4.92。189 行包括容差内的最后几位、符号零、结果类别和运行时行为。另列 91 行仅 NaN 编码有别、27 行查询接受状态不同、35 行设备属性值不同以及 3 行原生编译差异。相同输入在一对设备上通过只能支持该输入和配置。相同算法的不同名称、精度、枚举值及多个变体各自占官方的一行。
- 主要手册取 HIP 10.1 与 CUDA 13.0。hipTensor 10.1 手册入口返回 HTTP 404，表中明确标记补充使用的 hipTensor 7.2.4、cuTENSOR 2.4.1 与独立 NVIDIA GDS 指南。锁定 SDK 中缺少用于本次对照的 cuTENSOR 配套头文件，同时没有进行真实 GDS 存储 I/O、多 GPU 或 Windows 验证。两端缺少可比材料的行保留原表位置和已有线索。[来源清单及抓取状态](contract_pages.json)
