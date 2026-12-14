# 同类接口的不同细节：八项官方文档核对

[English](semantic_cases.md) · **简体中文**

本页保留首轮 D01–D08。用户要求的更广范围已在[第二轮 D09–D16](lab/ADDITIONAL_RESULTS.zh-CN.md)完成实测，覆盖与 WRITE 发布独立的内存、生命周期、配置和数值场景。

核对版本见[README](README.zh-CN.md)，对应函数逐项见 [CSV](api_pairs.csv)。本页把事实、从文档得到的推论和待验证项分开；“文档不同”不自动等于“实现有 bug”。

2026-11-26 实测更新：已按每类设计并运行独立探针，结果见 [lab/RESULTS.zh-CN.md](lab/RESULTS.zh-CN.md)。实际比较版本为 R9700/HIP 7.16.26385 与 RTX 5090/CUDA 13.4.92，与这里 CUDA 13.0 的文档基准分开标注。

## D01：WRITE——执行完成和对 CPU 发布数据不是同一句保证

**对应**：`cuStreamWriteValue32/64` → `hipStreamWriteValue32/64`。

CUDA 的 [WRITE flags][C2] 明确描述正常 WRITE 前有 stream 范围的内存 fence；旧接口的 no-memory-barrier flag 可放松它，该 flag 在 v2 不支持。HIP 的 [WRITE 页面][H1]描述前序命令执行完成后才执行 WRITE，并将 flags 标为保留/当前忽略。对照的 [HIP 7.17 页面][H2]仍采用这类表述。

**差别定位**：这是发布保证的文案不对称。CPU 看见通知后能否立即读取先前 payload，不能只靠“同 stream 有序”或 API 名称对应推导。它也不证明 HIP 绝不提供这种行为。完整论证及历史实验边界见 [memop 专题](memop_publication.zh-CN.md)。

实测：本轮 1 MiB kernel→默认 WRITE 在 R9700 的 32/64 位各 300/300 次快照不符，5090 各 0/300；同步后均正确。单次 D2H 变体在两端均 0/600，不把它和历史多次 D2H/Graph 协议混为一谈。

## D02：WAIT——多一个 mask，并且合法等待地址不同

**对应**：`cuStreamWaitValue32/64` → `hipStreamWaitValue32/64`。

HIP 的 [WAIT 说明][H1]有额外 mask 参数，默认全位；等待地址要求使用 `hipMallocSignalMemory` 分配的内存。CUDA 的 [WAIT 接口][C1]没有这个独立 mask 参数；文档使用 device address，注册 host memory 时要获取 device pointer，并排除 managed memory。

若内存字为 `0xA5000007`、目标为 `7`，HIP 的 EQ 配合 `mask=0xff` 可以只检查低位。把它改成 CUDA 的 EQ(value=7) 会比较完整字，不是同一条件。本轮已对两宽度实测：HIP 自然完成；CUDA 全字 EQ 未完成，诊断改写为 7 后回收。另有编译探针确认额外 mask 参数只被 HIP 接受。

**影响**：共用通知结构时，应有各自合法的 allocator 和地址转换；不能把 HIP 的 mask 当作 CUDA flags，也不能认为所有 GPU 可访问地址都适合 HIP WAIT。WRITE 的地址条件也不应被擅自缩成与 WAIT 完全相同。

## D03：GTE——循环序号比较与普通大小比较的文档不同

CUDA [WAIT 文档][C1]明确把默认条件定义为固定位宽差值的有符号非负判断，即循环意义上的 GTE。HIP [页面][H1]写为掩码后的值与目标进行大小比较，没有给出相同的循环序号说明。

只按两边公式解读，32 位 `current=0`、`target=0xffffffff`、全位 mask：

```text
CUDA：差值按 32 位回绕为 1，有符号解释仍为 1，条件满足。
HIP 页面公式的普通无符号解读：0 >= 0xffffffff，条件不满足。
```

**结论强度更新**：初稿只有公式推演；本轮两宽度实测已确认 `0/max`、`max/0` 及半区间边界的行为不同。24 条平台/宽度观察全部与上述两种公式吻合。没有把诊断解锁后的完成算成自然完成。其他版本、Graph/batch 及 ASIC 仍需分别核对。

移植带代数的通知协议时，应写明回绕和最大在途距离；不要把普通整数 `>=` 当成循环序号比较。EQ 协议也必须明确 epoch 的复用规则。

<a id="d04"></a>

## D04：event——HIP 有 scope 扩展，默认值文档还存在冲突

**对应**：`cudaEventCreateWithFlags` → `hipEventCreateWithFlags`。

[HIP flags 定义][H4]提供 `hipEventReleaseToSystem`、`hipEventReleaseToDevice` 和 `hipEventDisableSystemFence`。前两项在 CUDA 平台被文档标为无操作；这不是两个可直接替换成同名 CUDA flag 的枚举值。[CUDA event 文档][C5]应按其自己列出的 flags 使用。

同一个 HIP 7.16 文档集还有需要警惕的不一致：

| HIP 官方页面 | 描述 |
|---|---|
| [Coherence control][H3] | 默认 recorded event 使用 device scope；需要 system scope 时可显式选择 |
| [Event management][H5] / [Global definitions][H4] | 提供关闭 system fence 的 flag，并描述关闭后 host/其他设备可见性风险 |

**不能据此断言所有版本默认 event 都缺少 system fence。** 本轮 mapped+coherent kernel 实验中，默认 scope、显式 system 和 device event 均 0/300 错误，关闭 system fence 为 300/300。这里所有 event 带 DisableTiming，未测 flags 完全为 0 或 coarse-grained payload，也不能由通过反推精确物理 scope。默认契约仍需结合版本实现或维护者澄清。对于显式发布设计，创建时明确要求 system release，同时核对实际执行、capture 保留和生命周期，表意更清楚。

HIP 的 [coherence 指南][H3]还区分 fine-/coarse-grained memory：不能把 pinned、mapped、coherent 当成同一个属性。其 host 分配默认值表与脚注也不完全直观，应结合 flags/环境条件阅读；不能只摘表格里的 Default 一行判断。

## D05：MemcpyAsync——host 是否阻塞，双方承诺的表述不同

**对应**：`cudaMemcpyAsync` → `hipMemcpyAsync`。

对于 host 端涉及 pageable memory 的传输，CUDA 的 [API synchronization behavior][C3]保留了可能对 host 同步、可能进行 staging 的空间。HIP 的 [hipMemcpyAsync 说明][H6]写未 pinned 时同步执行，并建议用 `hipHostMalloc` 实现异步传输。

**这是文档允许行为的差别，不是“CUDA pageable 一定异步、HIP 一定慢”。** pinned 传输也不等于通知已发布，更不等于 CPU 可以在没有正确交接的情况下读取目标。可移植程序应使用合适的 host 内存、保持源/目标生命周期，并用明确完成条件判断可读取的时机。

实测进一步限制了文档的简单解读：两端 4 KiB pageable H2D 都微秒级返回且 stream 未完成；8 MiB 时 HIP 返回已完成、CUDA 返回仍未完成；pageable D2H 两端都等待完成。不能把 HIP 的未 pinned 同步说明当成所有方向/大小的实际 host 完成保证，详见 lab 原始计时和数据校验。

## D06：ballot / shuffle——函数同名，掩码和 warp 宽度不能硬编码

HIP [语言扩展][H7]的 ballot/active mask 使用 64 位结果；CUDA [warp vote][C4-vote]为 32 位。`__ballot_sync` 的参与 mask 类型也不同。用 32 位变量接收 HIP 结果可能丢掉高位，之后的 popcount/位移也要匹配宽度。

两边 shuffle 文档的默认参数**都是 `warpSize`**，不是两种不同的参数定义。但 CUDA 的 warp 是 32 lane，HIP AMD 目标可能是 32 或 64 lane；默认实际分组可能不同。不能把这件事表述为“所有 AMD 都是 64”，R9700 的情况也不能替代 CDNA。依据：[HIP shuffle][H7-shuffle]、[CUDA shuffle][C4-shuffle]、[AMD porting guide][H8]。

例如，逻辑上要求 32 lane 的子组，迁移时应明确其 width，并为当前实际参与线程构造合法 mask；不能简单把 `0xffffffff` 视为任何 HIP 目标的完整 warp。实测两卡均为 wave32，HIP ballot/activemask 类型 8 字节、CUDA 4 字节；默认 shuffle 在这两张卡上没有分组差异，未测 wave64。

## D07：launch bounds——相同写法，第二参数的单位不同

这是语言限定符，不是 host API。CUDA [Launch Bounds][C4-launch]的第二参数是期望的每 SM 最小驻留 block 数。AMD [移植指南][H8-launch]明确要求将其换算成 HIP 的每 execution unit 最小 warp 数，换算受目标 CU/WGP 配置和 warpSize 影响。

因此同一行 `__launch_bounds__(256, 2)` 不能未经换算就解释为两边相同的 occupancy 约束。可能影响寄存器分配、spill 和性能；它不是内存可见性差异。移植时可先只保留第一参数的最大 block 线程数约束，再针对目标调优第二参数。

本轮编译产物已确认：第二参数 2/4 在 AMD LLVM IR 中为 `amdgpu-waves-per-eu=2/4`，在 CUDA PTX 中为 `.minnctapersm 2/4`；四个变体的 GPU 写回正确，没有据简单 kernel 宣称性能影响。

## D08：cache config——有官方对应，不等于 AMD 后端有该能力

**对应**：`cudaDeviceSetCacheConfig` → `hipDeviceSetCacheConfig`。

HIP [Device management][H9]明确写 AMD 不支持该 L1/shared 配置接口并返回 `hipErrorNotSupported`。CUDA [对应接口][C6]是偏好设置，能否改变分区取决于硬件；CUDA 固定分区设备上也可以不起作用。

**实测修正：不能把文档的不支持返回码当成已验证的运行事实。** 本机原包 HIP 的四种 setter 全部返回 success，随后 getter 始终为 None；5090 的 setter 也成功，但 getter 反映四种请求。这是文档/实现偏差和可观察状态差异。不能由此证明实际硬件 cache 分区变化；`hipDeviceGetCacheConfig` 附近的忽略提示，也不能替代 setter 的返回值说明。

## 怎么把这些发现用于新的移植

先用[官方对应表](api_mapping.zh-CN.md)定位，再按顺序核对：参数类型/单位 → 内存合法性 → 等待的执行完成点 → 发布范围 → Graph/capture 支持 → 能力和错误 → 版本条件。最后才用真实输入/输出实验判断当前组合是否满足应用需求。

本轮没有发现文档明确证明“ROCm 缺乏 CPU/GPU 同步机制”。发现的是：名称转换覆盖不了这些条件；其中有明确差异，也有保证缺少同等表述，以及官方文档自身需要澄清的地方。

[H1]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H2]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H3]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html
[H4]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[H5]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html
[H6]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html
[H7]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#warp-vote-and-ballot-functions
[H7-shuffle]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#warp-shuffle-functions
[H8]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html#warpsize
[H8-launch]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_porting_guide.html#porting-from-cuda-launch-bounds
[H9]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html
[C1]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html
[C2]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141
[C3]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/api-sync-behavior.html
[C4-vote]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#warp-vote-functions
[C4-shuffle]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#warp-shuffle-functions
[C4-launch]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#launch-bounds
[C5]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html
[C6]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html
