# #13877 对应的官方文档差异：通知与数据发布

[English](memop_publication.md) · **简体中文**

核对日期：2026-11-26。本文核对官方契约；以前的现象、设备和计数见[原博客及证据](case-studies/stream-memop/README.zh-CN.md)。没有重新运行历史测试。

同日已使用新探针开展当前环境实测，见 [lab 第一轮结果](lab/RESULTS.zh-CN.md)。R9700/原包 HIP 7.16 的直接 kernel→默认 WRITE 两宽度各 300/300 次通知时快照不符，5090/CUDA 13.4 各 0/300；默认 scope/system/device event 对照通过，disable-system-fence 对照失败。新 D2H 单次 1 MiB 变体两端均通过。它们与历史版本、三次 D2H 或 Graph 结果分别保存，没有替换原始证据。

## 1. 比较的确实是官方对应接口

AMD [HIPIFY Driver 表][M2]把 `cuStreamWriteValue32/64` 及其 `_v2` 名称对应到 `hipStreamWriteValue32/64`。这是功能移植入口的直接证据。

但这张表没有逐项展开“通知前，哪些先前写入已对哪些观察者可见”。先确认名称对应，再查独立的 API 和 flags 文档，是两步工作。

## 2. CUDA 把通知前 fence 写在 flags 文档里

CUDA 13.0 的 [WRITE 接口][C1]把 flags 指向 `CUstreamWriteValue_flags`。该 [枚举说明][C2]有关键短语：**“memory fence before the write”**，并解释其与 system fence 类似、但范围是 stream。

因此只读函数简介里的“向内存写一个值”会漏掉重要语义。旧 API 的 no-memory-barrier 选项是放松正常行为的选择；同一文档还说 v2 不支持这个选项。不能看到 HIP 映射了两个版本，就把这个旧 flag 的含义也原样搬过去。

该保证仍有适用前提：通知地址与 payload 的分配/映射合法，producer 被正确排在同一 stream 或依赖链上，CPU 按平台支持的方法观察通知。CUDA [memop 页面][C1]也排除 managed memory，并提醒 memop 握手不是 CUDA 调度器自动认识的任意任务依赖。不能把发布保证扩大成任意指针、任意队列、任意协议都正确。

## 3. HIP 的对应页描述执行顺序，没有同等发布说明

HIP 7.16 的 [WRITE 页面][H1]说 WRITE 在同一 stream 的前序命令执行完成后发生，flags 当前保留。HIP 7.17 的[对应页面][H2]仍如此描述。

这说明我们可以引用“前序执行完成”的描述，但不能仅从该句推出 CUDA flags 里那条更具体的发布契约。**这是文档保证不对称，不是证明所有 HIP 实现都没有 fence，也不是证明 CLR 一定违反规范。** 若其他规范章节或维护者进一步补足保证，需要相应修订结论。

## 4. 为什么应用会在这里出错

应用需要的关系是：

```mermaid
flowchart LR
    A[GPU 生产 payload] --> B[建立对 CPU 的发布边界]
    B --> C[写 ready 通知]
    C --> D[CPU 正确观察 ready]
    D --> E[CPU 读取本轮 payload]
```

同 stream 顺序说明 A、C 的执行先后；CPU 观察 C 后读取 A 的结果，还依赖 B 及内存条件。`ready` 和 payload 可以处在不同的内存区域和缓存条件中；通知可见，不自动等于 payload 已按所需范围发布。

这也解释了为什么“用上正确 signal memory”不能直接结束调查。它解决通知变量是否适合 WAIT 的前提，不是 payload 所有先前写入的发布证明。

## 5. 与历史实验如何对应

| 材料 | 可以支持的结论 | 不能自动支持的结论 |
|---|---|---|
| [RTX 5090 原始代码/结果](case-studies/stream-memop/evidence/README.zh-CN.md) | 当时 CUDA 栈的直接 kernel→WRITE 场景未观察到旧输入 | 所有 NVIDIA 设备和所有 producer 都已经资格验证 |
| [HIP 严格 kernel、D2H 及 event 对照](case-studies/stream-memop/reproduce.zh-CN.md) | 指定 R9700/库/内存组合存在通知后旧数据；显式发布路径在该矩阵通过 | 单凭实验确定固件、驱动或 CLR 唯一责任 |
| [FreeToken 已合并代码快照](case-studies/stream-memop/code/README.zh-CN.md) | 实际应用可以显式建立交接并做数值资格检查 | HIP 默认 WRITE 的公共契约已经改变 |
| [11 月 5 日的关闭记录](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6646606759) | 当时 #13877 按现有 HIP 契约处理，关闭且未合入 | 原始观察失效，或所有后续契约讨论都不再需要 |

以前的错误计数各有 producer、内存和协议范围，本文不重新合并它们为一个总失败率。完整实验身份继续引用原证据包。

## 6. 在已有 HIP 上建立交接时，应明确什么

如果需要 host 等待完成，可以使用适合该内存和 event flags 的显式同步。若 CPU 要轮询轻量通知并与 Graph 重放配合，则需要同时设计通知前发布与通知后的消费。两种应用侧思路在此前材料中已有实现：

1. copy 路径：payload 操作 → **明确 system release 的 event record** → WRITE(ready)。保持同一 stream 或明确 Graph 边；capture 时确保 record 真正保留为每轮执行的节点。event 的创建、复用和销毁也属于协议。
2. kernel IO：把数据搬运和发布放在受控 kernel 协议内，覆盖实际写 payload 的线程及其完成关系，再发布 ready。不能仅在某个无关线程放一个 fence 就声称覆盖所有 producer。

这些是既有应用方案的结构说明，不是适用于所有分配和后端的完整代码。HIP [coherence 指南][H3]、[event flags][H4]说明了 release scope；默认 event 的文档冲突见 [D04](semantic_cases.zh-CN.md#d04)。历史可复制代码和数值校验在[原博客代码目录](case-studies/stream-memop/code/README.zh-CN.md)。

两边同名的 `__threadfence_system()` 也不能被当作通用 stream fence 插件。它约束调用线程相关的内存访问，不会自动等待其他 block 的全部生产者，也不自动给任意先前 dispatch 或 SDMA 建立完整发布协议。具体范围应分别按 [HIP 语言文档][H7]、[CUDA fence 文档][C4]解释。

## 7. 适合用于博客或维护者讨论的说法

> AMD 官方给出了 CUDA Driver memop 到 HIP 的名称对应。进一步阅读契约，CUDA 明确描述正常 WRITE 前的 stream 范围 fence；所核对 HIP 对应页描述执行完成顺序，没有同等发布说明。我们的历史测试表明，直接复用依赖通知前发布的协议存在实际移植风险。因此应用需要按 HIP 的内存与同步条件显式建立交接；若希望默认 WRITE 承担更强保证，应先明确适用内存、producer、batch 每项行为和成本，再讨论契约及实现归属。

这个结论有官方文档依据，也保留了实现归属和版本范围的边界；无需把它包装成已经证明的芯片或 runtime 违规。

[M2]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html
[H1]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H2]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H3]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html
[H4]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[H7]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#memory-fence-instructions
[C1]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html
[C2]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141
[C4]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#memory-fence-functions
