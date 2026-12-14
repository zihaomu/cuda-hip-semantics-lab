# GPU 已经通知，CPU 为什么还读到旧数据？一次 HIP/CUDA 内存交接的排查与写法

[English](blog.md) · **简体中文**

> 2026-11-05更新：库提案 #13877 已由作者关闭、未合入，[关闭回复](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6646606759)确认按当前HIP契约选择应用侧显式发布。下文11-04的open状态属于当时快照；实验结果及技术建议保留。

2026-11-04 · 独立复现数据采集于 2026-10-27；应用落地状态核对到 2026-11-04。

在 FreeToken 的 CPU/GPU 混合 MoE 推理中，GPU 会把激活和路由交给 CPU，CPU 计算部分专家，再把结果交还给 GPU。这个过程中，最危险的失败不是程序崩溃，而是双方握手正常、模型却使用了上一轮输入。

我们实际遇到了这样的序列：GPU 先生产数据，再写 `ready`；CPU 看到本轮 `ready`，立即读输入，却读到了旧值。独立 HIP/C++ 程序也能复现，因此问题不依赖模型或 PyTorch。

相应的 RTX 5090/CUDA 对照没有观察到旧数据。这篇文章把代码、文档和测量摆在一起，说明移植时应该依赖哪些保证，以及在已有 ROCm 上如何完成正确的数据交接。它采用一个工程前提：**不要依赖尚未合入的库补丁，应使用现有 HIP 接口建立明确的发布边界。**

应用修复 [FreeToken #764](https://github.com/FlashML-org/FreeToken/pull/764) 已于 2026-11-03 合并。库层提案 [ROCm/rocm-systems #13877](https://github.com/ROCm/rocm-systems/pull/13877) 在本文核对时仍然 open、尚未合入；reviewer 对接口保证、修复层和成本有明确异议。本文接受这些问题尚未解决，不把这次现象描述为已证实的芯片、驱动或固件缺陷。

## 1. 我们需要的，是“数据先到，通知后到”

原始业务流程可以缩成：

```text
GPU: D2H(activation, expert_ids, weights)
     → WRITE(ready)

CPU: acquire-load(ready)
     → read inputs → compute experts → release-store(done)

GPU: WAIT(done) → read/copy CPU results → continue
```

这里有两个不同的地址：业务数据 `payload`，以及一个很小的通知变量 `ready`。我们希望 CPU 一旦观察到本轮通知，就能读取本轮数据。

```mermaid
flowchart LR
    A[GPU 写入本轮 payload] --> B[通知之前的系统范围发布]
    B --> C[GPU 更新 ready]
    C --> D[CPU acquire 观察 ready]
    D --> E[CPU 读取本轮 payload]
```

Stream 中的执行先后，和 CPU 通过另一个地址观察数据的先后，是需要分别确认的保证。`acquire` 是接收方的约束，不能替发送方补出没有发生的发布。`volatile` 也不能代替设备端的内存发布。

还有一个常见误区：**flag 使用了合法 signal memory，不代表另一块 payload 自动获得了发布保证。** 通知地址是否可用、payload 是否可由 CPU/GPU 访问、内存的一致性属性，以及两个地址之间的先后关系，需要逐一处理。

## 2. 一个不包含模型、拷贝或 Graph 的反例

为了排除 D2H 实现和 Graph 的干扰，我们采用 reviewer 建议的直接 kernel 场景：

1. 分配 CPU/GPU 都能合法访问的 payload，通知使用单独的 allocation。
2. 每轮先把 payload 填成 `0xa5`，让旧数据容易识别。
3. 一个 256 block × 256 thread 的 kernel 写入随 epoch 变化的模式。
4. 同一个非默认 stream 提交一次默认 WRITE，通知 CPU。
5. CPU 以 acquire 观察 epoch，立即复制并逐 word 检查 payload。
6. **CPU 检查完成之后**，主线程才执行 stream synchronize，并另做一次检查。

这个反例没有应用侧 GPU fence，没有 GPU WAIT，也没有前置 `WRITE(done=0)`。后者可能改变提交或发布时序，不能用包含额外 WRITE 的通过结果替代单次通知测试。

两边的生产 kernel 做同一件事：

```cpp
// 示意；完整、带超时和错误检查的源码见 code/ 目录。
__global__ void writeDataShader(uint32_t* output, size_t words, uint32_t epoch) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < words; i += size_t(gridDim.x) * blockDim.x) {
    output[i] = 0x80000001u ^ (epoch * 107u) ^ (uint32_t(i) * 13007u);
  }
}
```

NVIDIA 一侧使用 CUDA runtime 启动 kernel，使用 **CUDA Driver API** 提交通知：

```cpp
writeDataShader<<<256, 256, 0, stream>>>(payload_device, words, epoch);
RT(cudaGetLastError());
DR(cuStreamWriteValue64(reinterpret_cast<CUstream>(stream),
                      reinterpret_cast<CUdeviceptr>(ready_device),
                      epoch, CU_STREAM_WRITE_VALUE_DEFAULT));
// CPU 在 cudaStreamSynchronize 之前取得快照。
```

这里的接口是 `cuStreamWriteValue64`，不是一个叫 `cudaStreamWriteValue64` 的 runtime 接口。完整程序负责初始化兼容的 CUDA context，并用 GPU 可用的设备别名传递地址。

AMD 一侧对应的提交是：

```cpp
hipLaunchKernelGGL(WriteDataShader, dim3(256), dim3(256), 0, stream,
                   payload_device, words, epoch);
MEMOP_CHECK(hipGetLastError());
MEMOP_CHECK(hipStreamWriteValue64(stream, ready_device, epoch,
                                 hipStreamWriteValueDefault));
// CPU 同样在 hipStreamSynchronize 之前取得快照。
```

HIP payload 使用 `hipHostMallocMapped | hipHostMallocCoherent`，并通过 `hipHostGetDevicePointer` 取得设备别名；HIP 通知使用 `hipExtMallocWithFlags(..., hipMallocSignalMemory)`。CUDA 使用各自合法的 mapped pinned allocation。两边比较的是相同的逻辑协议，并非声称两种硬件的缓存策略或物理内存属性完全相同。

两边的 CPU 观察者遵循同一顺序，完整版本有等待超时：

```cpp
while (__atomic_load_n(ready_host, __ATOMIC_ACQUIRE) != epoch) {
  // 完整程序在此检查超时；此处仅展示观察顺序。
}
std::memcpy(snapshot.data(), payload_host, bytes);
validate_every_word(snapshot, epoch);  // 不先同步stream，不拿当前payload当参考
```

完整原始源码：[CUDA](code/cuda_memop_publication.cu)、[HIP kernel/WRITE/event](code/strict-kernel-event.cpp)。这些文件保持历史实测源码的字节不变，SHA256 可以离线核对。

## 3. 实测：通知时不正确，同步后正确

本节使用两个独立主机上的历史实测，不是本轮重新跑的新数据。

| 项目 | NVIDIA 对照 | AMD 对照 |
|---|---|---|
| GPU | GeForce RTX 5090 / sm_120 | Radeon AI PRO R9700 / gfx1201 |
| 软件身份 | nvcc 13.0.88，libcudart 13.0.96，driver 615.71.09 | 锁定 ROCm10.1 foundation，stock HIP 7.16.26385 |
| 通知 | 默认 CUDA driver WRITE32/64 | 默认 HIP WRITE32/64 |
| payload | mapped host memory | mapped coherent host memory |
| 基础提交方式 | Eager | Eager |

AMD 的 ROCm 发行身份与 HIP 组件版本是两项信息；不要把 HIP 7.16 读成“本节使用 ROCm 7.16”。独立程序没有加载 PyTorch。实际 DSO 路径与 hash 均保留在证据中。

每个宽度分别运行 4 KiB ×250轮、1 MiB ×2000轮、8 MiB ×250轮，两个宽度合计5000轮：

| 协议 | CPU 通知时含错误的快照 / 已检查轮数 | stream 同步后错误 | 超时 |
|---|---:|---:|---:|
| RTX5090：kernel → 默认 WRITE | 0 / 5000 | 0 | 0 |
| R9700：kernel → 默认 WRITE | 4991 / 5000 | 0 | 0 |
| R9700：kernel → system-release event → 默认 WRITE | 0 / 5000 | 0 | 0 |

**一轮只算一次快照错误**：即便里面有十万个 word 不匹配，也不是十万次独立失败。表中的错误率是这个刻意构造的协议测试的结果，不是 GPU 的一般读内存错误率。

例如，1 MiB、64位通知的原始 HIP 日志是：

```text
IDENTITY hip=71626385 pci=0000:c3:00.0 arch=gfx1201 width=64 bytes=1048576 mode=eager ready=signal
MISMATCH epoch=1 wrong_words=76676
MISMATCH epoch=2 wrong_words=102188
RESULT {"width":64,"bytes":1048576,"iterations":2000,"checked":2000,"bad_before_sync":2000,"bad_after_sync":0,"bad_words":208712448,"timeout":0}
```

加入 event 后，同规格2000轮的 `bad_before_sync`、`bad_after_sync` 均为0。CUDA 同规格2000轮也均为0。原始日志分别在 [HIP 无 event](evidence/hip/matrix-kernel-eager-none-64-1048576-2000.log)、[HIP 有 event](evidence/hip/matrix-kernel-eager-system-64-1048576-2000.log)、[CUDA](evidence/cuda/write64-1048576bytes.log)。

Graph 也能保留这个差异。HIP 的 eager、原生 capture、显式 Graph 三组共15000轮，未加 event 时14991轮出现旧数据；加 event 后0/15000。另一个严格 D2H→通知→CPU计算→结果回传程序，四种提交模式合计20000个任务，无 event 时16789个任务的 CPU 输入和对应 GPU 输出错误，加 event 后均为0。输入/输出错误是同一批任务，不能相加算成33578个任务。

CUDA 的5000轮独立对照只有 Eager kernel producer，不能把它写成“CUDA 的所有 D2H/Graph 模式也验证过”。完整分组见[数据说明](evidence/README.zh-CN.md)。

## 4. API 名字相近，文档里的承诺不同

在 [CUDA13.0 的 WRITE flags 说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141)中，正常 WRITE 行为包含写入前的 fence，其语义类似 `__threadfence_system()`，但作用于 stream；同处说明 v2 不支持 no-barrier flag。

这是默认通知为什么可以成为数据交接点的一项文档依据。它仍不取消内存分配、设备别名和访问方式的前提，也不承诺任意指针、外设或并发协议都安全。

[HIP10.1 的 stream memory operations 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html)将这组接口标为 Beta，描述的是 WRITE 在同一 stream 中先前命令完成执行之后发生。该页没有给出等价的通知前发布文案；WRITE 的 flags 还被描述为保留参数。不要凭名字相近就把 CUDA 的 barrier 选项和承诺搬过来。

| 需要区分的保证 | 应用实际需要确认的内容 |
|---|---|
| 执行顺序 | 操作在 stream 里排在谁后面 |
| 同步范围 | 是否覆盖 CPU 等其他 agent |
| 发布时机 | 数据是否在通知可见之前发布 |
| 内存条件 | payload/flag 是否允许这种 CPU/GPU 访问 |
| Graph 保留 | 所需动作是否随每次 replay 真正执行 |

因此，“CUDA 通过、HIP 失败”可以说明已测协议存在行为差异；**它不能独自判定 HIP 违反了已有合同，更不能定位某个硬件组件违约。** 即使最终按功能增强而不是 bug 修复处理，应用仍需要现在就正确工作。

## 5. 从实现看，SYSTEM scope 为什么还不够

在调查使用的[固定设备库源码](https://github.com/ROCm/llvm-project/blob/d6f6cb691863e9258034ab48c1dfce21689d5606/amd/device-libs/opencl/src/misc/amdblit.cl#L805)中，WRITE helper 的核心是：

```cpp
atomic_store_explicit(ptrUlong, value,
                      memory_order_relaxed, memory_scope_all_svm_devices);
```

这里同时出现了 system 范围和 relaxed 顺序。范围回答“哪些观察者属于这次操作”，顺序回答“之前哪些写入必须先被观察”；两者不能互相替代。我们也不能脱离 caller 的屏障和依赖，只看这一行就断言 helper 错了。

另一个关键是通知 kernel 的**结束 release**。如果 CPU 观察的是 kernel 中途发出的 `ready` store，那么 kernel 结束时才发生的 release，不能被当作 CPU 读数据之前已经经过的发布点。调查中的 AQL 对照支持这个方向，但没有唯一确定旧数据停在某一级缓存，更没有证明固件忽略了已经请求的保证。

这也是为什么本文不建议随便插入一个“只执行 `__threadfence_system()` 的空 kernel”就结束分析。CUDA WRITE 文档说的是 stream 范围；一个设备线程里的 fence 是否足以覆盖其他 kernel、workgroup 或 SDMA producer，需要额外的同步链论证。

## 6. 在现有 HIP 上怎么写

### 做法 A：CPU 等明确的 host 同步点

如果 CPU 可以阻塞，这是最容易理解和维护的基线：

```cpp
HIP_CHECK(hipMemcpyAsync(host_payload, device_payload, bytes,
                        hipMemcpyDeviceToHost, stream));
HIP_CHECK(hipStreamSynchronize(stream));
consume_on_cpu(host_payload);  // 在 host 同步之后读取
```

也可以记录适当的 event 并让 CPU 等它完成。HIP 的[一致性控制文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html)列出了同步点的可见性范围，并允许用 `hipEventReleaseToSystem` 请求 event 的 system release。内存类型仍要符合该同步方式。

代价是 CPU/GPU 重叠可能减少。对已有 MoE 往返协议，也不能把 `hipStreamSynchronize` 放在“GPU 已经 WAIT(done)、CPU 还没计算 done”的位置，否则会形成循环等待。最简单的同步基线应该把 CPU 读取放在 GPU WAIT 入队之前，或者重新组织依赖。

### 做法 B：在数据与通知之间放一个明确的发布 event

保留异步握手和 Graph，可以采用在本机验证过的顺序：

```text
D2H 或 kernel 产生 payload
→ system-release event
→ WRITE(ready)
→ CPU acquire/read/compute
→ CPU release(done)
→ GPU WAIT(done)
```

关键调用如下，错误检查宏及完整程序在附带源码中：

```cpp
hipEvent_t publication = nullptr;
HIP_CHECK(hipEventCreateWithFlags(
    &publication, hipEventDisableTiming | hipEventReleaseToSystem));

// stream 上此前已排好本轮 payload 的生产/复制。
HIP_CHECK(hipEventRecordWithFlags(publication, stream, hipEventRecordExternal));
HIP_CHECK(hipStreamWriteValue64(stream, ready, epoch, hipStreamWriteValueDefault));
```

这里两个 flag 解决不同问题：`hipEventReleaseToSystem` 请求 event 记录时的系统范围发布；`hipEventRecordExternal` 让 capture 保留实际 event-record 节点，随 Graph 重放。[Event 文档](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html)描述了后者，不能只看 `hipEventRecord` 返回成功。

应用需要保持 event、输入输出 buffer 和通知参数的生命周期，覆盖 Graph replay 与 recapture；并避免多个未完成的 event recording 竞争同一 event。对并发 graph/多路 in-flight 工作，不能无条件共享一个全局 event。FreeToken 的合入实现按任务保存 event，具体实现见[固定合并源码](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/kernel/csrc/cpu_moe/gpu_sync_hip.cpp#L247)。

这一做法有明确的 API 意图和当前测试支持，但本文没有把它扩大到所有内存类型、peer/NIC、所有 GPU 或任意并发协议。额外 event 控制组中，default/device event 也出现过通过，因此本次实验并不能唯一归因于某条特定 cache 指令；应用选择显式 system-release event 的理由，是表达所需语义。

### 做法 C：让写数据的 kernel 自己完成发布

对每层输入很小、握手频繁的业务，可以把复制和通知融合起来。FreeToken 已有的 KernelIO 正是这样做的：一个 block 的线程复制输入，**每个写线程**执行 system fence，然后 block 同步，再由负责通知的线程更新 flag。

下面摘出[合并代码](code/freetoken/gpu_sync_io.cu)的发布部分；省略号代表输入复制，不能直接当作完整 kernel 编译：

```cpp
// 省略：同一 block 内协作写入 io_x、io_ids、io_w。
__threadfence_system();
__syncthreads();
if (threadIdx.x == 0) {
  *has_cpu = 1;
  *done = 0;
  __threadfence_system();
  *ready = task;
  __threadfence_system();
}
```

这是写数据的线程参与发布；不要简化成“任意一个线程最后 fence 一次就能发布所有其他线程的数据”。`__syncthreads()` 仅覆盖同一 block，也不能直接照搬到多 block 的通知设计。

KernelIO 的收益还有合并多次小复制、跳过没有 CPU route 的任务，以及融合 CPU 输出读取和累加。它更快并不意味着“system fence 免费”，也不意味着复制或等待 API 本身存在等量性能问题。高性能自定义协议仍要针对内存、dtype、Graph 和 CPU/GPU 双向交接验证真实数据。

## 7. FreeToken 最终合入了什么

最终合入的 `9cacd0896c9beb67d88c22a38be54236023b4605` 并不是强制所有 AMD 路径使用 event：

- BF16 条件满足且 probe 通过时，优先使用已有 KernelIO。
- KernelIO 不可用，或 FP16/FP32 等走复制路径时，使用适当的 copy/event/memop 交接；没有 memop 握手时，Eager 有 host-function 回退。
- 启动检查针对模型实际 activation dtype，并与**同步 CPU 执行的独立参考**比较；覆盖变化输入、路由、空 CPU 任务及 Hybrid 累加。
- BF16 KernelIO 数值检查失败时会重试有序 copy 路径；若 Eager 正确而 Graph 不正确，各 TP rank 一致关闭 decode graphs。Eager 错误或 capture/runtime API 错误会终止启动。

这样做很重要：Eager 和 Graph 如果共享同一错误交接方式，二者“彼此相等”也可能一起算错。同步独立参考比仅比较两个异步路径更可靠。

合并前的[公开测试报告](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6520510101)给出的现象是：R9700 的无 event 数值诊断10次均失败；event 和 KernelIO 在 R9700、W7900D 上各10次均通过。W7900D 没有复现同一无 event 失败。它是另一轮、另一位测试者的报告，不与前文5000轮原始数据混计。

同一报告的三层 FP8/BF16 小工作量，H2048/I768/E8/K4、batch1、四个 CPU worker、Hybrid 累加且每 token 一个 CPU 专家，三进程中位延迟如下：

| GPU | event＋copies＋memops | KernelIO |
|---|---:|---:|
| R9700 | 103.08 µs | 91.92 µs |
| W7900D | 112.56 µs | 94.74 µs |

这是特定 IO 路径的小工作量比较，不是两张卡的通用性能排名，也不是补丁相对整个 main 的模型加速。历史模型测速还存在未定位的长尾停顿，不能用删掉慢轮后的速度推断同步成本；相关三轮原始汇总放在 [historical-model](evidence/historical-model/timing-summary.json)。

## 8. 为什么一张 AMD 卡复现，另一张没有

这正是不能把通过当成跨平台合同的原因。分配属性、缓存策略、执行路径、运行库与固件的组合，可能让某种未明确发布的序列在一张卡上暂时表现正确。

后续[公开调查](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6533314804)提出 W7900D 的映射策略、SYSTEM-acquire 处理中的额外 writeback 等可能解释，并提供了控制实验。这些是测试者对指定栈的分析，不是本文独立确认的唯一物理根因。生产代码应选择所需的发布语义，而不是按 GPU 型号猜测可以去掉它。

## 9. 怎样复现和迁移

本目录包含原始 C++ 源码、原始日志、实际运行库身份和离线核对脚本。[复现指南](reproduce.zh-CN.md)给出 build/run 命令，分别记录退出码、超时和加载 DSO；失败控制组返回非零，不能记成通过。

迁移 CPU/GPU 交接时，我会先做这几件事：

1. **画出数据和通知的完整路径**，确认 payload 与 flag 的分配方式、设备别名及系统范围。
2. **先建立一个明确正确的同步基线**，再选择 event 或融合 kernel 等优化。
3. **把发布放在通知之前**；CPU `acquire` 和“通知值有变化”不能替代它。
4. **单独检查 capture/replay**，验证真实 payload 随每轮改变，不能只检查节点数或通知次数。WAIT 支持也不能充当 batch/Graph 的通用能力查询。
5. **保留失败、超时和内存/库身份**。Graph 捕获缺口、发布错误、数值差异、OOM 与长尾停顿，需要各自的证据。

这次最实用的收获是：HIP 可以通过现有同步接口与经过验证的应用协议完成 CPU/GPU 交接；移植通知代码时，需要读到内存顺序的具体承诺，不能让 API 名字相似或某张卡上的通过结果替我们作决定。

---

资料入口：[官方文档与固定源码索引](references.zh-CN.md) · [数据范围、版本与 SHA256](evidence/README.zh-CN.md) · [原始 CUDA/HIP 源码](code/README.zh-CN.md)

本文没有新增 GPU 测量，没有发布私下沟通内容，也没有将未合入库候选描述成已部署修复。关于当前生产栈的结论，应以它实际使用的版本、内存配置和重新验证结果为准。
