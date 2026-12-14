# 文档和公开来源索引

[English](references.md) · **简体中文**

核对日期：2026-11-04。固定版本链接用于说明当时合同，不自动代表未来版本；各官方页面的检索时间、HTML hash和短摘录见 [official-sources.json](evidence/docs/official-sources.json)。完整官方网页不随博客包转载。

## 官方API文档

1. [CUDA13.0：CUstreamWriteValue_flags](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141)。关键短语为“memory fence before the write”；说明正常WRITE有类似system fence、但作用于stream的语义，并说明v2不支持no-barrier flag。不要只看现代WRITE函数简介而遗漏flags条目。
2. [CUDA13.0：Stream Memory Operations](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html)。用于查询指针、内存种类、能力及调度限制；不能把轻量memop握手当作任意CUDA任务之间都能被调度器识别的依赖。
3. [HIP10.1：Stream memory operations](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html)。WRITE描述先前命令的执行完成；WAIT文档要求signal memory，并列出单项WAIT查询。该页未提供对应的默认WRITE通知前发布说明。
4. [HIP10.1：Coherence control](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html)。用于选择合法内存、host同步点及system-release event；默认分配的属性可能受flags/环境影响，示例用显式mapped/coherent条件。
5. [HIP10.1：Event management](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/event_management.html)。`hipEventRecordExternal` 在capture时保留external event节点；这里同时需要处理event记录的顺序和生命周期。

以上文案差异支持保守的移植策略，不自动证明某一层违反规范。文章中的API选择还结合了附带的真实输入/输出实验和已合入应用实现。

## 固定源码

6. [FreeToken合并commit](https://github.com/FlashML-org/FreeToken/commit/9cacd0896c9beb67d88c22a38be54236023b4605)：2026-11-03合入，PR #764。
7. [GpuSync的HIP发布/等待](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/kernel/csrc/cpu_moe/gpu_sync_hip.cpp#L247)：每任务event、external recording、reset/ready WRITE，以及native/显式节点路径。
8. [KernelIO的publish/combine](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/kernel/csrc/cpu_moe/gpu_sync_io.cu#L20)：写数据线程参与system fence、单block交接、跳过空任务与融合累加。
9. [启动数值检查和回退](https://github.com/FlashML-org/FreeToken/blob/9cacd0896c9beb67d88c22a38be54236023b4605/python/freetoken/moe/cpu_executor.py#L345)：按activation dtype对照同步CPU参考，处理KernelIO重试、Graph数值失败及API错误。
10. [设备库WRITE helper，LLVM `d6f6cb69`](https://github.com/ROCm/llvm-project/blob/d6f6cb691863e9258034ab48c1dfce21689d5606/amd/device-libs/opencl/src/misc/amdblit.cl#L805)：relaxed、all-SVM-device-scope store；不能脱离caller依赖单独判定该primitive有错。
11. [HSA packet release字段，rocm-systems `02d6cbc7`](https://github.com/ROCm/rocm-systems/blob/02d6cbc71114d691b674a444a948d5d0d705c3a8/projects/rocr-runtime/runtime/hsa-runtime/inc/hsa.h#L2924)：解释dispatch release的时机在kernel完成之后、packet完成之前。它不等同于kernel中通知store之前的发布。

FreeToken实际合并代码快照和Apache-2.0许可随材料提供；两个独立反例的完整来源在 [provenance.json](evidence/provenance.json)。

## 公开实验和评审

12. [#764及合入说明](https://github.com/FlashML-org/FreeToken/pull/764)：应用最终采用KernelIO优先及有序copy回退；合入不表示库提案也已接受。
13. [RTX5090独立实测](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6435423373)：直接kernel、两宽度、三个尺寸，共5000轮；提供公开可复制代码与记录。
14. [R9700/W7900D及NVIDIA应用测试报告](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6520510101)：其他测试者公开的应用资格与层延迟；博客与本地原始实验分开标注。
15. [W7900D与R9700差异的后续分析](https://github.com/FlashML-org/FreeToken/pull/764#issuecomment-6533314804)：映射/缓存和固件操作的解释属于报告者的分析，不在博客中升级为独立确认的唯一根因。
16. [库层提案 #13877](https://github.com/ROCm/rocm-systems/pull/13877)：核对时仍open且未合入，原head为 `65467398df1f6781507dda33227d8f4cf078a2c7`。正文按当前库补丁未获接受的前提选择应用方案。
17. [模型三方案集中跟进](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6443439345)：候选正确性与性能边界，含全部慢轮；不能用这些数据宣称已部署CLR修复或稳定模型提速。

博客包保存PR的状态元数据、公开评论/评审链接和body hash，供定位当时记录；不全文转载review文本，也不包含私信。全部技术结论保持在代码、文档及公开证据的范围内。
