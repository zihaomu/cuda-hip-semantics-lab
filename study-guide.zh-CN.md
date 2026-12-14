# HIP 与 CUDA：官方 API 对应关系及语义细节

[English](study-guide.md) · **简体中文**

**查全部接口请看[全目录对照](full_audit/README.zh-CN.md)。** HIPIFY 10.1 的 13 张 CUDA→HIP 官方表共有 9,795 条，5,858 条填写了 HIP 名称。[逐条总表](full_audit/all_entries.zh-CN.csv)保留空映射、编译声明、文档出处和双端实测状态。[行为与契约索引](full_audit/behavior_and_contract.zh-CN.csv)可直接按 API 搜索结论和迁移写法。下文的 47 条是最初 16 个实验主题的选例。

**博客正文已成稿（2026-12-03）：[《CUDA 与 HIP：接口映射之外的语义差异》](blog.zh-CN.md)。** 文章以快速除法、资源销毁、偏移 Memset 和 kernel 配置为主线，并链接到下列实验与证据；配套的源码、日志和移植示例随仓库提供。

**从 CUDA 移植时，先看[16 项 HIP 写法索引](porting/README.zh-CN.md)。** 每项可跳到正文的 CUDA 使用意图、HIP 代码与适用条件。附 [HIP 可执行示例](porting/examples.hip)和 [RTX 5090 原生快速除法对照](porting/results/divide-comparison.json)。

文档核对日期：2026-11-26。主对照为 **ROCm 10.1 / HIP 7.16 与 CUDA 13.0** 的固定版本文档；另核对了 ROCm 10.2 / HIP 7.17 的 stream memop 页面。

**范围已扩展：[第二轮独立 API 实验](lab/ADDITIONAL_RESULTS.zh-CN.md)** 新增 D09–D16，覆盖偏移地址 Memset、stream 销毁、Free、limits、指针属性、动态 shared-memory 上限、priority 和快速除法。新增四类明显运行行为差异，另有设备能力差异与一致性对照；不再围绕原 WRITE/event 协议展开。

**同日实测更新：[lab 第一轮结果](lab/RESULTS.zh-CN.md)** 已完成 R9700/HIP 7.16 与 RTX 5090/CUDA 13.4 的八类对照。kernel→默认 WRITE、WAIT mask、GTE 回绕、ballot 类型和 launch-bounds 编译属性已有实际证据；D05/D08 也发现文档表述不能直接预测本机行为。以下八类是核对项目，不等于八个都已证明的 bug 或完全不同的运行结果。

**官方提供了 API 名称的对应表，但名称对应不等于全部行为保证相同。** 更准确地说，这是移植映射，不是严格的一一映射：部分 CUDA 旧接口和 `_v2` 接口会映射到同一个 HIP 名称。检查代码能否编译后，还要检查参数、合法内存、执行顺序、可见性、能力和版本条件。[AMD 对应表入口][M0]、[HIPIFY Driver 映射][M2]。

本目录把“做同类事情”与“契约完全等价”分开。没有把没有写出的保证解释为禁止提供该保证，也没有把单卡实验外推为所有 AMD/NVIDIA 设备的表现。

## 从哪里看

| 文件 | 内容 |
|---|---|
| [blog.zh-CN.md](blog.zh-CN.md) | 面向读者的完整博客初稿，采用已确认标题 |
| [api_mapping.zh-CN.md](api_mapping.zh-CN.md) | 官方完整映射入口、重点 API 对应、Runtime/Driver 区分 |
| [api_pairs.csv](api_pairs.csv) | 本文围绕 16 个实验主题选取的 47 条对应记录，含 46 条函数映射和 1 条语言限定符对应关系 |
| [semantic_cases.zh-CN.md](semantic_cases.zh-CN.md) | 八类细节：两边怎么写、差在哪里、可能影响、结论强度 |
| [memop_publication.zh-CN.md](memop_publication.zh-CN.md) | #13877 主线：为什么 WRITE 的对应关系不能替代发布契约 |
| [lab/](lab/README.zh-CN.md) | 八类实验设计、同源探针、两端原始日志及结果审计 |
| [lab/ADDITIONAL_RESULTS.zh-CN.md](lab/ADDITIONAL_RESULTS.zh-CN.md) | 新增八组独立场景，含数值、生命周期、内存和 kernel 配置 |
| [sources.zh-CN.md](sources.zh-CN.md) | 19 个官方来源、版本、定位方法和文档冲突 |
| [evidence/official-sources.json](evidence/official-sources.json) | 本轮抓取时间、HTML SHA256、标题和短摘录 |
| [evidence/verification.json](evidence/verification.json) | 本地链接、来源和映射核对记录；不代表 GPU 资格验证 |
| [evidence/blog-review-20261203.json](evidence/blog-review-20261203.json) | 12 月 3 日初稿的关键结论、原始日志身份及链接核对（早于移植示例版） |

移植示例版在追加全目录入口前的正文和日志散列见[历史快照](evidence/porting-review-20261203.json)。当前正文、总表及新实验归档的散列见[全目录核验](full_audit/verification.json)。

## 已经找到的重点

| 编号 | 同类接口 | 文档核对结果 | 结论性质 |
|---|---|---|---|
| D01 | `cuStreamWriteValue*` / `hipStreamWriteValue*` | CUDA 有通知前 stream 范围 fence 的明确描述；HIP 对应页描述执行顺序 | 保证表述不对称 |
| D02 | `cuStreamWaitValue*` / `hipStreamWaitValue*` | HIP 多一个 mask 参数，且 WAIT 指针要求 signal memory | 签名与前提不同 |
| D03 | 同上，默认/GTE 比较 | CUDA 明确采用循环序号比较；HIP 页面展示掩码后的大小比较 | 回绕差异已在两宽度实测确认 |
| D04 | `cudaEventCreateWithFlags` / `hipEventCreateWithFlags` | HIP 有额外 release scope 控制；HIP 自己的默认 scope 说明存在冲突 | 扩展及文档不一致 |
| D05 | `cudaMemcpyAsync` / `hipMemcpyAsync` | 对 pageable host memory，CUDA 写可能同步，HIP 写同步执行 | host 返回行为表述不同 |
| D06 | `__ballot_sync`、`__activemask`、`__shfl_sync` | 掩码位宽不同；默认 subgroup 宽度还取决于 `warpSize` | 类型与硬件条件不同 |
| D07 | `__launch_bounds__` | 第二参数的 occupancy 单位不同 | 官方明确的语言语义差异 |
| D08 | `cudaDeviceSetCacheConfig` / `hipDeviceSetCacheConfig` | HIP 页面称不支持；本机 HIP 实际 success/getter=None，CUDA getter 反映偏好 | 文档/实现偏差及可观察状态差异 |

每条的官方依据、必要限定及移植建议见[逐项分析](semantic_cases.zh-CN.md)。本表不是全部 HIP/CUDA API 的差异清单；完整名称查询使用官方 HIPIFY 表。

## 和此前博客的关系

[原博客](case-studies/stream-memop/blog.zh-CN.md)讲一次真实 CPU/GPU 数据交接问题；这里整理可复用的官方契约核对方法。历史代码、设备、库 hash 和错误计数仍以[博客证据](case-studies/stream-memop/evidence/README.zh-CN.md)为准。

对 #13877，本文采用的表述是：**CUDA 有明确描述的通知前发布语义；所核对 HIP 对应页没有给出相同说明。历史实测暴露了应用移植风险，不能仅凭名称对应认定 CLR 违反已有规范。** 这也是保留实验、接受应用侧显式发布、关闭该实现提案后，仍值得整理这件事的原因。

[M0]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/api_syntax.html
[M2]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html
