"""Reviewed claims with per-symbol primary links. Related calls do not count as separate runtime trials."""
# Each tuple gives CUDA spellings, the kind of evidence, a scoped observation and the porting action.
CASES=[
 ('nvrtcGetPTX nvrtcGetPTXSize','format_contract',
  'NVRTC 的 PTX 路径产生文本；普通 hipRTC GetCode 路径产生可装载的 AMD code object。大小查询分别描述各自的缓冲区。',
  '缓存键包含后端、架构、编译选项与格式。HIP 用 hiprtcGetCodeSize/hiprtcGetCode，按二进制长度保存。'),
 ('nvrtcGetCUBIN nvrtcGetCUBINSize','format_contract',
  'HIPIFY 将这两个 CUDA binary 接口映射到 hipRTC 的 bitcode 接口；HIP 的 -fgpu-rdc 产生 LLVM bitcode，CUDA sm 目标的 CUBIN 是设备二进制。',
  '需要可装载的 AMD 模块就走普通 GetCode；要继续链接 LLVM IR 才用 GetBitcode。'),
 ('cudaMemcpyBatchAsync','argument_contract',
  'CUDA 为 attrs/attrsIdxs/numAttrs 规定逐组拷贝属性；HIP 10.1 明列这三个参数目前未支持。此条是参数契约核对。',
  '原程序依赖 source-access-order 等属性时，分解为显式有序的 hipMemcpyAsync 并保证源的生命周期。'),
 ('cudaStreamBeginCaptureToGraph','argument_contract',
  'CUDA 接受用于每个依赖的可选 edge-data 数组；HIP 10.1 要求 dependencyData 传 nullptr。',
  '普通依赖使用空指针。依赖非默认边语义时，先重构为有明确先后关系的节点再 capture。'),
 ('cudaGraphExecUpdate','signature_contract',
  'CUDA 使用 resultInfo 结构，HIP 以 hErrorNode_out 和 updateResult_out 两个独立输出参数报告更新结果。',
  '为两端分别实现错误信息适配，读取各自提供的字段。'),
 ('cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags','argument_contract',
  'CUDA 文档定义在缓存影响 occupancy 的平台上禁用 caching override 的 flag；HIP 将 flags 描述为目前忽略。',
  '在 HIP 上用真实 block 大小和动态 LDS 重新查询、测量。不要把 CUDA cache override 当作可移植的控制。'),
 ('curandMakeMTGP32KernelState','argument_contract',
  'hipRAND 明确区分后端：cuRAND 路径需要用同一组 params 初始化 k，rocRAND 路径忽略 k。',
  '双后端程序在调用前按 cuRAND 要求初始化参数。仅在锁定 rocRAND 后端的路径上省略。'),
 ('CUFFT_XT_FORMAT_1D_INPUT_SHUFFLED','backend_support',
  'cuFFT 文档为多 GPU 的特定一维 FFT 描述这种预重排子格式；hipFFT 文档明确 rocFFT 后端未实现该子格式。',
  '去掉对这项预重排的依赖，按目标后端支持的 descriptor/布局重建数据分布并验证输出。'),
 ('cuFileRead cuFileWrite','documentation_scope',
  '所核对的 NVIDIA GDS 独立产品参考列出 host 或 device memory；HIP 10.1 的同步 I/O 函数页将缓冲区描述为 GPU buffer。尚未用 host 缓冲区作 I/O 对照。',
  '双后端的 GPU 直通路径使用各自支持的 GPU buffer。普通主机文件 I/O 使用主机接口。'),
 ('cudaSetDeviceFlags','documentation_scope',
  'HIP 将 LmemResizeToMax 记为静默忽略；CUDA 13.0 记为弃用，保留本地内存大小的行为已是不可关闭的默认行为。',
  '移植时移除对该标志动态改变分配策略的依赖；此文案差异不等于两端测到了不同的显存用量。'),
 ('cyl_bessel_i0 cyl_bessel_i0f cyl_bessel_i1 cyl_bessel_i1f','guide_vs_execution',
  'HIP 10.1 math guide 在 Unsupported 表列出这四项，HIPIFY 给出同名映射；原包 HIP 编译、GPU 执行成功。在 -1、0、1、2 上另与独立级数对照。',
  '需要这些函数时，给每个目标后端加编译和数值资格测试，按应用输入范围制定容差。'),
 ('__saturatef','special_values',
  'CUDA 明确 NaN 及非正数产生 +0。所测 HIP 对 quiet NaN 保留 NaN，-0 也保留符号。',
  '需要该 CUDA 边界时用 portable_semantics.hpp 中 cuda_saturate。'),
 ('__hisinf','special_values',
  'CUDA 的 half 判无穷函数约定 -∞ 返回 -1、+∞ 返回 1。实测 HIP 对二者都返回 1。',
  '只判真假用 !=0；若代码依赖符号，用 cuda_half_isinf。'),
 ('__hadd_sat __hsub_sat __hmul_sat __hfma_sat __hadd2_sat __hsub2_sat __hmul2_sat __hfma2_sat','special_values',
  'CUDA 饱和 half 运算规定将 NaN 结果变成 +0；测试覆盖标量与 half2，在 R9700 与 5090 观察到类别差异。各函数的原始输入和结果见 half_results.csv。',
  '若需要 CUDA 的 NaN 策略，逐 lane 在同一精度的运算结果上显式饱和；FMA 保留融合和舍入，不能拆成两次舍入。'),
 ('cuStreamWriteValue32 cuStreamWriteValue64','publication_contract',
  'CUDA 默认 WRITE 有通知前 stream 范围 fence 的文字；核对的 HIP 页讲前序执行完成。原实验在特定 payload 上看到通知与 CPU 数据可见性差异。',
  '参考既有 D01/D04：同 stream 明确系统 release 和独立信号槽。'),
 ('cuStreamWaitValue32 cuStreamWaitValue64','wait_contract',
  'CUDA cyclic GTE 按回绕差值，HIP 文档列出带掩码的比较，HIP 还有独立 mask 参数。32/64 两宽度已测。',
  '全字 EQ 使用全位 mask。循环序号需要保留差值符号语义，或重写生产者协议。'),
 ('cudaStreamDestroy','completion_contract',
  'CUDA 对有在途工作的 stream 描述为立即返回；HIP 文档允许等待，本机观察到了等待。',
  '需要非阻塞前台时转交 ticket，完成后回收。'),
 ('__fdividef','special_values',
  'CUDA 规定极大有限分母区间的特例，原生 HIP 快速除法在这组边界上给出不同结果。',
  '选择普通除法或针对该区间的兼容函数，见既有 D16。'),
]
# Only expand suffixes explicitly addressed by the vendor's compatibility guide.
SOLVER='https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html'
NVSOL='https://docs.nvidia.com/cuda/archive/13.0.0/cusolver/index.html'
RNG='https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html'
NVRNG='https://docs.nvidia.com/cuda/archive/13.0.0/curand/host-api-overview.html'
FILE='https://rocm.docs.amd.com/projects/hipFile/en/docs-10.1.0/reference/hipFile-cuFile-compatibility.html'
GDS='https://docs.nvidia.com/gpudirect-storage/api-reference-guide/cufile-api-functional-specification.html'
HIPW='https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html'
NVW='https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html'
SOURCE_OVERRIDES={}
def rule(names,kind,observation,port,hip_doc,cuda_doc):
    CASES.append((' '.join(names),kind,observation,port))
    for n in names:SOURCE_OVERRIDES[n]=(cuda_doc,hip_doc)
def dense(op):
    return ['cusolverDn'+dtype+op for dtype in 'SDCZ']
rule(['cusolverRf'+n for n in ('BatchAnalyze','BatchRefactor','BatchResetValues','BatchSetupHost','BatchSolve','BatchZeroPivot','SetAlgs','SetMatrixFormat','SetNumericProperties','SetResetValuesFastMode')],
     'backend_support','hipSOLVER 的兼容指南逐名列出这些 Rf 接口在 rocSOLVER 后端返回 NOT_SUPPORTED；NVIDIA 给出对应的 Rf 操作。',
     '按后端的实际返回码选择求解路径，不要仅凭已链接的符号启用批量重分解。',SOLVER+'#id2',NVSOL)
rule(['cusolverSp'+t+'csrlsvchol'+h for t in 'SD' for h in ('','Host')],
     'argument_contract','AMD 兼容指南说明该组 Cholesky API 在 reorder=1 时使用 AMD 排序代替 CUDA 所要求的 RCM。',
     '依赖指定排列时，在应用中显式生成并应用所需的排列，数值回归检查残差。',SOLVER+'#unsupported-methods',NVSOL)
rule(['cusolverSpScsrlsvqr'],'backend_algorithm','AMD 说明这个单精度稀疏 QR 路径会转为稠密矩阵，且不支持重新排序。',
     '估算稠密化的 O(n²) 空间；大规模稀疏问题选用有相应稀疏实现的路径。',SOLVER+'#unsupported-methods',NVSOL)
rule(['cusolverDn'+t+t+op for t in 'SDCZ' for op in ('gels','gesv')],
     'output_contract','对这些兼容入口，rocSOLVER 后端没有实现迭代改进，niters 不作为迭代次数输出。',
     '不要用 niters 决定收敛或重试；自行检查残差，确需迭代改进时显式实现。',SOLVER+'#arguments-not-referenced-by-rocsolver',NVSOL)
rule(dense('gesvdaStridedBatched'),'output_contract','兼容指南说明 rocSOLVER 不使用这组 batched SVD 的 hRnrmF 输出。',
     '使用输出矩阵自行计算所需的残差范数。',SOLVER+'#arguments-not-referenced-by-rocsolver',NVSOL)
rule(dense('gesvd_bufferSize'),'workspace_contract','rocSOLVER 的空间需求依赖 jobu/jobv，兼容入口没有这两个参数，HIP 需取多组请求的最大值。',
     '在 HIP 上重新查询。若分配紧张，可改用带实际 jobu/jobv 的 hipSOLVER 常规入口。',SOLVER+'#performance-implications-of-the-hipsolverdn-api',NVSOL)
rule(dense('getrf'),'workspace_contract','这组兼容入口没有 lwork，rocSOLVER 路径要在调用内再次查询空间大小。',
     '调优时比较可显式传工作区大小的 hipSOLVER 常规 API，保留每设备查询结果。',SOLVER+'#performance-implications-of-the-hipsolverdn-api',NVSOL)
rule([n for op in ('getrs','potrs','potrsBatched','potrfBatched') for n in dense(op)],
     'workspace_contract','这些兼容入口未显式接收工作区。AMD 指南说明 rocSOLVER 后端需要非零工作区，并会通过自动工作区机制提供。',
     '评估隐式分配开销；可以使用明确传入工作区的常规 hipSOLVER 路径。',SOLVER+'#performance-implications-of-the-hipsolverdn-api',NVSOL)
rule(['CURAND_RNG_'+k for k in ('PSEUDO_XORWOW','PSEUDO_MRG32K3A','PSEUDO_MTGP32','PSEUDO_PHILOX4_32_10','PSEUDO_MT19937','QUASI_SCRAMBLED_SOBOL32','QUASI_SCRAMBLED_SOBOL64')],
     'rng_contract','rocRAND 的兼容性表将此算法列为不保证与 cuRAND 的 legacy 序列逐项相同（相同种子、维数和偏移）。',
     '精确回放要保存随机输入或共享算法、计数器与输出顺序协议；统计分布和序列逐项相同是不同要求。',RNG,NVRNG)
rule(['cuFileDriverOpen','cuFileDriverClose','cuFileDriverClose_v2'],'lifecycle_contract',
     'hipFile 的兼容指南提示 open/close 的副作用和计数可能不同；CUDA Close 两个名称在 HIPIFY 中指向同一入口。',
     '显式管理库的所有者和成对关闭，避免跨两个后端推断相同引用计数。',FILE,GDS)
rule(['__all_sync','__any_sync','__ballot_sync','__match_all_sync','__match_any_sync','__shfl_sync','__shfl_down_sync','__shfl_up_sync','__shfl_xor_sync'],
     'warp_mask_contract','这些同步 warp 内建函数的参与 mask 在 AMD HIP 中是 64 位，CUDA 是 32 位；两端都要求参与 lane 遵守调用约束。',
     '使用对应宽度与真实参与者构造掩码；CUDA 32-lane 子组的 shuffle 显式传 width=32。',HIPW,NVW)
