# CUDA and HIP across the full API catalog

**English** · [简体中文](README.zh-CN.md)

**The 13 official CUDA → HIP tables in HIPIFY 10.1 contain 9,795 rows. Of these, 5,858 name a HIP counterpart.** We have execution evidence from both platforms for 546 rows. Under the recorded conditions, 189 showed differences in numerical values, return results, timing or output formats. We also identified 103 specific documentation or contract findings, of which 32 overlap with the observed differences. Browse the **[260 findings by API family](behavior_and_contract.md)** or filter the [CSV](behavior_and_contract.csv) by interface, conclusion, porting advice and evidence. [Official HIPIFY catalog](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/hip_supported_apis.html)

**We screened the entire catalog. Behavioral verification remains incomplete.** Of the 5,858 mapped entries, 5,242 still lack both a paired behavior result and an individually reviewed contract finding. These include functions, types, enums and macros. Even among the 2,386 function declarations that both host compilers resolve unambiguously, 2,257 fall into this group. The [open entries](pending_behavior.csv) list each by family and section.

## Where to start

| Question | File | How to read it |
|---|---|---|
| Is there an official mapping? Which evidence is available? | [All 9,795 entries](all_entries.csv) | Filter by `family`, `cuda` or `hip`. Each row retains the original table, version and support flags, documentation, declaration locations and conclusions. |
| What happened on each platform? | [Experiment index](runtime_evidence.csv) | `level` distinguishes numerical, sequence, compilation, capability and NaN encoding results as well as matching controls. A mapping can have several experiments. |
| What do the vendors document? How should I port the code? | [103 contract reviews](reviewed_contracts.csv) | Read `conclusion` alongside `porting`. Two source columns link back to manuals or official mappings. Some entries also have independent hardware results. |
| Which declarations, enums, ABI details or device properties differ? | [2,316 entries in the broad index](difference_index.csv) | Includes declarations, encodings, device properties, documentation and behavior. Filter by `primary=execution_difference` for the 189 observed differences. |
| Which passages need a closer reading? | [Documentation review leads](doc_review_queue.csv) | Topic labels differ across the two passages in 1,002 rows. Read the original text to assess impact. |
| How can I reproduce the results and identify the libraries? | [Reproduction](REPRODUCE.md), [summary](summary.json), [archive checks](verification.json) | Experiments record PCI addresses, compiler options, loaded DSO paths and hashes. Raw device output is in `results/`. |

## Examples that affect code

### 1. Rounding can change a half-to-integer conversion

For the half value `1.5`, `__half2int_rn` returned `2` on the 5090 and `1` on the R9700. Both devices received exactly the FP16 bits `0x3e00`. NVIDIA defines `rn` as rounding to nearest with ties to even. We started with 27 inputs for each of 120 scalar conversion mappings. All 3,240 source patterns matched across devices. There were 142 different results across 30 mappings. [CUDA half conversions](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html) · [AMD mapping](https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Device_API_supported_by_HIP.html) · [Results and input bits](conversion_results.csv)

We then enumerated **all 63,488 finite FP16 bit patterns** with signed 32-bit int as the sole destination. Counts below measure deviations from independent floor, ties-to-even, ceiling and truncation references. Both signed zeros are included. NaNs and infinities were excluded from integer conversion.

| Direction | Native CUDA | Native HIP | HIP after exact widening to float and rounding in the same direction |
|---|---:|---:|---:|
| `rd` down | 0 | 24,576 | 0 |
| `rn` nearest even | 0 | 11,264 | 0 |
| `ru` up | 0 | 24,576 | 0 |
| `rz` toward zero | 0 | 0 | 0 |

```cpp
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// Convert finite half to signed 32-bit int, rounding ties to even.
__device__ int round_half_to_even(__half h) {
    return __float2int_rn(__half2float(h));
}
```

Every finite half has an exact float representation. For the other directions, replace the final conversion with `__float2int_rd`, `__float2int_ru` or `__float2int_rz`. All four variants matched CUDA across the finite domain. Other integer widths, integer-to-half conversions and nonfinite inputs have separate entries and require their own counts. [CUDA results](results/rounding-cuda/manifest.json) · [Native and alternative HIP results](results/rounding-hip/manifest.json)

### 2. A finite complex magnitude can become infinity

cuComplex has 3 types and 23 functions across 26 rows. We compared all three layouts and ran every function. The magnitude of `(2^100, 2^99)` is about `1.4173e30`, within the float range. On the 5090, `cuCabsf` returned finite `0x718f1bbd`. On the R9700, `hipCabsf` returned `+∞`. Complex division has a related edge case. Zero divided by a nonzero complex number with two tiny components can yield zero or NaN. For a wide dynamic range, include both finite examples in regression tests with a high-precision reference. Both platforms passed the ordinary addition control `(1+2i)+(-3+4i)=-2+6i`. [Complex values and bits](complex_results.csv) · [Device tests](complex_kernel.in)

### 3. A matching seed and algorithm name may fail to reproduce training inputs bit for bit

With ordinary Philox and the same seed, a fresh generator reproduced the sequence on each machine. Across machines, only the first four of 1,024 raw outputs matched. The next 1,020 differed. In separate tests of nine generators, all 1,024 words matched for each of Sobol32 and Sobol64. All 1,024 differed for each scrambled variant. Pseudorandom tests fixed legacy ordering. Sobol used two dimensions and the default quasi ordering. For exact replay, save the random words or define the algorithm, counter assignment and output order yourself. For distributional requirements, test the relevant statistics. These experiments did not measure random quality. [rocRAND compatibility with cuRAND](https://rocm.docs.amd.com/projects/rocRAND/en/docs-10.1.0/conceptual/curand-compatibility.html) · [CUDA sequences](results/library-cuda.json) · [HIP sequences](results/library-hip.json)

### 4. An operation may be unsupported even after compilation and handle creation succeed

With valid fresh Rf handles, `cusolverRfSetResetValuesFastMode(OFF)` and `cusolverRfSetNumericProperties(0,0)` both succeeded. Both hipSOLVER calls returned `HIPSOLVER_STATUS_NOT_SUPPORTED`, consistent with AMD's rocSOLVER backend guidance. Check each setter's status before relying on the setting. Another example is the copy attributes of `cudaMemcpyBatchAsync`. HIP 10.1 documents three unsupported attribute parameters. When source access order matters, implement that ordering and source lifetime explicitly on HIP. [hipSOLVER compatibility](https://rocm.docs.amd.com/projects/hipSOLVER/en/docs-10.1.0/howto/usage.html#id2) · [HIP memory APIs](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html) · [Contract reviews](reviewed_contracts.csv)

### 5. Code retrieval can yield different file formats

For the same kernel, NVRTC's `nvrtcGetPTX` produced PTX text. Ordinary HIPRTC `hiprtcGetCode` produced an ELF code object. Another official pairing maps `nvrtcGetCUBIN` to `hiprtcGetBitcode`. CUDA returned ELF for sm_120 and HIP returned LLVM bitcode with `-fgpu-rdc`. Include the backend, target, options and format in cache keys. Use the ordinary GetCode path for loadable AMD modules. This experiment inspected the returned buffer format. [NVRTC](https://docs.nvidia.com/cuda/archive/13.0.0/nvrtc/index.html) · [HIPRTC](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_rtc.html) · [CUDA results](results/runtime-cuda.json) · [HIP results](results/runtime-hip.json)

### Other boundary cases and controls

| Case | Observations and porting implications |
|---|---|
| `__hisinf`, `__saturatef`, packed min/max | Across 65,536 half patterns, `__hisinf` differed only for negative infinity. CUDA returned `-1` and HIP `1`. Test `!=0` for truth. For sign information or CUDA saturation semantics on NaN and signed zero, use the [HIP device functions](portable_semantics.hpp). All four replacements were checked bitwise against [native CUDA output](results/recipe-check.json). |
| BLAS index reductions | For `[NaN,3,1,2]`, FP32/64 CUDA amin/amax returned 3/2 respectively. HIP returned 1 for both. Indices are one-based. Both passed independent finite controls. Define NaN selection or filtering explicitly. [CUDA inputs and results](results/blas-cuda.json) · [HIP results](results/blas-hip.json) |
| 1D FFT and sparse vectors | Six FFT variants across lengths 7, 8 and 17 passed independent DFT tolerance checks in 24 groups. Every group had at least one bitwise difference. With sorted or unsorted unique indices, FP32 sparse Gather, Scatter and Axpby matched independent references elementwise on both platforms. [CUDA](results/transform-cuda.json) · [HIP](results/transform-hip.json) |
| Documentation and shipped libraries | HIP 10.1 lists four single- and double-precision `cyl_bessel_i0/i1` functions as unsupported. All compiled and ran on HIP, matching an independent series at −1, 0, 1 and 2. Qualify each deployment version separately. [AMD math guide](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported) · [32 reference checks](results/bessel-oracle.json) |
| Graph updates | In these headers, `cudaGraphExecUpdate` takes three arguments and writes a result-info structure. HIP takes four and returns an error node and update result separately. Read the fields each side provides for failure diagnostics. [CUDA Graph](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__GRAPH.html) · [HIP Graph](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/graph_management.html) |
| CUB target macros | We checked 11 mapped macros. On device, `CUB_PTX_ARCH` was 1200 and `HIPCUB_ARCH` was 1. In the tested package, `HIPCUB_WARP_THREADS` expanded to an undeclared rocPRIM symbol. Substituting `warpSize` in this kernel returned 32, matching the native 5090 macro. Check constant-expression requirements separately for templates. [HIP diagnostic](results/cub-hip/build.log) · [HIP result](results/cub-hip/manifest.json) · [CUDA result](results/cub-cuda/manifest.json) |

## Coverage of the 13 official tables

Paired runs count distinct official rows, including enum inputs to capability queries. Observed differences use the 189-row definition above. Documentation findings cover conditional backend support, parameters, result interpretation and discrepancies between manuals and shipped libraries. A zero indicates no evidence in that column so far.

| Official table | Rows | HIP name | Paired runs | Observed differences | Documentation findings |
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
| **Total** | **9,795** | **5,858** | **546** | **189** | **103** |

## Counting rules and limitations

- We preserve each family and CUDA name, including aliases, macros, enums, types and removed entries. In 3,937 rows the catalog gives no direct HIP name. Among mapped rows, 29 have a version-specific U flag, 28 an experimental flag and 2 a HIP removal version. Of the original 47 examples, 46 functions link back. The language qualifier `__launch_bounds__` remains in the [original experiments](../lab/RESULTS.md). Separate products such as cuDNN and NCCL are outside these 13 tables.
- Across 391 manual pages, we located symbols or reference tables on both sides for 1,525 rows. After normalizing names and whitespace, 1,493 passages differed and 32 matched. Scanning 399 AMD and 435 NVIDIA SDK headers produced paired comments for 1,382 rows, including 1,216 with wording differences. In total, 2,273 rows have comparable text in manuals or headers. Length, examples and parameter names all affect wording. These counts measure text coverage. The contract table records individual reviews.
- Both compilers measured at least one declaration property for 4,613 rows. Function arity differed in 36 rows, broad return or parameter type shapes in 1,651, constant encodings in 325 and concrete type size or alignment in 56. Four more had an incomplete type on one side. Categories overlap. For example, mapping a typed C++ handle to `void*` changes the prototype shape. Explicitly convert names or fields when persisting parameters, handles or binary protocols across backends.
- Hardware tests used R9700/gfx1201 with ROCm 10.1 / HIP 7.16.26385 and RTX 5090/sm_120 with CUDA Toolkit 13.4.92. The 189 rows include low bits within tolerance, signed zero, result classes and runtime behavior. Separate categories cover 91 NaN-encoding-only differences, 27 query acceptance differences, 35 device property differences and 3 native compilation differences. A passing pair establishes only the tested input and configuration. Different names, precisions, enum values and variants of the same algorithm occupy separate official rows.
- The main manuals were HIP 10.1 and CUDA 13.0. The hipTensor 10.1 entry returned HTTP 404. Supplemental hipTensor 7.2.4, cuTENSOR 2.4.1 and NVIDIA GDS guides are marked in the tables. The pinned SDK lacked the matching cuTENSOR headers. We did not test real GDS storage I/O, multiple GPUs or Windows. Rows without comparable material retain their original positions and available leads. [Sources and retrieval status](contract_pages.json)
