# CUDA–HIP Semantics Lab

**English** · [简体中文](README.zh-CN.md)

When you port a CUDA call to HIP, which parts of its behavior can your code rely on? This project compares the two vendors’ API documentation, runs the same cases on AMD and NVIDIA GPUs, and tests HIP implementations for cases where an application needs the observed CUDA behavior.

**[Open the interactive lab](https://zihaomu.github.io/cuda-hip-semantics-lab/en/)** · [中文版](https://zihaomu.github.io/cuda-hip-semantics-lab/zh/) · [One-minute video](ui/demo.en.mp4) · [Lab guide](ui/README.md)

Try the same FP16 input on both recorded backends, then switch to the tested HIP expression. The five experiments, guided demo and [260 searchable findings](https://zihaomu.github.io/cuda-hip-semantics-lab/en/#index) are available in English and Chinese. To use the lab offline, open [ui/en.html](ui/en.html) after downloading the repository. No GPU is required.

![The same FP16 input of 1.5 returned 2 on the RTX 5090 and 1 on the R9700](ui/preview.en.png)

**[Browse the 260 findings](full_audit/behavior_and_contract.md)** · [Findings as CSV](full_audit/behavior_and_contract.csv) · [Full catalog of 9,795 entries](full_audit/all_entries.csv) · [Read the porting article](blog.md)

For example, `__half2int_rn` returned `2` on the RTX 5090 and `1` on the R9700 for the same exactly representable half-precision input, `1.5`. To get round-to-nearest, ties-to-even behavior on the tested HIP stack, use `__float2int_rn(__half2float(h))`. Every finite half is exactly representable as a float. This expression matched both native CUDA and an independent rounding reference for all 63,488 finite FP16 bit patterns. [CUDA results](full_audit/results/rounding-cuda/manifest.json) · [HIP results for both implementations](full_audit/results/rounding-hip/manifest.json)

## Coverage

The 13 official HIPIFY 10.1 tables contain 9,795 entries, including functions, types, enumerators, and macros. Of these, 5,858 name a HIP counterpart.

| Evidence | Entries |
|---|---:|
| Tested on both platforms | 546 |
| Observed runtime differences on the tested configurations | 189 |
| Findings from API documentation or contracts | 103 |
| Entries in both finding categories | 32 |
| **Distinct entries in the findings list** | **260** |

The 260 entries cover **252 function mappings and 8 enum values**. Differences include return codes, synchronization timing, compiler output formats, and floating-point results that can still fall within tolerance. For 5,242 mapped entries, the audit has neither a two-platform run nor an individually reviewed contract finding. [Counting method](full_audit/README.md) · [Entries awaiting review](full_audit/pending_behavior.csv)

| Tested GPU | GPU driver | SDK |
|---|---|---|
| AMD Radeon AI PRO R9700, gfx1201 | Linux `amdgpu` 7.1.9.31600000 | ROCm 10.1.0, HIP 7.16.26385 |
| NVIDIA GeForce RTX 5090, sm_120 | NVIDIA 615.71.09 | CUDA Toolkit 13.4.92 |

The documentation comparison primarily uses the ROCm 10.1 HIP manuals and the CUDA 13.0 manuals. Each finding identifies its test conditions or source so you can judge whether it applies to your deployment. [AMD environment](full_audit/results/foundation.json) · [NVIDIA environment](full_audit/results/nvidia-environment.txt)

## Explore the project

Every guide, report and article has a language switch below its title. English files use the base name. Chinese documents and CSV tables with explanatory text use the `.zh-CN` suffix. Both editions share API names, row numbers, raw results and source code.

| What you want to do | Where to start |
|---|---|
| Look up a CUDA call, its HIP counterpart, and the evidence for a difference | [Per-entry findings](full_audit/behavior_and_contract.md) · [Contract reviews](full_audit/reviewed_contracts.csv) |
| Port stream, event, warp, or numerical operations using compilable HIP examples | [16 porting cases](porting/README.md) |
| Inspect matched experiments on memory publication, waits, copies, and resource lifetimes | [Lab guide](lab/README.md) · [First experiment series](lab/RESULTS.md) · [Second series](lab/ADDITIONAL_RESULTS.md) |
| Trace the FreeToken case where the CPU observed a GPU notification before the data it announced | [Case study, source, and logs](case-studies/stream-memop/README.md) · [Publication guarantees](memop_publication.md) |
| Find the original API selection and vendor references | [Study guide](study-guide.md) · [API mappings](api_mapping.md) · [Sources](sources.md) |

## Verify the archive

From the repository root, run the following command with Python 3.10 or later. It checks catalog entries, archived results, and file hashes on a CPU-only machine.

```bash
python3 full_audit/verify.py
```

The reproduction guide also explains how to recompute comparisons from raw bit patterns and rerun the FP16 rounding case on a single AMD or NVIDIA GPU. Environment records retain image digests. Paths and PCI addresses in archived commands identify the original test machines. [Reproduction guide](full_audit/REPRODUCE.md) · [Upstream code provenance and licenses](case-studies/stream-memop/code/README.md)
