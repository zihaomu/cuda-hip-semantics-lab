# HIP and CUDA API mappings and semantic details

**English** · [简体中文](study-guide.zh-CN.md)

**For all APIs, see the [full audit](full_audit/README.md).** The 13 official HIPIFY 10.1 CUDA→HIP tables contain 9,795 entries, including 5,858 with HIP names. The [catalog](full_audit/all_entries.csv) retains empty mappings, declaration checks, documentation and runtime status. Search the [behavior and contract index](full_audit/behavior_and_contract.csv) for findings and porting advice. The 47 mappings below come from the original 16 topics.

**Article completed December 3, 2026.** [CUDA and HIP semantics beyond API mappings](blog.md) covers fast division, resource destruction, offset Memset and kernel configuration. The repository includes sources, logs and porting examples.

**Start a port with the [16 HIP recipes](porting/README.md).** Each links to the CUDA intent, HIP code and conditions. See the [runnable HIP examples](porting/examples.hip) and [RTX 5090 fast division comparison](porting/results/divide-comparison.json).

We reviewed the versioned **ROCm 10.1 / HIP 7.16 and CUDA 13.0** documentation on November 26, 2026, plus the ROCm 10.2 / HIP 7.17 stream memory operations page.

The [second round](lab/ADDITIONAL_RESULTS.md) added D09–D16, covering offset Memset, stream destruction, Free, limits, pointer attributes, dynamic shared memory limits, priority and fast division. Four clear behavioral differences emerged alongside capability differences and matching controls, independently of the original WRITE/event protocol.

The [first round](lab/RESULTS.md) on the same day compared eight cases on R9700/HIP 7.16 and RTX 5090/CUDA 13.4. It recorded kernel→default WRITE, WAIT masks, GTE wraparound, ballot types and launch-bounds attributes. D05/D08 show where documentation alone poorly predicts local behavior. These eight questions do not amount to eight proven bugs.

**Check what the program relies on after mapping names.** Legacy CUDA functions and `_v2` versions may map to one HIP name. After compiling, check arguments, legal memory, ordering, visibility, capabilities and versions. See [AMD’s index][M0] and [HIPIFY Driver mappings][M2].

Similar operations can have different contracts. An omitted guarantee does not forbid stronger behavior. Single-device observations remain specific to those configurations.

## Reading guide

| File | Contents |
|---|---|
| [blog.md](blog.md) | Full technical article |
| [api_mapping.md](api_mapping.md) | Mapping tables, selected pairs and Runtime versus Driver calls |
| [api_pairs.csv](api_pairs.csv) | 47 pairings across 16 topics, comprising 46 functions and one language qualifier |
| [semantic_cases.md](semantic_cases.md) | Eight cases with code, impact and strength of evidence |
| [memop_publication.md](memop_publication.md) | Why a WRITE mapping alone cannot establish publication semantics in #13877 |
| [lab/](lab/README.md) | Eight experiments, shared probes, raw logs and audits |
| [lab/ADDITIONAL_RESULTS.md](lab/ADDITIONAL_RESULTS.md) | Eight additional numerical, lifetime, memory and kernel configuration cases |
| [sources.md](sources.md) | 19 official sources, versions, locations and documentation conflicts |
| [evidence/official-sources.json](evidence/official-sources.json) | Fetch times, HTML SHA256, titles and excerpts |
| [evidence/verification.json](evidence/verification.json) | Local link, source and mapping checks. GPU qualification is separate. |
| [evidence/blog-review-20261203.json](evidence/blog-review-20261203.json) | December 3 draft claims, log identity and link checks before adding the recipes |

The [historical snapshot](evidence/porting-review-20261203.json) records article and log hashes before adding the catalog links. The [audit verification](full_audit/verification.json) covers the current article, catalog and new experiments.

## Key findings

| ID | Related APIs | Review | Evidence |
|---|---|---|---|
| D01 | `cuStreamWriteValue*` / `hipStreamWriteValue*` | CUDA specifies a stream-scoped fence before notification. HIP describes execution order. | Guarantees differ in wording |
| D02 | `cuStreamWaitValue*` / `hipStreamWaitValue*` | HIP adds a mask argument and requires signal memory for the WAIT pointer. | Different signature and prerequisites |
| D03 | Same APIs, default/GTE comparison | CUDA specifies cyclic sequence comparison. HIP describes masked magnitude comparison. | Verified wraparound difference at both widths |
| D04 | `cudaEventCreateWithFlags` / `hipEventCreateWithFlags` | HIP adds release scope controls. HIP descriptions of the default scope conflict. | Extension and inconsistent documentation |
| D05 | `cudaMemcpyAsync` / `hipMemcpyAsync` | With pageable host memory, CUDA says the call may synchronize and HIP describes synchronous execution. | Different host return wording |
| D06 | `__ballot_sync`, `__activemask`, `__shfl_sync` | Mask width differs. Default subgroup width also depends on `warpSize`. | Types and hardware conditions |
| D07 | `__launch_bounds__` | The second parameter measures occupancy in different units. | Explicit language-level difference |
| D08 | `cudaDeviceSetCacheConfig` / `hipDeviceSetCacheConfig` | HIP documentation says unsupported. HIP returned success with getter=None. CUDA reflected the preference. | Documentation discrepancy and observable state |

See the [case analysis](semantic_cases.md) for sources, limitations and advice. Search the official HIPIFY tables for the complete name catalog.

## Connection to the earlier article

The [original article](case-studies/stream-memop/blog.md) investigates a CPU/GPU handoff. Here we generalize the method for checking contracts. Refer to the [original evidence](case-studies/stream-memop/evidence/README.md) for historical code, devices, library hashes and error counts.

For #13877, **CUDA explicitly describes publication before notification. The reviewed HIP page omits that wording. The measurements show a porting risk, but the name mapping alone cannot establish a CLR specification violation.** The experiments remain useful after adopting explicit application-side publication and closing the implementation proposal.

[M0]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/api_syntax.html
[M2]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html
