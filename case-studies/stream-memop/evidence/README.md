# Evidence, counting units and provenance

**English** · [简体中文](README.zh-CN.md)

This directory preserves the independent October 27, 2026 logs and public status checked November 4. No additional GPU measurements were made. CUDA and HIP used the same logical protocol with platform-specific legal allocations. Physical cache properties may differ.

## Direct kernel in eager mode

Each cell counts CPU snapshots with errors at notification. Multiple bad words in one snapshot count once. All post-sync error counts were zero.


| Width | Payload bytes | Rounds per case | CUDA bad snapshots | HIP without event | HIP system event |
|---:|---:|---:|---:|---:|---:|
| 32 | 4096 | 250 | 0 | 250 | 0 |
| 32 | 1048576 | 2000 | 0 | 1991 | 0 |
| 32 | 8388608 | 250 | 0 | 250 | 0 |
| 64 | 4096 | 250 | 0 | 250 | 0 |
| 64 | 1048576 | 2000 | 0 | 2000 | 0 |
| 64 | 8388608 | 250 | 0 | 250 | 0 |

Totals were CUDA 0/5,000, HIP without event 4,991/5,000 and HIP with system event 0/5,000.

## Formal HIP matrix

| Producer | Submission | Event | Processes | Rounds checked | Bad snapshots or tasks |
|---|---|---|---:|---:|---:|
| kernel | eager | none | 6 | 5000 | 4991 |
| kernel | eager | system | 6 | 5000 | 0 |
| kernel | capture | none | 6 | 5000 | 5000 |
| kernel | capture | system | 6 | 5000 | 0 |
| kernel | graph | none | 6 | 5000 | 5000 |
| kernel | graph | system | 6 | 5000 | 0 |
| d2h | eager | none | 1 | 5000 | 1789 |
| d2h | eager | system | 1 | 5000 | 0 |
| d2h | capture-native | none | 1 | 5000 | 5000 |
| d2h | capture-native | system | 1 | 5000 | 0 |
| d2h | capture-explicit | none | 1 | 5000 | 5000 |
| d2h | capture-explicit | system | 1 | 5000 | 0 |
| d2h | explicit | none | 1 | 5000 | 5000 |
| d2h | explicit | system | 1 | 5000 | 0 |

Kernel totals were 14,991/15,000 without an event and 0/15,000 with one. D2H totals were 16,789/20,000 and 0/20,000 tasks respectively. Incorrect CPU inputs and corresponding GPU outputs describe the same tasks and must count only once. Each D2H task used 544 bytes, distinct from the kernel payloads including 1 MiB.

The main matrix had 44 processes plus 8 smoke-r2 and 8 controls, for 60 formal processes. All finished without timeouts or diagnostic releases. Three early smoke runs interrupted by occupancy checks are excluded. Default and device events also passed in the controls, preventing attribution to one cache instruction.

## Hardware, software and loaded libraries

- CUDA used RTX 5090 / sm_120 at PCI `0000:E1:00.0`, nvcc 13.0.88, libcudart 13.0.96 and driver 615.71.09. The driver-reported CUDA capability 13.4 is separate from the compiler and runtime versions.
- HIP used R9700 / gfx1201 at PCI `0000:c3:00.0`, pinned ROCm 10.1 foundation, HIP 7.16.26385 and Clang 24. ROCm distribution and HIP component versions are recorded separately.
- AMD image `sha256:a79c374ab2bc93c0e4358da6c7bda5cb84cf1308e8aff74fc99fc95c511cbd03`.
- Both counterexamples are native C++ and load no PyTorch.

| DSO | Historical SHA256 |
|---|---|
| CUDA libcuda.so.615.71.09 | `85a8cc8cf00419ceb295ec62c481d05b4cdbdab10f25c5375d6d24bdbe00b4d9` |
| CUDA libcudart.so.13.0.96 | `96c42e418cec19054186b9429c321603cc190bf26a18104e19408117a2a817b0` |
| stock HIP libamdhip64.so.7 | `6d1dbee8cb3ad924e4c1bca7734e22f2c93026eb3bc871a7f64a916778d55e36` |
| stock ROCr libhsa-runtime64.so.1 | `12d49db16881b9505629192231d5b3971e9030b26a326fc2c003e92da7de0c44` |

Original runners recorded actual paths and hashes. The article bundle excludes DSOs and binaries. The offline script checks consistency of sources, logs and records without rehashing the remote driver or rerunning hardware. CUDA source and binary were checked on receipt. DSO files were absent from that transfer. See `cuda/original-audit.json`.

## Application merge and external reports

FreeToken #764 merged November 3, 2026 at `9cacd0896c9beb67d88c22a38be54236023b4605`. At review time library PR #13877 was open and unmerged at public head 65467398df. GitHub may populate `merge_commit_sha` with a test merge object before merging. Verify actual status separately.

October 30 W7900D/R9700 numbers, layer timings and firmware analysis come from [public reports](../references.md). Their raw logs are outside this bundle. We did not independently reproduce them. A clean W7900D run cannot establish a general HIP publication guarantee.

`historical-model/` preserves three October 27 rounds on another R9700 at PCI `0000:a3:00.0`. It covers stock, unmerged private release and matching source rebuilds separately from the main stock matrix. The 32K stalls remain unexplained. All slow rounds are included. These results cannot establish stable speedups or be pooled with the October 30 model and cache setup.

## Offline checks

```bash
python3 scripts/verify_evidence.py
```

The script verifies copied source hashes, six CUDA logs and manifests, and 60 HIP logs with exit codes, timeout and DSO records. It writes `verified-summary.json`. Exit 0 indicates consistent evidence, including stale controls recorded as failures. See `provenance.json` for origins and `material-validation.json` for the scope of script checks.
