# HIP porting examples for CUDA developers

**English** · [简体中文](README.zh-CN.md)

Choose the CUDA use case that matches your program. The first column links to the HIP implementation in the article. The last column gives the scope of validation. The December 3 tests used the unmodified R9700 package with ROCm 10.1 and HIP 7.16.26385. Fast division also has a native RTX 5090 / CUDA 13.4.92 reference. For the November 26 measurements of the original APIs, see [round one](../lab/RESULTS.md) and [round two](../lab/ADDITIONAL_RESULTS.md).

| CUDA use case | Preserving behavior in HIP | What we checked |
|---|---|---|
| [D01 · Publish with default WRITE](../blog.md#d01) | In one stream, producer → system-release event → signal WRITE. CPU reads ready with acquire before consuming. | Eager WRITE64, 32 rounds × 1 MiB, zero word errors. Earlier tests covered WRITE32 with an independent CPU observer and graph execution. |
| [D02 · Full-word EQ WAIT](../blog.md#d02) | Allocate an 8-byte signal, match notification width and pass an all-ones EQ mask. | Correct downstream write after WAIT64. Earlier controls included 32-bit waits and partial masks. |
| [D03 · Wait across wraparound](../blog.md#d03) | For a CPU-owned counter, inspect the top bit of the unsigned difference, latch the threshold in a dedicated signal and wait for EQ(1). | Tested wraparound in both directions at 32 and 64 bits. Jumping from max to 1 satisfied threshold 0 at 64 bits. External device producers need a separate protocol. |
| [D04 · Event consumer and scope](../blog.md#d04) | Use record/wait for GPU dependencies, explicit release scope for CPU publication and preserve the event node during capture. | Explicit system release in eager execution. Graph results come from earlier tests. |
| [D05 · Async transfers and host reuse](../blog.md#d05) | Use pinned staging with same-stream copies. Reuse after completion. | Pinned H2D/D2H round trip. CPU checked the data and both guards. |
| [D06 · Warp32 ballot and shuffle](../blog.md#d06) | Use a 64-bit participation mask, extract each logical group of 32 and shuffle with width 32. | 64 threads with different predicates in two groups. Checked ballot, active mask, popcount and broadcast per lane on wave32. |
| [D07 · Launch bounds](../blog.md#d07) | Preserve the thread cap first. Translate or tune the second parameter per target and query theoretical residency for the actual kernel. | Single-argument kernel passed. A 64-thread launch reported 32 active blocks/MP. Earlier tests retained two-argument LLVM IR and PTX. |
| [D08 · CachePreferShared](../blog.md#d08) | Omit optional hints. Use shared memory/LDS and a block barrier for reuse. | Kernel read LDS filled by other lanes. Cache partitioning and throughput remain unmeasured. |
| [D09 · Memset on a sub-buffer](../blog.md#d09) | Use hipMemsetAsync with the original byte count and stream. | Offset 16, 4,096 bytes and 16 guard bytes on each side all passed. Earlier tests checked host return on the default stream. |
| [D10 · Retire a busy stream](../blog.md#d10) | Transfer sole ownership with retire, collect in the main loop and drain on shutdown. | First collect returned NotReady. After collection the GPU-written value was 71. |
| [D11 · Free after last use](../blog.md#d11) | Allocate and free on the same stream when pools are supported. Order cross-stream use explicitly. | Tested the pool branch and checked all bytes after D2H. The fallback and multi-stream paths are guidance. |
| [D12 · Bound printf storage](../blog.md#d12) | Handle UnsupportedLimit. Preallocate bounded records and format on the host. | Query returned 215. Seven records read, eighth sentinel intact. Native printf formatting and ordering need separate handling. |
| [D13 · Device alias of a host pointer](../blog.md#d13) | Use mapped allocation and hipHostGetDevicePointer. Stage ordinary pageable input. | GPU wrote through the alias and CPU read back. No GPU dereference of arbitrary malloc addresses. |
| [D14 · Enforce a dynamic shared memory cap](../blog.md#d14) | Check setter status and enforce the cap in a common launcher. | Limit 1,024. A 512-byte request returned 46. The application rejected 2,048 and preserved the sentinel. |
| [D15 · High, medium and low priority](../blog.md#d15) | Query greatest/least on this device, create streams by role and order work with events. | All three roles read back within the local range [-1, 1]. Preemption and latency were outside scope. |
| [D16 · Fast division boundaries](../blog.md#d16) | Use `/` for an ordinary quotient or fast_divide_large_y for CUDA’s very large divisor behavior. | Of 56 shared inputs, 39 matched bitwise. The remaining 17 produced NaNs with different encodings. |

## Build and reproduce

Download [examples.hip](examples.hip), [recipes.hpp](recipes.hpp), [divide_probe.cu](divide_probe.cu), [divide.hpp](divide.hpp) and [verify.py](verify.py). The first pair forms a standalone HIP example. The numerical sources run the port and native CUDA intrinsic on identical inputs. A standard Linux HIP SDK can build the examples directly. Substitute your GPU index, architecture and PCI address below. The program checks single-device visibility and PCI identity before launching.

```bash
hipcc -std=c++17 -O2 -pthread --offload-arch=gfx1201 examples.hip -o hip-examples
HIP_VISIBLE_DEVICES=1 timeout 35s ./hip-examples 0000:43:00.0
```

With the packaged SDK used here, run the following on the respective machines with fresh output directories, then copy the CUDA output directory to the comparison machine.

```bash
# R9700, from this directory
HIP_VISIBLE_DEVICES=1 /home/zihaomu/zihaomu_workspace/rocm10-launch.sh \
  python -u verify.py hip /opt/venv/bin/hipcc gfx1201 0000:43:00.0 my-hip

# RTX 5090, on the machine with a copy of these sources
CUDA_VISIBLE_DEVICES=GPU-5864d26e-25e9-041f-2901-2745fccf5e30 \
LD_LIBRARY_PATH=/usr/local/cuda-13.4/lib64 \
  python3 verify.py cuda /usr/local/cuda-13.4/bin/nvcc sm_120 0000:81:00.0 my-cuda

# Compare raw bits except NaN encodings. Distinguish +0 from -0.
python3 compare_divide.py my-hip/divide_probe.log my-cuda/divide_probe.log
```

`HIP(call)` and `require(...)` exit on failure in the standalone program. In a service, propagate errors to the resource owner and arrange cleanup. The WAIT example starts an independently progressing CPU producer first. The runner sets a 35-second process timeout. See the code and corresponding article sections for slot ownership, converged groups and kernel input sizes.

## Evidence

- [R9700 output](results/hip/examples.log), [build commands, library and source SHA256](results/hip/manifest.json) and [environment](results/foundation.json).
- [RTX 5090 inputs and output bits](results/cuda/divide_probe.log), [commands and DSO SHA256](results/cuda/manifest.json), [R9700 output bits](results/hip/divide_probe.log) and [per-input comparison](results/divide-comparison.json).
- The first HIP link failed because the pip SDK lacked unversioned link names. The runner created links to the same DSOs in a temporary directory. The final build and run succeeded. [First build log](results/hip-sdk-link-attempt/build-divide_probe.log)
