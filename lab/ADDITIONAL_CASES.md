# Round two · Cases independent of WRITE publication

**English** · [简体中文](ADDITIONAL_CASES.zh-CN.md)

On November 26, 2026 we broadened the API coverage beyond the original publication protocol. This round runs no WRITE/WAIT handshake.

| ID | Case | Observations and criteria |
|---|---|---|
| D09 | `Memset` at base and offsets 1/16 bytes, with Async controls | Queue a bounded delay. Time host return, query the stream and check every byte to separate pointer conditions from API choice. |
| D10 | Destroy a busy stream | Time destruction and query an independent completion event. Retain output until completion and retire the handle permanently. |
| D11 | Free regular and asynchronous allocations or nullptr | Keep the freed object out of the running kernel and observe whether Free waits for independent valid work. Avoid use after free. |
| D12 | Stack, printf FIFO and device heap limits | Query, set the same value and query again. Record raw errors and distinguish capability limits from bugs. |
| D13 | Pageable, pinned, device, offset and null pointers | Compare status and type. An unspecified alias for unregistered memory cannot establish a violation. |
| D14 | Dynamic shared memory limit | Set and read back 1 KiB, then launch with 512 B and 2 KiB. Record errors or check actual data on success. |
| D15 | Stream priority and clamping | Query the range and test endpoints, zero and outliers. Ranges are device-specific. |
| D16 | `__fdividef` and ordinary division | Load ordinary inputs, very large finite divisors and infinity from device buffers. Record raw bits. Fast division need not be correctly rounded. |

## Official references

- [HIP memory](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/memory_management.html) and [CUDA memory](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html).
- [HIP stream](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_management.html) and [CUDA stream](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html).
- [HIP device limits](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/device_management.html) and [CUDA device limits](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__DEVICE.html).
- [CUDA 13.0 fast math](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html). This versioned reference was located later. Compilation used CUDA 13.4.

[additional_lab.cpp](src/additional_lab.cpp) reuses identity and allocation helpers but skips earlier publication cases. Use `scripts/run_suite.py --suite additional ... --only all` with a new source snapshot and separate output directory. Host, GPU, library and process isolation match round one.

Both platforms finished. [ADDITIONAL_RESULTS.md](ADDITIONAL_RESULTS.md) reports differences, matching controls and conditions for all eight candidates. The candidate count is independent of the bug count.
