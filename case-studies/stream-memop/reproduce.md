# Build and reproduce

**English** · [简体中文](reproduce.zh-CN.md)

These Linux/x86_64 programs use Linux process maps, POSIX timeouts and GCC/Clang atomics. We have not qualified this bundle on Windows/PAL or other platforms.

Sources match the October 27, 2026 tests. New packaging scripts rebuild them and save fresh results. Supply your compiler and explicitly choose one GPU. The scripts do not download SDKs, overwrite libraries or automatically select a device. Original data remains in `evidence/` and new results go to `runs/`.

## Start with the CPU-only checks

```bash
python3 scripts/verify_evidence.py
python3 scripts/build.py --help
python3 scripts/run.py --help
```

A successful audit means the source hashes, logs and historical results agree. **The stale no-event controls remain failures.**

## NVIDIA · Original RTX 5090 comparison

Tests used nvcc 13.0.88, libcudart 13.0.96 and driver 615.71.09. The original program requires 5090 in the GPU name. Use the same GPU class for these commands.

```bash
export CUDA_VISIBLE_DEVICES='<one target GPU UUID>'
export CUDA_LAUNCH_BLOCKING=0

python3 scripts/build.py cuda --compiler /usr/local/cuda-13.0/bin/nvcc \
  --arch sm_120 \
  --cuda-stub-dir /usr/local/cuda-13.0/targets/x86_64-linux/lib/stubs

# Start with a 64-bit notification, 1 MiB and 64 rounds.
python3 scripts/run.py cuda --width 64 --iterations 64 --bytes 1048576

# Reproduce the two widths and three payload sizes, totaling 5,000 rounds.
python3 scripts/run.py cuda --historical-matrix
```

Use `--cuda-stub-dir` only for linking. Keep it out of runtime `LD_LIBRARY_PATH`. Execution needs the real driver `libcuda`. Locate the stubs in your SDK, or omit this option if the driver library is linkable.

The program passes a converted `cudaStream_t` to a Driver API WRITE in a compatible context. The signal and payload use separate mapped pinned allocations. The GPU path deliberately omits an application fence and reset WRITE.

For a 4090 or other device, change the guard in a **copy** and choose the appropriate `sm_*`. Record the new hash and measurements under the actual GPU. The original CUDA data covers only eager kernel→WRITE on 5090. There is no separate CUDA D2H or graph matrix here.

## AMD · Direct kernel and strict D2H

The historical setup used pinned ROCm 10.1 foundation, stock HIP 7.16.26385 and R9700/gfx1201. For a conventional SDK installation, run the following.

```bash
export HIP_VISIBLE_DEVICES='<one target HIP GPU UUID>'
export MEMOP_EXPECTED_PCI='<matching PCI address, e.g. 0000:c3:00.0>'
export HIP_LAUNCH_BLOCKING=0
export GPU_STREAMOPS_CP_WAIT=0

python3 scripts/build.py hip --compiler /path/to/the/intended/hipcc --arch gfx1201

# Eager by default. Run the same binary without an event and with system release.
python3 scripts/run.py hip --width 64 --iterations 64 --bytes 1048576

# Add a strict ready/done round trip with one WRITE and check CPU input and GPU output.
python3 scripts/run.py hip --width 64 --iterations 64 --d2h
```

Replace the placeholders. The original device used UUID `GPU-ba542171283f7073` and PCI `0000:c3:00.0`. Use your own identifiers. The program checks visible device count and actual PCI.

For a Python-packaged SDK, the script can create local Clang layout aliases.

```bash
BLOG_HIP_SDK=/path/to/site-packages/_rocm_sdk_core
python3 scripts/build.py hip --sdk-root "$BLOG_HIP_SDK" --arch gfx1201
```

This creates aliases only in `build/hip/sdk-shim` and leaves the SDK untouched. Supply the normal runtime environment and dependency search paths. See the original [build commands](evidence/hip/build.json) and [compiler and library identity](evidence/hip/build-environment.json). Toolchain, path and build changes can affect the binary hash. The runner records the actual hash.

### Run the graph matrix only on a known ROCr configuration

```bash
python3 scripts/run.py hip --historical-matrix --graphs --rocr-graph-profile --d2h
```

This option selects the known ROCr setup and sets `GPU_ENABLE_PAL=0`. It is **a configuration choice**. Avoid using actual batch calls to probe unknown backends or PAL. `hipDeviceAttributeCanUseStreamWaitValue` covers individual WAIT only. Verify batch, capture and graph support independently. Older releases may lack native capture. Check nodes and actual data even on success.

The matrix includes 36 kernel cases (3 submission modes × 2 widths × 3 sizes × 2 event choices) plus 8 D2H cases (4 modes × 2 choices), totaling 44 processes. The archive also contains 8 smoke runs and 8 controls.

The native kernel program accepts the following options.

```text
hip_kernel_publication WIDTH ITERATIONS BYTES MODE mapped|signal none|system|device|default
MODE: eager, batch, capture, capture-batch, graph
```

The article runner defaults to signal memory and eager submission. The graph option adds capture/graph. Invoke the original program for device/default controls. A pass cannot pinpoint a single cache operation.

The strict D2H program supports these options.

```text
hip_d2h_publication MODE 1 ITERATIONS coherent none|release-event|device-event|default-event
MODE: eager, capture-native, capture-explicit, explicit
```

This bundle counts only the single-task protocol without a preceding GPU reset WRITE. The CPU main thread resets done each round.

## Reading the results

| Status | Meaning |
|---|---|
| `NO_MISMATCH` / native exit0 | All rounds completed without observed stale data. |
| `OBSERVED_MISMATCH` / native exit1 | Wrong CPU snapshot or matching output. Intentional no-event controls keep this status. |
| `ERROR` / native exit 2 or similar | Setup, API, build or execution error. Exclude from passes. |
| `SKIP` / CUDA native exit77 | Required operation unavailable. Exclude from passes. |
| `TIMEOUT` / native exit 124 or outer termination | Timeout or diagnostic release. Exclude from passes. |

The runner saves every case and returns nonzero if any status differs from `NO_MISMATCH`. On an affected R9700 a nonzero exit for the no-event control is expected. Preserve it in the counts.

Each case includes commands, exit codes, raw logs, loaded DSO paths, SHA256 and environment variables. Changing the library path can change the implementation. `hipRuntimeGetVersion()` alone cannot identify a stock package.

## Why synchronize at the end?

The CPU finishes copying and validating the snapshot first. Stream synchronization then verifies final output, prevents concurrent writes during payload reuse and supports cleanup. It cannot repair the saved snapshot. Moving it before CPU observation would change the protocol.

The main thread waits for CPU acknowledgment before starting another round. Signals use increasing epochs and payloads change every round. CPU and process timeouts apply. Diagnostic D2H release allows cleanup only and never qualifies the round.

**Keep `HIP_LAUNCH_BLOCKING=1`, `CUDA_LAUNCH_BLOCKING=1` and unexpected synchronization from changing observation timing.** Leave `GPU_STREAMOPS_CP_WAIT=1` disabled in this profile.
