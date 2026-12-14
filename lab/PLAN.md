# Experiment plan and decision rules

**English** · [简体中文](PLAN.zh-CN.md)

## Environments

On AMD we used `/home/zihaomu/zihaomu_workspace/rocm10-launch.sh` to select the pinned foundation image. Record PCI, UUID and KFD ordinal separately. Start GPU work only after verifying the expected PCI address. Reserve only a free device and release only your own reservation.

On NVIDIA select one GPU UUID and a separate SSH working directory. Leave other experiments untouched. Check applicable remote AGENTS.md instructions, utilization and compute processes first. Log events on each host’s own clock because clocks can drift.

The remote host had CUDA 13.4. Our primary reference was the CUDA 13.0 manual. Label the runs 13.4 and keep them separate from the October 13.0 results. Consult the corresponding release documentation for changes.

## Initial bounded matrix

1. D01. Two producers × two notification widths, 1 MiB, 300 rounds each and a separate system-release event reference. Check capabilities and a minimal positive case first.
2. D02. Positive 32/64-bit full-word EQ, HIP low-bit EQ and a negative CUDA full-word control. Observe for 100 ms before writing the exact target and cleaning up.
3. D03. Both widths with ordinary counters, 0/max wrap, max/0 reverse wrap and half-range boundaries. Use separate processes and distinguish natural completion from release.
4. D04. Kernel and D2H × event flags. Match D01 patterns, address classes and observation method. Start at 32 bits, 1 MiB, 300 rounds and expand as needed.
5. D05. H2D/D2H × pageable/pinned × 4 KiB/8 MiB. Precede each with a 30 ms delay. After warmup, record host duration, stream status on return and final data three times. Limit processes to 15 seconds.
6. D06. Compare default and explicit 32-lane shuffle, ballot and active mask types and contents on both GPUs. Record type sizes separately at compilation.
7. D07. No qualifier, one parameter, second parameter 2 or 4. Retain LLVM IR/PTX and compiler output. Query function attributes and check each kernel’s writes.
8. D08. Get/set None, Shared, L1 and Equal. Log raw enum values without assuming identical encodings.

## Result categories

- `completed_correct` means completion and expected I/O for the tested conditions only.
- `observed_stale` records a mismatch at notification. Report the post-sync result separately even if correct.
- `blocked_then_released` records a WAIT that required diagnostic release after the observation window.
- `api_error` retains the raw API code. Discuss unsupported features separately from other errors.
- `timeout` covers exit code 124 and internal timeouts. Neither counts as correct.
- `not_applicable` requires a reason, such as unavailable flags, arguments or an inapplicable probe.
- `compile_evidence` covers signatures, types and LLVM IR/PTX. It supports conclusions about compilation only.

The runner hashes sources and binaries with SHA256. Each live process exports paths and hashes for HIP/ROCr/CUDA DSOs from `/proc/self/maps`. All formal subprocesses have outer timeouts. CPU responders and observers use stop flags and join. On internal timeout the experiment exits directly to avoid blocking again in destruction.
