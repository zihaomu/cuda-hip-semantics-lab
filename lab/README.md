# HIP and CUDA API semantics experiments

**English** · [简体中文](README.zh-CN.md)

Work began November 26, 2026 to test the eight documentation questions in the parent directory and revise conclusions. **Measurements apply to the recorded GPUs, compilers, runtimes and memory conditions. A successful run cannot establish a public guarantee.**

**[Round two complete](ADDITIONAL_RESULTS.md).** D09–D16 cover eight independent cases without WRITE/WAIT handshakes. We observed differences in offset Memset, busy-stream destruction, dynamic shared limit checks and fast division. The report also includes capabilities and matching controls.

**[Round one complete](RESULTS.md).** Both sides ran D01–D08 without formal timeouts. The tests confirmed kernel publication, WAIT mask/GTE, type and compiler attribute differences and revised expectations for D05/D08. GPU reservations have been released.

Local AMD used the shared ROCm 10.1 foundation launcher independently of host ROCm. Remote SSH alias `nvidia-5090x2` provided one RTX 5090. Only idle devices were used. Other jobs, SDKs, drivers and system configuration stayed untouched. We logged actual identities, commands, exit codes and loaded DSO hashes.

## Eight initial experiments

| ID | Question | Method | Interpretation |
|---|---|---|---|
| D01 | Publication before default WRITE | No reset WRITE. Kernel→WRITE and kernel→D2H→WRITE, 32/64 bits. CPU snapshots at notification, compares each word and separately checks after sync. | Final synchronization cannot correct an earlier snapshot. Each side uses a valid notification allocation. |
| D02 | WAIT mask and legal address | Positive EQ on signal/mapped memory, partial HIP mask and blocking full-word CUDA control. Separate arity probe. | Avoid potentially hanging WAITs on unsupported managed or non-signal addresses. Record restrictions from signatures and documentation. |
| D03 | GTE wrap and half range | Normal, wrapping and half-range WAITs at both widths. GPU writes completion and CPU observes with a bound. | Release blocked cases with a value satisfying both rules. Count interventions separately. |
| D04 | Event publication and defaults | D01 protocol with no event, default, system, device and disable-system-fence. Check every input word. | Missing CUDA extensions are inapplicable. Event execution does not require a host query. |
| D05 | MemcpyAsync host return | Bounded delay kernel then H2D/D2H, pageable/pinned. Time the host call, query the stream and check data. | Delay identifies waiting. No bandwidth comparison. Separate first touch and warmup. |
| D06 | Ballot type and shuffle width | Compile-time type checks and device output for warpSize, active mask, ballot and default/explicit 32-lane shuffle. | Both devices may use wave32, leaving wave64 behavior open. |
| D07 | Second launch-bounds parameter | Shared qualifier variants, AMD LLVM IR/attributes, CUDA PTX, runtime output and function attributes. | Emitted metadata is more direct than a timing. Keep blocks and waves distinct. |
| D08 | Cache preference support | Get/set each preference, log raw status and text, check numbers on success and restore the original setting. | Change only this process context. Separate unsupported from success with no visible effect. |

WAIT has an internal observation window and an overall process timeout. All releases are labeled. Leave `GPU_STREAMOPS_CP_WAIT=1` disabled. Never signal other users’ processes or containers.

## Files and progress

- [PLAN.md](PLAN.md) gives the reproducible matrix and success criteria.
- [PROGRESS.md](PROGRESS.md) records execution, environments and findings.
- [REPRODUCE.md](REPRODUCE.md) covers builds, execution and CPU-only audits.
- `src/` contains shared probes and compiler checks.
- `scripts/` manages builds, timeouts, DSO identity and result processing.
- `runs/` holds logs, JSON and hashes for each build and run.
- [RESULTS.md](RESULTS.md) separates documentation findings from observations and lists remaining gaps.
- [ADDITIONAL_CASES.md](ADDITIONAL_CASES.md) and [ADDITIONAL_RESULTS.md](ADDITIONAL_RESULTS.md) cover the second design and results.

The initial documentation snapshot is `evidence/verification-docs-only-20261126.json` in the parent tree. Use each round’s manifests and audits for actual GPU evidence.
