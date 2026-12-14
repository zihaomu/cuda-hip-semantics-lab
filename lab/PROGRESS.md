# Execution log

**English** · [简体中文](PROGRESS.zh-CN.md)

## November 26, 2026 · Environment checks

- The user authorized eight comparisons on the local AMD system and a remote RTX 5090.
- Local parent AGENTS.md called for the pinned ROCm 10.1 foundation, excluded host ROCm and reserved GPU3 for other work.
- At 17:07 CST, PCI 03 carried a large job, 23/43 ran FreeToken TP2, 63/83/c3/e3 had no compute load and a3 had light use. The previous GPU5 reservation was released. Existing jobs would remain untouched.
- SSH alias `nvidia-5090x2` was reachable. Both RTX 5090s showed 0% / 16 MiB and no compute app. We selected only GPU0 UUID `GPU-5864d26e-25e9-041f-2901-2745fccf5e30`.
- Remote compiler `/usr/local/cuda-13.4/bin/nvcc` reported V13.4.92 with driver 615.71.09. We separated these results from historical CUDA 13.0.
- All eight plans and criteria were ready. Implementation and execution were pending, with no new passes yet.

## Qualifying and correcting the first probes

- The AMD pip SDK hipcc inherited a stale `ROCM_PATH` and lacked the unversioned `libamdhip64.so` development link. We created a symlink overlay under the output directory and selected packaged bitcode explicitly. SDK and loaded libraries stayed intact.
- HIP signal memory required exactly 8 bytes. The API rejected the first 4,096-byte notification allocation. We corrected the setup and excluded this preparation error from memop failures.
- CUDA 13.4 `cudaDeviceProp` lacked the clockRate field used by the probe. We switched to an attribute query and passed explicit arguments for overloaded MemcpyAsync.
- An early CUDA negative WAIT smoke test timed out because the responder started after potentially synchronizing calls. We stopped our r1 runner, reclaimed its sole orphan and excluded those cases. Warming up the completion kernel and starting an independent CPU responder first allowed the CUDA r2 WAIT matrix to finish.
- Early results showed 32 lanes on both cards, 8-byte HIP ballot/activemask versus 4-byte CUDA, AMD LLVM IR waves-per-eu=2/4 and CUDA PTX min-blocks-per-SM entries.
- Two observations needed confirmation. Small pageable H2D returned before HIP stream completion. HIP cache setters succeeded while getters kept reporting None. We retained raw results and deferred conclusions about the documented differences.

## Formal matrix and cleanup

- Each side completed 39 main processes from shared source and 12 GTE rechecks after a label correction. The audit covered 126 commands, 102 experiments and 122 deduplicated observations. No formal run timed out.
- D01. For each of 32/64-bit notifications after the direct kernel, HIP saw 300/300 stale snapshots and CUDA 0/300. All results were correct after sync. The single 1 MiB D2H variant recorded 0/600 on each side, separately from the historical protocol.
- D02/D03. Only HIP naturally satisfied the partial mask. GTE wrap and half-range results differed at both widths. All interventions were logged.
- D04. On mapped coherent kernel output, HIP default scope, system and device events passed. Disabling the system fence yielded 300/300 stale snapshots. Timing was disabled throughout. Coarse-grained memory and flags=0 were outside scope.
- D05. Both returned early for 4 KiB pageable H2D. At 8 MiB HIP had completed and CUDA had not. We retained direction and size instead of generalizing by vendor.
- D06/D07. Both wave32 devices showed the 64/32-bit type difference. LLVM IR and PTX confirmed different units for the second launch-bounds argument.
- D08. HIP setters succeeded and getters always returned None, contrary to the documented unsupported status. CUDA getters reflected the preference. Physical cache partition changes remain unproven.
- HIP DSO SHA256 matched the foundation lock. All formal source snapshots, binaries, logs and loaded library hashes were archived separately from failed attempts.
- Released the shared reservation at 09:19:49 UTC. The local card returned to about 60.9 MB. Both remote cards showed 0% / 16 MiB, no residual processes and no compute app. Other jobs, drivers, SDKs and PRs were untouched.
- Updated [RESULTS.md](RESULTS.md) and the eight parent descriptions together. Earlier articles and evidence bundles were unchanged at that point.

## Round two · Broader API coverage

- Added D09–D16 without WRITE/WAIT handshakes. Shared source, 30 experiments, 84 observations and 42 audited commands across both sides. No timeouts.
- Independent differences involved host blocking on offset Memset, waiting during busy-stream destruction, dynamic shared limit enforcement and fast division with large divisors.
- `__fdividef(2^127,2^127)` returned 1 on HIP and 0 on CUDA. CUDA documents the special case. HIP warns that some kernel attributes may be ignored, so D14 alone cannot establish a violation.
- printf FIFO and priority ranges reflect capabilities. Ordinary and async-origin Free agreed on the main behavior. Primary pointer classes matched. GPU dereference of the alias was untested.
- Added 13 official mappings for a total of 47. Recorded versioned URLs, times and hashes for 13 additional official pages.
- Renamed an imprecise D13 metadata field in current source only. The original snapshots and logs retain their bytes. This field provides no contractual evidence.
- Released the AMD reservation with about 61 MB in use. Both 5090s showed 0% / 16 MiB and no compute app. Other jobs, SDKs, drivers, libraries and PRs stayed intact.
- [Full results](ADDITIONAL_RESULTS.md).
