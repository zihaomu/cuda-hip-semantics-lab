# CPU/GPU handoff in HIP and CUDA

**English** · [简体中文](README.zh-CN.md)

November 5, 2026. [The library PR closed without merging](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6646606759). The article includes a dated update. Historical status JSON remains unchanged.

Read [The GPU signaled. Why did the CPU still see old data?](blog.md)

For developers porting CUDA notification protocols to HIP, the article includes complete counterexamples on both sides, logs, documentation differences, three handoff patterns for existing HIP and the merged FreeToken design. The appendices provide historical data and reproduction steps.

| File or directory | Purpose |
|---|---|
| [blog.md](blog.md) | Article with log excerpts, code and Mermaid diagrams |
| [reproduce.md](reproduce.md) | Linux builds, single-GPU execution, graph coverage and exit codes |
| [references.md](references.md) | Official documents, pinned sources and public discussion |
| [code/](code/README.md) | Byte-identical CUDA/HIP probes and merged FreeToken snapshots |
| [evidence/](evidence/README.md) | Original results, DSO identity, merge and review status, supporting records |
| [scripts/verify_evidence.py](scripts/verify_evidence.py) | Standard-library integrity checks without a GPU |
| [scripts/build.py](scripts/build.py) | Build the probes and record commands, source and binary hashes |
| [scripts/run.py](scripts/run.py) | Select a single GPU explicitly. Preserve failures, timeouts and loaded DSO hashes. |

Verify the bundle with these commands.

```bash
cd case-studies/stream-memop
python3 scripts/verify_evidence.py
```

The article was written November 4, 2026. The core independent experiments ran October 27. FreeToken #764 merged November 3 at `9cacd0896c9beb67d88c22a38be54236023b4605`. At the November 4 review, #13877 was open and unmerged. The production approach assumes no guarantee from that patch.

This bundle uses historical code and results without new GPU runs. The packaged build/run scripts differ from the historical runners. See `evidence/material-validation.json` for their check coverage. New runs write to `build/` and `runs/`, preserving `evidence/`.

Original licenses remain in effect. The FreeToken snapshot includes its Apache-2.0 LICENSE. No single license is asserted for the entire bundle. Retain provenance, versions and counting units on publication. The article uses no private correspondence.
