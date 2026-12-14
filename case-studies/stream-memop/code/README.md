# Code provenance and use

**English** · [简体中文](README.zh-CN.md)

| File | Status and use |
|---|---|
| [cuda_memop_publication.cu](cuda_memop_publication.cu) | Original RTX 5090 source from October 27, 2026, byte for byte. Eager WRITE32/64, one notification and no application fence. |
| [strict-kernel-event.cpp](strict-kernel-event.cpp) | Same-day stock HIP kernel probe with a single WRITE, event controls and graph modes. |
| [strict-d2h-event.cpp](strict-d2h-event.cpp) | Same-day stock HIP round trip. One task, no GPU reset WRITE. Checks real CPU input and GPU output. |
| [freetoken/gpu_sync_hip.cpp](freetoken/gpu_sync_hip.cpp) | Original file from merge `9cacd0896c9beb67d88c22a38be54236023b4605`. Shows event ownership and memop capture paths. |
| [freetoken/gpu_sync_io.cu](freetoken/gpu_sync_io.cu) | Same commit. Fused publication and combine through FreeToken’s CUDA/HIP compatibility layer. |

The first three are standalone programs. See [reproduction instructions](../reproduce.md). Building the HIP kernel probe with `HIP_MEMOP_PUBLICATION_STANDALONE=1` removes the Catch2 dependency. The original hidden Catch registration at the end is unused in standalone mode.

The FreeToken files **require the full project’s headers and build**. See the [merge commit](https://github.com/FlashML-org/FreeToken/tree/9cacd0896c9beb67d88c22a38be54236023b4605) and [Apache-2.0 license](freetoken/LICENSE). Other files retain their original notices. We left unlicensed experiment headers and source hashes untouched.

[provenance.json](../evidence/provenance.json) lists origins and SHA256 values. Article snippets illustrate call order. Consult full sources for error macros, allocation, timeouts and cleanup.
