# The contracts behind #13877 — notification and data publication

**English** · [简体中文](memop_publication.zh-CN.md)

Reviewed 2026-11-26. This article compares official contracts. The [original article and evidence](case-studies/stream-memop/README.md) record earlier observations, devices and counts. Historical tests were not rerun.

New probes ran that day in the current environment. See [round one](lab/RESULTS.md). Direct kernel → default WRITE gave mismatched snapshots at notification in 300/300 trials per width on R9700 with stock HIP 7.16, and 0/300 on 5090 with CUDA 13.4. Default, system and device event controls passed. Disabling the system fence failed. A new single 1 MiB D2H variant passed on both. Those results remain separate from historical versions, three-copy D2H and Graph evidence.

## 1. The official mapping

AMD's [HIPIFY Driver table][M2] maps `cuStreamWriteValue32/64` and the `_v2` names to `hipStreamWriteValue32/64`. This establishes the entry points to use when porting.

It leaves open which prior writes become visible to which observers before notification. After confirming the names, read the API and flag documentation separately.

## 2. CUDA documents a pre-notification fence under flags

The CUDA 13.0 [WRITE API][C1] refers to `CUstreamWriteValue_flags`. The [enum documentation][C2] specifies a **“memory fence before the write”** similar to a system fence with stream scope.

Reading only the function summary misses this behavior. The legacy no-memory-barrier option relaxes the default. The same documentation excludes that option from v2. A HIP mapping for both versions does not transfer the legacy flag semantics.

The guarantee assumes valid payload and notification allocations and mappings, proper producer ordering in the stream or dependency chain, and a supported CPU observation method. CUDA's [memop page][C1] excludes managed memory and warns that the scheduler cannot automatically infer arbitrary dependencies from a memop handshake. The guarantee cannot cover every pointer, queue or protocol.

## 3. HIP describes execution order without an equivalent publication statement

The HIP 7.16 [WRITE page][H1] says WRITE follows execution of prior commands in the same stream and reserves the flags. [HIP 7.17][H2] retains that description.

This supports a claim about execution order. The stronger CUDA flag contract requires additional evidence. **The documented guarantees differ. Whether HIP implementations issue a fence and whether CLR violates a specification remain open.** Additional specifications or maintainer clarification may change this interpretation.

## 4. How applications can fail

The application needs the following sequence.

```mermaid
flowchart LR
    A[GPU produces payload] --> B[Establish publication to CPU]
    B --> C[Write ready signal]
    C --> D[CPU observes ready correctly]
    D --> E[CPU reads current payload]
```

Stream order constrains A and C. Reading the result of A after observing C also depends on B and the memory conditions. `ready` and the payload can occupy different memory regions with different caching behavior. Seeing a notification alone cannot establish publication at the required scope.

Correct signal memory is one requirement for a valid WAIT. It leaves the publication of earlier payload writes to be established separately.

## 5. Interpreting historical evidence

| Material | Supported conclusion | Beyond the evidence |
|---|---|---|
| [Original RTX 5090 code and results](case-studies/stream-memop/evidence/README.md) | No stale input was observed with direct kernel → WRITE on that CUDA stack | Qualification of all NVIDIA devices and producers |
| [Strict HIP kernel, D2H and event controls](case-studies/stream-memop/reproduce.md) | On the specified R9700, library and memory combinations, stale data followed notification. Explicit publication passed this matrix | Sole responsibility of firmware, driver or CLR |
| [Merged FreeToken code snapshot](case-studies/stream-memop/code/README.md) | An application can establish an explicit handoff and qualify it numerically | A change to the public default HIP WRITE contract |
| [November 5 closure record](https://github.com/ROCm/rocm-systems/pull/13877#issuecomment-6646606759) | #13877 was closed without merging under the prevailing HIP contract | Invalidation of observations or resolution of every future contract question |

Each historical count belongs to its own producer, memory and protocol. We keep these separate and refer to the original evidence bundle for exact experiment identity.

## 6. Designing a handoff with existing HIP

A waiting host can use explicit synchronization appropriate to the memory and event flags. CPU polling with Graph replay requires both publication before notification and consumption afterward. Earlier material implements two application designs.

1. Copy path — payload operation → **event record requesting system release** → WRITE(ready). Use one stream or explicit Graph edges. Ensure capture retains the record as a node on every replay. Creation, reuse and destruction are part of the protocol.
2. Kernel I/O — move data and publish it within a controlled kernel protocol. Cover the actual writing threads and their completion relationships before publishing ready. A fence in an unrelated thread cannot cover all producers.

These are outlines of existing designs. Check allocations and backends individually. The HIP [coherence guide][H3] and [event flags][H4] describe release scope. See [D04](semantic_cases.md#d04) for conflicting default-event descriptions and the [original code directory](case-studies/stream-memop/code/README.md) for historical implementations and numerical checks.

`__threadfence_system()` constrains memory accesses associated with the calling thread. It cannot automatically wait for all producers in other blocks or publish arbitrary prior dispatches or SDMA transfers. Interpret scope using the [HIP language guide][H7] and [CUDA fence documentation][C4].

## 7. A statement for an article or maintainer discussion

> AMD officially maps CUDA Driver memops to HIP. CUDA documents a stream-scoped fence before ordinary WRITE. The reviewed HIP pages describe execution order without an equivalent publication statement. Historical tests show a real risk when porting a protocol that depends on publication before notification. Applications should establish a handoff under HIP's memory and synchronization conditions. A stronger default WRITE guarantee would require agreement on eligible memory, producers, per-entry batch behavior and cost before assigning contract and implementation responsibility.

This interpretation follows the documentation while keeping implementation ownership and version scope open. A hardware or runtime violation remains unproven.

[M2]: https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/tables/CUDA_Driver_API_functions_supported_by_HIP.html
[H1]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H2]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.2.0/reference/hip_runtime_api/modules/stream_memory_operations.html
[H3]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/memory_management/coherence_control.html
[H4]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/doxygen/html/group___global_defs.html
[H7]: https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_cpp_language_extensions.html#memory-fence-instructions
[C1]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__MEMOP.html
[C2]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1g57787c039734758648d92109c7373141
[C4]: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#memory-fence-functions
