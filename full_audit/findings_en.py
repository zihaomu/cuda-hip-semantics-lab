"""English text for the reviewed audit. Identical findings share one translation."""
import re


# Each key is a representative official row. english_tables expands it only to
# rows with exactly the same Chinese text in that column.
CONTRACTS = {
    32: "HIP silently ignores LmemResizeToMax. CUDA 13.0 deprecates the flag because retaining local memory is now mandatory.",
    44: "CUDA accepts an optional edge-data array for dependencies. HIP 10.1 requires nullptr for dependencyData.",
    49: "CUDA documents an immediate return with work in flight. HIP permits waiting, which we observed here.",
    103: "CUDA provides a flag to disable the caching override where caching affects occupancy. HIP currently ignores flags.",
    161: "CUDA defines per-group copy attributes through attrs, attrsIdxs and numAttrs. HIP 10.1 lists all three as unsupported. This finding concerns the parameter contract.",
    344: "CUDA writes the update result to a resultInfo structure. HIP uses two outputs, hErrorNode_out and updateResult_out.",
    3706: "CUDA cyclic GTE uses a wrapped difference. HIP documents a masked comparison and provides an extra mask parameter. Both 32-bit and 64-bit cases were tested.",
    3710: "CUDA documents a stream-scoped fence before a default WRITE signals completion. The reviewed HIP page describes completion of preceding work. With the tested payload, CPU visibility at notification differed.",
    4037: "These synchronized warp intrinsics take a 64-bit participation mask on AMD HIP and a 32-bit mask on CUDA. Both require all participating lanes to follow the call rules.",
    4141: "CUDA specifies special results for very large finite divisors. Native HIP fast division produced different results at these boundaries.",
    4216: "CUDA saturating half operations map a NaN result to +0. Scalar and half2 tests on the R9700 and RTX 5090 found different result classes. See half_results.csv for the input and output bits.",
    4298: "CUDA specifies −1 for negative infinity and 1 for positive infinity. The tested HIP implementation returned 1 for both.",
    4500: "CUDA specifies +0 for NaN and nonpositive inputs. The tested HIP implementation preserved quiet NaN and the sign of −0.",
    4714: "The HIP 10.1 math guide lists these four functions as unsupported. HIPIFY maps them by name. All four compiled and ran with the installed HIP package. We checked −1, 0, 1 and 2 against an independent series expansion.",
    5119: "HIPIFY maps two CUDA binary APIs to hipRTC bitcode APIs. With -fgpu-rdc, HIP produces LLVM bitcode. CUDA CUBIN for an sm target is device machine code.",
    5133: "NVRTC emits PTX text. The normal hipRTC GetCode path emits a loadable AMD code object. Each size query describes its own output buffer.",
    5321: "The hipFile compatibility guide warns that open/close side effects and counts can differ. HIPIFY maps two CUDA Close names to one HIP entry point.",
    5346: "The NVIDIA GDS reference lists host or device memory. The HIP 10.1 synchronous I/O page describes a GPU buffer. Host-buffer I/O was not tested.",
    8402: "The rocSOLVER backend does not implement iterative refinement for these compatibility APIs. It does not return an iteration count in niters.",
    8423: "rocSOLVER workspace size depends on jobu and jobv. These compatibility APIs omit both, so HIP must take the maximum across several queries.",
    8424: "The compatibility guide says rocSOLVER does not use the hRnrmF output for these batched SVD operations.",
    8430: "These compatibility APIs omit lwork. The rocSOLVER path must query the workspace size again inside the call.",
    8432: "These compatibility APIs take no explicit workspace. AMD documents that rocSOLVER needs nonzero workspace and supplies it automatically.",
    8830: "The hipSOLVER compatibility guide lists these Rf functions as returning NOT_SUPPORTED on rocSOLVER. NVIDIA documents the corresponding Rf operations.",
    8909: "For these Cholesky calls with reorder=1, the AMD guide specifies AMD ordering in place of CUDA’s RCM ordering.",
    8955: "AMD documents that this single-precision sparse QR path converts the matrix to dense form and does not support reordering.",
    9049: "The rocRAND compatibility table gives no guarantee of matching cuRAND’s legacy sequence word for word, even with the same seed, dimensions and offset.",
    9143: "hipRAND requires k to be initialized with the same params on cuRAND. The rocRAND backend ignores k.",
    9247: "cuFFT describes this pre-shuffled subformat for certain multi-GPU 1D FFTs. hipFFT explicitly lists it as unimplemented on rocFFT.",
}

ADVICE = {
    1: "Check primary and both sources for the scope of the evidence. Verify functionality, scheduling, numerical behavior and errors for your use case.",
    2: "The official table gives no HIP name. Check alternatives and version support separately.",
    52: "Build a type-safe adapter from both declarations. Account for default arguments, handles and argument semantics.",
    560: "Construct objects using the target headers. Convert fields individually across boundaries instead of copying raw layouts.",
    595: "Translate by symbol. Define protocol values for persistence or transfer across an ABI.",
    677: "Query the current device and check the status. Select a supported path.",
    4014: "Use isnan for classification. Normalize NaNs explicitly when persisting raw bits.",
    4314: "Inspect native compilation logs and the alternative tested against CUDA output.",
    9776: "Read warpSize in HIP device code. It was 32 on this gfx1201. Specialize templates requiring compile-time constants per target.",
    5: "Retest with the relevant devices, data types, memory and inputs. Decide whether the observed difference matters to your application.",
    32: "Remove dependencies on this flag changing allocation policy at runtime. The documentation alone does not establish a difference in measured memory use.",
    44: "Pass a null pointer for ordinary dependencies. If you rely on special edge semantics, express the required ordering with explicit nodes before capture.",
    49: "For a nonblocking foreground thread, transfer ownership to a retirement ticket and reclaim resources after completion.",
    103: "Query and measure occupancy again on HIP with the actual block size and dynamic LDS. Avoid relying on CUDA’s cache override.",
    161: "If ordering attributes such as source access order matter, use explicitly ordered hipMemcpyAsync calls and keep each source alive.",
    344: "Adapt diagnostics to each backend and read the fields it supplies.",
    3706: "Use an all-ones mask for full-word EQ. For cyclic counters, preserve the sign of the wrapped difference or redesign the producer protocol.",
    3710: "Follow D01/D04. Use an explicit system-scope release on the same stream and a separate signal slot.",
    4037: "Build masks with the correct width and actual participants. Set width=32 explicitly when shuffling within CUDA-style groups of 32.",
    4141: "Use ordinary division or a compatibility function for this range. See D16.",
    4216: "For CUDA NaN handling, saturate each lane after computing at the original precision. Preserve fused rounding for FMA to avoid rounding twice.",
    4298: "Test != 0 for a Boolean result. Use cuda_half_isinf when the sign matters.",
    4500: "For CUDA boundary behavior, use cuda_saturate from portable_semantics.hpp.",
    4714: "Check compilation and numerical results on every target backend. Choose tolerances for the input range your application uses.",
    5119: "Use the normal GetCode path to load an AMD module. Choose GetBitcode for further LLVM IR linking.",
    5133: "Include backend, architecture, compiler options and format in cache keys. Use hiprtcGetCodeSize and hiprtcGetCode and store the full binary length.",
    5321: "Assign explicit ownership and pair each open with a close. Reference counts may differ across backends.",
    5346: "For GPU-direct transfers, use a GPU buffer supported by the target backend. Use host APIs for ordinary host file I/O.",
    8402: "Check residuals directly instead of using niters to decide convergence or retries. Implement iterative refinement explicitly if needed.",
    8423: "Query again on HIP. If memory is tight, use the regular hipSOLVER API that accepts the actual jobu and jobv.",
    8424: "Compute the required residual norm from the output matrices.",
    8430: "When tuning, compare the regular hipSOLVER API with explicit workspace size and retain per-device query results.",
    8432: "Measure the cost of implicit allocation. The regular hipSOLVER path accepts an explicit workspace.",
    8830: "Select the solver path from actual backend status codes. Check support before enabling batched refactorization.",
    8909: "If a specific permutation matters, generate and apply it explicitly in the application. Check residuals in regression tests.",
    8955: "Budget O(n²) storage for conversion to dense form. For large sparse problems, use a backend with a sparse implementation.",
    9049: "For exact replay, save random inputs or share the algorithm, counter assignment and output order. Test statistical agreement separately.",
    9143: "For dual-backend code, initialize the parameters as cuRAND requires. Skip this step only on a rocRAND-only path.",
    9247: "Remove the dependency on this pre-shuffle. Rebuild the distribution using a supported descriptor and layout, then validate the output.",
}
for i, mode in enumerate(('rd', 'rn', 'ru', 'rz'), 4223):
    ADVICE[i] = f"For finite half to signed int32, use __float2int_{mode}(__half2float(h)). All 63,488 finite inputs matched CUDA and an independent rounding reference."

OBSERVATIONS = {
    116: "D11. The main waiting behavior matched across safe controls for regular allocations, pool allocations and null.",
    174: "D09. The calls returned early at the base and offsets of 1 and 16 bytes. All bytes were correct.",
    4314: "Native CUDA compiled. The native HIP call failed with these half headers. A lane-wise alternative with signed-zero handling was checked separately.",
    6469: "Both new handles defaulted to NOT_ALLOWED. Both settings could be read back after being set explicitly.",
    6569: "Across six inputs, values and indices matched. No cases differed only in NaN encoding.",
    6651: "Across six inputs, values and indices matched. Only NaN encoding differed for nan_first and nan_last.",
    8125: "FP32 vectors with sorted and unsorted unique indices matched independent references elementwise on both backends.",
    9334: "Both backends created plans, checked numerical results and destroyed plans for six transform types at lengths 7, 8 and 17.",
    9770: "Device compilation target macros were 1200 on CUDA and 1 on HIP.",
    9776: "The HIP macro expanded to warp_size(), undeclared in this rocPRIM. Using warpSize in device code returned 32, matching the native CUDA macro here.",
    5: "D08. HIP always reported None on this device. CUDA reflected the selected preference.",
    17: "D08. After setting the preference, the two getters returned different values.",
    49: "D10. HIP waited for the busy stream to finish. CUDA returned before the completion event was ready.",
    87: "D14. After setting the dynamic shared memory limit to 1,024 bytes, CUDA rejected a 2,048-byte launch and HIP accepted it.",
    160: "D05. When the 8 MiB pageable host-to-device copy returned, CUDA still had work in flight and HIP had completed it.",
    169: "D09. For offsets of 1 and 16 bytes on the default stream, completion status at host return differed.",
    201: "D13. The alias fields differed for a normal malloc address. The aliases were not dereferenced.",
    3706: "D02/D03. Full-mask GTE differed across counter wraparound. We also tested EQ with a mask.",
    3710: "D01. After a kernel and default WRITE, the 1 MiB snapshot before synchronization was stale in 300/300 HIP trials and 0/300 CUDA trials.",
    4035: "D06. The return type occupied 8 bytes on HIP and 4 bytes on CUDA.",
    4504: "D06. Default grouping and explicit width=32 gave the same result on the tested wave32 device.",
    5119: "The same kernel source produced ELF on CUDA and LLVM bitcode on HIP. The archive lists targets and compiler flags.",
    5133: "The same kernel source produced PTX on CUDA and ELF on HIP. The archive lists targets and compiler flags.",
    6625: "Across six inputs, values or indices differed for nan_first. No cases differed only in NaN encoding.",
    6675: "Across six inputs, values or indices differed for ties. Only NaN encoding differed for nan_first and nan_last.",
    8849: "With a new valid Rf handle, CUDA succeeded. The rocSOLVER backend returned HIPSOLVER_STATUS_NOT_SUPPORTED (7).",
}


def describe(text, descriptions):
    if text in descriptions:
        return descriptions[text]
    nums = [int(n) for n in re.findall(r'\d+', text)]
    if text.startswith('CUDA / HIP [返回码, 值]'):
        return text.replace('[返回码, 值]', '[status, value]').replace('。', '.')
    if '位型相同' in text:
        total, same, nan, other = nums
        return (f"Of {total:,} inputs, {same:,} matched bit for bit, {nan:,} differed only "
                f"in NaN encoding and {other:,} had other differences.")
    if '相同编码的源操作数' in text:
        total, different = nums
        return f"Of {total} identically encoded inputs, {different} converted differently."
    if '个有限 half 位型' in text:
        total, cuda, hip, widened = nums
        return (f"Across all {total:,} finite half patterns, CUDA differed from the rounding "
                f"reference {cuda} times, native HIP {hip:,} times and HIP via float {widened} times.")
    if text.startswith('生成器端到端'):
        return f"Each GPU reproduced its own sequence. Across GPUs, {nums[1]:,} of {nums[0]:,} raw words differed."
    if text.startswith('XORWOW/'):
        return text.replace(' 不同', ' mismatches').replace('；', '. ')
    if 'DFT' in text:
        return (f"Both backends passed an independent DFT check on {nums[0]} 1D transforms. "
                f"Output bits differed on {nums[-1]} transforms.")
    raise ValueError(f"Missing experiment translation: {text}")


def english_tables(tables):
    """Translate individual experiments before joining multiple results for one API."""
    by_id = {int(r['row']): r for r in tables['all_entries']}

    def lookup(field, translations):
        return {by_id[n][field]: value for n, value in translations.items()}

    observations = lookup('observation', OBSERVATIONS)
    advice = lookup('porting', ADVICE)
    contracts = lookup('contract_finding', CONTRACTS)
    results = {}
    output = {name: [row.copy() for row in rows] for name, rows in tables.items()}
    for r in output['runtime_evidence']:
        r['summary'] = describe(r['summary'], observations)
        results.setdefault(r['row'], []).append(r['summary'])
    for rows in output.values():
        for r in rows:
            if r.get('observation'):
                r['observation'] = ' '.join(results[r['row']])
            if r.get('porting'):
                r['porting'] = advice[r['porting']]
            for field in ('conclusion', 'contract_finding'):
                if r.get(field):
                    r[field] = contracts[r[field]]
            for value in r.values():
                if isinstance(value, str) and re.search(r'[\u4e00-\u9fff]', value):
                    raise ValueError(f"Untranslated row {r['row']}: {value}")
    return output
