# Reproduce the catalog and paired experiments

**English** · [简体中文](REPRODUCE.zh-CN.md)

Run these commands from this directory. Collection scripts overwrite results with the same names, so use a separate working copy to preserve the archive. Only downloading and parsing official pages requires `requests` and `lxml`. Reading archived data, recalculating results and checking local hashes require Python 3.10 or later.

## Recompute from archived raw output

```bash
python3 compare_math.py
python3 compare_half.py
python3 compare_conversions.py
python3 compare_complex.py
python3 assemble.py
python3 verify.py
```

Running `assemble.py` regenerates both editions of the findings article and five CSV pairs covering the catalog, broad differences, runtime evidence, contract reviews and focused findings. When changing experiments or descriptions, review [English translations](findings_en.py) and refresh the page data using the [lab guide](../ui/README.md).

Device probes retain generated `.cu` files, binaries, raw output, compiler options, actual device information and SHA256 hashes of loaded libraries. Python DSO tests retain inputs, outputs, source SHA256, library paths and hashes. Check the archive against [verification.json](verification.json). For the devices and input limits of D01–D16 see [round one](../lab/RESULTS.md) and [round two](../lab/ADDITIONAL_RESULTS.md).

## Check FP16 rounding on one GPU

Open Bash in this directory with HIP or CUDA installed. Set the PCI address and target architecture, then run the matching block. The program requires exactly one visible device and checks its PCI address. Example architectures match the archived devices.

```bash
work_dir=$(mktemp -d)
# AMD. Replace the address and visible ordinal with those of your device.
gpu_pci=0000:43:00.0
hipcc -DAMD -x hip -std=c++17 -O2 --offload-arch=gfx1201 \
  results/rounding-hip/rounding.cu -o "$work_dir/rounding"
HIP_VISIBLE_DEVICES=0 "$work_dir/rounding" "$gpu_pci" > "$work_dir/hip.bin"
```

```bash
work_dir=$(mktemp -d)
# NVIDIA. Replace the address and visible ordinal with those of your device.
gpu_pci=0000:81:00.0
nvcc -std=c++17 -O2 -arch=sm_120 -cudart=shared \
  results/rounding-cuda/rounding.cu -o "$work_dir/rounding"
CUDA_VISIBLE_DEVICES=0 "$work_dir/rounding" "$gpu_pci" > "$work_dir/cuda.bin"
```

Each mode produces 65,536 little-endian 32-bit integers ordered by FP16 input bits. The following compares the new output with archived CUDA values for finite inputs. Set `side` to the backend used above. Counts are in native rd, rn, ru, rz order. HIP also prints four results after widening to float.

```bash
side=hip  # Use cuda for NVIDIA
python3 - "$side" "$work_dir/$side.bin" <<'PYTHON'
import gzip
import struct
import sys
from pathlib import Path

side, filename = sys.argv[1:]
modes = ["rd", "rn", "ru", "rz"]
labels = modes + (["widen_" + mode for mode in modes] if side == "hip" else [])
raw = Path(filename).read_bytes()
oracle = gzip.decompress(Path("results/rounding-cuda/words.bin.gz").read_bytes())
block = 65536 * 4
if len(raw) != len(labels) * block or len(oracle) != 4 * block:
    raise SystemExit("Unexpected output size")
for i, label in enumerate(labels):
    actual = struct.unpack_from("<65536i", raw, i * block)
    reference = struct.unpack_from("<65536i", oracle, (i % 4) * block)
    print(label, sum(x != y for bits, (x, y) in enumerate(zip(actual, reference))
                     if (bits & 0x7c00) != 0x7c00), "/ 63488")
PYTHON
```

## Freeze the official tables

```bash
python3 catalog.py
python3 contract_index.py
```

`HIP_AUDIT_CACHE` can point to a separate source cache. See [catalog_sources.json](catalog_sources.json) for catalog and table URLs and HTML hashes, and [contract_pages.json](contract_pages.json) for API pages, hashes and failed downloads. Pages can change within a release. Compare hashes first. With a cache, run `python3 verify.py --source-cache "$HIP_AUDIT_CACHE"` to check order and names against the original HTML. Save new capture timestamps in a separate snapshot.

## Collect SDK and GPU results

Run the scripts in two Linux environments. AMD used `rocm10-launch.sh` from the parent workspace with `HIP_VISIBLE_DEVICES=1` to isolate gfx1201 at PCI `0000:43:00.0`. CUDA selected sm_120 at `0000:81:00.0` via `CUDA_VISIBLE_DEVICES=GPU-5864d26e-25e9-041f-2901-2745fccf5e30` and added `/usr/local/cuda-13.4/lib64` to the library path. Programs check the visible device count and PCI address before allocating device memory. Adjust the pinned SDK paths and GPU targets for your environment.

```bash
# In the selected AMD container
side=hip
pci=0000:43:00.0
include_dir=/opt/rocm/core-10.1/include
# On the 5090 host, use these three values instead
# side=cuda
# pci=0000:81:00.0
# include_dir=/usr/local/cuda-13.4/targets/x86_64-linux/include

mkdir -p "results/sdk-$side"
python3 sdk_probe.py "$side" "results/sdk-$side" --include "$include_dir"
python3 signature_probe.py "results/sdk-$side/sdk.json" "results/sdk-$side/signatures.json"
python3 header_index.py "$side" "$include_dir" "results/headers-$side.json"
python3 header_docs.py "$side" "results/headers-$side.json" "results/header-docs-$side.json"

python3 runtime_probe.py "$side" "$pci" "results/sdk-$side/sdk.json" "results/runtime-$side.json"
python3 library_probe.py "$side" "$pci" "results/sdk-$side/sdk.json" "results/library-$side.json"
python3 blas_probe.py "$side" "$pci" "results/blas-$side.json"
python3 transform_probe.py "$side" "$pci" "results/sdk-$side/sdk.json" "results/transform-$side.json"
python3 math_probe.py "$side" "$pci" "results/math-$side"
python3 conversion_probe.py "$side" "$pci" "results/conversion-$side"
python3 rounding_probe.py "$side" "$pci" "results/rounding-$side"
python3 complex_probe.py "$side" "$pci" "results/complex-$side"
python3 cub_probe.py "$side" "$pci" "results/cub-$side"
```

For CUDA run `python3 half_probe.py cuda "$pci" results/half-cuda`. For HIP first run `python3 half_probe.py hip "$pci" results/half-hip-native-attempt` to capture compiler diagnostics for two packed min/max calls. Then run `python3 half_probe.py hip "$pci" results/half-hip --portable-pair-minmax` for the remaining native functions and two lane-wise controls. Put CUDA outputs in the same tree and run `python3 check_recipes.py` in the AMD container for a bitwise comparison of the HIP replacements. The host FP16 reference uses Python `struct.unpack('<e')`, `floor`, ties-to-even `round`, `ceil` and `trunc`.

Device binaries and Python library probes can load HIP DSOs from different SDK layouts. Locally compiled kernel tests recorded DSOs under `/opt/rocm/core-10.1/lib/`. Several library tests explicitly loaded `_rocm_sdk_core/lib/` in the Python environment. Compare `loaded_libraries` per probe. File SHA256 hashes differ across layouts even when the HIP API version matches. Support flags, numerical results, source signatures and runtime contracts have separate evidence columns.
