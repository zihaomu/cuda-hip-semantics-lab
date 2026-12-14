# 重算全表与双端实验

[English](REPRODUCE.md) · **简体中文**

在本目录运行命令。保留归档副本时，在单独工作目录重跑，采集脚本会写同名结果。只有下载和解析官方网页需要 Python 的 `requests`、`lxml`。读取归档、重算数值以及验证本地散列使用 Python 3.10 或更高版本。

## 从已有原始结果复算

```bash
python3 compare_math.py
python3 compare_half.py
python3 compare_conversions.py
python3 compare_complex.py
python3 assemble.py
python3 verify.py
```

运行 `assemble.py` 会同时生成中英文逐条清单，以及总表、广义差异、运行证据、契约核对和逐条差异五组 CSV。更新实验或说明时，请同步检查 [英文译文](findings_en.py)，再按[交互实验室指南](../ui/README.zh-CN.md)刷新网页数据。

编译和执行过的设备探针保留了生成的 `.cu`、二进制、原始输出、编译选项、真实设备和加载库的 SHA256。直接调用 DSO 的 Python 测试保留输入、输出、源码 SHA256、运行库路径与散列。通过 [verification.json](verification.json) 可以验证所有归档文件。旧实验 D01–D16 的设备和输入边界见[第一轮](../lab/RESULTS.zh-CN.md)和[第二轮](../lab/ADDITIONAL_RESULTS.zh-CN.md)。

## 在一张 GPU 上复核 FP16 舍入

在本目录中打开 Bash，使用已安装的 HIP 或 CUDA SDK。先设置目标卡在本机的 PCI 地址和编译目标，再选择对应的一段命令。设定可见设备后，程序会要求恰好一张可见卡并核对其 PCI 地址。下列示例中的架构与归档设备一致。

```bash
work_dir=$(mktemp -d)
# AMD。用实际目标设备的地址和可见序号替换下面两个值。
gpu_pci=0000:43:00.0
hipcc -DAMD -x hip -std=c++17 -O2 --offload-arch=gfx1201 \
  results/rounding-hip/rounding.cu -o "$work_dir/rounding"
HIP_VISIBLE_DEVICES=0 "$work_dir/rounding" "$gpu_pci" > "$work_dir/hip.bin"
```

```bash
work_dir=$(mktemp -d)
# NVIDIA。用实际目标设备的地址和可见序号替换下面两个值。
gpu_pci=0000:81:00.0
nvcc -std=c++17 -O2 -arch=sm_120 -cudart=shared \
  results/rounding-cuda/rounding.cu -o "$work_dir/rounding"
CUDA_VISIBLE_DEVICES=0 "$work_dir/rounding" "$gpu_pci" > "$work_dir/cuda.bin"
```

每种舍入模式产生一个包含 65,536 个 32 位小端整数的块，按 FP16 输入位型排列。以下命令把新结果与归档的 CUDA 输出逐项比较，只统计有限输入。将 `side` 设为上一步选择的后端。输出依次表示原生 rd、rn、ru、rz 的差异数，HIP 还会输出先扩展为 float 的四种结果。

```bash
side=hip  # NVIDIA 使用 cuda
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

## 冻结官方表格

```bash
python3 catalog.py
python3 contract_index.py
```

`HIP_AUDIT_CACHE` 可以指向单独的原文缓存。目录入口、子表 URL 与 HTML 散列见 [catalog_sources.json](catalog_sources.json)，API 手册页、散列和无法下载的地址见 [contract_pages.json](contract_pages.json)。同一版本网页也可能被勘误，先对照散列再比较两次抓取。已有缓存可用 `python3 verify.py --source-cache "$HIP_AUDIT_CACHE"` 对照原 HTML 逐表核对顺序与名称。重新采集产生的新时间戳应保存在新快照。

## 采集 SDK 和显卡结果

在两台 Linux 环境分别运行下面的脚本。AMD 本轮通过工作区父目录的 `rocm10-launch.sh`，设 `HIP_VISIBLE_DEVICES=1`，隔离到 PCI `0000:43:00.0` 的 gfx1201。CUDA 使用 `CUDA_VISIBLE_DEVICES=GPU-5864d26e-25e9-041f-2901-2745fccf5e30` 选择 PCI `0000:81:00.0` 的 sm_120，并将 `/usr/local/cuda-13.4/lib64` 加入库路径。程序在分配设备内存前校验可见设备数量和 PCI 地址。脚本中锁定了本实验的 SDK 路径和 GPU 编译目标，换环境时需要相应改动。

```bash
# 在选定的 AMD 容器内
side=hip
pci=0000:43:00.0
include_dir=/opt/rocm/core-10.1/include
# 在 5090 主机运行时改用以下三个值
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

CUDA 使用 `python3 half_probe.py cuda "$pci" results/half-cuda`。HIP 先以 `python3 half_probe.py hip "$pci" results/half-hip-native-attempt` 保留当前 SDK 对两个 packed min/max 调用的编译诊断，再以 `python3 half_probe.py hip "$pci" results/half-hip --portable-pair-minmax` 跑其余原生函数和两条按 lane 对照。把 CUDA 原始结果放在同一棵目录后，在 AMD 容器运行 `python3 check_recipes.py`，对单独给出的 HIP 等效写法逐位验证。主机的 FP16 舍入参考使用 Python `struct.unpack('<e')`、`floor`、ties-to-even 的 `round`、`ceil` 和 `trunc`。

设备二进制与 Python 库探针可能从不同 SDK 布局加载 HIP DSO。本机编译的内核测试记录了 `/opt/rocm/core-10.1/lib/` 下的实际 DSO，若干库测试则显式载入 Python 环境的 `_rocm_sdk_core/lib/`。按每个探针的 `loaded_libraries` 对照。两种布局的文件 SHA256 有差异，即使两者报告相同的 HIP API 版本。支持标记、单机数值、源级签名及运行契约各有自己的证据列。
