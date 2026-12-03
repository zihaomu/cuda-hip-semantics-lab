"""Validate signed FP16 -> int rounding, using every finite binary16 representation."""
import array
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

root = Path(__file__).resolve().parent
side, pci, dest = sys.argv[1:]
out = Path(dest).resolve()
out.mkdir(parents=True, exist_ok=True)
hip = side == 'hip'
modes = dict(rd=math.floor, rn=round, ru=math.ceil, rz=math.trunc)
operations = {f'__half2int_{mode}': f'__half2int_{mode}(xh)' for mode in modes}
if hip:
    operations.update({f'widen_{mode}': f'__float2int_{mode}(__half2float(xh))' for mode in modes})
template = root / 'half_kernel.in'
src = out / 'rounding.cu'
binary = out / 'rounding.bin'
cases = [f'case {i}: if ((a & 0x7c00u) != 0x7c00u) value = unsigned({expr}); break;' for i, expr in enumerate(operations.values())]
src.write_text(template.read_text().replace('CASES','\n'.join(cases)).replace('SAMPLES','0').replace('ARITIES',','.join('1' for _ in cases)))
sdk = '/opt/rocm/core-10.1'
cc = ['/opt/venv/bin/hipcc','-DAMD','-x','hip','--offload-arch=gfx1201','--rocm-path='+sdk,'--hip-path='+sdk,'--rocm-device-lib-path='+sdk+'/lib/llvm/amdgcn/bitcode'] if hip else ['/usr/local/cuda-13.4/bin/nvcc','-arch=sm_120','-cudart=shared']
cmd = cc + ['-std=c++17','-O2',str(src),'-o',str(binary)]
subprocess.run(cmd,check=True,timeout=180)
proc = subprocess.run([binary,pci],capture_output=True,check=True,timeout=60)
words = array.array('i')
words.frombytes(proc.stdout)
assert words.itemsize == 4 and sys.byteorder == 'little' and len(words) == 65536 * len(cases)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
raw = out / 'words.bin.gz'
raw.write_bytes(gzip.compress(proc.stdout,mtime=0))
results = {}
for i,name in enumerate(operations):
    method = modes[name.rsplit('_',1)[1]]
    tested = different = 0
    first = None
    for bits in range(65536):
        x = struct.unpack('<e',bits.to_bytes(2,'little'))[0]
        if not math.isfinite(x):
            continue
        actual = words[65536*i+bits]
        expected = method(x)
        tested += 1
        if actual != expected:
            different += 1
            if first is None:
                first = dict(bits=hex(bits), x=x, actual=actual, reference=expected)
    assert tested == 63488
    results[name] = dict(tested=tested, different=different, first=first)
(out/'manifest.json').write_text(json.dumps(dict(side=side,pci=pci,rc=proc.returncode,command=cmd,
        results=results, expressions=operations, generator_sha256=sha(__file__), template_sha256=sha(template),
        binary_sha256=sha(binary),source_sha256=sha(src),raw_compressed_sha256=sha(raw),
        loaded_libraries={p:sha(p) for p in proc.stderr.decode().splitlines() if p.startswith('/')}),indent=2)+'\n')
print(side,{name:item['different'] for name,item in results.items()})
