"""Run every callable in the selected HIPIFY cuComplex table using runtime-supplied inputs."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

root = Path(__file__).resolve().parent
side, pci, folder = sys.argv[1:]
out = Path(folder).resolve()
out.mkdir(exist_ok=True, parents=True)
samples = [(0.,0.),(-0.,0.),(0.,-0.),(1.,2.),(-3.,4.),(2.**100,2.**99),(2.**-100,-2.**-101),
           (2.**900,2.**899),(2.**-900,2.**-901),(1.0000001192092896,-1.),(float('inf'),2.),
           (-float('inf'),float('inf')),(float('nan'),2.),(-1.,float('nan'))]
def word(v):
    return int.from_bytes(struct.pack('<d',v),'little')
inputs = [(word(x),word(y)) for x,y in samples]
rows = list(csv.DictReader((root/'official_rows.csv').open()))
ops = []
cases = []
for row, r in enumerate(rows,1):
    n = r['cuda']
    if r['family']!='CUComplex API' or n in ('cuFloatComplex','cuDoubleComplex','cuComplex'):
        continue
    if n.startswith('make_'):
        typ = 'd' if 'Double' in n else 'f'
        arity, scalar, expr = 1, False, f'x{typ}.x,x{typ}.y'
    elif n.startswith('cuComplex'):
        typ = 'd' if n.endswith('Float') else 'f'
        arity, scalar, expr = 1, False, 'x'+typ
    else:
        typ = 'f' if n.endswith('f') else 'd'
        stem = n[:-1] if typ == 'f' else n
        scalar = stem in ('cuCabs','cuCimag','cuCreal')
        arity = 1 if scalar or stem=='cuConj' else 3 if stem=='cuCfma' else 2
        expr = ','.join(x+typ for x in 'xyz'[:arity])
    result_bits = (32 if typ=='f' else 64) if not n.startswith('cuComplex') else (32 if n.endswith('Float') else 64)
    call = f'{r[side]}({expr})'
    save = 'u=bits(t);' if scalar else 'u=bits(t.x);v=bits(t.y);'
    cases.append(f'case {len(ops)}: {{auto t={call};{save}break;}}')
    ops.append(dict(row=row,cuda=n,hip=r['hip'],arity=arity,scalar=scalar,bits=result_bits))
assert len(ops)==23
template = root/'complex_kernel.in'
src = out/'complex.cu'
binary = out/'complex.bin'
raw = out/'pairs.bin'
src.write_text(template.read_text().replace('CASES','\n'.join(cases)).replace('INPUT',','.join(hex(w)+'ull' for pair in inputs for w in pair)).replace('OPS',str(len(ops))))
sdk = '/opt/rocm/core-10.1'
cc = ['/opt/venv/bin/hipcc','-DAMD','-x','hip','--offload-arch=gfx1201','--rocm-path='+sdk,'--hip-path='+sdk,'--rocm-device-lib-path='+sdk+'/lib/llvm/amdgcn/bitcode'] if side=='hip' else ['/usr/local/cuda-13.4/bin/nvcc','-arch=sm_120','-cudart=shared']
cmd = cc+['-std=c++17','-O2',str(src),'-o',str(binary)]
subprocess.run(cmd,check=True,timeout=180)
proc = subprocess.run([binary,pci,raw],check=True,timeout=60,capture_output=True,text=True)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out/'manifest.json').write_text(json.dumps(dict(side=side,pci=pci,rc=proc.returncode,command=cmd,
        ops=ops,inputs=inputs,generator_sha256=sha(__file__),template_sha256=sha(template),
        source_sha256=sha(src),binary_sha256=sha(binary),pairs_sha256=sha(raw),
        loaded_libraries={p:sha(p) for p in proc.stdout.splitlines() if p.startswith('/')}),indent=2)+'\n')
print(side,len(ops),'cuComplex functions')
