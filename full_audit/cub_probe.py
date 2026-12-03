"""Check the mapped CUB macros in a device translation unit including the public umbrella."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

root=Path(__file__).resolve().parent
side,pci,destination=sys.argv[1:]
out=Path(destination).resolve()
out.mkdir(exist_ok=True,parents=True)
hip=side=='hip'
ops=[]
for row,r in enumerate(csv.DictReader((root/'official_rows.csv').open()),1):
    if r['family']=='CUB API' and r['hip']:
        ops.append(dict(row=row,cuda=r['cuda'],hip=r['hip']))
template=root/'half_kernel.in'
src=out/'cub.cu'
binary=out/'cub.bin'
head='#if defined(AMD)\n#include <hipcub/hipcub.hpp>\n#else\n#include <cub/cub.cuh>\n#endif\n'
cases=[]
for i,r in enumerate(ops):
    n=r[side]
    expr=n if r['cuda'] in ('CUB_PTX_ARCH','CUB_PTX_WARP_THREADS') else '1'
    cases.append(f'case {i}:\n#ifdef {n}\n value=unsigned({expr});\n#else\n value=0xffffffffu;\n#endif\n break;')
body=template.read_text().replace('CASES','\n'+'\n'.join(cases)+'\n').replace('SAMPLES','0').replace('ARITIES',','.join('2' for _ in ops))
src.write_text(head+body)
sdk='/opt/rocm/core-10.1'
cc=['/opt/venv/bin/hipcc','-DAMD','-x','hip','--offload-arch=gfx1201','--rocm-path='+sdk,'--hip-path='+sdk,'--rocm-device-lib-path='+sdk+'/lib/llvm/amdgcn/bitcode'] if hip else ['/usr/local/cuda-13.4/bin/nvcc','-arch=sm_120','-cudart=shared','-I/usr/local/cuda-13.4/targets/x86_64-linux/include/cccl']
cmd=cc+['-std=c++17','-O2',str(src),'-o',str(binary)]
attempt=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
(out/'build.log').write_text(attempt.stdout+attempt.stderr)
replacements={}
if attempt.returncode:
    if not hip or "no member named 'warp_size'" not in attempt.stderr:
        raise RuntimeError(attempt.stderr[:1200])
    replacements['CUB_PTX_WARP_THREADS']='warpSize'
    (out/'native.cu').write_text(src.read_text())
    src.write_text(src.read_text().replace('unsigned(HIPCUB_WARP_THREADS)','unsigned(warpSize)'))
    with (out/'fallback-build.log').open('w') as log:
        subprocess.run(cmd,check=True,timeout=180,stdout=log,stderr=subprocess.STDOUT)
proc=subprocess.run([binary,pci],capture_output=True,check=True,timeout=45)
raw=out/'words.bin'
raw.write_bytes(proc.stdout)
values=struct.unpack('<'+'I'*len(ops),proc.stdout)
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
m=dict(side=side,pci=pci,rc=proc.returncode,command=cmd,native_compile_exit=attempt.returncode,replacements=replacements,results={r['cuda']:None if k==0xffffffff else k for r,k in zip(ops,values)},
       generator_sha256=sha(__file__),template_sha256=sha(template),source_sha256=sha(src),binary_sha256=sha(binary),
       words_sha256=sha(raw),loaded_libraries={p:sha(p) for p in proc.stderr.decode().splitlines() if p.startswith('/')})
(out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
print(side,m['results'])
