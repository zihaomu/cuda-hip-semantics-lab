"""Build the HIP recipes and compare directly with saved native CUDA output bit patterns."""
import array
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
mh=json.loads((R/'half-cuda/manifest.json').read_text())
mm=json.loads((R/'math-cuda/manifest.json').read_text())
def words(b,fmt):
    a=array.array(fmt);a.frombytes(b);return a
hdata=words(gzip.decompress((R/'half-cuda/words.bin.gz').read_bytes()),'I')
mdata=words((R/'math-cuda/words.bin').read_bytes(),'Q')
targets=['__hisinf','__hmax2','__hmin2','__saturatef']
expected={};off=0;n=len(mh['samples'])
for op in mh['ops']:
    length=65536 if op['arity']==1 else n*n
    if op['cuda'] in targets: expected[op['cuda']]=hdata[off:off+length]
    off+=length
n32=len(mm['inputs']['32'])
idx=next(i for i,o in enumerate(mm['ops']) if o['cuda']=='__saturatef')
expected['__saturatef']=list(mdata[idx*n32*n32:(idx+1)*n32*n32:n32])
code=(ROOT/'half_kernel.in').read_text().replace('#ifdef AMD','#include "portable_semantics.hpp"\n#ifdef AMD',1)
code=code.replace('SAMPLES',','.join(map(str,mh['samples']))).replace('ARITIES','1,2,2,1')
code=code.replace('unsigned value=0;', 'const unsigned fp32[]={'+','.join(str(i)+'u' for i in mm['inputs']['32'])+'}; unsigned value=0;')
code=code.replace('unsigned count=arities[op]==1?65536:n*n;',f'unsigned count=op==3?{n32}:arities[op]==1?65536:n*n;')
code=code.replace('CASES','case 0:value=unsigned(cuda_half_isinf(xh));break;case 1:value=pack(cuda_pair_extreme<true>(xv,yv));break;case 2:value=pack(cuda_pair_extreme<false>(xv,yv));break;case 3:value=__float_as_uint(cuda_saturate(__uint_as_float(fp32[k])));break;')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with tempfile.TemporaryDirectory() as tmp:
    src=Path(tmp)/'recipes.hip';src.write_text(code);exe=Path(tmp)/'recipes'
    sdk='/opt/rocm/core-10.1'
    command=['/opt/venv/bin/hipcc','-DAMD','-std=c++17','-O2','-I'+str(ROOT),'--offload-arch=gfx1201','--rocm-path='+sdk,'--hip-path='+sdk,'--rocm-device-lib-path='+sdk+'/lib/llvm/amdgcn/bitcode',str(src),'-o',str(exe)]
    subprocess.run(command,check=True,timeout=120)
    run=subprocess.run([exe,'0000:43:00.0'],capture_output=True,check=True,timeout=45)
    results=words(run.stdout,'I');off=0;report={}
    for n in targets:
        oracle=expected[n];got=results[off:off+len(oracle)]
        assert len(got)==len(oracle)
        report[n]=dict(tested=len(oracle),different_bits=sum(a!=b for a,b in zip(oracle,got)))
        off+=len(oracle)
    assert off==len(results)
    (R/'recipe-check.json').write_text(json.dumps(dict(cases=report,command=command,exit_code=run.returncode,
        target_pci='0000:43:00.0',binary_sha256=sha(exe),source_sha256=sha(src),header_sha256=sha(ROOT/'portable_semantics.hpp'),
        loaded_libraries={p:sha(p) for p in run.stderr.decode().splitlines() if p.startswith('/')}),indent=2)+'\n')
    print(report)
    assert not any(r['different_bits'] for r in report.values())
