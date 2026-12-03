"""Run mapped scalar and packed binary16 intrinsics. Outputs retain raw lane bits."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent
side,pci,where=sys.argv[1:4];fallback='--portable-pair-minmax' in sys.argv[4:];out=Path(where).resolve();out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((ROOT/'official_rows.csv').open()))
spec={}
def add(names,arity,inp,ret):
    for name in names.split():spec[name]=[arity,inp,ret]
for packed in (False,True):
    two='2' if packed else '';inp='v' if packed else 'h'
    for n in 'ceil cos exp exp10 exp2 floor log log10 log2 rcp rint rsqrt sin sqrt trunc'.split():
        add('h'+two+n,1,inp,inp)
    for n in ('abs','neg'):add('__h'+n+two,1,inp,inp)
    for n in ('add','sub','mul'):
        for suffix in ('','_rn','_sat'):add('__h'+n+two+suffix,2,inp,inp)
    add('__h'+two+'div',2,inp,inp)
    add('__hmax'+two+' __hmin'+two,2,inp,inp)
    add('__hfma'+two+' __hfma'+two+'_sat',3,inp,inp)
    for op in ('eq','equ','ge','geu','gt','gtu','le','leu','lt','ltu','ne','neu'):
        add('__h'+op+two,2,inp,'v' if packed else 'int')
        if packed:add('__hb'+op+'2',2,inp,'int')
add('__hisnan2',1,'v','v');add('__hisnan __hisinf',1,'h','int')
add('__half2float',1,'h','f32');add('__hmax_nan __hmin_nan',2,'h','h')
ops=[];cases=[]
for idx,r in enumerate(rows,1):
    if r['family']!='CUDA Device API' or not r['hip'] or r['cuda'] not in spec:continue
    arity,t,result=spec[r['cuda']];j=len(ops);args=','.join(v+t for v in 'xyz'[:arity])
    call=r[side]+'('+args+')'
    portable=side=='hip' and fallback and r['cuda'] in ('__hmax2','__hmin2')
    if portable:
        scalar=r['cuda'][:-1]
        call=f'__halves2half2({scalar}(__low2half(xv),__low2half(yv)),{scalar}(__high2half(xv),__high2half(yv)))'
    expr={'h':f'__half_as_ushort({call})','v':f'pack({call})','int':f'unsigned(int({call}))','f32':f'__float_as_uint({call})'}[result]
    cases.append(f'case {j}: value={expr};break;')
    ops.append(dict(row=idx,cuda=r['cuda'],symbol=r[side],arity=arity,input=t,result=result,portable=portable))
pos=[0,1,0x3ff,0x400,0x1400,0x3400,0x3800,0x3bff,0x3c00,0x3c01,0x3e00,0x4000,0x4200,0x4900,0x7bff,0x7c00,0x7e01]
samples=pos+[x|0x8000 for x in pos]
src=(ROOT/'half_kernel.in').read_text().replace('CASES','\n'.join(cases)).replace('SAMPLES',','.join(map(str,samples)))
src=src.replace('ARITIES',','.join(str(o['arity']) for o in ops))
cpp=out/'half.cu';cpp.write_text(src);exe=out/'half.bin'
sdk='/opt/rocm/core-10.1'
flags=(['/opt/venv/bin/hipcc','-DAMD','-x','hip','--offload-arch=gfx1201','--rocm-path='+sdk,'--hip-path='+sdk,'--rocm-device-lib-path='+sdk+'/lib/llvm/amdgcn/bitcode'] if side=='hip' else ['/usr/local/cuda-13.4/bin/nvcc','-arch=sm_120','-cudart=shared'])
cmd=[*flags,'-std=c++17','-O2',str(cpp),'-o',str(exe)]
with (out/'build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
proc=subprocess.run([exe,pci],check=True,capture_output=True,timeout=90)
assert len(proc.stdout)==sum(65536 if op['arity']==1 else len(samples)**2 for op in ops)*4
raw=out/'words.bin.gz';raw.write_bytes(gzip.compress(proc.stdout,compresslevel=5,mtime=0))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out/'manifest.json').write_text(json.dumps(dict(side=side,pci=pci,ops=ops,samples=samples,rc=proc.returncode,compile=cmd,
 run=[str(exe),pci],generator_sha256=sha(__file__),template_sha256=sha(ROOT/'half_kernel.in'),source_sha256=sha(cpp),binary_sha256=sha(exe),raw_compressed_sha256=sha(raw),
 raw_sha256=hashlib.sha256(proc.stdout).hexdigest(),loaded_libraries={p:sha(p) for p in proc.stderr.decode().splitlines() if p.startswith('/')}),indent=2)+'\n')
print(side,len(ops),'operations',len(proc.stdout)//4,'test points')
