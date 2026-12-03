"""Exercise mapped scalar conversion intrinsics on defined, representable integer domains."""
import csv,json,hashlib,re,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
side,pci,path=sys.argv[1:];hip=side=='hip';out=Path(path).resolve();out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((root/'official_rows.csv').open()))
integers={'short':'short','ushort':'unsigned short','int':'int','uint':'unsigned','ll':'long long','ull':'unsigned long long'}
unsigned={'uint','ull','ushort'}
ty='double|float|half|bfloat16|ll|ull|int|uint|short|ushort'
pattern=re.compile(fr'^__({ty})2({ty})(?:_(rd|rn|ru|rz))?$')
samples=[-16777217.,-32704.,-2049.,-3.125,-2.5,-1.9995,-1.5,-1.25,-1.,-0.5,-0.1,-0.0,
         0.0,0.1,0.5,1.,1.+2**-24,1.+2**-11,1.+2**-8,1.25,1.5,1.9995,2.5,3.125,2049.,32704.,16777217.]
ops=[]
for i,r in enumerate(rows,1):
    m=pattern.match(r['cuda'])
    if r['family']=='CUDA Device API' and r['hip'] and m:
        ops.append(dict(row=i,cuda=r['cuda'],symbol=r[side],source=m[1],dest=m[2]))
def scalar(t,v):
    if t=='half':return f'__float2half_rn(static_cast<float>({v}))'
    if t=='bfloat16':return f'__float2bfloat16(static_cast<float>({v}))'
    return f"static_cast<{integers.get(t,t)}>({v})"
def bits(t,v):
    fn={'float':'__float_as_uint','double':'__double_as_longlong','half':'__half_as_ushort','bfloat16':'__bfloat16_as_ushort'}
    if t in fn:return f'{fn[t]}({v})'
    return f'static_cast<unsigned long long>({v})'
src=out/'conversion.cu';exe=out/'conversion.bin'
template=(root/'conversion_kernel.in').read_text()
sdk='/opt/rocm/core-10.1'
cmd=(['/opt/venv/bin/hipcc','-DAMD','-x','hip','--offload-arch=gfx1201','--rocm-path='+sdk,'--hip-path='+sdk,'--rocm-device-lib-path='+sdk+'/lib/llvm/amdgcn/bitcode'] if hip else ['/usr/local/cuda-13.4/bin/nvcc','-arch=sm_120','-cudart=shared'])
cmd+=[ '-std=c++17','-O2',str(src),'-o',str(exe)]
missing={}
for attempt in range(4):
    cases=[]
    for k,o in enumerate(ops):
        t,v=o['source'],o['dest'];n=o['row']
        if n in missing:continue
        adjust=''
        if t in unsigned or v in unsigned:adjust+='x=fabs(x);'
        if t in ('short','ushort') or v in integers or t in ('half','bfloat16'):
            adjust+='if(fabs(x)>16000.0)x=copysign(16000.0,x);'
        cases.append(f'#line {n} "op_row"\ncase {k}:{{{adjust}auto arg={scalar(t,"x")};auto converted={o["symbol"]}(arg); input={bits(t,"arg")}; output={bits(v,"converted")};break;}}')
    src.write_text(template.replace('CASES','\n'.join(cases)).replace('SAMPLES',','.join(map(repr,samples))).replace('COUNT',str(len(ops))))
    run=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
    (out/f'build-{attempt}.log').write_text(run.stdout+run.stderr)
    if not run.returncode:break
    failed=set(int(x) for x in re.findall(r'op_row(?::|\()(\d+)(?::\d+:|\))[^\n]*?\berror',run.stderr))
    if not failed.difference(missing):raise RuntimeError(run.stderr[-1000:])
    for n in failed:missing[n]='native_compile_rejected'
else:raise RuntimeError('unresolved build errors')
raw=out/'pairs.bin';run=subprocess.run([exe,pci,raw],capture_output=True,text=True,check=True,timeout=45)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out/'manifest.json').write_text(json.dumps(dict(side=side,pci=pci,ops=ops,samples=samples,missing=missing,rc=run.returncode,command=cmd,
 generator_sha256=sha(__file__),template_sha256=sha(root/'conversion_kernel.in'),binary_sha256=sha(exe),source_sha256=sha(src),pairs_sha256=sha(raw),
 loaded_libraries={p:sha(p) for p in run.stdout.splitlines() if p.startswith('/')}),indent=2)+'\n')
print(side,len(ops),len(missing),'compile rejections')
