"""Exercise the documented legacy-sequence compatibility table and two solver setters."""
import ctypes as c
import csv
import hashlib
import json
from pathlib import Path
import sys
side,pci,sdk,out=sys.argv[1:];hip=side=='hip';root=Path(__file__).resolve().parent
P=c.c_void_p;I=c.c_int;S=c.c_size_t;U=c.c_ulonglong
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lib(n):
    path=next(Path('/opt/venv/lib').glob('python*/site-packages/_rocm_sdk_*/lib/lib'+n+'.so.*')) if hip else Path('/usr/local/cuda-13.4/lib64/lib'+n+'.so')
    return c.CDLL(str(path))
rt=lib('amdhip64' if hip else 'cudart');rng=lib('hiprand' if hip else 'curand');sol=lib('hipsolver' if hip else 'cusolver')
def call(lib,n,types,*args):
    f=getattr(lib,n);f.argtypes=types;f.restype=I;return f(*args)
def rtcall(n,types,*args):
    rc=call(rt,('hip' if hip else 'cuda')+n,types,*args)
    if rc:raise RuntimeError((n,rc))
dev=I();buf=c.create_string_buffer(32);rtcall('GetDeviceCount',[P],c.byref(dev));rtcall('DeviceGetPCIBusId',[P,I,I],buf,32,0)
assert dev.value==1 and buf.value.decode().lower()==pci.lower()
vals=json.loads(Path(sdk).read_text())['rows']
nums={r[side]:vals[str(i)]['value'][0] for i,r in enumerate(csv.DictReader((root/'official_rows.csv').open()),1) if 'value' in vals.get(str(i),{})}
pre='HIPRAND_' if hip else 'CURAND_'
class Rejected(Exception):pass
def rg(n,types,*args):
    rc=call(rng,('hiprand' if hip else 'curand')+n,types,*args)
    if rc:raise Rejected(n,rc)
def trial(kind):
    h=P();device=P();n=1024;bits=64 if '64' in kind else 32
    rg('CreateGenerator',[P,I],c.byref(h),nums[pre+'RNG_'+kind])
    try:
        if kind.startswith('QUASI'):
            rg('SetQuasiRandomGeneratorDimensions',[P,c.c_uint],h,2)
            order='QUASI_DEFAULT'
        else:
            rg('SetPseudoRandomGeneratorSeed',[P,U],h,0x31415926)
            order='PSEUDO_LEGACY'
        rg('SetGeneratorOrdering',[P,I],h,nums[pre+'ORDERING_'+order])
        # Leave offset at its documented default of zero. MTGP32 does not support setting offsets.
        rtcall('Malloc',[P,S],c.byref(device),n*bits//8)
        try:
            rg('GenerateLongLong' if bits==64 else 'Generate',[P,P,S],h,device,n)
            rtcall('DeviceSynchronize',[])
            host=((c.c_uint64 if bits==64 else c.c_uint32)*n)()
            rtcall('Memcpy',[P,P,S,I],host,device,c.sizeof(host),2)
            return {'words':list(host)}
        finally:rtcall('Free',[P],device)
    finally:rg('DestroyGenerator',[P],h)
def solver(n,t,*args):
    return call(sol,('hipsolverRf' if hip else 'cusolverRf')+n,t,*args)
res={};handle=P()
rc=solver('Create',[P],c.byref(handle));res['create']=rc
if not rc:
    try:
        mode=nums[('HIPSOLVERRF' if hip else 'CUSOLVERRF')+'_RESET_VALUES_FAST_MODE_OFF']
        res['SetResetValuesFastMode']=solver('SetResetValuesFastMode',[P,I],handle,mode)
        res['SetNumericProperties']=solver('SetNumericProperties',[P,c.c_double,c.c_double],handle,0.,0.)
    finally:res['destroy']=solver('Destroy',[P],handle)
call(rt,('hip' if hip else 'cuda')+'GetLastError',[])
outcomes={}
for generator in ('PSEUDO_XORWOW','PSEUDO_MRG32K3A','PSEUDO_MTGP32','PSEUDO_PHILOX4_32_10','PSEUDO_MT19937','QUASI_SOBOL32','QUASI_SCRAMBLED_SOBOL32','QUASI_SOBOL64','QUASI_SCRAMBLED_SOBOL64'):
    results=[]
    for i in range(2):
        try:obs=trial(generator)
        except Rejected as e:obs={'failed_call':e.args[0],'rc':e.args[1]}
        results.append(obs)
        call(rt,('hip' if hip else 'cuda')+'GetLastError',[])
    outcomes[generator]=dict(repeat_equal=results[0]==results[1],trials=results)
    print(side,generator,len(results[0].get('words',[])),results[0].get('rc',''),flush=True)
paths={s.split()[-1] for s in Path('/proc/self/maps').read_text().splitlines() if '/' in s and '.so' in s}
Path(out).write_text(json.dumps(dict(source_sha256=sha(__file__),pci=pci,rc=0,solver=res,generators=outcomes,
 loaded_libraries={p:sha(p) for p in sorted(paths) if any(Path(p).name.startswith('lib'+n+'.so') for n in ['cuda','cudart','amdhip64','hipsolver','cusolver','rocsolver','hiprand','rocrand','curand','hsa-runtime64'])}),separators=(',',':'))+'\n')
