"""Compare ten scalar-returning BLAS operations with valid, explicitly allocated vectors."""
import ctypes as c
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import struct
side,pci,out=sys.argv[1:];hip=side=='hip'
base=Path('/usr/local/cuda-13.4/lib64')
def library(n):
    p=next(Path('/opt/venv/lib').glob('python*/site-packages/_rocm_sdk_*/lib/lib'+n+'.so.*')) if hip else base/('lib'+n+'.so')
    return c.CDLL(str(p))
rt=library('amdhip64' if hip else 'cudart');blas=library('hipblas' if hip else 'cublas')
P=c.c_void_p;I=c.c_int;S=c.c_size_t
def invoke(lib,n,types,*args):
    f=getattr(lib,n);f.argtypes=types;f.restype=I
    rc=f(*args)
    if rc:raise RuntimeError((n,rc))
def r(n,t,*a):invoke(rt,('hip' if hip else 'cuda')+n,t,*a)
def b(n,t,*a):invoke(blas,('hipblas'+n if hip else 'cublas'+n+'_v2'),t,*a)
devices=I();p=c.create_string_buffer(32)
r('GetDeviceCount',[P],c.byref(devices));r('DeviceGetPCIBusId',[P,I,I],p,32,0)
assert devices.value==1 and p.value.decode().lower()==pci.lower()
h=P();b('Create',[P],c.byref(h))
# Both header sets encode HOST pointer mode as zero. Set explicitly, including for scalar outputs.
b('SetPointerMode',[P,I],h,0)
scenarios={'finite':[-3,4,0,1],'ties':[-4,4,4,-4],'nan_first':[float('nan'),3,1,2],
           'nan_last':[3,1,2,float('nan')],'signed_zeros':[-0.,0.,-0.,0.],'two_inf':[float('inf'),2,-float('inf'),1]}
results={}
for bits,T,ch in [(32,c.c_float,'s'),(64,c.c_double,'d')]:
    d=P();r('Malloc',[P,S],c.byref(d),4*c.sizeof(T))
    try:
        for case,values in scenarios.items():
            host=(T*4)(*values)
            r('Memcpy',[P,P,S,I],d,host,c.sizeof(host),1)
            for op in ('amin','amax','asum','nrm2','dot'):
                index=op in ('amin','amax')
                n='I'+ch+op if index else ch.upper()+op
                val=I(-100) if index else T(-100)
                args=[h,4,d,1];types=[P,I,P,I]
                if op=='dot': args.extend([d,1]);types.extend([P,I])
                b(n,[*types,P],*args,c.byref(val))
                r('DeviceSynchronize',[])
                if case=='finite':
                    ref={'amin':3,'amax':2,'asum':8,'dot':26,'nrm2':26**0.5}[op]
                    if abs(val.value-ref)>1.e-5: raise ValueError((n,ref,val.value))
                value=val.value if index else bytes(val).hex()
                results.setdefault(('hipblas'+n if hip else 'cublas'+n+'_v2'),{})[case]=value
    finally:r('Free',[P],d)
b('Destroy',[P],h)
paths={s.split()[-1] for s in Path('/proc/self/maps').read_text().splitlines() if '/' in s and '.so' in s}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
Path(out).write_text(json.dumps(dict(pci=pci,source_sha256=sha(__file__),rc=0,cases={k:[str(x) for x in v] for k,v in scenarios.items()},results=results,
  float_encoding='host little-endian IEEE bytes',loaded_libraries={p:sha(p) for p in paths if any(Path(p).name.startswith('lib'+n+'.so') for n in ['cuda','cudart','amdhip64','hipblas','cublas','rocblas','hsa-runtime64'])}),indent=2)+'\n')
print(side,len(results)*len(scenarios),'BLAS results')
