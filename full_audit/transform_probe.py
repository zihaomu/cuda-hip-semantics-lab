"""Small 1D FFTs and sparse vector operations with independent host references."""
import cmath
import csv
import ctypes as C
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import sys

side, pci, sdk, destination = sys.argv[1:]
root = Path(__file__).resolve().parent
hip = side == 'hip'
P, I, S = C.c_void_p, C.c_int, C.c_size_t
rows = list(csv.DictReader((root/'official_rows.csv').open()))
sdk_rows = json.loads(Path(sdk).read_text())['rows']
enums = {r['cuda']:sdk_rows[str(i)]['value'][0] for i,r in enumerate(rows,1) if 'value' in sdk_rows.get(str(i),{})}
def lib(name):
    path = (next(Path('/opt/venv/lib').glob('python*/site-packages/_rocm_sdk_*/lib/lib'+name+'.so.*')) if hip
            else Path('/usr/local/cuda-13.4/lib64')/('lib'+name+'.so'))
    return C.CDLL(str(path))
runtime = lib('amdhip64' if hip else 'cudart')
fft = lib('hipfft' if hip else 'cufft')
sparse = lib('hipsparse' if hip else 'cusparse')
def call(dso,name,types,*args):
    fn = getattr(dso,name)
    fn.argtypes = types
    fn.restype = I
    rc = fn(*args)
    if rc:
        raise RuntimeError((name,rc))
def rt(n,t,*a):
    call(runtime,('hip' if hip else 'cuda')+n,t,*a)
def ft(n,t,*a):
    call(fft,('hipfft' if hip else 'cufft')+n,t,*a)
def sp(n,t,*a):
    call(sparse,('hipsparse' if hip else 'cusparse')+n,t,*a)
count=I()
bus=C.create_string_buffer(32)
rt('GetDeviceCount',[P],C.byref(count))
rt('DeviceGetPCIBusId',[P,I,I],bus,32,0)
assert count.value==1 and bus.value.decode().lower()==pci.lower()
def upload(buf,stack):
    ptr=P()
    rt('Malloc',[P,S],C.byref(ptr),C.sizeof(buf))
    stack.callback(rt,'Free',[P],ptr)
    rt('Memcpy',[P,P,S,I],ptr,buf,C.sizeof(buf),1)
    return ptr
def download(buf,ptr):
    rt('Memcpy',[P,P,S,I],buf,ptr,C.sizeof(buf),2)
def dft(x,sign):
    return [sum(v*cmath.exp(sign*2j*math.pi*k*j/len(x)) for j,v in enumerate(x)) for k in range(len(x))]
def scalars(xs,cplx):
    return [f for z in xs for f in ((z.real,z.imag) if cplx else (z.real,))]
fft_results={}
for kind in ('C2C','Z2Z','R2C','D2Z','C2R','Z2D'):
    c2c=kind[0]==kind[-1]
    realin=kind[0] in 'RD'
    realout=kind[-1] in 'RD'
    t=C.c_double if any(k in kind for k in 'ZD') else C.c_float
    H=P if hip else I
    for n in (7,8,17):
        for sign in ((-1,1) if c2c else (1,) if realout else (-1,)):
            real=[float((j*5+3)%11-5) for j in range(n)]
            series=[complex(v,(j*3)%7-3) for j,v in enumerate(real)]
            if realout:
                # Hermitian input, including an exactly real DC and Nyquist.
                half=[complex(real[j],0 if j==0 or 2*j==n else (j*3)%7-3) for j in range(n//2+1)]
                full=half+[half[j].conjugate() for j in range((n-1)//2,0,-1)]
                inputs,reference=scalars(half,True),scalars(dft(full,1),False)
            elif realin:
                inputs,reference=real,scalars(dft(real,-1)[:n//2+1],True)
            else:
                inputs,reference=scalars(series,True),scalars(dft(series,sign),True)
            src=(t*len(inputs))(*inputs)
            dst=(t*len(reference))()
            with ExitStack() as stack:
                a,b=upload(src,stack),upload(dst,stack)
                h=H()
                ft('Plan1d',[P,I,I,I],C.byref(h),n,enums['CUFFT_'+kind],1)
                stack.callback(ft,'Destroy',[H],h)
                nargs,types=([sign],[I]) if c2c else ([],[])
                ft('Exec'+kind,[H,P,P,*types],h,a,b,*nargs)
                download(dst,b)
            error=max(abs(ref-obs) for ref,obs in zip(reference,dst))
            assert error < (1.e-10 if t==C.c_double else 5.e-5),(kind,n,error)
            fft_results.setdefault(kind,{})[f'n{n}/s{sign}']=dict(max_abs_error=error,output_hex=bytes(dst).hex(),count=len(reference))
sparse_results={}
for offsets in ([0,2,4],[4,0,2]):
    for mode in ('Gather','Scatter','Axpby'):
        with ExitStack() as stack:
            idx=(I*3)(*offsets)
            x=(C.c_float*3)(2,-1,4)
            y=(C.c_float*5)(10,20,30,40,50)
            di,dx,dy=(upload(v,stack) for v in (idx,x,y))
            h=P();sx=P();sy=P()
            sp('Create',[P],C.byref(h));stack.callback(sp,'Destroy',[P],h)
            sp('CreateSpVec',[P,C.c_int64,C.c_int64,P,P,I,I,I],C.byref(sx),5,3,di,dx,enums['CUSPARSE_INDEX_32I'],enums['CUSPARSE_INDEX_BASE_ZERO'],enums['CUDA_R_32F'])
            stack.callback(sp,'DestroySpVec',[P],sx)
            sp('CreateDnVec',[P,C.c_int64,P,I],C.byref(sy),5,dy,enums['CUDA_R_32F'])
            stack.callback(sp,'DestroyDnVec',[P],sy)
            reference=list(x if mode=='Gather' else y)
            if mode=='Gather':
                sp(mode,[P,P,P],h,sy,sx)
                reference=[y[i] for i in offsets]
                download(x,dx)
            elif mode=='Scatter':
                sp(mode,[P,P,P],h,sx,sy)
                for i,v in zip(offsets,x): reference[i]=v
                download(y,dy)
            else:
                alpha=C.c_float(2);beta=C.c_float(-1)
                sp(mode,[P,P,P,P,P],h,C.byref(alpha),sx,C.byref(beta),sy)
                reference=[-v for v in y]
                for i,v in zip(offsets,x): reference[i]+=2*v
                download(y,dy)
            actual=list(x if mode=='Gather' else y)
            assert actual==reference,(mode,offsets,actual,reference)
            sparse_results.setdefault(mode,[]).append(dict(indices=offsets,expected=reference,actual=actual))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
paths={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/' in line and '.so' in line}
prefixes=('libcudart.','libcuda.','libamdhip64.','libhsa-runtime64.','libhipfft.','librocfft.','libcufft.','libhipsparse.','librocsparse.','libcusparse.')
Path(destination).write_text(json.dumps(dict(side=side,pci=pci,rc=0,source_sha256=sha(__file__),sdk_sha256=sha(sdk),
    fft=fft_results,sparse=sparse_results,loaded_libraries={p:sha(p) for p in sorted(paths) if Path(p).name.startswith(prefixes)}),indent=2)+'\n')
print(side,'FFT',sum(map(len,fft_results.values())),'sparse',sum(map(len,sparse_results.values())))
