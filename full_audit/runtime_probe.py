"""Read-only capabilities plus bounded RTC, BLAS and RNG tests on one isolated device."""
import argparse
import csv
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('side',choices=['hip','cuda']);p.add_argument('pci');p.add_argument('sdk',type=Path);p.add_argument('out',type=Path)
a=p.parse_args()
hip=a.side=='hip'
ptr=c.c_void_p; integer=c.c_int; ref=c.byref; size=c.c_size_t; string=c.c_char_p
rows=list(csv.DictReader((ROOT/'official_rows.csv').open()))
sdk=json.loads(a.sdk.read_text())
nums={row[a.side]:v['value'][0] for i,row in enumerate(rows,1)
      if (v:=sdk['rows'].get(str(i))) and 'value' in v}
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
libs={}
def library(prefix):
    if hip:
        paths=sorted(Path('/opt/venv/lib').glob('python*/site-packages/_rocm_sdk_*/lib/lib'+prefix+'.so.*'))
    else:
        paths=[Path('/usr/local/cuda-13.4/lib64/lib'+prefix+'.so')]
    lib=c.CDLL(str(paths[0]))
    libs[prefix]=lib
    return lib
rt=library('amdhip64' if hip else 'cudart'); rtc=library('hiprtc' if hip else 'nvrtc')
blas=library('hipblas' if hip else 'cublas'); rng=library('hiprand' if hip else 'curand')
def fn(lib,nv,amd,*types):
    f=getattr(lib,amd if hip else nv);f.argtypes=list(types);f.restype=integer;return f
def expect(rc,where):
    if rc:raise RuntimeError((where,rc))
def call(lib,suffix,args,types,prefixes=('cuda','hip')):
    return fn(lib,prefixes[0]+suffix,prefixes[1]+suffix,*types)(*args)
def rtcall(suffix,args,types):
    expect(call(rt,suffix,args,types),suffix)
def inspect_device():
    count=integer();rtcall('GetDeviceCount',[ref(count)],[c.POINTER(integer)])
    buf=c.create_string_buffer(32);rtcall('DeviceGetPCIBusId',[buf,len(buf),0],[ptr,integer,integer])
    if count.value!=1 or buf.value.decode().lower()!=a.pci.lower():raise ValueError('unexpected GPU')
    version=integer();rtcall('RuntimeGetVersion',[ref(version)],[ptr])
    return {'pci':buf.value.decode(),'runtime_api':version.value,'image':os.environ.get('DEEPINFER_IMAGE_ID')}
def queries():
    output={}
    for i,r in enumerate(rows,1):
        if r['family']!='CUDA Runtime API' or not r['hip']:continue
        n=r[a.side]
        if n not in nums:continue
        if r['cuda'].startswith('cudaDevAttr') and r['hip'].startswith('hipDeviceAttribute'):
            dest=integer();rc=call(rt,'DeviceGetAttribute',[ref(dest),nums[n],0],[ptr,integer,integer])
        elif r['cuda'].startswith('cudaLimit') and r['hip'].startswith('hipLimit'):
            dest=size();rc=call(rt,'DeviceGetLimit',[ref(dest),nums[n]],[ptr,integer])
        else:continue
        output[i]=[rc,dest.value if not rc else None]
        if rc:
            # Capability failures are expected. Consume their per-thread status before independent library tests.
            call(rt,'GetLastError',[],[])
    return output
def rtc_result(bitcode):
    h=ptr();source=b'extern "C" __global__ void audit_write(int *p) { *p = 73; }'
    def go(s,args,types):
        expect(call(rtc,s,args,types,('nvrtc','hiprtc')),s)
    go('CreateProgram',[ref(h),source,b'audit.cu',0,None,None],[ptr,string,string,integer,ptr,ptr])
    try:
        opts=([b'--offload-arch=gfx1201',b'-fgpu-rdc'] if bitcode else [b'--offload-arch=gfx1201']) if hip else [
            b'--gpu-architecture=sm_120' if bitcode else b'--gpu-architecture=compute_120']
        args=(string*len(opts))(*opts)
        go('CompileProgram',[h,len(args),args],[ptr,integer,c.POINTER(string)])
        kind=('Bitcode' if bitcode else 'Code') if hip else ('CUBIN' if bitcode else 'PTX')
        length=size();go('Get'+kind+'Size',[h,ref(length)],[ptr,ptr])
        blob=c.create_string_buffer(length.value);go('Get'+kind,[h,blob],[ptr,ptr])
        data=blob.raw
        fmt='ELF' if data.startswith(b'\x7fELF') else 'LLVM-BC' if data[:4]==b'BC\xc0\xde' else 'PTX' if b'.version' in data and b'.target' in data else 'unclassified'
        if fmt=='unclassified':raise ValueError((kind,data[:16]))
        return {'getter':'Get'+kind,'options':[o.decode() for o in opts],'bytes':len(data),'format':fmt,'first16':data[:16].hex(),'sha256':hashlib.sha256(data).hexdigest()}
    finally:go('DestroyProgram',[ref(h)],[ptr])
def atomics():
    h=ptr();expect(fn(blas,'cublasCreate_v2','hipblasCreate',ptr)(ref(h)),'blas create')
    get=fn(blas,'cublasGetAtomicsMode','hipblasGetAtomicsMode',ptr,ptr)
    setmode=fn(blas,'cublasSetAtomicsMode','hipblasSetAtomicsMode',ptr,integer)
    try:
        mode=integer(-1);expect(get(h,ref(mode)),'get')
        result={'fresh':mode.value,'explicit':{}}
        for text in ['NOT_ALLOWED','ALLOWED']:
            val=nums[('HIPBLAS' if hip else 'CUBLAS')+'_ATOMICS_'+text]
            expect(setmode(h,val),'set');expect(get(h,ref(mode)),'get')
            if mode.value!=val:raise ValueError('set/get mismatch')
            result['explicit'][text]=val
        return result
    finally:expect(fn(blas,'cublasDestroy_v2','hipblasDestroy',ptr)(h),'blas destroy')
def random_words(gen,order):
    prefix='HIPRAND_' if hip else 'CURAND_'
    handle=ptr();device=ptr();n=1024
    def go(s,args,types):expect(call(rng,s,args,types,('curand','hiprand')),s)
    go('CreateGenerator',[ref(handle),nums[prefix+'RNG_PSEUDO_'+gen]],[ptr,integer])
    try:
        go('SetPseudoRandomGeneratorSeed',[handle,0x31415926],[ptr,c.c_ulonglong])
        if order!='IMPLICIT':go('SetGeneratorOrdering',[handle,nums[prefix+'ORDERING_PSEUDO_'+order]],[ptr,integer])
        rtcall('Malloc',[ref(device),n*4],[ptr,size])
        try:
            go('Generate',[handle,device,n],[ptr,ptr,size])
            rtcall('DeviceSynchronize',[],[])
            host=(c.c_uint32*n)()
            key='hipMemcpyDeviceToHost' if hip else 'cudaMemcpyDeviceToHost'
            rtcall('Memcpy',[host,device,n*4,nums[key]],[ptr,ptr,size,integer])
            return list(host)
        finally:rtcall('Free',[device],[ptr])
    finally:go('DestroyGenerator',[handle],[ptr])
report={'argv':sys.argv,'utc':datetime.now(timezone.utc).isoformat(),'source_sha256':sha(__file__),'catalog_sha256':sha(ROOT/'official_rows.csv'),'sdk_sha256':sha(a.sdk),'device':inspect_device(),
        'queries':queries(),'rtc':[rtc_result(False),rtc_result(True)],'blas':atomics(),'rng':{}}
for g in ('XORWOW','PHILOX4_32_10'):
    for ordering in ('IMPLICIT','LEGACY'):
        trials=[]
        for repeat in range(2):
            try: trials.append({'words':random_words(g,ordering)})
            except RuntimeError as exc:
                stage,rc=exc.args[0]
                trials.append({'failed_call':stage,'rc':rc})
        report['rng'][g+'/'+ordering]={'trials':trials,'repeat_equal':trials[0]==trials[1]}
        print(g,ordering,list(trials[0]) if 'words' in trials[0] else trials[0],flush=True)
records={line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/' in line and '.so' in line}
report['loaded_libraries']={p:sha(p) for p in sorted(records) if Path(p).is_file() and
    any(Path(p).name.startswith('lib'+s+'.so') for s in [*libs,'cuda','rocrand','rocblas','hsa-runtime64'])}
report['exit_code']=0
a.out.write_text(json.dumps(report,separators=(',',':'))+'\n')
print(report['device'],len(report['queries']),report['rtc'],report['blas'],list(report['rng']),flush=True)
