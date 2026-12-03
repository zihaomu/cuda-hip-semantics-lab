"""Generate and run matched, side-effect-free scalar device math probes (Linux)."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
side, pci, outarg=sys.argv[1:]
out=Path(outarg).resolve();out.mkdir(parents=True,exist_ok=True)
hip=side=='hip'
rows=list(csv.DictReader((ROOT/'official_rows.csv').open()))
unary=set('acos acosh asin asinh atan atanh cbrt ceil cos cosh cospi cyl_bessel_i0 cyl_bessel_i1 erf erfc erfcinv erfcx erfinv exp exp10 exp2 expm1 fabs floor j0 j1 lgamma log log10 log1p log2 logb nearbyint normcdf normcdfinv rcbrt rint round rsqrt sin sinh sinpi sqrt tan tanh tgamma trunc y0 y1'.split())
binary=set('atan2 copysign fdim fmax fmin fmod hypot nextafter pow remainder rhypot'.split())
ternary={'fma','norm3d','rnorm3d'}
intrinsic={'__cosf':1,'__sinf':1,'__expf':1,'__exp10f':1,'__logf':1,'__log10f':1,'__log2f':1,
           '__tanf':1,'__saturatef':1,'__fdividef':2,'fdividef':2,'__powf':2,'__fma_rn':3,'__fmaf_rn':3}
for letter in 'df':
    for op in ('add','sub','div','mul','sqrt','rcp','rsqrt'):
        intrinsic[f'__{letter}{op}_rn']=1 if op in ('sqrt','rcp','rsqrt') else 2
ops=[]
for idx,r in enumerate(rows,1):
    symbol=r['cuda']
    if r['family']!='CUDA Device API' or not r['hip']:continue
    base=symbol.removesuffix('f')
    if symbol in unary|binary|ternary:base=symbol
    if symbol in intrinsic:
        arity=intrinsic[symbol];bits=64 if symbol.startswith('__d') or symbol=='__fma_rn' else 32
    elif base in unary|binary|ternary:
        arity=1 if base in unary else 2 if base in binary else 3;bits=64 if base==symbol else 32
    else:continue
    ops.append(dict(row=idx,symbol=r[side],cuda=symbol,bits=bits,arity=arity))
# Positive and negative zero, min subnormal/normal, neighbors of one,
# finite extremes, infinities and quiet NaN. Each side receives identical bits.
positive=[0,1,0x00800000,0x33800000,0x3e800000,0x3f000000,0x3f7fffff,0x3f800000,
          0x3f800001,0x3fc00000,0x40000000,0x40400000,0x41200000,0x7e800000,0x7f000000,0x7f7fffff,0x7f800000,0x7fc00001]
doubles=[0,1,0x0010000000000000,0x3e70000000000000,0x3fd0000000000000,0x3fe0000000000000,0x3fefffffffffffff,0x3ff0000000000000,
         0x3ff0000000000001,0x3ff8000000000000,0x4000000000000000,0x4008000000000000,0x4024000000000000,0x7fd0000000000000,0x7fe0000000000000,0x7fefffffffffffff,0x7ff0000000000000,0x7ff8000000000001]
inputs={32:positive+[x|1<<31 for x in positive],64:doubles+[x|1<<63 for x in doubles]}
TEMPLATE=r'''
#ifdef AMD
#include <hip/hip_runtime.h>
#define API_(n) hip##n
#else
#include <cuda_runtime.h>
#define API_(n) cuda##n
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <strings.h>
#include <vector>
#define TRY(n,...) do{auto rc=API_(n)(__VA_ARGS__);if(int(rc)){std::fprintf(stderr,#n " rc=%d\n",int(rc));std::exit(2);}}while(0)
using U=unsigned long long;
__global__ void calculate(const U* in,unsigned n,U* out) {
    unsigned j=blockIdx.y*blockDim.x+threadIdx.x;
    if(j>=n*n)return;
    const unsigned a=j/n,b=j%n,c=(a+3*b+7)%n;
    const float xf=__uint_as_float(unsigned(in[a])),yf=__uint_as_float(unsigned(in[b])),zf=__uint_as_float(unsigned(in[c]));
    const double xd=__longlong_as_double(in[n+a]),yd=__longlong_as_double(in[n+b]),zd=__longlong_as_double(in[n+c]);
    U result=0;
    switch(blockIdx.x) {
    CASES
    }
    out[blockIdx.x*n*n+j]=result;
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    char pci[32]{};int count=0;TRY(GetDeviceCount,&count);TRY(DeviceGetPCIBusId,pci,sizeof(pci),0);
    if(count!=1||strcasecmp(pci,argv[1]))return 3;
    U host[]={INPUTS};const unsigned n=sizeof(host)/(2*sizeof(U));
    U *in,*out;std::vector<U> data(NUM_OPS*n*n);
    TRY(Malloc,&in,sizeof(host));TRY(Malloc,&out,data.size()*sizeof(U));
    TRY(Memcpy,in,host,sizeof(host),API_(MemcpyHostToDevice));
    calculate<<<dim3(NUM_OPS,(n*n+63)/64),64>>>(in,n,out);TRY(GetLastError);
    TRY(Memcpy,data.data(),out,data.size()*sizeof(U),API_(MemcpyDeviceToHost));
    TRY(Free,out);TRY(Free,in);
    std::ofstream f(argv[2],std::ios::binary); f.write(reinterpret_cast<char*>(data.data()),data.size()*sizeof(U));f.close();if(!f)return 4;
    std::ifstream maps("/proc/self/maps");std::set<std::string> libs;
    for(std::string line;std::getline(maps,line);){auto pos=line.find('/');if(pos!=line.npos &&
        (line.find("libamdhip64")!=line.npos||line.find("libhsa-runtime64")!=line.npos||line.find("libcuda")!=line.npos))libs.insert(line.substr(pos));}
    for(const auto& lib:libs) std::puts(lib.c_str());
}
'''
if hip:
    compiler='/opt/venv/bin/hipcc'
    sdk='/opt/rocm/core-10.1'
    flags=['-DAMD','-x','hip','--offload-arch=gfx1201','--rocm-path='+sdk,'--hip-path='+sdk,'--rocm-device-lib-path='+sdk+'/lib/llvm/amdgcn/bitcode']
else:compiler='/usr/local/cuda-13.4/bin/nvcc';flags=['-arch=sm_120','-cudart=shared']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
src=out/'math.cu';exe=out/'math.bin';raw=out/'words.bin'
cases=[]
for k,op in enumerate(ops):
    f=op['bits']==32
    arg=','.join(v+('f' if f else 'd') for v in 'xyz'[:op['arity']])
    cases.append(f"case {k}: result={'__float_as_uint' if f else '__double_as_longlong'}({op['symbol']}({arg}));break;")
src.write_text(TEMPLATE.replace('CASES','\n'.join(cases)).replace('NUM_OPS',str(len(ops))).replace('INPUTS',','.join(hex(i)+'ull' for a in inputs.values() for i in a)))
cmd=[compiler,'-std=c++17','-O2',*flags,str(src),'-o',str(exe)]
with (out/'build.log').open('w') as log:
    subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
proc=subprocess.run([exe,pci,raw],capture_output=True,text=True,check=True,timeout=40)
(out/'manifest.json').write_text(json.dumps(dict(side=side,pci=pci,ops=ops,inputs=inputs,command=cmd,run=[str(exe),pci,str(raw)],rc=proc.returncode,
    generator_sha256=sha(__file__),source_sha256=sha(src),binary_sha256=sha(exe),words_sha256=sha(raw),
    loaded_libraries={p:sha(p) for p in proc.stdout.splitlines() if p.startswith('/')}),indent=2)+'\n')
print(side,len(ops),'operations',raw.stat().st_size,'output bytes')
