"""Inspect installed Linux host SDK declarations, without calling catalogue functions."""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HEADERS = {
 'CUDA Runtime API':('cuda_runtime_api.h','hip/hip_runtime_api.h'),
 'CUDA Driver API':('cuda.h','hip/hip_runtime_api.h'),
 'CUDA RTC API':('nvrtc.h','hip/hiprtc.h'),
 'CUComplex API':('cuComplex.h','hip/hip_complex.h'),
 'CUDA Device API':('cuda_fp16.h cuda_bf16.h vector_types.h','hip/hip_fp16.h hip/hip_bfloat16.h hip/hip_vector_types.h'),
 'CUFile API*':('cufile.h','hipfile.h'),
 'CUBLAS API':('cublas_v2.h cublasLt.h cublasXt.h','hipblas/hipblas.h hipblaslt/hipblaslt.h'),
 'CUSPARSE API':('cusparse.h','hipsparse/hipsparse.h'),
 'CUSOLVER API':('cusolverDn.h cusolverSp.h cusolverRf.h cusolverMg.h','hipsolver/hipsolver.h'),
 'CURAND API':('curand.h','hiprand/hiprand.h'),
 'CUFFT API':('cufft.h cufftXt.h cufftw.h','hipfft/hipfft.h hipfft/hipfftXt.h hipfft/hipfftw.h'),
 'CUTENSOR API':('cutensor.h','hiptensor/hiptensor.h'),
 'CUB API':('cccl/cub/cub.cuh','hipcub/hipcub.hpp')}
PRELUDE = r"""
#include <cstdio>
#include <type_traits>
#include <cstddef>
template<class T,class=void> struct Size { static constexpr size_t bytes=0, alignment=0; };
template<class T> struct Size<T,std::void_t<decltype(sizeof(T))>> {
    static constexpr size_t bytes=sizeof(T), alignment=alignof(T);
};
template<class T> struct Fn { static void emit(int) {} };
template<class R,class... A> struct Fn<R(A...)> {
    static void emit(int id) { std::printf("%d function %zu 0\n",id,sizeof...(A)); }
};
template<class R,class... A> struct Fn<R(A...) noexcept> : Fn<R(A...)> {};
template<class T> void layout(int id) {
    std::printf("%d type %zu %zu\n",id,Size<T>::bytes,Size<T>::alignment);
}
template<auto V> void value(int id) {
    if constexpr(std::is_integral_v<decltype(V)> || std::is_enum_v<decltype(V)>)
        std::printf("%d value %lld 0\n",id,static_cast<long long>(V));
}
"""
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('side',choices=['hip','cuda']);ap.add_argument('out',type=Path)
    ap.add_argument('--include',type=Path,required=True)
    args=ap.parse_args()
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader((ROOT/'official_rows.csv').open()))
    inc=args.include
    flags=['g++','-std=c++17','-O0','-w','-fmax-errors=0','-fno-diagnostics-show-caret','-fno-diagnostics-color','-I'+str(inc)]
    if args.side=='hip':flags+=['-D__HIP_PLATFORM_AMD__=1']
    else:flags+=['-I'+str(inc/'cccl')]
    report={'side':args.side,'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
            'flags':flags,'program_sha256':sha(Path(__file__)),'catalog_sha256':sha(ROOT/'official_rows.csv'),
            'families':{},'rows':{}}
    for family,(ch,hh) in HEADERS.items():
        family_key=family.split()[0].lower()+('-'+family.split()[1].lower() if family.startswith('CUDA ') else '')
        heads=(ch if args.side=='cuda' else hh).split()
        info={'headers':{},'missing_headers':[],'status':'pending','attempts':[]}
        report['families'][family]=info
        pre=PRELUDE
        with tempfile.TemporaryDirectory() as name:
            tmp=Path(name);src=tmp/'main.cpp';exe=tmp/'probe'
            # Compile headers individually, permitting a partial SDK installation.
            for h in heads:
                p=inc/h
                if not p.is_file():
                    info['missing_headers'].append(h);continue
                src.write_text(pre+'\n#include <'+h+'>\n')
                test=subprocess.run([*flags,'-fsyntax-only',src],capture_output=True,text=True,timeout=90)
                if test.returncode:
                    info.setdefault('header_errors',{})[h]=test.stderr.splitlines()[:6];continue
                pre+='\n#include <'+h+'>\n';info['headers'][str(p)]=sha(p)
            if not info['headers']:
                info['status']='no_host_compilable_header'
            else:
                expressions={}
                for i,r in enumerate(rows,1):
                    symbol=r[args.side]
                    if r['family']!=family or not re.fullmatch(r'[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*',symbol):continue
                    # Syntax-fragment macros cannot be substituted as C++ expressions.
                    if 'NAMESPACE' in symbol or symbol.startswith('__attribute'): continue
                    for k,expr in enumerate([f'Fn<decltype({symbol})>::emit({i})',f'layout<{symbol}>({i})',f'value<{symbol}>({i})']):
                        expressions[3*i+k]=expr
                for attempt in range(5):
                    src.write_text(pre+'\nint main(){\n'+''.join(f'#line {j} "probe_row"\n{expr};\n' for j,expr in expressions.items())+'}\n')
                    proc=subprocess.run([*flags,src,'-o',exe],capture_output=True,text=True,timeout=180,
                                        env={**os.environ,'LC_ALL':'C'})
                    bad={int(x) for x in re.findall(r'probe_row:(\d+):\d+: (?:fatal )?error:',proc.stderr)}
                    info['attempts'].append({'returncode':proc.returncode,'invalid_forms':len(bad),'source_sha256':sha(src)})
                    if not proc.returncode:
                        run=subprocess.run([exe],check=True,capture_output=True,text=True,timeout=30)
                        raw=out/(family_key+'.tsv')
                        raw.write_text(run.stdout);info.update(status='ok',log=raw.name,sha256=sha(raw))
                        for line in run.stdout.splitlines():
                            idx,kind,a,b=line.split()
                            report['rows'].setdefault(idx,{})[kind]=[int(a),int(b)]
                        break
                    before=len(expressions)
                    expressions={j:expr for j,expr in expressions.items() if j not in bad}
                    if len(expressions)==before:
                        info.update(status='compile_error',detail=proc.stderr.splitlines()[:12]);break
                if info['status']=='pending': info['status']='compile_error'
        print(args.side,family,info['status'],len(report['rows']),flush=True)
        (out/'sdk.json').write_text(json.dumps(report,separators=(',',':'))+'\n')
if __name__=='__main__':main()
