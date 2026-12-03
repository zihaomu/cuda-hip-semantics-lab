"""Collect direct two-sided behavioral evidence per official row. Use only comparable observations."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from decimal import Decimal,localcontext
import struct
from compare_math import load as math_dump
ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
def read(p):return json.loads(p.read_text())
def csvrows(p):return list(csv.DictReader(p.open()))
def evidence(rows):
    result=defaultdict(list)
    def add(row,level,summary,source):
        result[int(row)].append(dict(level=level,summary=summary,evidence=source))
    ids={(r['family'],r['cuda']):i for i,r in enumerate(rows,1)}
    cub={s:read(R/('cub-'+s)/'manifest.json') for s in ('cuda','hip')}
    arch='CUB_PTX_ARCH'
    vals=[cub[s]['results'][arch] for s in ('cuda','hip')]
    assert None not in vals
    add(ids['CUB API',arch],'device_property' if vals[0]!=vals[1] else 'tested_match',f'设备编译目标宏取值 CUDA / HIP = {vals[0]} / {vals[1]}。','results/cub-cuda/manifest.json;results/cub-hip/manifest.json')
    warp='CUB_PTX_WARP_THREADS'
    assert cub['hip']['replacements']=={warp:'warpSize'} and not cub['cuda']['replacements']
    add(ids['CUB API',warp],'compile_difference',f"HIP 宏展开引用当前 rocPRIM 未声明的 warp_size()；设备代码改用 warpSize 得到 {cub['hip']['results'][warp]}，本机 CUDA 原生宏为 {cub['cuda']['results'][warp]}。",
        'results/cub-hip/build.log;results/cub-cuda/manifest.json;results/cub-hip/manifest.json')
    tr={s:read(R/('transform-'+s+'.json')) for s in ('cuda','hip')}
    source='results/transform-cuda.json;results/transform-hip.json'
    for kind,first in tr['cuda']['fft'].items():
        other=tr['hip']['fft'][kind]
        assert first.keys()==other.keys()
        mismatch=sum(first[k]['output_hex']!=other[k]['output_hex'] for k in first)
        add(ids['CUFFT API','cufftExec'+kind],'fft_numeric' if mismatch else 'tested_match',
            f'{len(first)} 组 1D 变换，两端均通过独立 DFT 数值对照，{mismatch} 组输出缓冲区位型不同。',source)
    for n in ('cufftPlan1d','cufftDestroy'):
        add(ids['CUFFT API',n],'tested_match','长度 7、8、17，六种变换类型，两端完成计划创建、数值校验和销毁。',source)
    for n in ('Gather','Scatter','Axpby'):
        assert tr['cuda']['sparse'][n]==tr['hip']['sparse'][n]
        add(ids['CUSPARSE API','cusparse'+n],'tested_match','FP32 向量分别采用有序、无序且唯一的索引。两端结果逐元素等于独立参考。',source)
    for q in csvrows(ROOT/'complex_results.csv'):
        level='complex_numeric' if int(q['numeric']) else 'nan_encoding_only' if int(q['nan_encoding']) else 'tested_match'
        add(q['row'],level,f"复数 API，{q['points']} 组输入：完整位型相同 {q['same_bits']}，仅 NaN 编码不同 {q['nan_encoding']}，其余不同 {q['numeric']}。",
            'complex_results.csv')
    for q in csvrows(ROOT/'conversion_results.csv'):
        n=int(q['same_input'])
        diffs=int(q['different_output_on_same_input'])
        assert n==int(q['samples'])
        add(q['row'],'conversion_numeric' if diffs else 'tested_match',
            f'{n} 个相同编码的源操作数，其中 {diffs} 个转换结果不同。',
            'conversion_results.csv')
    rounding={side:read(R/('rounding-'+side)/'manifest.json')['results'] for side in ('cuda','hip')}
    for mode in ('rd','rn','ru','rz'):
        n='__half2int_'+mode
        a,b=rounding['cuda'][n],rounding['hip'][n]
        replacement=rounding['hip']['widen_'+mode]
        assert a['tested']==b['tested']==replacement['tested']==63488 and a['different']==0
        assert replacement['different']==0
        add(ids['CUDA Device API',n],'conversion_numeric' if b['different'] else 'tested_match',
            f"全部 63488 个有限 half 位型：对独立舍入参考，CUDA 偏差 0，HIP 原生偏差 {b['different']}，HIP 经精确扩展为 float 再按模式转换偏差 0。",
            'results/rounding-cuda/manifest.json;results/rounding-hip/manifest.json')
    for q in csvrows(ROOT/'math_results.csv')+csvrows(ROOT/'half_results.csv'):
        portable=q.get('hip_portable_replacement')=='True'
        if portable:
            add(q['row'],'compile_difference','CUDA 原生可编译；HIP 当前 half 头文件中原生调用编译失败。按 lane 改写并修正有符号零后另行对照。','results/half-hip-native-attempt/build.log;results/recipe-check.json')
            continue
        n=int(q['points']);same=int(q['same_bits']);nan=int(q['nan_encoding'])
        level='math_numeric' if n>same+nan else 'nan_encoding_only' if n>same else 'tested_match'
        summary=f'{n} 个输入，位型相同 {same}，仅 NaN 编码不同 {nan}，其余不同 {n-same-nan}。'
        add(q['row'],level,summary,'half_results.csv' if 'hip_portable_replacement' in q else 'math_results.csv')
    hip,cu=[read(R/('runtime-'+s+'.json')) for s in ('hip','cuda')]
    assert hip['source_sha256']==cu['source_sha256']
    for i in sorted(set(hip['queries'])|set(cu['queries']),key=int):
        values=[v['queries'].get(i) for v in (cu,hip)]
        if None in values:level='one_sided_query'
        elif (values[0][0]==0)!=(values[1][0]==0):level='query_acceptance'
        elif values[0]!=values[1]:level='device_property'
        else:level='tested_match'
        add(i,level,f'CUDA / HIP [返回码, 值] = {values[0]} / {values[1]}。','results/runtime-cuda.json;results/runtime-hip.json')
    for i,n in enumerate(('nvrtcGetPTX','nvrtcGetCUBIN')):
        a,b=cu['rtc'][i],hip['rtc'][i]
        assert (a['format'],b['format']) in [('PTX','ELF'),('ELF','LLVM-BC')]
        add(ids['CUDA RTC API',n],'runtime_format',f"同一 kernel 源码；CUDA {a['format']}，HIP {b['format']}。编译目标和选项见原始记录。",'results/runtime-cuda.json;results/runtime-hip.json')
    rng={}
    for k,x in cu['rng'].items():
        y=hip['rng'][k]
        assert x['repeat_equal'] and y['repeat_equal']
        aa=x['trials'][0]['words'];bb=y['trials'][0]['words']
        rng[k]=dict(samples=len(aa),different=sum(a!=b for a,b in zip(aa,bb)),first_mismatch=next((i for i,(a,b) in enumerate(zip(aa,bb)) if a!=b),None))
        assert len(aa)==len(bb)==1024
    add(ids['CURAND API','curandGenerate'],'rng_sequence','；'.join(f"{k}: {v['different']}/1024 不同" for k,v in rng.items()),'results/runtime-cuda.json;results/runtime-hip.json')
    assert hip['blas']==cu['blas']
    add(ids['CUBLAS API','cublasGetAtomicsMode'],'tested_match','新 handle 的默认值在两端均为 NOT_ALLOWED；显式设置两档后皆可读回。','results/runtime-cuda.json;results/runtime-hip.json')
    a,b=[read(R/('blas-'+s+'.json')) for s in ('cuda','hip')]
    for n,v in a['results'].items():
        idx=ids['CUBLAS API',n];peer=b['results'][rows[idx-1]['hip']]
        diffs=[];representation=[]
        for case in v:
            if v[case]==peer[case]:continue
            if isinstance(v[case],str):
                fmt='<f' if len(v[case])==8 else '<d'
                f,g=(struct.unpack(fmt,bytes.fromhex(x))[0] for x in (v[case],peer[case]))
                if f!=f and g!=g:representation.append(case);continue
            diffs.append(case)
        level='blas_behavior' if diffs else 'nan_encoding_only' if representation else 'tested_match'
        add(idx,level,f"6 组输入；数值/索引不同 {diffs}，仅 NaN 编码不同 {representation}。",'results/blas-cuda.json;results/blas-hip.json')
    cu,hip=[read(R/('library-'+s+'.json')) for s in ('cuda','hip')]
    assert cu['source_sha256']==hip['source_sha256']
    for key,first in cu['generators'].items():
        second=hip['generators'][key]
        assert first['repeat_equal'] and second['repeat_equal']
        a,b=[t['trials'][0]['words'] for t in (first,second)]
        assert len(a)==len(b)==1024
        different=sum(x!=y for x,y in zip(a,b))
        rng[key]=dict(samples=1024,different=different,first_mismatch=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None))
        add(ids['CURAND API','CURAND_RNG_'+key],'rng_sequence' if different else 'tested_match',
            f'生成器端到端：两端各自重复一致；1024 个原始字中 {different} 个不同。',
            'results/library-cuda.json;results/library-hip.json')
    for method in ('SetResetValuesFastMode','SetNumericProperties'):
        a,b=cu['solver'][method],hip['solver'][method]
        assert cu['solver']['create']==hip['solver']['create']==0 and a==0 and b==7
        add(ids['CUSOLVER API','cusolverRf'+method],'library_acceptance',
            '新建有效 Rf handle，CUDA 调用成功；rocSOLVER 后端返回 HIPSOLVER_STATUS_NOT_SUPPORTED (7)。',
            'results/library-cuda.json;results/library-hip.json')
    # The original raw reports identify the operation actually executed. Do not promote other aliases.
    original={
        'cuStreamWriteValue32':('historical_runtime','D01：kernel→默认 WRITE 的 1 MiB 预同步快照，HIP 300/300 旧，CUDA 0/300。'),
        'cuStreamWriteValue64':('historical_runtime','D01：kernel→默认 WRITE 的 1 MiB 预同步快照，HIP 300/300 旧，CUDA 0/300。'),
        'cuStreamWaitValue32':('historical_runtime','D02/D03：全位 GTE 的序号跨零比较不同，亦测了 EQ mask。'),
        'cuStreamWaitValue64':('historical_runtime','D02/D03：全位 GTE 的序号跨零比较不同，亦测了 EQ mask。'),
        'cudaStreamDestroy':('historical_runtime','D10：忙 stream 销毁时 HIP 等到完成，CUDA 在完成事件就绪前返回。'),
        'cudaMemset':('historical_runtime','D09：同一默认 stream 中，子指针偏移 1、16 时两端 host 返回状态不同。'),
        'cudaMemcpyAsync':('historical_runtime','D05：8 MiB pageable H2D 返回时 CUDA 尚未完成，HIP 已完成。'),
        'cudaDeviceSetCacheConfig':('historical_runtime','D08：设置偏好后两端 getter 不同。'),
        'cudaDeviceGetCacheConfig':('historical_runtime','D08：本机 HIP 始终报告 None，CUDA 反映设置的偏好。'),
        'cudaFuncSetAttribute':('historical_runtime','D14：设置动态共享内存上限 1024 后，请求 2048 的后续 launch 在两端接受状态不同。'),
        'cudaPointerGetAttributes':('historical_runtime','D13：普通 malloc 地址的 alias 字段有差异，未解引用。'),
        '__ballot_sync':('historical_runtime','D06：HIP 返回宽度 8 字节，CUDA 为 4 字节。'),
        '__activemask':('historical_runtime','D06：HIP 返回宽度 8 字节，CUDA 为 4 字节。'),
        'cudaFree':('tested_match','D11：在安全的普通/池来源、null 三种对照中，观测到的主要等待行为相同。'),
        'cudaMemsetAsync':('tested_match','D09：基址、偏移 1 与 16 提前返回且字节正确。'),
        '__shfl_sync':('tested_match','D06：wave32 实机的默认分组和显式 width=32 相同。')}
    for (family,n),i in ids.items():
        if n in original:
            level,summary=original[n];src='../lab/ADDITIONAL_RESULTS.md' if summary.startswith(('D09','D10','D11','D13','D14')) else '../lab/RESULTS.md'
            add(i,level,summary,src)
    return result,rng

def bessel_oracle():
    result=[]
    for side in ['hip','cuda']:
        m,data=math_dump(side)
        for i,op in enumerate(m['ops']):
            if not op['cuda'].startswith('cyl_bessel_'):continue
            order=int(op['cuda'].split('_i')[1][0]);bits=op['bits'];inputs=m['inputs'][str(bits)]
            fmt='<f' if bits==32 else '<d'
            def asfloat(b):return struct.unpack(fmt,b.to_bytes(bits//8,'little'))[0]
            for num in [-1.0,0.0,1.0,2.0]:
                j=next(j for j,x in enumerate(inputs) if asfloat(x)==num)
                observed=asfloat(data[i*len(inputs)**2+j*len(inputs)])
                with localcontext() as ctx:
                    ctx.prec=65;x=Decimal(num)/2;t=x if order else Decimal(1);v=t
                    for k in range(1,60):t=t*x*x/(k*(k+order));v+=t
                error=abs(observed-float(v))
                assert error< (0.000001 if bits==32 else 1.e-14)
                result.append(dict(side=side,symbol=op['cuda'],x=num,observed=observed,reference=str(v),abs_error=error))
    return result
