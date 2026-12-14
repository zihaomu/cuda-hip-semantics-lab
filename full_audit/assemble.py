"""Join independent probes without treating an unchecked property as agreement."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from crosscheck import ROOT, R, bessel_oracle, csvrows, evidence, read
from findings_en import english_tables
from reviewed import CASES, SOURCE_OVERRIDES

def save(name,rows):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def chinese_evidence(rows):
    """Preserve raw paths and point readers to the matching lab reports."""
    for original in rows:
        row = original.copy()
        for key in ('evidence', 'experiment_evidence'):
            if key in row:
                row[key] = row[key].replace('RESULTS.md', 'RESULTS.zh-CN.md')
        yield row


def save_behavior_markdown(rows, summary, catalog, zh):
    def tr(chinese, english):
        return chinese if zh else english

    families = {
        'CUDA Runtime API': 'CUDA Runtime', 'CUDA Driver API': 'CUDA Driver',
        'CUComplex API': 'cuComplex', 'CUDA Device API': 'CUDA Device',
        'CUDA RTC API': tr('NVRTC 与 HIPRTC', 'NVRTC and HIPRTC'), 'CUFile API*': 'cuFile',
        'CUBLAS API': 'cuBLAS', 'CUSPARSE API': 'cuSPARSE', 'CUSOLVER API': 'cuSOLVER',
        'CURAND API': 'cuRAND', 'CUFFT API': 'cuFFT', 'CUTENSOR API': 'cuTENSOR', 'CUB API': 'CUB',
    }
    groups = defaultdict(list)
    for row in rows:
        groups[families[row['family']]].append(row)
    measured = sum(r['primary'] == 'execution_difference' for r in rows)
    reviewed = sum(bool(r['contract_finding']) for r in rows)
    type_entries = {r['row'] for r in catalog if 'type' in r['section'].lower()}
    enum_count = sum(r['row'] in type_entries for r in rows)
    compared = summary['mapped'] - summary['runtime_untested_mapped']
    amd = read(R/'foundation.json')
    gpu = amd['devices'][0]
    nvidia_env = (R/'nvidia-environment.txt').read_text().splitlines()
    nvidia = next(csv.DictReader(nvidia_env[:2], skipinitialspace=True))
    toolkit = next(line.split(', V')[1] for line in nvidia_env if line.startswith('Cuda compilation tools, release '))
    lines = [
        '# CUDA 与 HIP 逐条差异清单', '', '[English](behavior_and_contract.md) · **简体中文**', '',
        f"本次核对了 HIPIFY 10.1 官方目录的 **{summary['official_families']} 张表、{summary['total']:,} 条记录**，"
        f"其中 **{summary['mapped']:,} 条**列有 HIP 对应名称。清单收录了 **{len(rows)} 条**有实测差异或文档依据的记录，"
        f"涉及 **{len(rows) - enum_count} 个函数映射**和 **{enum_count} 个枚举取值**。"
        '[逐条原始目录](official_rows.csv)', '',
        '## 实测机器与软件版本', '',
        '| 平台 | 实测 GPU | GPU 驱动 | 运行库与工具链 |',
        '|---|---|---|---|',
        f"| AMD | {gpu['name']}（{gpu['architecture']}） | Linux `amdgpu` 内核模块 `{amd['driver_module']}` | "
        f"ROCm {amd['rocm_release']}，HIP {amd['hip_build']} |",
        f"| NVIDIA | {nvidia['name']}（计算能力 {nvidia['compute_cap']}） | NVIDIA 驱动 `{nvidia['driver_version']}` | "
        f"CUDA Toolkit {toolkit} |", '',
        f"全目录实验使用 PCI `{gpu['pci_bus_id']}` 的 R9700，早期 D01–D16 实验使用同型号的 `0000:e3:00.0`。"
        '文档结论主要依据 ROCm 10.1 的 HIP 手册和 CUDA 13.0 手册，表中版本用于复核运行结果。'
        '[AMD 环境记录](results/foundation.json) · [NVIDIA 环境记录](results/nvidia-environment.txt) · [早期实验环境](../lab/RESULTS.zh-CN.md)', '',
        '## 多少条出现差异', '',
        f'- **双端实测**覆盖 {compared} 条映射，其中 **{measured} 条**出现本清单统计的运行差异，包含容差内的数值差异。',
        f'- **文档与契约**发现涉及 **{reviewed} 条**，其中 **{measured + reviewed - len(rows)} 条**也有运行差异，两组去重后为 **{len(rows)} 条**。'
        '这些数字按映射条目计数，结论包括接口限制、允许的数值差异及需要调整移植代码的行为。',
        f"- **待核对**的映射有 {summary['mapped_without_direct_semantic_finding_or_bilateral_runtime']:,} 条，目前缺少双端运行或逐项契约结论。"
        '[待核对清单](pending_behavior.csv)', '',
        '目录计数包括函数、类型、枚举和宏。以下条目标题中的编号沿用官方表的全目录行号。'
        '[CSV 版](behavior_and_contract.zh-CN.csv) · [完整统计口径](README.zh-CN.md)', '',
        '## 分类导航', '', '| API 类别 | 条目数 |', '|---|---:|',
    ] if zh else [
        '# CUDA and HIP findings by API', '', '**English** · [简体中文](behavior_and_contract.zh-CN.md)', '',
        f"The HIPIFY 10.1 catalog covers **{summary['official_families']} tables and {summary['total']:,} entries**. "
        f"**{summary['mapped']:,} entries** name a HIP counterpart. The **{len(rows)} findings** below cover "
        f"**{len(rows) - enum_count} function mappings** and **{enum_count} enum values** with measured differences "
        "or documented evidence. [Original catalog](official_rows.csv)", '',
        '## Hardware and software', '',
        '| Platform | GPU | GPU driver | Runtime and toolchain |', '|---|---|---|---|',
        f"| AMD | {gpu['name']} ({gpu['architecture']}) | Linux `amdgpu` kernel module `{amd['driver_module']}` | "
        f"ROCm {amd['rocm_release']}, HIP {amd['hip_build']} |",
        f"| NVIDIA | {nvidia['name']} (compute capability {nvidia['compute_cap']}) | NVIDIA driver `{nvidia['driver_version']}` | "
        f"CUDA Toolkit {toolkit} |", '',
        f"The full audit used the R9700 at PCI `{gpu['pci_bus_id']}`. D01–D16 used the same model at `0000:e3:00.0`. "
        "Contract findings mainly use the ROCm 10.1 HIP manuals and CUDA 13.0 manuals. The versions above identify the runs. "
        "[AMD environment](results/foundation.json) · [NVIDIA environment](results/nvidia-environment.txt) · "
        "[Earlier tests](../lab/RESULTS.md)", '',
        '## Coverage', '',
        f"- **Paired tests** covered {compared} mappings. **{measured}** showed differences counted here, "
        "including numerical differences within tolerance.",
        f"- **Documentation and contracts** identified **{reviewed}** mappings. Of these, **{measured + reviewed - len(rows)}** "
        f"also differed in execution, giving **{len(rows)} distinct entries**. Findings include API restrictions, "
        "permitted numerical variation and behavior requiring porting changes.",
        f"- **Awaiting review** — {summary['mapped_without_direct_semantic_finding_or_bilateral_runtime']:,} mappings lack "
        "both paired runtime results and individual contract findings. [Open entries](pending_behavior.csv)", '',
        "Catalog counts include functions, types, enums and macros. Entry numbers refer to the original catalog rows. "
        "[CSV](behavior_and_contract.csv) · [Counting rules](README.md)", '',
        '## Browse by family', '', '| API family | Entries |', '|---|---:|',
    ]
    for family, entries in groups.items():
        anchor = family.lower().replace(' ', '-')
        lines.append(f'| [{family}](#{anchor}) | {len(entries)} |')
    for family, entries in groups.items():
        lines.extend(['', f'## {family}', ''])
        for r in entries:
            lines.extend([f"### {r['row']} · `{r['cuda']}` → `{r['hip']}`", ''])
            if r['observation']:
                label = tr('实测差异', 'Observed difference') if r['primary'] == 'execution_difference' else tr('实测对照', 'Control')
                lines.append(f"- **{label}** {r['observation']}")
            if r['contract_finding']:
                lines.append(f"- **{tr('文档与契约', 'Documentation and contract')}** {r['contract_finding']}")
            lines.append(f"- **{tr('移植建议', 'Porting advice')}** {r['porting']}")
            links = []
            for path in filter(None, r['evidence'].split(';')):
                label = path.removeprefix('results/').removeprefix('../lab/').removesuffix('/manifest.json')
                links.append(f'[{label}]({path})')
            for label, field in [(tr('CUDA 文档', 'CUDA documentation'), 'cuda_source'), (tr('HIP 文档', 'HIP documentation'), 'hip_source')]:
                if r[field] and r[field] != r['official_table']:
                    links.append(f'[{label}]({r[field]})')
            links.append(f"[{tr('HIPIFY 映射', 'HIPIFY mapping')}]({r['official_table']})")
            lines.extend([tr('- **证据与来源** ', '- **Evidence and sources** ') + ' · '.join(links), ''])
    (ROOT / tr('behavior_and_contract.zh-CN.md', 'behavior_and_contract.md')).write_text('\n'.join(lines), encoding='utf-8')

def main():
    official=csvrows(ROOT/'official_rows.csv')
    sources=read(ROOT/'catalog_sources.json')
    assert len({(r['family'],r['cuda']) for r in official})==len(official)==sum(x['rows'] for x in sources['pages'])
    assert len(sources['pages'])==13
    related={(r['cuda_api'],r['hip_api']):r['semantic_review'] for r in csvrows(ROOT.parent/'api_pairs.csv')}
    docs=read(ROOT/'contract_index.json')
    sdk={s:read(R/('sdk-'+s)/'sdk.json') for s in ('hip','cuda')}
    sig={s:read(R/('sdk-'+s)/'signatures.json')['rows'] for s in sdk}
    hdr={s:read(R/('headers-'+s+'.json'))['hits'] for s in sdk}
    header_docs={}
    cub={s:read(R/('cub-'+s)/'manifest.json')['results'] for s in sdk}
    for side in sdk:
        data=read(R/('header-docs-'+side+'.json'))
        assert data['headers_manifest_sha256']==digest(R/('headers-'+side+'.json'))
        assert data['script_sha256']==digest(ROOT/'header_docs.py')
        header_docs[side]=data['rows']
    for side in sdk:
        base=R/('sdk-'+side);report=sdk[side]
        assert report['catalog_sha256']==digest(ROOT/'official_rows.csv')
        assert report['program_sha256']==digest(ROOT/'sdk_probe.py')
        assert read(base/'signatures.json')['sdk_sha256']==digest(base/'sdk.json')
        assert all(digest(base/i['log'])==i['sha256'] for i in report['families'].values() if i['status']=='ok')
    ev,rng=evidence(official)
    original={(r['cuda'],r['hip']) for r in official}
    assert [k for k in related if k not in original]==[('__launch_bounds__','__launch_bounds__')]
    review={name:(kind,why,action) for names,kind,why,action in CASES for name in names.split()}
    assert set(review)<=set(r['cuda'] for r in official)
    rows=[];contract_rows=[];runtime_rows=[];candidates=[];summary={}
    observed={'runtime_format','rng_sequence','math_numeric','conversion_numeric','complex_numeric','fft_numeric','blas_behavior','library_acceptance','historical_runtime'}
    def link(side,name):
        return docs[side].get(name,{}).get('link','')
    for i,r in enumerate(official,1):
        c,h=r['cuda'],r['hip'];idx=str(i)
        old=related.get((c,h),'')
        tags=[];review_level,claim,advice=review.get(c,('','',''))
        macro=''
        if r['family']=='CUB API' and h:
            present=[cub[s][c] is not None for s in ('cuda','hip')]
            macro=' / '.join('defined' if v else 'undefined' for v in present)
            if present[0]!=present[1]:tags.append('macro_presence')
        category=[];details={}
        for key in ('function','type','value'):
            a,b=(sdk[s]['rows'].get(idx,{}).get(key) for s in ('cuda','hip'))
            if a is not None and b is not None:
                category.append(key)
                if key=='type' and (not a[0] or not b[0]):
                    if a!=b: tags.append('opaque_vs_complete')
                elif a!=b:tags.append({'function':'arity','type':'size_or_align','value':'constant_value'}[key])
                details[key]=[a[0] if key!='type' else a,b[0] if key!='type' else b]
        signature=''
        if idx in sig['cuda'] and idx in sig['hip']:
            a,b=[sig[s][idx][0] for s in ('cuda','hip')]
            if a!=b:tags.append('prototype_shape')
            signature=a+' / '+b
        ha,hb=[hdr[s].get(r[s]) for s in ('cuda','hip')]
        cu,hi=link('cuda',c),link('hip',h)
        t1=set(docs['cuda'].get(c,{}).get('topics',[]));t2=set(docs['hip'].get(h,{}).get('topics',[]))
        paired_docs=bool(cu and hi)
        manual_wording=''
        if paired_docs:
            manual_wording='same_after_name_normalization' if docs['cuda'][c]['normalized_sha256']==docs['hip'][h]['normalized_sha256'] else 'different_wording'
        ca,cb=(header_docs[s].get(r[s]) for s in ('cuda','hip'))
        if ca and cb:
            wording='same_after_name_normalization' if ca['normalized_sha256']==cb['normalized_sha256'] else 'different_wording'
        else:
            wording='cuda_only' if ca else 'hip_only' if cb else 'not_located'
        def comment_ref(comment):
            return f"{comment['file']}:{comment['line']}" if comment else ''
        other_release='docs-7.2.4/' in hi or '/cutensor/2.4.1/' in cu or '/gpudirect-storage/' in cu
        if paired_docs and (t1!=t2):
            candidates.append(dict(row=i,cuda=c,hip=h,cuda_only_topics='|'.join(sorted(t1-t2)),hip_only_topics='|'.join(sorted(t2-t1)),cuda_doc=cu,hip_doc=hi,coverage='supplemental_version' if other_release else 'main_docs'))
        events=ev.get(i,[]);levels={e['level'] for e in events}
        for e in events:runtime_rows.append(dict(row=i,family=r['family'],cuda=c,hip=h,**e))
        if review_level:
            hip_ref=hi or ('https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_rtc.html' if 'hiprtc' in h else r['source'])
            cu_ref=cu or ('https://docs.nvidia.com/cuda/archive/13.0.0/cufft/index.html' if c.startswith('CUFFT') else r['source'])
            if review_level=='guide_vs_execution':hip_ref='https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/reference/math_api.html#unsupported'
            cu_ref,hip_ref=SOURCE_OVERRIDES.get(c,(cu_ref,hip_ref))
            contract_rows.append(dict(row=i,family=r['family'],cuda=c,hip=h,kind=review_level,conclusion=claim,porting=advice,cuda_source=cu_ref,hip_source=hip_ref,experiment_evidence=';'.join(dict.fromkeys(e['evidence'] for e in events))))
        if not h: primary='no_mapping_name'
        elif levels & observed:primary='execution_difference'
        elif 'compile_difference' in levels:primary='compile_difference'
        elif 'query_acceptance' in levels:primary='query_acceptance'
        elif 'device_property' in levels:primary='device_property'
        elif review_level:primary='documented_finding'
        elif 'nan_encoding_only' in levels:primary='nan_encoding_only'
        elif 'tested_match' in levels:primary='match_in_test'
        elif tags:primary='declaration_difference'
        elif 'one_sided_query' in levels:primary='one_sided_query'
        elif category:primary='declarations_compared'
        elif paired_docs:primary='docs_located'
        elif ha and hb:primary='header_names_located'
        else:primary='mapping_or_one_sided_evidence'
        if not h:boundary='官方 HIP 名称栏为空；单独检查替代 API 和版本。'
        elif levels & observed:boundary='保留测试的设备、数据类型、内存或输入条件；运行差异需要按应用要求判断。'
        elif 'compile_difference' in levels:boundary='查看原生编译日志和经 CUDA oracle 验证的替代。'
        elif 'query_acceptance' in levels or 'device_property' in levels:boundary='查询当前设备并检查返回码；在可用条件下选用对应路径。'
        elif 'constant_value' in tags:boundary='按符号转换，持久化或跨 ABI 传输时定义自己的协议值。'
        elif 'size_or_align' in tags or 'opaque_vs_complete' in tags:boundary='用目标头文件构造对象，跨边界按字段转换，避免复制原始布局。'
        elif 'prototype_shape' in tags or 'arity' in tags:boundary='按两边声明实现类型安全的适配层，区分默认参数、句柄和参数语义。'
        elif 'nan_encoding_only' in levels:boundary='若只关心 NaN 分类，使用 isnan；持久化原始位型时显式规范化。'
        else:boundary='当前证据范围见 primary 和两侧来源；功能、调度、数值与错误路径仍按用例验证。'
        if c in ('__half2int_rd','__half2int_rn','__half2int_ru','__half2int_rz'):
            mode=c.rsplit('_',1)[1]
            boundary=f'有限 half 转 32 位 int：用 __float2int_{mode}(__half2float(h))。全部 63488 个有限位型已对照 CUDA 与独立舍入参考。'
        if c=='CUB_PTX_WARP_THREADS':boundary='在 HIP 设备代码读取 warpSize；本次 gfx1201 的值为 32。需要编译期常量的模板须按目标单独实例化。'
        def loc(h):return f'{h[0]}:{h[1]} ({h[2]})' if h else ''
        rows.append(dict(row=i,**r,primary=primary,actual_levels='|'.join(sorted(levels)),observation=' '.join(e['summary'] for e in events),
              reviewed_contract=review_level,contract_finding=claim,porting=advice or boundary,header_dimensions='|'.join(category),
              header_differences='|'.join(tags),cuda_then_hip_values=json.dumps(details,separators=(',',':')) if details else '',signature_cuda_then_hip=signature,
              cuda_doc=cu,hip_doc=hi,docs_supplemental_version=other_release,manual_wording=manual_wording,doc_topic_comparison=('different_topics' if t1!=t2 else 'same_topics') if paired_docs else '',
              cuda_sdk_location=loc(ha),hip_sdk_location=loc(hb),sdk_comment_comparison=wording,cub_device_macro_cuda_then_hip=macro,
              cuda_comment_location=comment_ref(ca),hip_comment_location=comment_ref(cb),legacy_sample=(c,h) in related,legacy_topic=old))
    save('doc_review_queue.csv',candidates)
    contracts_by_row={r['row']: r for r in contract_rows}
    focused=[]
    for r in rows:
        if r['primary']!='execution_difference' and not r['reviewed_contract']:
            continue
        d=contracts_by_row.get(r['row'],{})
        paths=list(dict.fromkeys(p for e in ev.get(r['row'],[]) for p in e['evidence'].split(';')))
        focused.append(dict(row=r['row'],family=r['family'],cuda=r['cuda'],hip=r['hip'],primary=r['primary'],
            observation=r['observation'],contract_finding=r['contract_finding'],porting=r['porting'],
            evidence=';'.join(paths),cuda_source=d.get('cuda_source') or r['cuda_doc'],hip_source=d.get('hip_source') or r['hip_doc'],official_table=r['source']))
    differences=[r for r in rows if r['header_differences'] or r['reviewed_contract'] or
                 set(r['actual_levels'].split('|')) & (observed|{'device_property','query_acceptance','compile_difference','nan_encoding_only'})]
    difference_index = [{k:r[k] for k in ['row','family','cuda','hip','primary','actual_levels','observation','reviewed_contract','contract_finding','header_differences','porting']} for r in differences]
    def counts(data,key):return dict(Counter(r[key] for r in data))
    families=[]
    for p in sources['pages']:
        a=[r for r in rows if r['family']==p['family']]
        families.append(dict(family=p['family'],rows=len(a),mapped=sum(bool(x['hip']) for x in a),
              paired_declarations=sum(bool(x['header_dimensions']) for x in a),paired_doc_links=sum(bool(x['hip_doc'] and x['cuda_doc']) for x in a),
              runtime_difference=sum(x['primary']=='execution_difference' for x in a),url=p['url']))
    summary=dict(total=len(rows),mapped=sum(bool(x['hip']) for x in rows),legacy_rows_joined=sum(x['legacy_sample'] for x in rows),
       official_families=len(families),families=families,primary_counts=counts(rows,'primary'),evidence_levels=counts(runtime_rows,'level'),
       header_differences=dict(Counter(t for r in rows for t in r['header_differences'].split('|') if t)),runtime_evidence_rows=len(ev),
       official_rows_with_paired_declarations=sum(bool(r['header_dimensions']) for r in rows),reviewed_contract_rows=len(contract_rows),
       paired_doc_links=sum(f['paired_doc_links'] for f in families),doc_topic_review_queue=len(candidates),rng=rng,
       difference_index_rows=len(differences),number_sources=len(read(ROOT/'contract_pages.json')['sha256']),
       runtime_untested_mapped=sum(bool(r['hip']) and not any(e['level'] not in ('compile_difference','one_sided_query') for e in ev.get(r['row'],[])) for r in rows),
       mapped_without_direct_semantic_finding_or_bilateral_runtime=sum(bool(r['hip']) and not r['reviewed_contract'] and not any(e['level'] not in ('compile_difference','one_sided_query') for e in ev.get(r['row'],[])) for r in rows))
    summary['paired_function_declarations']=sum('function' in r['header_dimensions'].split('|') for r in rows)
    summary['behavior_and_contract_rows']=len(focused)
    summary['paired_function_without_direct_bilateral_runtime_or_reviewed_contract']=sum('function' in r['header_dimensions'].split('|') and not r['reviewed_contract'] and not any(e['level'] not in ('compile_difference','one_sided_query') for e in ev.get(r['row'],[])) for r in rows)
    summary['runtime_docs_union']=sum(bool(r['reviewed_contract']) or r['primary'] in ('execution_difference','compile_difference','query_acceptance','nan_encoding_only','device_property') for r in rows)
    summary['mapped_header_comments']=counts([r for r in rows if r['hip']],'sdk_comment_comparison')
    summary['paired_manual_wording']=counts([r for r in rows if r['manual_wording']],'manual_wording')
    summary['mapped_with_paired_comparable_descriptions']=sum(bool(r['hip']) and (bool(r['manual_wording']) or r['sdk_comment_comparison'] in ('different_wording','same_after_name_normalization')) for r in rows)
    pending=[r for r in rows if r['hip'] and not r['reviewed_contract'] and not any(e['level'] not in ('compile_difference','one_sided_query') for e in ev.get(r['row'],[]))]
    assert len(pending)==summary['mapped_without_direct_semantic_finding_or_bilateral_runtime']
    save('pending_behavior.csv',[{k:r[k] for k in ('row','family','section','cuda','hip','primary','header_dimensions','header_differences','sdk_comment_comparison','cuda_doc','hip_doc','cuda_comment_location','hip_comment_location')} for r in pending])
    assert sum(summary['primary_counts'].values())==len(rows)
    tables = dict(all_entries=rows, runtime_evidence=runtime_rows, reviewed_contracts=contract_rows,
                  behavior_and_contract=focused, difference_index=difference_index)
    english = english_tables(tables)
    for name, entries in tables.items():
        save(name + '.zh-CN.csv', list(chinese_evidence(entries)))
        save(name + '.csv', english[name])
    save_behavior_markdown(list(chinese_evidence(focused)), summary, rows, zh=True)
    save_behavior_markdown(english['behavior_and_contract'], summary, rows, zh=False)
    (R/'bessel-oracle.json').write_text(json.dumps(bessel_oracle(),indent=2)+'\n')
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print({k:v for k,v in summary.items() if k not in ('families','rng')})
if __name__=='__main__':main()
