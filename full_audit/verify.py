"""Check row identity, evidence files, probe manifests and the frozen audit snapshot."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text())
def csvrows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true',help='write the verified snapshot manifest')
    parser.add_argument('--source-cache',type=Path,help='also verify source-page identities and table contents')
    args = parser.parse_args()
    official = csvrows('official_rows.csv')
    rows = csvrows('all_entries.csv')
    summary = read(ROOT/'summary.json')
    assert len(rows)==len(official)==summary['total']
    assert list(range(1,len(rows)+1))==[int(r['row']) for r in rows]
    assert len({(r['family'],r['cuda']) for r in rows})==len(rows)
    assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(official,rows))
    reports = {}
    for filename in ('difference_index.csv','behavior_and_contract.csv','reviewed_contracts.csv','doc_review_queue.csv','pending_behavior.csv','runtime_evidence.csv','math_results.csv','complex_results.csv','half_results.csv','conversion_results.csv'):
        entries=csvrows(filename)
        for r in entries:
            base=rows[int(r['row'])-1]
            assert (r['cuda'],r['hip'])==(base['cuda'],base['hip'])
            for field in ('evidence','experiment_evidence'):
                for path in r.get(field,'').split(';'):
                    if path:
                        assert (ROOT/path).is_file(),path
        reports[filename]=len(entries)
    assert reports['pending_behavior.csv']==summary['mapped_without_direct_semantic_finding_or_bilateral_runtime']
    assert reports['difference_index.csv']==summary['difference_index_rows']
    markdown=ROOT/'behavior_and_contract.md'
    headings=re.findall(r'^### (\d+) · `([^`]+)` → `([^`]+)`$',markdown.read_text(),re.M)
    assert headings==[(r['row'],r['cuda'],r['hip']) for r in csvrows('behavior_and_contract.csv')]
    assert collections.Counter(r['primary'] for r in rows)==summary['primary_counts']
    table_rows=[line.split('|')[1:-1] for line in (ROOT/'README.md').read_text().splitlines()
                if re.match(r'^\| (?:Runtime|Driver|Device|RTC|CUB|cu\w+) \|',line)]
    assert len(table_rows)==len(summary['families'])==13
    for line,family in zip(table_rows,summary['families']):
        items=[r for r in rows if r['family']==family['family']]
        checked=sum(bool(set(r['actual_levels'].split('|'))-{'','compile_difference','one_sided_query'}) for r in items)
        counts=[len(items),sum(bool(r['hip']) for r in items),checked,sum(r['primary']=='execution_difference' for r in items),sum(bool(r['reviewed_contract']) for r in items)]
        assert [int(v.strip().replace(',','')) for v in line[1:]]==counts,(line[0],counts)
    legacy=csvrows('../api_pairs.csv')
    assert {r['cuda_api'] for r in legacy}-{r['cuda'] for r in rows if r['legacy_sample']=='True'}=={'__launch_bounds__'}
    for side,pci in [('hip','0000:43:00.0'),('cuda','0000:81:00.0')]:
        for name in ('math','half','conversion','rounding','complex','cub'):
            loc=ROOT/'results'/(name+'-'+side)
            m=read(loc/'manifest.json')
            assert m['rc']==0 and m['pci'].lower()==pci and m['loaded_libraries']
            assert m['generator_sha256']==sha(ROOT/(name+'_probe.py'))
            assert m['source_sha256']==sha(loc/(name+'.cu')) and m['binary_sha256']==sha(loc/(name+'.bin'))
            if 'template_sha256' in m:
                assert m['template_sha256']==sha(ROOT/(('half' if name in ('rounding','cub') else name)+'_kernel.in'))
            for field,file in [('words_sha256','words.bin'),('pairs_sha256','pairs.bin'),('raw_compressed_sha256','words.bin.gz')]:
                if field in m: assert m[field]==sha(loc/file)
        for name in ('runtime','blas','library','transform'):
            m=read(ROOT/'results'/(name+'-'+side+'.json'))
            actual=m['device']['pci'] if name=='runtime' else m['pci']
            assert actual.lower()==pci and m.get('rc',m.get('exit_code'))==0 and m['loaded_libraries']
            assert m['source_sha256']==sha(ROOT/(name+'_probe.py'))
    recipes=read(ROOT/'results/recipe-check.json')
    assert recipes['header_sha256']==sha(ROOT/'portable_semantics.hpp')
    assert all(v['different_bits']==0 for v in recipes['cases'].values())
    for p in (markdown,ROOT/'README.md',ROOT/'REPRODUCE.md',ROOT.parent/'README.md',ROOT.parent/'blog.zh-CN.md'):
        for link in re.findall(r'\]\(([^)\n]+)\)',p.read_text()):
            u=urlsplit(link)
            if not (u.scheme or u.netloc or not u.path):
                target=(p.parent/unquote(u.path)).resolve()
                assert target.exists() or (args.record and target==ROOT/'verification.json'),(p,link)
    sources=read(ROOT/'catalog_sources.json')
    pages=read(ROOT/'contract_pages.json')['sha256']
    if args.source_cache:
        from lxml import html
        def cache(url,checksum):
            p=args.source_cache/hashlib.sha256(url.encode()).hexdigest()
            assert sha(p)==checksum
            return p
        cache(sources['index'],sources['index_sha256'])
        for page in sources['pages']:
            dom=html.fromstring(cache(page['url'],page['html_sha256']).read_bytes())
            names=[tuple(' '.join(cell.text_content().split()) for cell in td) for td in
                   (tr.xpath('td') for tr in dom.xpath('//article//table[thead]/tbody/tr'))]
            source_columns=('cuda','cuda_added','cuda_deprecated','cuda_changed','cuda_removed','hip','hip_added','hip_deprecated','hip_changed','hip_removed','unsupported_cuda_versions','experimental')
            assert names==[tuple(r[k] for k in source_columns) for r in official if r['family']==page['family']]
        for url,h in pages.items(): cache(url,h)
    files={str(p.relative_to(ROOT)):sha(p) for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='verification.json'}
    snapshot=dict(official_rows=len(rows),official_tables=len(sources['pages']),source_pages_with_hash=len(pages),reports=reports,
            files_sha256=files,navigation_sha256={str(p.relative_to(ROOT.parent)):sha(p) for p in
                              [ROOT.parent/'README.md',ROOT.parent/'blog.zh-CN.md']})
    record=ROOT/'verification.json'
    if args.record:
        record.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    else:
        assert read(record)==snapshot,'Snapshot or artifact changed since recording'
    print(f"Verified {len(rows)} rows, {len(files)} audit files, {len(pages)} vendor page identities. Source cache checked: {bool(args.source_cache)}")
if __name__=='__main__':
    main()
