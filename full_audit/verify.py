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

BILINGUAL = ('all_entries', 'behavior_and_contract', 'difference_index',
             'runtime_evidence', 'reviewed_contracts')


def check_translations(name, english):
    """Explanatory fields vary by language. All other data is shared."""
    zh = csvrows(name + '.zh-CN.csv')
    assert len(zh) == len(english), name
    for left, right in zip(english, zh):
        assert list(left) == list(right), name
        for field, value in left.items():
            translated = right[field]
            if field in ('observation', 'porting', 'summary', 'conclusion', 'contract_finding'):
                assert bool(value) == bool(translated), (name, left['row'], field)
                assert not re.search(r'[\u4e00-\u9fff]', value), (name, left['row'], field)
                if value:
                    assert re.search(r'[\u4e00-\u9fff]', translated), (name, left['row'], field)
                continue
            if field in ('evidence', 'experiment_evidence'):
                for path in translated.split(';'):
                    if path:
                        assert (ROOT / path).is_file(), path
                value = value.replace('RESULTS.md', 'RESULTS.zh-CN.md')
            assert value == translated, (name, left['row'], field)


def check_documents(record):
    """Check sibling editions, local links and stable anchors in the reader guides."""
    base = ROOT.parent
    documents = {p: p.read_text(encoding='utf-8') for p in base.rglob('*.md')
                 if not any(part.startswith('.') for part in p.relative_to(base).parts)}
    for path, text in documents.items():
        zh = path.name.endswith('.zh-CN.md')
        other = path.with_name(path.name.removesuffix('.zh-CN.md') + '.md') if zh else path.with_suffix('.zh-CN.md')
        assert other in documents and f']({other.name})' in text.splitlines()[2], path
        assert re.findall(r'^(#+) ', text, re.M) == re.findall(r'^(#+) ', documents[other], re.M), path
        if not zh:
            assert not re.search(r'[\u4e00-\u9fff]', text.replace('简体中文', '').replace('中文版', '')), path
        links = re.findall(r'\]\(([^)\n]+)\)', text) + re.findall(r'^\[[^\]]+\]:\s+(\S+)', text, re.M)
        for link in links:
            u = urlsplit(link)
            if u.scheme or u.netloc:
                continue
            target = (path.parent / unquote(u.path)).resolve() if u.path else path
            assert target.exists() or (record and target == ROOT / 'verification.json'), (path, link)
            if target in documents and target != other:
                assert target.name.endswith('.zh-CN.md') == zh, (path, link)
            if target.suffix == '.csv' and target.stem.removesuffix('.zh-CN') in BILINGUAL:
                assert target.name.endswith('.zh-CN.csv') == zh, (path, link)
            if target in documents and u.fragment:
                content = documents[target]
                anchors = re.findall(r'<a id="([^"]+)"', content)
                anchors += [title.lower().replace(' ', '-') for title in re.findall(r'^## (.+)$', content, re.M)]
                assert unquote(u.fragment) in anchors, (path, link)
    print(f"Verified {len(documents) // 2} document pairs and {len(BILINGUAL)} CSV pairs.")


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
    check_translations('all_entries', rows)
    reports = {}
    for filename in ('difference_index.csv','behavior_and_contract.csv','reviewed_contracts.csv','doc_review_queue.csv','pending_behavior.csv','runtime_evidence.csv','math_results.csv','complex_results.csv','half_results.csv','conversion_results.csv'):
        entries=csvrows(filename)
        if Path(filename).stem in BILINGUAL:
            check_translations(Path(filename).stem, entries)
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
    assert collections.Counter(r['primary'] for r in rows)==summary['primary_counts']
    for suffix in ('', '.zh-CN'):
        markdown=ROOT/f'behavior_and_contract{suffix}.md'
        headings=re.findall(r'^### (\d+) · `([^`]+)` → `([^`]+)`$',markdown.read_text(),re.M)
        assert headings==[(r['row'],r['cuda'],r['hip']) for r in csvrows('behavior_and_contract.csv')]
        table_rows=[line.split('|')[1:-1] for line in (ROOT/f'README{suffix}.md').read_text().splitlines()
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
    navigation = [ROOT.parent/name for name in ('README.md','README.zh-CN.md','blog.md','blog.zh-CN.md')]
    check_documents(args.record)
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
            files_sha256=files,navigation_sha256={str(p.relative_to(ROOT.parent)):sha(p) for p in navigation})
    record=ROOT/'verification.json'
    if args.record:
        record.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    else:
        assert read(record)==snapshot,'Snapshot or artifact changed since recording'
    print(f"Verified {len(rows)} rows, {len(files)} audit files, {len(pages)} vendor page identities. Source cache checked: {bool(args.source_cache)}")
if __name__=='__main__':
    main()
