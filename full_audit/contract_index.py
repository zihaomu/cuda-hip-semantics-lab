"""Index public symbol definitions and contract topics on the pinned vendor manuals."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urldefrag, urljoin, urlparse
from catalog import ROOT, load, clean

AMD='https://rocm.docs.amd.com/projects/{}/en/docs-10.1.0/'
NV='https://docs.nvidia.com/cuda/archive/13.0.0/'
AMD_PROJECTS=['HIP','hipBLAS','hipSPARSE','hipSOLVER','hipRAND','hipFFT','hipTensor','hipFile','hipCUB','rocRAND','rocBLAS','hipBLASLt']
NV_MANUALS=['cuda-runtime-api','cuda-driver-api','cuda-math-api','nvrtc','cublas','cusparse','cusolver','curand','cufft']
FEATURES={
 'limited_support':r'not supported|unsupported|not implemented|currently only supports|not yet implemented',
 'ignored':r'ignored|has no effect|no effect on|no.op',
 'host_wait':r'asynchronous|synchronous|blocks? the (?:calling |host )?thread|non.blocking',
 'scope':r'system.scope|system.level|host visib|memory fence|release.to.system',
 'allocation':r'page.locked|pinned memory|pageable|managed memory',
 'alignment':r'align(?:ed|ment) (?:to|of|requirement)|multiple of',
 'reproducibility':r'deterministi|reproducib|not guaranteed|undefined behavior',
 'rounding':r'round.to|rounding|denormal|subnormal|flush.to.zero',
 'workspace':r'work ?space|scratch buffer',
 'atomic':r'atomic operation|atomics mode',
 'capture':r'stream capture|graph capture',
}
TOKEN=re.compile(r'\b[A-Za-z_]\w*(?:::\w+)*\b')
def links(dom,u,root,side):
    pages=set()
    for href in dom.xpath('//a/@href'):
        v=urldefrag(urljoin(u,href))[0]
        if not v.startswith(root) or not v.endswith('.html') or '/_sources/' in v: continue
        tail=v[len(root):]
        if side=='hip':
            if re.search(r'(?:^|/)(?:reference|api-reference|api|device|how-to|howto|conceptual)/|funcs|functions',tail,re.I) and not re.search('changelog|python-api|fortran|install|tutorial|examples',tail,re.I):
                pages.add(v)
        elif '/gpudirect-storage/' in root and tail.startswith('cufile-api-'):
            pages.add(v)
        elif re.search(r'group__|modules\.html|/[^/]*api\.html|api-reference|api_overview|api-overview|index\.html',tail,re.I):
            pages.add(v)
    return pages
def get_sections(dom, names):
    def words(text):
        return set(TOKEN.findall(text)).intersection(names)
    def output(syms,anchor,body):
        if not anchor or not body:return
        for sym in syms:
            yield sym,anchor,body
    for dt in dom.xpath('//dt[@id or @class="description"]'):
        labels=dt.xpath('.//*[contains(concat(" ",@class," ")," sig-name ")]')
        if labels:
            syms=words(' '.join(clean(t) for t in labels))
        else:
            signature=clean(dt)
            first=signature.split('(',1)[0].strip()
            match=TOKEN.findall(first)
            syms={match[-1]} & names if match else set()
        anchor=dt.get('id') or next(iter(dt.xpath('./a/@id')),None)
        dd=dt.getnext()
        if dd is not None and dd.tag=='dd' and syms:
            yield from output(syms,anchor,clean(dd))
    # Some library manuals use functions as leaf section titles or grouped prototypes.
    for sec in dom.xpath('//section[@id]'):
        headings=sec.xpath('./h1|./h2|./h3|./h4|./h5')
        if not headings:continue
        label=clean(headings[0]).rstrip('# ')
        syms=words(label)
        for proto in sec.xpath('./div[contains(@class,"highlight")]/div/pre|./div[contains(@class,"highlight")]/pre'):
            # A call in a tutorial is not the API's own definition.
            declared=re.findall(r'(?:^|\n)\s*(?:extern\s+"C"\s+)?(?:[A-Za-z_]\w*(?:Status_t|Result_t|Result|Status)|void|int|size_t)\s+([A-Za-z_]\w*)\s*\(',proto.text_content())
            syms.update(set(declared) & names)
        if syms and not sec.xpath('./section'):
            yield from output(syms,sec.get('id'),clean(sec))
def source_sets():
    groups=[('hip',AMD.format(p),[AMD.format(p)+'index.html']) for p in AMD_PROJECTS]
    extra=['reference/hip_runtime_api/modules/device_management.html','how-to/hip_rtc.html',
           'how-to/hip_cpp_language_extensions.html','doxygen/html/group___global_defs.html']
    groups[0][2].extend(AMD.format('HIP')+x for x in extra)
    groups += [('cuda',NV+p+'/',[NV+p+'/index.html']) for p in NV_MANUALS]
    # The separate product manuals use their own release numbers. Keep them distinguishable.
    groups.extend([
      ('hip','https://rocm.docs.amd.com/projects/hipTensor/en/docs-7.2.4/', ['https://rocm.docs.amd.com/projects/hipTensor/en/docs-7.2.4/api-reference/api-reference.html']),
      ('cuda','https://docs.nvidia.com/cuda/cutensor/2.4.1/', ['https://docs.nvidia.com/cuda/cutensor/2.4.1/api/cutensor.html','https://docs.nvidia.com/cuda/cutensor/2.4.1/api/types.html']),
      ('cuda','https://docs.nvidia.com/gpudirect-storage/api-reference-guide/',['https://docs.nvidia.com/gpudirect-storage/api-reference-guide/index.html'])])
    return groups
def main():
    rows=list(csv.DictReader((ROOT/'official_rows.csv').open()))
    names={side:{r[side] for r in rows if r[side]} for side in ['hip','cuda']}
    mapped={side:{} for side in names}
    for r in rows:
        if r['hip']:
            for side in mapped:
                mapped[side].setdefault(r[side],r['hip'].lower())
    def fingerprint(body,side):
        norm=' '.join(mapped[side].get(word,word.lower()) for word in re.findall(r'[A-Za-z_]\w*|[0-9]+|[^\w\s]',body))
        return hashlib.sha256(norm.encode()).hexdigest()
    seeds=source_sets()
    tasks={(side,root,u) for side,root,urls in seeds for u in urls}
    by_side={side:defaultdict(list) for side in names}
    fetched={}; errors={}; candidates=[]; seen=set()
    def visit(task):
        side,root,url=task
        try:
            dom,sha=load(url)
        except Exception as e:return task,None,[],[],str(e)
        found=[]
        for sym,anchor,body in get_sections(dom,names[side]):
            flags=[k for k,pat in FEATURES.items() if re.search(pat,body,re.I)]
            found.append((sym,url+'#'+anchor,flags,fingerprint(body,side),len(body)))
            if 'ignored' in flags or 'limited_support' in flags:
                hits=list(re.finditer(FEATURES['limited_support']+'|'+FEATURES['ignored'],body,re.I))
                if hits:
                    pos=hits[0].start()
                    # Private scratch for editorial verification, never redistribute snippets wholesale.
                    candidates.append((side,sym,url+'#'+anchor,body[max(0,pos-70):pos+130]))
        if url.endswith(('/reference/math_api.html','/reference/complex_math_api.html')):
            for tr in dom.xpath('//article//table/tbody/tr'):
                cells=tr.xpath('td')
                if not cells:continue
                first=clean(cells[0]).split('(',1)[0]
                tokens=TOKEN.findall(first)
                if not tokens or tokens[-1] not in names[side]:continue
                sec=tr.xpath('ancestor::section[@id][1]')
                if sec:
                    body=clean(tr)
                    found.append((tokens[-1],url+'#'+sec[0].get('id'),['reference_table'],fingerprint(body,side),len(body)))
        return task,sha,links(dom,url,root,side),found,''
    with ThreadPoolExecutor(max_workers=9) as pool:
        for depth in range(4):
            work=sorted(tasks-seen)
            if not work:break
            print('depth',depth,'pages',len(work),flush=True)
            tasks=set()
            for (side,root,u),sha,out,found,error in pool.map(visit,work):
                seen.add((side,root,u))
                if error:errors[u]=error;continue
                fetched[u]=sha
                for sym,anchor,flags,sha_body,length in found:
                    by_side[side][sym].append((anchor,flags,sha_body,length))
                tasks.update((side,root,v) for v in out)
    for side in by_side:
        for k,values in by_side[side].items():
            # Prefer a precise definition in the platform wrapper or primary SDK over a backend manual.
            values.sort(key=lambda v:(any(x in v[0] for x in ['/rocRAND/','/rocBLAS/']), '_CPP' not in v[0] and 'group__' not in v[0],len(v[0]),v[0]))
            by_side[side][k]=dict(link=values[0][0],topics=values[0][1],normalized_sha256=values[0][2],length=values[0][3])
    from catalog import CACHE
    (CACHE/'editorial_candidates.json').write_text(json.dumps(candidates))
    (ROOT/'contract_index.json').write_text(json.dumps(by_side,separators=(',',':'))+'\n')
    (ROOT/'contract_pages.json').write_text(json.dumps(dict(sha256=fetched,retrieval_errors=errors),indent=2)+'\n')
    print('pages',len(fetched),'errors',len(errors),'definitions',{k:len(v) for k,v in by_side.items()},flush=True)
if __name__=='__main__': main()
