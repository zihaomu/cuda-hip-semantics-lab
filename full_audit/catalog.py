"""Build the frozen HIPIFY row catalogue. Install lxml and requests; cached inputs are optional."""
import csv
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

from lxml import html
import requests

ROOT = Path(__file__).resolve().parent
INDEX = 'https://rocm.docs.amd.com/projects/HIPIFY/en/docs-10.1.0/reference/hip_supported_apis.html'
CACHE = Path(os.environ.get('HIP_AUDIT_CACHE', '/tmp/zihaomu-hipify10-doc-cache'))
CACHE.mkdir(exist_ok=True, parents=True)
def load(url):
    cache = CACHE / hashlib.sha256(url.encode()).hexdigest()
    if not cache.exists():
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=(8, 45))
                r.raise_for_status()
                cache.write_bytes(r.content)
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(1+attempt)
    body = cache.read_bytes()
    return html.fromstring(body), hashlib.sha256(body).hexdigest()
def clean(el):
    return ' '.join(el.text_content().split())
def write_csv(path, rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
def parse_table(spec):
    family,url=spec
    dom,h=load(url)
    rows=[]
    for table in dom.xpath('//article//table[thead]'):
        head=table.xpath('thead/tr/th')
        columns=[clean(x) for x in head]
        if columns[:6]!=['CUDA','A','D','C','R','HIP']:
            raise ValueError((url,columns))
        heading=table.xpath('ancestor::section[1]')[0]
        section=clean(heading.xpath('./h1|./h2|./h3|./h4')[0]).rstrip('#').strip()
        for tr in table.xpath('tbody/tr'):
            cells=[clean(x) for x in tr.xpath('td')]
            if len(cells)!=12: raise ValueError((url,section,cells))
            cuda,ca,cd,cc,cr,hip,ha,hd,hc,hr,hu,he=cells
            rows.append(dict(family=family,section=section,cuda=cuda,hip=hip,
                        cuda_added=ca,cuda_deprecated=cd,cuda_changed=cc,cuda_removed=cr,
                        hip_added=ha,hip_deprecated=hd,hip_changed=hc,hip_removed=hr,
                        unsupported_cuda_versions=hu,experimental=he,source=url+'#'+heading.get('id')))
    if not rows: raise ValueError(url)
    return rows,dict(family=family,url=url,html_sha256=h,rows=len(rows))
def main():
    dom,ih=load(INDEX)
    specs=[]
    for tr in dom.xpath('//article//tbody/tr'):
        cells=tr.xpath('td')
        if len(cells)!=2:continue
        links=cells[1].xpath('.//a/@href')
        if not links:continue
        if len(links)!=1: raise ValueError(links)
        specs.append((clean(cells[0]),urljoin(INDEX,links[0])))
    if len(specs)!=len(set(specs)) or not specs:raise ValueError(specs)
    rows=[]; sources=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for chunk,source in pool.map(parse_table,specs):
            rows+=chunk;sources.append(source)
    write_csv(ROOT/'official_rows.csv',rows)
    (ROOT/'catalog_sources.json').write_text(json.dumps(dict(index=INDEX,index_sha256=ih,
        generated_utc=datetime.now(timezone.utc).isoformat(),pages=sources),indent=2)+'\n')
    print([(x['family'],x['rows']) for x in sources],len(rows))
if __name__=='__main__':
    main()
