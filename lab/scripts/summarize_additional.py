#!/usr/bin/env python3
"""Audit D09-D16 without interpreting API differences as automatic failures."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


root=Path(sys.argv[1]).resolve()
manifests={b:root/name/'manifest-all.json' for b,name in [('hip','amd'),('cuda','nvidia')]}
rows=[];issues=[];docs={};command_count=0
for backend,p in manifests.items():
    d=json.loads(p.read_text());docs[backend]=d
    if not d.get('end_utc'):issues.append(f'incomplete {backend}')
    if sha(p.parent/'memop_lab')!=d['binary_sha256']:issues.append(f'binary {backend}')
    if sha(p.parent/'runner.py')!=d['runner_sha256']:issues.append(f'runner {backend}')
    for name,digest in d['source_sha256'].items():
        if sha(p.parent/'source'/Path(name).name)!=digest:issues.append(f'source {backend} {name}')
    for c in d['commands']:
        command_count+=1
        if sha(p.parent/c['log'])!=c['log_sha256']:issues.append(f'log {backend} {c["label"]}')
        if c['process_timeout'] or c['api_errors']:issues.append(f'execution {backend} {c["label"]}')
        for r in c['results']:
            if any(r.get(k,0) for k in ['bad_bytes','bad_words']):issues.append(str(r))
            if r['case']=='D14' and r.get('kind')=='launch' and r['launch_code']==0 and (r['sync_code']!=0 or r['value']!=46):issues.append(str(r))
            rows.append({'backend':backend,'label':c['label'],'exit_code':c['exit_code'],'manifest':str(p.relative_to(root)),**r})
if docs['hip']['source_sha256']!=docs['cuda']['source_sha256']:issues.append('cross-platform sources differ')
for backend in manifests:
    if {r['case'] for r in rows if r['backend']==backend}!={f'D{i:02}' for i in range(9,17)}:issues.append(f'missing coverage {backend}')
timing=[]
for b in manifests:
    for offset in [0,1,16]:
        for async_api in [False,True]:
            rr=[r for r in rows if r['backend']==b and r['case']=='D09' and r['offset']==offset and r['async_api']==async_api]
            if len(rr)!=3:issues.append(f'timing repetitions {b} {offset} {async_api}')
            timing.append({'backend':b,'offset':offset,'async_api':async_api,'median_host_us':statistics.median(r['api_host_us'] for r in rr),'stream_complete_at_return':[r['stream_complete_at_return'] for r in rr]})
result={'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Eight independent additional API probes; original R9700 and RTX5090 stacks; no memop publication protocol.',
        'rows':rows,'memset_timing':timing,'libraries':{b:d['loaded_libraries'] for b,d in docs.items()},
        'source_sha256':docs['hip']['source_sha256'],
        'annotation_caveat':'Original D13 alias_fields_not_a_contract_for_unregistered was a conservative probe annotation, not an established official-contract statement. Current source renames it to unregistered_alias_dereference_not_tested; raw logs remain unchanged.'}
(root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
keys=sorted({k for r in rows for k in r})
with (root/'comparison.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
audit={'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'commands':command_count,'runtime_processes':sum(bool(c['results']) for d in docs.values() for c in d['commands']),
       'result_rows':len(rows),'formal_timeouts':sum(c['process_timeout'] for d in docs.values() for c in d['commands']),
       'issues':issues,'passed':not issues,'comparison_sha256':sha(root/'comparison.json'),'summarizer_sha256':sha(Path(__file__))}
(root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))
if issues:raise SystemExit(1)
