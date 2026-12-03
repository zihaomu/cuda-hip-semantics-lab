#!/usr/bin/env python3
"""Audit retained bytes and aggregate observations without running a GPU."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import re
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    root = args.run.resolve()
    paths = {
        'hip': {'main': root/'amd-formal/manifest-all.json',
                'gte': root/'amd-gte-confirm/manifest-D03.json'},
        'cuda': {'main': root/'nvidia-remote/formal/manifest-all.json',
                 'gte': root/'nvidia-remote/gte-confirm/manifest-D03.json'},
    }
    errors, rows, manifests, compile_evidence = [], [], {}, []
    command_count = 0
    runtime_processes = 0
    process_timeouts = 0
    for backend, phases in paths.items():
        manifests[backend] = {}
        for phase, path in phases.items():
            manifest = json.loads(path.read_text())
            manifests[backend][phase] = manifest
            if not manifest.get('end_utc'):
                errors.append(f'Incomplete manifest: {path}')
            if sha(path.parent/'memop_lab') != manifest['binary_sha256']:
                errors.append(f'Binary hash mismatch: {path}')
            if sha(path.parent/'runner.py') != manifest['runner_sha256']:
                errors.append(f'Runner snapshot hash mismatch: {path}')
            for name, digest in manifest['source_sha256'].items():
                source = path.parent/manifest['source_snapshot']/Path(name).name
                if sha(source) != digest:
                    errors.append(f'Source hash mismatch: {source}')
            for command in manifest['commands']:
                command_count += 1
                log = path.parent/command['log']
                if sha(log) != command['log_sha256']:
                    errors.append(f'Log hash mismatch: {log}')
                if command['process_timeout']:
                    process_timeouts += 1
                    errors.append(f'Formal process timeout: {backend} {command["label"]}')
                if command['api_errors']:
                    errors.append(f'Unexpected API error: {backend} {command["label"]}')
                if command['label'].startswith('signature-'):
                    expected = backend == 'hip'
                    if (command['exit_code'] == 0) != expected:
                        errors.append(f'Unexpected signature outcome: {backend} {command["label"]}')
                    compile_evidence.append({'backend': backend, 'phase': phase, 'label':command['label'],
                                             'exit_code':command['exit_code'],
                                             'expected_compile_success':expected,
                                             'log':str(log.relative_to(root))})
                if command['results']:
                    runtime_processes += 1
                for result in command['results']:
                    # Initial equal-max had only a reporting-label typo (D02).
                    # Use the corrected independent D03 run, preserving raw logs.
                    is_gte = command['label'].startswith('WAIT-') and result.get('variant') not in ['eq-full','eq-mask']
                    if phase == 'main' and is_gte:
                        continue
                    if phase == 'gte' and not is_gte:
                        errors.append(f'Unexpected GTE-confirm result: {result}')
                    row = {'backend':backend,'phase':phase,'label':command['label'],
                           'exit_code':command['exit_code'],
                           'manifest':str(path.relative_to(root)),**result}
                    if row.get('status') in ['timeout','data_error']:
                        errors.append(f'Incomplete/incorrect control: {row}')
                    if row.get('timeout'):
                        errors.append(f'Internal timeout: {row}')
                    if row.get('bad_after_sync',0) or row.get('bad_words',0) or row.get('bad_lanes',0):
                        errors.append(f'Final data mismatch: {row}')
                    if 'iterations' in row and row.get('completed') != row['iterations']:
                        errors.append(f'Incomplete publication sample: {row}')
                    if 'natural_completion' in row:
                        if row['natural_completion'] == row['diagnostic_unlock'] or not row['completed_after_observation']:
                            errors.append(f'Invalid WAIT accounting: {row}')
                    rows.append(row)

    for phase in ['main','gte']:
        if manifests['hip'][phase]['source_sha256'] != manifests['cuda'][phase]['source_sha256']:
            errors.append(f'Cross-platform source mismatch in {phase}')
    for backend in paths:
        cases={r['case'] for r in rows if r['backend']==backend}
        if cases != {f'D{i:02}' for i in range(1,9)}:
            errors.append(f'Case coverage mismatch for {backend}: {cases}')

    # Check documented GTE predicates separately from numeric-data publication.
    gte_checks=[]
    for row in rows:
        if row['case'] != 'D03':
            continue
        width=row['width'];maximum=(1<<width)-1
        delta=(row['initial']-row['target'])&maximum
        cyclic=delta < (1<<(width-1))
        ordinary=row['initial'] >= row['target']
        expected=cyclic if row['backend']=='cuda' else ordinary
        matched=row['natural_completion']==expected
        gte_checks.append({'backend':row['backend'],'width':width,'variant':row['variant'],
                           'natural':row['natural_completion'],'cuda_formula':cyclic,
                           'hip_literal_unsigned_formula':ordinary,'matched':matched})
        if not matched:
            errors.append(f'GTE predicate mismatch: {row}')

    ir=(root/'amd-formal/bounds.ll').read_text()
    attrs={m.group(1):m.group(2) for m in re.finditer(r'^attributes #(\d+) = (.+)$',ir,re.M)}
    amd_bounds={}
    for name,attribute in re.findall(r'^define .*?@(bounds_\w+)\([^\n]* #(\d+) \{',ir,re.M):
        line=attrs[attribute]
        waves=re.search(r'"amdgpu-waves-per-eu"="([^"]+)"',line)
        threads=re.search(r'"amdgpu-flat-work-group-size"="([^"]+)"',line)
        amd_bounds[name]={'waves_per_eu':waves.group(1) if waves else None,
                          'flat_work_group_size':threads.group(1) if threads else None}
    ptx=(root/'nvidia-remote/formal/bounds.ptx').read_text()
    cuda_bounds={}
    for name,body in re.findall(r'\.visible \.entry (bounds_\w+)(.*?)(?=\.visible \.entry|\Z)',ptx,re.S):
        blocks=re.search(r'\.minnctapersm\s+(\d+)',body)
        threads=re.search(r'\.maxntid\s+(\d+)',body)
        cuda_bounds[name]={'min_blocks_per_sm':int(blocks.group(1)) if blocks else None,
                           'max_threads':int(threads.group(1)) if threads else None}
    for n in [2,4]:
        if amd_bounds.get(f'bounds_min{n}',{}).get('waves_per_eu')!=str(n):
            errors.append(f'AMD launch-bounds metadata mismatch for {n}')
        if cuda_bounds.get(f'bounds_min{n}',{}).get('min_blocks_per_sm')!=n:
            errors.append(f'CUDA launch-bounds metadata mismatch for {n}')

    timing=[]
    for backend in paths:
        for direction in ['h2d','d2h']:
            for memory in ['pageable','pinned_default']:
                for size in [4096,8388608]:
                    group=[r for r in rows if r['backend']==backend and r['case']=='D05' and r['direction']==direction and r['host_memory']==memory and r['bytes']==size]
                    if len(group)!=3:
                        errors.append(f'Missing timing repetitions: {backend} {direction} {memory} {size}')
                        continue
                    timing.append({'backend':backend,'direction':direction,'host_memory':memory,
                                   'bytes':size,'median_api_host_us':statistics.median(r['api_host_us'] for r in group),
                                   'stream_complete_at_return':[r['stream_complete_at_return'] for r in group]})
    summary={'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'scope':'Selected R9700/ROCm10.1/HIP7.16 and RTX5090/CUDA13.4; eager execution only.',
             'canonical_rows':rows,'timing_summary':timing,'gte_predicate_checks':gte_checks,
             'bounds_metadata':{'hip_llvm':amd_bounds,'cuda_ptx':cuda_bounds},
             'compile_evidence':compile_evidence,
             'identities':{backend:next(c['identities'][0] for c in manifests[backend]['main']['commands'] if c['identities']) for backend in paths},
             'libraries':{backend:manifests[backend]['main']['loaded_libraries'] for backend in paths}}
    (root/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    columns=['backend','case','label','phase','exit_code','status','producer','event','width','variant','bytes','completed','stale_snapshots','bad_after_sync','natural_completion','diagnostic_unlock','api_host_us','stream_complete_at_return','warp_size','ballot_result_bytes','set_code','reported_value','manifest']
    with (root/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    audit={'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'scope':'Byte identity and observation accounting; not proof of universal API guarantees.',
           'manifest_files':[str(p.relative_to(root)) for phases in paths.values() for p in phases.values()],
           'commands_checked':command_count,'runtime_processes':runtime_processes,
           'canonical_result_rows':len(rows),'coverage':{backend:sorted({r['case'] for r in rows if r['backend']==backend}) for backend in paths},
           'gte_formula_checks':len(gte_checks),'formal_process_timeouts':process_timeouts,
           'issues':errors,'passed':not errors,'summarizer_sha256':sha(Path(__file__)),
           'comparison_json_sha256':sha(root/'comparison.json'),'comparison_csv_sha256':sha(root/'comparison.csv')}
    (root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
    if errors:
        raise SystemExit(1)


if __name__=='__main__':
    main()
