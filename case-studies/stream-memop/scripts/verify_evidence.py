#!/usr/bin/env python3
"""Offline integrity/result audit. Success does not turn stale-data controls into passing protocols."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text())


def parse_log(path, kind):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith('RESULT '):
            rows.append(json.loads(line[7:]))
        elif kind == 'd2h' and line.startswith('{'):
            value = json.loads(line)
            if value.get('stage') == 'result':
                rows.append(value)
    assert len(rows) == 1, path
    return rows[0]


def main():
    provenance = load('evidence/provenance.json')
    for relative, info in provenance['origins'].items():
        assert sha(ROOT / relative) == info['sha256'], relative
    cuda = load('evidence/cuda/manifest.json')
    assert sha(ROOT / 'code/cuda_memop_publication.cu') == cuda['source_sha256']
    assert len(cuda['cases']) == 6
    for row in cuda['cases']:
        result = parse_log(ROOT / 'evidence/cuda' / row['log'], 'kernel')
        assert result == row['result']
        assert row['exit_code'] == 0 and not row['outer_timeout']
        assert result['checked'] == row['iterations'] and not result['timeout']
        assert result['bad_before_sync'] == result['bad_after_sync'] == 0
    builds = load('evidence/hip/build.json')
    for name in ['strict-kernel-event', 'strict-d2h-event']:
        assert sha(ROOT / 'code' / (name + '.cpp')) == builds[name]['source_sha256']
    records = []
    for phase in ['matrix', 'smoke-r2', 'controls']:
        for row in load('evidence/hip/' + phase + '-results.json'):
            result = parse_log(ROOT / 'evidence/hip' / (row['name'] + '.log'), row['kind'])
            assert row['results'] == [result]
            assert not row['process_timeout']
            if row['kind'] == 'kernel':
                assert result['checked'] == row['rounds'] and not result['timeout']
                assert result['bad_after_sync'] == 0
                bad = result['bad_before_sync']
            else:
                assert result['served'] == row['rounds'] and not result['diagnostic_unlock']
                assert result['bad_cpu_inputs'] == result['bad_gpu_outputs']
                bad = result['bad_cpu_inputs']
            assert row['returncode'] == int(bad != 0)
            if row['event'] != 'none':
                assert bad == 0
            assert {value for path, value in row['loaded_libraries'].items() if 'libamdhip64' in path} == {
                '6d1dbee8cb3ad924e4c1bca7734e22f2c93026eb3bc871a7f64a916778d55e36'}
            assert {value for path, value in row['loaded_libraries'].items() if 'libhsa-runtime64' in path} == {
                '12d49db16881b9505629192231d5b3971e9030b26a326fc2c003e92da7de0c44'}
            row['phase'] = phase
            records.append(row)
    assert len(records) == 60
    summaries = []
    for kind, modes in [('kernel', ['eager', 'capture', 'graph']),
                        ('d2h', ['eager', 'capture-native', 'capture-explicit', 'explicit'])]:
        for mode in modes:
            for event in ['none', 'system']:
                rows = [r for r in records if r['phase'] == 'matrix' and r['kind'] == kind and
                        r['mode'] == mode and r['event'] == event]
                summaries.append(dict(kind=kind, mode=mode, event=event, processes=len(rows),
                    checked=sum(r['rounds'] for r in rows),
                    bad_snapshots_or_tasks=sum(r['results'][0].get('bad_before_sync',
                                              r['results'][0].get('bad_cpu_inputs', 0)) for r in rows)))
    eager = next(r for r in summaries if r['kind'] == 'kernel' and r['mode'] == 'eager' and r['event'] == 'none')
    assert (eager['checked'], eager['bad_snapshots_or_tasks']) == (5000, 4991)
    matrix = [r for r in summaries if r['kind'] == 'kernel' and r['event'] == 'none']
    assert sum(r['checked'] for r in matrix) == 15000
    assert sum(r['bad_snapshots_or_tasks'] for r in matrix) == 14991
    for key, total in [('none', 16789), ('system', 0)]:
        rows = [r for r in summaries if r['kind'] == 'd2h' and r['event'] == key]
        assert sum(r['checked'] for r in rows) == 20000
        assert sum(r['bad_snapshots_or_tasks'] for r in rows) == total
    report = dict(offline_audit_passed=True, new_gpu_execution=False,
                  preserved_source_hashes_verified=True, cuda_cases=6, cuda_checked=5000,
                  cuda_bad_before_sync=0, hip_formal_processes=60,
                  binaries_or_dsos_included=False, dsos_rehashed_by_this_audit=False,
                  dso_scope='Historical runners recorded loaded DSO hashes; this audit checks consistency only.',
                  counting_unit='One CPU snapshot per epoch, or one complete D2H round trip; not individual words.',
                  hip_main_matrix=summaries)
    (ROOT / 'evidence/verified-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
