#!/usr/bin/env python3
"""Run explicit single-GPU probes, retaining mismatches, timeouts and DSO hashes."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vendor', choices=['hip', 'cuda'])
    parser.add_argument('--historical-matrix', action='store_true', help='six original width/size combinations')
    parser.add_argument('--graphs', action='store_true', help='HIP capture and explicit graph modes; known ROCr profile only')
    parser.add_argument('--rocr-graph-profile', action='store_true', help='explicit selection, not feature detection')
    parser.add_argument('--d2h', action='store_true', help='also run strict HIP ready/done round trips')
    parser.add_argument('--iterations', type=int, default=64)
    parser.add_argument('--width', type=int, choices=[32, 64], default=64)
    parser.add_argument('--bytes', type=int, default=1048576)
    parser.add_argument('--timeout', type=float, default=90)
    args = parser.parse_args()
    if args.iterations <= 0 or args.timeout <= 0 or args.bytes <= 0 or args.bytes % 4:
        parser.error('positive rounds/timeout and word-aligned bytes are required')
    if args.graphs and not (args.vendor == 'hip' and args.rocr_graph_profile):
        parser.error('--graphs requires HIP and explicit --rocr-graph-profile; no generic batch capability is assumed')
    if args.d2h and args.vendor != 'hip':
        parser.error('--d2h is a HIP-only extension of the original kernel comparison')
    visible = 'HIP_VISIBLE_DEVICES' if args.vendor == 'hip' else 'CUDA_VISIBLE_DEVICES'
    if not os.environ.get(visible):
        parser.error('explicitly set ' + visible + ' to exactly one target GPU')
    if args.vendor == 'hip' and not os.environ.get('MEMOP_EXPECTED_PCI'):
        parser.error('HIP requires MEMOP_EXPECTED_PCI, for example 0000:c3:00.0')
    if os.environ.get('GPU_STREAMOPS_CP_WAIT', '0') != '0':
        parser.error('GPU_STREAMOPS_CP_WAIT must be unset or 0 for this profile')
    blocking = 'HIP_LAUNCH_BLOCKING' if args.vendor == 'hip' else 'CUDA_LAUNCH_BLOCKING'
    if os.environ.get(blocking, '0') not in ['', '0']:
        parser.error(blocking + ' invalidates the asynchronous observation protocol')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output = ROOT / 'runs' / (args.vendor + '-' + stamp)
    output.mkdir(parents=True)
    env = os.environ.copy()
    if args.vendor == 'hip':
        env['GPU_STREAMOPS_CP_WAIT'] = '0'
        if args.graphs:
            # This selects the known profile. It is not a public feature query.
            env['GPU_ENABLE_PAL'] = '0'
    dimensions = ([(w, n, b) for w in [32, 64] for b, n in [(4096, 250), (1048576, 2000), (8388608, 250)]]
                  if args.historical_matrix else [(args.width, args.iterations, args.bytes)])
    cases = []
    for width, rounds, size in dimensions:
        if args.vendor == 'cuda':
            binary = ROOT / 'build/cuda/cuda_memop_publication'
            cases.append((f'kernel-{width}-{size}', [str(binary), str(width), str(rounds), str(size)]))
        else:
            binary = ROOT / 'build/hip/hip_kernel_publication'
            for mode in (['eager', 'capture', 'graph'] if args.graphs else ['eager']):
                for event in ['none', 'system']:
                    cases.append((f'kernel-{mode}-{event}-{width}-{size}',
                                  [str(binary), str(width), str(rounds), str(size), mode, 'signal', event]))
    if args.d2h:
        binary = ROOT / 'build/hip/hip_d2h_publication'
        for mode in (['eager', 'capture-native', 'capture-explicit', 'explicit'] if args.graphs else ['eager']):
            for event in ['none', 'release-event']:
                cases.append((f'd2h-{mode}-{event}', [str(binary), mode, '1',
                              str(5000 if args.historical_matrix else args.iterations), 'coherent', event]))
    records = []
    for name, command in cases:
        directory = output / name
        directory.mkdir()
        start = time.monotonic()
        timeout = False
        with (directory / 'test.log').open('w') as log:
            process = subprocess.Popen(command, cwd=directory, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timeout = True
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
        text = (directory / 'test.log').read_text()
        result = None
        paths = set()
        for line in text.splitlines():
            if line.startswith('RESULT '):
                result = json.loads(line[7:])
            elif line.startswith('{'):
                value = json.loads(line)
                if value.get('stage') == 'result':
                    result = value
            if line.startswith('DSO '):
                paths.add(line[4:])
            elif line.startswith('MAP '):
                fields = line[4:].split(None, 5)
                if len(fields) == 6 and fields[5].startswith('/'):
                    paths.add(fields[5])
        bad = (result.get('bad_before_sync', 0) + result.get('bad_after_sync', 0) +
               result.get('bad_cpu_inputs', 0) + result.get('bad_gpu_outputs', 0)) if result else 0
        required = int(command[3] if name.startswith('d2h-') else command[2])
        observed = result.get('checked', result.get('served')) if result else None
        completed = (bool(result) and observed == required and not timeout and
                     not result.get('timeout') and not result.get('diagnostic_unlock'))
        status = ('TIMEOUT' if timeout or (result and (result.get('timeout') or result.get('diagnostic_unlock'))) else
                  'NO_MISMATCH' if code == 0 and completed and not bad else
                  'OBSERVED_MISMATCH' if code == 1 and completed and bad else
                  'SKIP' if code == 77 else 'ERROR')
        record = dict(name=name, command=command, returncode=code, status=status,
                      timeout=timeout, result=result, elapsed_s=time.monotonic() - start,
                      binary_sha256=sha(command[0]),
                      environment={key: env.get(key) for key in [visible, blocking, 'MEMOP_EXPECTED_PCI',
                                   'GPU_STREAMOPS_CP_WAIT', 'GPU_ENABLE_PAL', 'LD_PRELOAD', 'LD_LIBRARY_PATH']},
                      loaded_dsos={p: sha(p) for p in sorted(paths) if Path(p).is_file()})
        records.append(record)
        (output / 'manifest.json').write_text(json.dumps(records, indent=2) + '\n')
        print(name, status, 'exit', code, result, flush=True)
    print('Raw results:', output)
    # Mismatches remain failures even when they are expected diagnostic controls.
    raise SystemExit(0 if all(r['status'] == 'NO_MISMATCH' for r in records) else 1)


if __name__ == '__main__':
    main()
