#!/usr/bin/env python3
"""Build and execute bounded standalone probes, preserving raw observations."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=['hip', 'cuda'], required=True)
    ap.add_argument('--compiler', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pci', required=True)
    ap.add_argument('--arch', required=True)
    ap.add_argument('--only', default='all', help='all, smoke, or comma-separated D01..D08')
    ap.add_argument('--reuse-build', action='store_true')
    ap.add_argument('--suite',choices=['initial','additional'],default='initial')
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = out/'source'
    if not source.exists():
        shutil.copytree(ROOT/'src', source)
    elif not args.reuse_build:
        raise RuntimeError('Build output already has a source snapshot; use a new output directory')
    runner_snapshot = out/'runner.py'
    if not runner_snapshot.exists():
        shutil.copy2(__file__, runner_snapshot)
    env = dict(os.environ)
    env['LAB_EXPECT_PCI'] = args.pci
    if args.backend == 'cuda':
        env['CUDA_MODULE_LOADING'] = 'EAGER'
    for name in ['GPU_STREAMOPS_CP_WAIT', 'HIP_LAUNCH_BLOCKING', 'CUDA_LAUNCH_BLOCKING', 'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY']:
        env.pop(name, None)
    manifest = {
        'start_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'backend': args.backend, 'suite':args.suite, 'host': platform.node(), 'kernel': platform.release(),
        'expected_pci': args.pci, 'arch': args.arch,
        'environment': {k: env.get(k) for k in ['HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','DEEPINFER_IMAGE_ID','DEEPINFER_ROCM_RELEASE','DEEPINFER_ENVIRONMENT_REPORT','LD_LIBRARY_PATH','GPU_STREAMOPS_CP_WAIT']},
        'source_sha256': {'src/'+p.name: sha(p) for p in sorted(source.glob('*')) if p.is_file()},
        'source_snapshot': 'source',
        'runner_sha256': sha(__file__), 'commands': [], 'loaded_libraries': {},
    }
    manifest_path = out / ('manifest-' + args.only.replace(',', '-') + '.json')

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    def execute(label, command, timeout=30):
        log = out / (label + '.log')
        if log.exists():
            raise RuntimeError(f'Refusing to replace existing log: {log}')
        start = time.monotonic()
        when = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with log.open('wb') as f:
            proc = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env,
                                    stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            expired = False
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                expired = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
                rc = 124
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                raise
        raw = log.read_text(errors='replace')
        record = {'label': label, 'command': list(map(str, command)), 'start_utc': when,
                  'elapsed_seconds': time.monotonic()-start, 'exit_code': rc,
                  'process_timeout': expired, 'log': log.name, 'log_sha256': sha(log),
                  'identities': [], 'results': [], 'api_errors': []}
        for line in raw.splitlines():
            for prefix, key in [('IDENTITY ', 'identities'), ('RESULT ', 'results'), ('API_ERROR ', 'api_errors')]:
                if line.startswith(prefix):
                    record[key].append(json.loads(line[len(prefix):]))
            if line.startswith('DSO '):
                path = Path(line[4:])
                if path.is_file() and str(path) not in manifest['loaded_libraries']:
                    manifest['loaded_libraries'][str(path)] = sha(path)
        manifest['commands'].append(record)
        save()
        print(json.dumps({'label': label, 'exit_code': rc, 'seconds': round(record['elapsed_seconds'], 3), 'results': record['results']}), flush=True)
        return record

    flags = (['-DLAB_HIP', '--offload-arch='+args.arch] if args.backend == 'hip'
             else ['-x', 'cu', '-arch='+args.arch, '-cudart=shared'])
    if args.backend == 'hip':
        # The locked pip SDK has device bitcode but its compiler wrapper inherits
        # a legacy ROCM_PATH. Select package paths explicitly without editing SDK.
        candidates = list(Path('/opt/venv/lib').glob('python*/site-packages/_rocm_sdk_core'))
        if len(candidates) == 1:
            core = candidates[0]
            bitcode = core/'lib/llvm/amdgcn/bitcode'
            if (bitcode/'ocml.bc').is_file():
                flags += ['--rocm-device-lib-path='+str(bitcode)]
            runtime = core/'lib/libamdhip64.so.7'
            if runtime.is_file():
                sdk = out/'sdk'
                sdk.mkdir(exist_ok=True)
                include = sdk/'include'
                if not include.is_symlink():
                    include.symlink_to(core/'include', target_is_directory=True)
                linkdir = sdk/'lib'
                linkdir.mkdir(exist_ok=True)
                link = linkdir/'libamdhip64.so'
                if not link.is_symlink():
                    link.symlink_to(runtime)
                for entry in core.iterdir():
                    destination = sdk/entry.name
                    if entry.name not in ['include','lib'] and not destination.exists():
                        destination.symlink_to(entry, target_is_directory=entry.is_dir())
                for entry in (core/'lib').iterdir():
                    destination = linkdir/entry.name
                    if entry.name != 'libamdhip64.so' and not destination.exists():
                        destination.symlink_to(entry, target_is_directory=entry.is_dir())
                flags += ['--rocm-path='+str(sdk), '--hip-path='+str(sdk), '-L'+str(linkdir)]
    common = [args.compiler, '-std=c++17', '-O2', *flags]
    binary = out / 'memop_lab'
    if not args.reuse_build:
        execute('compiler-version', [args.compiler, '--version'])
        build = execute('build', [*common, source/('additional_lab.cpp' if args.suite=='additional' else 'memop_lab.cpp'), '-o', binary,
                                 '-pthread' if args.backend == 'hip' else '-Xcompiler=-pthread',
                                 *([] if args.backend == 'hip' else ['-lcuda'])], timeout=120)
        if build['exit_code']:
            raise SystemExit('Build failed; inspect build.log')
        for label, extra in [('signature-wait-mask', []), ('signature-event-system', ['-DLAB_EVENT_FLAG'])]:
            probe = execute(label, [*common, *extra, '-c', source/'signature_probe.cpp', '-o', out/(label+'.o')], timeout=60)
            probe['expected_compile_success'] = args.backend == 'hip'
        if args.backend == 'hip':
            execute('bounds-ir', [*common, '--offload-device-only', '-S', '-emit-llvm', source/'bounds_unit.cpp', '-o', out/'bounds.ll'], timeout=90)
        else:
            execute('bounds-ptx', [*common, '--ptx', source/'bounds_unit.cpp', '-o', out/'bounds.ptx'], timeout=90)
    if not binary.is_file():
        raise SystemExit('No binary')
    manifest['binary_sha256'] = sha(binary)
    save()
    identity = execute('identity-' + args.only.replace(',', '-'), [binary, 'identity'])
    if identity['exit_code']:
        raise SystemExit('Identity check failed')
    selected = set(args.only.split(',')) if args.only not in ['all', 'smoke'] else set('D%02d'%i for i in range(1,9))
    smoke = args.only == 'smoke'
    jobs = []
    if 'D01' in selected:
        for width in [32,64]:
            for producer in ['kernel','d2h']:
                jobs.append((f'D01-{producer}-{width}', ['pub', str(width), producer, 'none', '10' if smoke else '300', str(1024**2)]))
    if 'D02' in selected or 'D03' in selected:
        for width in [32,64]:
            for variant in (['eq-full','eq-mask'] if 'D02' in selected else []) + (['ahead','behind','wrap','inverse-wrap','half','equal-max'] if 'D03' in selected else []):
                if smoke and variant not in ['eq-full','eq-mask','wrap','inverse-wrap']:
                    continue
                jobs.append((f'WAIT-{variant}-{width}', ['wait', str(width), variant]))
    if 'D04' in selected:
        events = ['default','system'] if smoke else ['default','system','device','disable']
        for producer in ['kernel','d2h']:
            for event in events:
                jobs.append((f'D04-{producer}-{event}', ['pub','32',producer,event,'10' if smoke else '300',str(1024**2)]))
    if 'D05' in selected:
        for direction in ['h2d','d2h']:
            for memory in ['pageable','pinned']:
                for size in ([4096] if smoke else [4096,8*1024**2]):
                    jobs.append((f'D05-{direction}-{memory}-{size}', ['async',direction,memory,str(size)]))
    for case, command in [('D06','warp'),('D07','bounds'),('D08','cache')]:
        if case in selected:
            jobs.append((case, [command]))
    if args.suite=='additional':
        jobs=[]
        for offset in [0,1,16]:
            for mode in ['sync','async']:
                jobs.append((f'D09-offset{offset}-{mode}',['memset',str(offset),mode]))
        jobs += [('D10-destroy',['destroy'])]
        jobs += [('D11-free-'+origin,['free',origin]) for origin in ['normal','async','null']]
        jobs += [(case,[command]) for case,command in [('D12','limits'),('D13','pointer'),('D14','shared'),('D15','priority'),('D16','math')]]
        if args.only!='all':
            jobs=[(label,argv) for label,argv in jobs if label.split('-')[0] in args.only.split(',')]
    for label, argv in jobs:
        execute(('smoke-' if smoke else '') + label, [binary,*argv], timeout=30)
    manifest['end_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
    print('MANIFEST', manifest_path, flush=True)


if __name__ == '__main__':
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, terminate)
    main()
