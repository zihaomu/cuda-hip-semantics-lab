#!/usr/bin/env python3
"""Compile the preserved reproducers; does not execute GPU work."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vendor', choices=['hip', 'cuda'])
    parser.add_argument('--compiler', help='hipcc/nvcc executable; HIP SDK layout uses its clang++')
    parser.add_argument('--arch', help='default: gfx1201 or sm_120')
    parser.add_argument('--sdk-root', type=Path, help='optional _rocm_sdk_core directory for HIP')
    parser.add_argument('--cuda-stub-dir', type=Path, help='link-only driver stubs; never added to runtime paths')
    args = parser.parse_args()
    output = ROOT / 'build' / args.vendor
    output.mkdir(parents=True, exist_ok=True)
    arch = args.arch or ('gfx1201' if args.vendor == 'hip' else 'sm_120')
    sdk = args.sdk_root.resolve() if args.sdk_root else None
    if sdk and args.vendor != 'hip':
        parser.error('--sdk-root is a HIP SDK option')
    compiler = args.compiler or (str(sdk / 'lib/llvm/bin/clang++') if sdk else
                                ('hipcc' if args.vendor == 'hip' else 'nvcc'))
    compiler = shutil.which(compiler)
    if not compiler:
        parser.error('compiler not found; activate the intended SDK or pass --compiler')
    version = subprocess.check_output([compiler, '--version'], text=True)
    common = [compiler, '-O2', '-std=c++17']
    targets = []
    if args.vendor == 'cuda':
        flags = ['-arch=' + arch, '--cudart', 'shared', '-Xcompiler', '-pthread']
        stubs = args.cuda_stub_dir
        if stubs:
            assert stubs.is_dir(), stubs
            flags += ['-L' + str(stubs.resolve())]
        targets.append(('cuda_memop_publication', ROOT / 'code/cuda_memop_publication.cu',
                        common + flags, ['-lcuda']))
    elif sdk:
        # A local layout alias gives Clang the versioned HIP library it expects.
        shim = output / 'sdk-shim'
        (shim / 'lib').mkdir(parents=True, exist_ok=True)
        for link, target in [(shim / 'include', sdk / 'include'),
                             (shim / 'lib/libamdhip64.so', sdk / 'lib/libamdhip64.so.7')]:
            if not link.exists() and not link.is_symlink():
                link.symlink_to(target)
            else:
                assert link.resolve() == target.resolve(), 'build alias belongs to a different SDK'
        headers = ['-pthread', '-D__HIP_PLATFORM_AMD__=1', '-I' + str(sdk / 'include')]
        kernel = common + headers + ['-DHIP_MEMOP_PUBLICATION_STANDALONE=1', '-x', 'hip',
                 '--offload-arch=' + arch, '--hip-path=' + str(shim),
                 '--rocm-device-lib-path=' + str(sdk / 'lib/llvm/amdgcn/bitcode')]
        libraries = ['-L' + str(sdk / 'lib'), '-Wl,-rpath,' + str(sdk / 'lib'),
                     '-l:libamdhip64.so.7', '-ldl']
        targets.append(('hip_kernel_publication', ROOT / 'code/strict-kernel-event.cpp', kernel, libraries))
        targets.append(('hip_d2h_publication', ROOT / 'code/strict-d2h-event.cpp', common + headers, libraries))
    else:
        flags = ['-pthread', '-x', 'hip', '--offload-arch=' + arch]
        targets.append(('hip_kernel_publication', ROOT / 'code/strict-kernel-event.cpp',
                        common + flags + ['-DHIP_MEMOP_PUBLICATION_STANDALONE=1'], ['-ldl']))
        targets.append(('hip_d2h_publication', ROOT / 'code/strict-d2h-event.cpp',
                        common + flags, ['-ldl']))
    records = []
    for name, source, prefix, suffix in targets:
        binary = output / name
        command = [*prefix, str(source), *suffix, '-o', str(binary)]
        with (output / (name + '-build.log')).open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        record = dict(name=name, command=command, returncode=result.returncode,
                      source_sha256=sha(source), compiler_version=version, arch=arch)
        if result.returncode == 0:
            record['binary_sha256'] = sha(binary)
        records.append(record)
        (output / 'build-manifest.json').write_text(json.dumps(records, indent=2) + '\n')
        print(name, result.returncode, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
