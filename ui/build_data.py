"""Export a small, offline subset of the frozen audit. Run with --check in CI."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import struct

import html_en

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'full_audit'
RESULTS = AUDIT / 'results'
SIDES = ('cuda', 'hip')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rounding():
    tables = {}
    stride = 65536 * 4
    for side in SIDES:
        folder = RESULTS / ('rounding-' + side)
        report = read(folder / 'manifest.json')
        raw = gzip.decompress((folder / 'words.bin.gz').read_bytes())
        # rounding_probe.py writes one array of 65,536 signed int32s per expression.
        assert len(raw) == stride * len(report['expressions'])
        for index, name in enumerate(report['expressions']):
            words = memoryview(raw)[index*stride:(index+1)*stride]
            tables[side, name] = report['results'][name], words
    samples = [-2.5, -1.5, -0.5, 0.5, 1.0, 1.5, 1.75, 2.5, 3.5]
    bits = [int.from_bytes(struct.pack('<e', x), 'little') for x in samples]
    modes = {}
    for mode in ('rn', 'rd', 'ru', 'rz'):
        native = '__half2int_' + mode
        runs = [tables['cuda', native], tables['hip', native], tables['hip', 'widen_' + mode]]
        assert all(s['tested'] == 63488 for s, _ in runs)
        assert runs[0][0]['different'] == runs[2][0]['different'] == 0
        modes[mode] = dict(different=runs[1][0]['different'], tested=runs[1][0]['tested'],
                           outputs=[[struct.unpack_from('<i', data, b*4)[0] for _, data in runs]
                                    for b in bits])
    # The explanation compares native HIP to truncation, not an assumed implementation.
    _, trunc = tables['hip', '__half2int_rz']
    for mode in modes:
        _, data = tables['hip', '__half2int_' + mode]
        for start in (0, 0x8000):
            finite = slice(4 * start, 4 * (start + 0x7c00))
            assert data[finite] == trunc[finite]
    return dict(samples=samples, bits=bits, modes=modes)


def observations():
    first = read(ROOT / 'lab/runs/20261126-initial/comparison.json')['canonical_rows']
    more = read(ROOT / 'lab/runs/20261126-additional/comparison.json')['rows']

    def pair(case, **keys):
        def lookup(side):
            match, = [row for row in first + more if row['backend'] == side and
                      row['case'] == case and all(row.get(k) == v for k, v in keys.items())]
            return match
        return [lookup(side) for side in SIDES]

    def columns(rows, *fields):
        return {field: [r[field] for r in rows] for field in fields}

    warp = columns(pair('D06'), 'warp_size', 'ballot_result_bytes', 'ballot')
    stream = columns(pair('D10'), 'api_host_us', 'event_complete_after_destroy')
    assert all(r['bad_words'] == 0 for r in pair('D10'))
    assert all(r['after_max_bytes'] == 1024 for r in pair('D14', kind='attribute'))
    shared = {n: columns(pair('D14', shared_bytes=n), 'launch_code', 'value') for n in (512, 2048)}
    return dict(warp=warp, stream=stream, shared=shared)


def sequence():
    sequences = []
    for side in SIDES:
        data = read(RESULTS / ('library-' + side + '.json'))
        run = data['generators']['PSEUDO_PHILOX4_32_10']
        assert run['repeat_equal']
        sequences.append(run['trials'][0]['words'])
    assert all(len(seq) == 1024 for seq in sequences)
    differences = [a != b for a, b in zip(*sequences)]
    assert differences.index(True) == 4 and sum(differences) == 1020
    return dict(words=list(zip(*sequences))[:12], different=sum(differences), total=len(differences))


def snippets():
    """Expose short excerpts offline and keep their GitHub line links in sync."""
    header = 'porting/recipes.hpp'
    excerpts = {}
    for name, path, start, end in [
        ('warp', header, '// D06.', '// D10.'),
        ('stream', header, '// D10.', '// D14.'),
        ('shared', header, '// D14.', None),
        ('random', 'full_audit/library_probe.py', 'def trial(', 'def solver('),
    ]:
        text = (ROOT / path).read_text(encoding='utf-8')
        offset = text.index(start)
        value = text[offset:text.index(end, offset) if end else None].rstrip()
        first = text[:offset].count('\n') + 1
        last = first + value.count('\n')
        excerpts[name] = dict(code=value, path=path, lines=f'#L{first}-L{last}')
    return excerpts


def findings(suffix):
    # Repeated long vendor URLs and evidence paths are stored once.
    sources = {}
    entries = []
    with (AUDIT / f'behavior_and_contract{suffix}.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            refs = []
            for key in ('cuda_source', 'hip_source', 'official_table', 'evidence'):
                values = [v for v in row.pop(key).split(';') if v]
                for value in values:
                    if key == 'evidence':
                        assert (AUDIT / value).is_file()
                    else:
                        assert value.startswith('https://')
                    refs.append([key, sources.setdefault(value, len(sources))])
            entries.append(dict(row, refs=refs))
    assert len(entries) == 260 and len({r['row'] for r in entries}) == 260
    assert sum(bool(r['contract_finding']) for r in entries) == 103
    assert sum(r['primary'] == 'execution_difference' for r in entries) == 189
    return dict(entries=entries, sources=list(sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = dict(rounding=rounding(), rng=sequence(), snippets=snippets(), **observations(), **findings('.zh-CN'))
    folder = Path(__file__).resolve().parent

    def emit(name, contents):
        target = folder / name
        if args.check:
            if target.read_bytes() != contents.encode():
                raise SystemExit(f'Stale {name}. Run python3 ui/build_data.py')
        else:
            target.write_bytes(contents.encode())

    def script():
        return '// Generated by ui/build_data.py from repository evidence.\nconst archive = ' + json.dumps(
            data, separators=(',', ':'), ensure_ascii=False) + ';\n'

    emit('data.js', script())
    data.update(findings(''))
    emit('data.en.js', script())
    emit('en.html', html_en.render((folder / 'index.html').read_text(encoding='utf-8')))
    if args.check:
        print('Verified both languages, 5 experiments and 260 findings against the repository.')


if __name__ == '__main__':
    main()
