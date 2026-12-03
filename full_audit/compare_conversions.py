"""Compare outputs only when the on-device operand has identical representation."""
import array
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read_side(side):
    path = ROOT / 'results' / ('conversion-' + side)
    manifest = json.loads((path / 'manifest.json').read_text())
    data = (path / 'pairs.bin').read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest['pairs_sha256']
    words = array.array('Q')
    words.frombytes(data)
    assert sys.byteorder == 'little' and words.itemsize == 8
    assert len(words) == 2 * len(manifest['ops']) * len(manifest['samples'])
    return manifest, words

def main():
    cuda, cu = read_side('cuda')
    hip, hi = read_side('hip')
    for key in ('samples', 'template_sha256', 'generator_sha256'):
        assert cuda[key] == hip[key]
    assert not cuda['missing'] and not hip['missing']
    records = []
    for i, (a, b) in enumerate(zip(cuda['ops'], hip['ops'], strict=True)):
        assert a['row'] == b['row']
        same_input = equal = 0
        examples = []
        for j, v in enumerate(cuda['samples']):
            offset = 2 * (i * len(cuda['samples']) + j)
            x, u = cu[offset:offset+2]
            y, w = hi[offset:offset+2]
            same_input += x == y
            equal += x == y and u == w
            if (x != y or u != w) and len(examples) < 3:
                examples.append(dict(host_sample=v, cuda_in=hex(x), hip_in=hex(y), cuda_out=hex(u), hip_out=hex(w)))
        records.append(dict(row=a['row'], cuda=a['symbol'], hip=b['symbol'], source_type=a['source'], dest_type=a['dest'],
                       samples=len(cuda['samples']), same_input=same_input, same_output_on_same_input=equal,
                       different_output_on_same_input=same_input-equal, excluded_input_mismatch=len(cuda['samples'])-same_input,
                       examples=json.dumps(examples, separators=(',', ':'))))
    with (ROOT / 'conversion_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print({k:sum(r[k] for r in records) for k in ('samples','same_input','same_output_on_same_input','different_output_on_same_input')})
    print('different rows', [(r['cuda'],r['different_output_on_same_input']) for r in records if r['different_output_on_same_input']])
if __name__ == '__main__':
    main()
