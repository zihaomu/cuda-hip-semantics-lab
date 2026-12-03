"""Compare components separately, counting each input tuple once."""
import array
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
from compare_math import classify

root = Path(__file__).resolve().parent
def read(side):
    d = root/'results'/('complex-'+side)
    m = json.loads((d/'manifest.json').read_text())
    raw = (d/'pairs.bin').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==m['pairs_sha256'] and sys.byteorder=='little'
    data = array.array('Q')
    data.frombytes(raw)
    return m,data
def main():
    a,c = read('cuda')
    b,h = read('hip')
    assert a['ops']==b['ops'] and a['inputs']==b['inputs']
    n = len(a['inputs'])
    assert len(c)==len(h)==2*n*n*len(a['ops'])
    rows = []
    for i,op in enumerate(a['ops']):
        bins=Counter()
        examples={}
        for j in (range(0,n*n,n) if op['arity']==1 else range(n*n)):
            off=2*(i*n*n+j)
            l=1 if op['scalar'] else 2
            first,second=c[off:off+l],h[off:off+l]
            def grade(x,y):
                if x==y:return 0
                if classify(x,op['bits'])==classify(y,op['bits'])=='nan':return 1
                return 2
            kind=['same_bits','nan_encoding','numeric'][max(grade(x,y) for x,y in zip(first,second))]
            bins[kind]+=1
            if kind!='same_bits' and kind not in examples:
                p,q=divmod(j,n)
                examples[kind]=dict(inputs=[a['inputs'][k] for k in (p,q,(p+3*q+7)%n)[:op['arity']]],
                                    cuda=list(map(hex,first)),hip=list(map(hex,second)))
        if op['cuda'] in ('cuCadd','cuCaddf'):
            off=2*(i*n*n+3*n+4)
            fmt='<f' if op['bits']==32 else '<d'
            expected=[int.from_bytes(struct.pack(fmt,x),'little') for x in (-2,6)]
            assert list(c[off:off+2])==list(h[off:off+2])==expected
        rows.append(dict(**op,points=sum(bins.values()),same_bits=bins['same_bits'],nan_encoding=bins['nan_encoding'],
                         numeric=bins['numeric'],examples=json.dumps(examples,separators=(',',':'))))
    with (root/'complex_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'functions',[(r['cuda'],r['numeric']) for r in rows if r['numeric']])
if __name__=='__main__':
    main()
