"""Compare per-operation outputs, retaining signed zero, NaN class and finite ULP distance."""
import array
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
def load(side):
    loc=ROOT/'results'/('math-'+side)
    manifest=json.loads((loc/'manifest.json').read_text())
    raw=(loc/'words.bin').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['words_sha256'] and sys.byteorder=='little'
    data=array.array('Q');data.frombytes(raw)
    return manifest,data
def classify(x,w):
    sign=1<<(w-1); m=x&(sign-1)
    mant=23 if w==32 else 52;inf=0x7f800000 if w==32 else 0x7ff0000000000000
    return 'nan' if m>inf else 'inf' if m==inf else 'zero' if m==0 else 'subnormal' if m<1<<mant else 'normal'
def ordered(x,w):
    mask=(1<<w)-1;return (mask^x) if x>>(w-1) else (1<<(w-1))+x
def main():
    hip,h=load('hip');cuda,c=load('cuda')
    assert hip['inputs']==cuda['inputs']
    assert [(o['row'],o['arity'],o['bits']) for o in hip['ops']]==[(o['row'],o['arity'],o['bits']) for o in cuda['ops']]
    records=[]
    for k,op in enumerate(hip['ops']):
        w=op['bits'];inputs=hip['inputs'][str(w)];n=len(inputs);arity=op['arity']
        assert len(h)==len(c)==len(hip['ops'])*n*n
        ids=range(0,n*n,n) if arity==1 else range(n*n)
        bins=Counter();examples={};max_ulp=0
        for j in ids:
            hx,cx=h[k*n*n+j],c[k*n*n+j]
            hc,cc=classify(hx,w),classify(cx,w)
            if hx==cx:reason='same_bits'
            elif hc==cc=='nan':reason='nan_encoding'
            elif hc==cc=='zero':reason='zero_sign'
            elif hc!=cc:reason='number_class'
            elif hc=='inf':reason='infinity_sign'
            else:reason='finite_bits'
            if reason=='finite_bits':max_ulp=max(max_ulp,abs(ordered(hx,w)-ordered(cx,w)))
            bins[reason]+=1
            if reason!='same_bits' and reason not in examples:
                a,b=divmod(j,n);z=(a+3*b+7)%n
                examples[reason]=dict(inputs=[hex(inputs[i]) for i in (a,b,z)[:arity]],hip=hex(hx),cuda=hex(cx))
        records.append(dict(row=op['row'],cuda=op['cuda'],hip=op['symbol'],bits=w,arity=arity,points=len(ids),
                            same_bits=bins['same_bits'],finite_bits=bins['finite_bits'],zero_sign=bins['zero_sign'],
                            number_class=bins['number_class'],infinity_sign=bins['infinity_sign'],nan_encoding=bins['nan_encoding'],
                            max_same_class_finite_ulp=max_ulp,examples=json.dumps(examples,separators=(',',':'))))
    with (ROOT/'math_results.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    print('operations',len(records),'points',sum(r['points'] for r in records))
    for cat in ['finite_bits','zero_sign','number_class','infinity_sign','nan_encoding']:
        active=[r['cuda'] for r in records if r[cat]]
        print(cat,len(active),active[:25])
if __name__=='__main__':main()
