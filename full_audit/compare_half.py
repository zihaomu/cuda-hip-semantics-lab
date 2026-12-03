"""Compare packed binary16 lane-by-lane. One mismatching lane makes the vector differ."""
import array
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
def get(side):
    path=ROOT/'results'/('half-'+side)
    meta=json.loads((path/'manifest.json').read_text())
    b=gzip.decompress((path/'words.bin.gz').read_bytes())
    assert hashlib.sha256(b).hexdigest()==meta['raw_sha256'] and sys.byteorder=='little'
    v=array.array('I');v.frombytes(b)
    return meta,v
def category(a,b,w):
    if a==b:return 'same_bits'
    sign=1<<(w-1);ma=a&(sign-1);mb=b&(sign-1)
    inf=0x7c00 if w==16 else 0x7f800000
    if ma>inf and mb>inf:return 'nan_encoding'
    if ma==mb==0:return 'zero_sign'
    def cls(v):
        return 'nan' if v>inf else 'inf' if v==inf else 'zero' if not v else 'subnormal' if v<(1<<(10 if w==16 else 23)) else 'normal'
    return 'number_class' if cls(ma)!=cls(mb) else 'other_numeric'
def main():
    mh,h=get('hip');mc,c=get('cuda')
    assert mh['samples']==mc['samples']
    assert [o['row'] for o in mh['ops']]==[o['row'] for o in mc['ops']]
    records=[];base=0;samples=mh['samples'];n=len(samples)
    for o in mh['ops']:
        un=o['arity']==1;count=65536 if un else n*n
        bins=Counter();examples={}
        for j in range(count):
            a,b=h[base+j],c[base+j]
            if a==b:key='same_bits'
            elif o['result']=='int':key='other_numeric'
            elif o['result']=='v':
                lanes={category(a&65535,b&65535,16),category(a>>16,b>>16,16)}
                key=next(k for k in ['number_class','other_numeric','zero_sign','nan_encoding'] if k in lanes)
            else:key=category(a,b,32 if o['result']=='f32' else 16)
            bins[key]+=1
            if key!='same_bits' and key not in examples:
                ids=([j] if un else [samples[j//n],samples[j%n],samples[(j//n+3*(j%n)+7)%n]][:o['arity']])
                examples[key]={'low_lane_inputs':list(map(hex,ids)),'hip':hex(a),'cuda':hex(b)}
        records.append(dict(row=o['row'],cuda=o['cuda'],hip=o['symbol'],points=count,hip_portable_replacement=o['portable'],
                            **{k:bins[k] for k in ['same_bits','nan_encoding','zero_sign','number_class','other_numeric']},
                            examples=json.dumps(examples,separators=(',',':'))))
        base+=count
    assert base==len(h)==len(c)
    with (ROOT/'half_results.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    print('operations',len(records),'points',base)
    for k in ['nan_encoding','zero_sign','number_class','other_numeric']:
        print(k,sum(bool(r[k]) for r in records))
if __name__=='__main__':main()
