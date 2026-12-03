"""Locate exact identifiers in the installed vendor headers. Lexical hits are not support claims."""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

BASE=Path(__file__).resolve().parent
side,root,out=sys.argv[1:]
root=Path(root)
rows=list(csv.DictReader((BASE/'official_rows.csv').open()))
wanted={r[side] for r in rows if re.fullmatch(r'[A-Za-z_]\w*',r[side])}
paths=[]
if side=='hip':
    for dir in ('hip','hipblas','hipblaslt','hipsparse','hipsolver','hiprand','hipfft','hiptensor','hipcub'):
        paths+=list((root/dir).rglob('*'))
    paths+=list(root.glob('*hip*'))
    paths+=list(Path('/opt/rocm/core-10.1').glob('lib/llvm/lib/clang/*/include/*hip*'))
else:
    paths+=list(root.glob('*'))+list((root/'crt').glob('*'))+list((root/'cccl/cub').rglob('*'))
    paths+=list(Path('/usr/local/cuda/include').glob('cutensor/**/*.h'))
token=re.compile(r'\b[A-Za-z_]\w*\b')
comments=re.compile(rb'/\*.*?\*/|//[^\n]*',re.S)
def blank(match):return b'\n'*match.group().count(b'\n')+b' '
best={};files={};rank={'macro':4,'prototype_or_call':3,'token':1}
for path in sorted(set(paths)):
    if not path.is_file() or path.suffix not in {'.h','.hpp','.cuh','.inl'}:continue
    raw=path.read_bytes()
    body=comments.sub(blank,raw).decode(errors='replace')
    for line_num,line in enumerate(body.splitlines(),1):
        for n in wanted.intersection(token.findall(line)):
            if re.search(r'^\s*#\s*(?:define)\s+'+n+r'\b',line):
                kind='macro'
            elif re.search(r'\b'+n+r'\s*\(',line):
                kind='prototype_or_call'
            else: kind='token'
            if n in best and rank[best[n][2]]>=rank[kind]:continue
            best[n]=(str(path),line_num,kind)
    files[str(path)]=hashlib.sha256(raw).hexdigest()
Path(out).write_text(json.dumps(dict(side=side,searched_headers=files,hits=best,
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),separators=(',',':'))+'\n')
print(side,len(files),'headers',len(best),'unique names')
