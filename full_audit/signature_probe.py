"""Classify parameter/return types of the unambiguously resolved host functions."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent
sdk_path,out=map(Path,sys.argv[1:])
sdk=json.loads(sdk_path.read_text())
rows=list(csv.DictReader((ROOT/'official_rows.csv').open()))
code=r'''
#include <type_traits>
#include <cstdio>
#include <string>
template<class T> std::string kind(bool pointee=false) {
    if constexpr(std::is_const_v<T>)return "const "+kind<std::remove_const_t<T>>(pointee);
    else if constexpr(std::is_volatile_v<T>)return "volatile "+kind<std::remove_volatile_t<T>>(pointee);
    else if constexpr(std::is_pointer_v<T>)return "*"+kind<std::remove_pointer_t<T>>(true);
    else if constexpr(std::is_reference_v<T>)return "&"+kind<std::remove_reference_t<T>>(true);
    else if constexpr(std::is_void_v<T>)return "void";
    else if constexpr(std::is_function_v<T>)return "function";
    else if constexpr(std::is_same_v<T,bool>)return "bool";
    else if constexpr(std::is_enum_v<T>)return "enum"+std::to_string(sizeof(T));
    else if constexpr(std::is_integral_v<T>)return (std::is_signed_v<T>?"i":"u")+std::to_string(sizeof(T));
    else if constexpr(std::is_floating_point_v<T>)return "f"+std::to_string(sizeof(T));
    else return "aggregate"; // opaque records included; no recursive field-equivalence inference
}
template<class T> struct Shape;
template<class R,class... A> struct Shape<R(A...)> {
    static void emit(int row) {
        std::string sig=kind<R>()+"(";
        size_t i=0;((sig+=(i++?",":"")+kind<A>()),...);
        std::printf("%d\t%s)\t%s\n",row,sig.c_str(),__PRETTY_FUNCTION__);
    }
};
template<class R,class... A> struct Shape<R(A...) noexcept>: Shape<R(A...)>{};
'''
out.mkdir(parents=True,exist_ok=True)
result={}
for family,info in sdk['families'].items():
    ids=[(i,r[sdk['side']]) for i,r in enumerate(rows,1)
         if r['family']==family and 'function' in sdk['rows'].get(str(i),{})]
    if not ids:continue
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/'s.cpp';exe=Path(d)/'s'
        src.write_text(code+'\n'+''.join('#include "'+h+'"\n' for h in info['headers'])+'int main(){\n'+
                       ''.join(f'Shape<decltype({n})>::emit({i});\n' for i,n in ids)+'}\n')
        subprocess.run([*sdk['flags'],src,'-o',exe],check=True,timeout=120)
        for line in subprocess.check_output([exe],text=True,timeout=30).splitlines():
            i,shape,original=line.split('\t')
            result[i]=[shape,original]
(out/'signatures.json').write_text(json.dumps(dict(side=sdk['side'],rows=result,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    sdk_sha256=hashlib.sha256(sdk_path.read_bytes()).hexdigest()),separators=(',',':'))+'\n')
print(sdk['side'],len(result),flush=True)
