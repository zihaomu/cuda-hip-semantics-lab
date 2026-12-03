"""Compare both device dumps; sign of zero matters, NaN payload does not."""
import argparse
import json
from pathlib import Path
import re

def read_rows(path):
    rows = {}
    for line in path.read_text().splitlines():
        if re.fullmatch(r"[0-9a-f]{8}( [0-9a-f]{8}){2}", line):
            x, y, value = (int(field, 16) for field in line.split())
            if (x, y) in rows:
                raise ValueError(f"duplicate input in {path}: {line}")
            rows[x, y] = value
    return rows

def nan(bits):
    return (bits & 0x7fffffff) > 0x7f800000

parser = argparse.ArgumentParser()
parser.add_argument("hip", type=Path)
parser.add_argument("cuda", type=Path)
args = parser.parse_args()
hip, cuda = read_rows(args.hip), read_rows(args.cuda)
if len(hip) != 56 or hip.keys() != cuda.keys():
    raise SystemExit("incomplete or different input sets")
exact = sum(hip[k] == cuda[k] for k in hip)
nan_only = sum(hip[k] != cuda[k] and nan(hip[k]) and nan(cuda[k]) for k in hip)
bad = [{"x": hex(x), "y": hex(y), "hip": hex(hip[x, y]), "cuda": hex(cuda[x, y])}
       for x, y in hip if hip[x, y] != cuda[x, y] and not (nan(hip[x, y]) and nan(cuda[x, y]))]
print(json.dumps(dict(inputs=len(hip), identical_bits=exact, different_nan_bits=nan_only,
                      mismatches=bad), indent=2))
raise SystemExit(bool(bad))
