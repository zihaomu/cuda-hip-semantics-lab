"""Index symbol-attached SDK comments without redistributing the manuals.

Associate a comment with its following declaration or its single enumerator. Ignore
nearby uses, function bodies, generic tutorial examples, and unattached prose.
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
side, header_manifest, destination = sys.argv[1:]
catalog = list(csv.DictReader((root / 'official_rows.csv').open()))
names = {row[side] for row in catalog if row[side]}
headers = json.loads(Path(header_manifest).read_text())['searched_headers']
token = re.compile(r'\b[A-Za-z_]\w*\b')
blocks = re.compile(r'/\*\*[!<]?(.*?)\*/|/\*!(.*?)\*/|((?:^[ \t]*///[^\n]*(?:\n|$))+)', re.S | re.M)
definition = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
enum_comment = re.compile(r'^[ \t]*(\w+)(?:[ \t]*=[^,;\n]+)?[ \t]*,?[ \t]*(?:///<?|//!<?|/\*\*<|/\*!<)\s*(.+?)\s*(?:\*/)?$', re.M)
themes = {
    'ignored': r'\bignored\b|\bhas no effect\b',
    'unavailable': r'not (?:yet )?(?:implemented|supported)|\bunsupported\b',
    'visibility': r'memory fence|system.scope|host visib',
    'ordering': r'order(?:ing|ed)|synchron(?:ous|ize)|asynchronous',
    'reproducibility': r'reproducib|deterministi|not guaranteed',
    'special_value': r'\bnan\b|\binfinity\b|signed zero|denormal|subnormal',
    'workspace': r'workspace|work space|scratch buffer',
    'allocation': r'page.locked|pageable|pinned|managed memory',
    'alignment': r'alignment|must be aligned',
    'rounding': r'rounding|round.to.',
}
# Compare wording conservatively. An exact match after whitespace and symbol substitution
# means the extracted comments match, including parameter and return-value descriptions.
mapped = {}
for idx, row in enumerate(catalog):
    if row['hip']:
        mapped.setdefault(row[side], row['hip'].lower())
def sha(data):
    return hashlib.sha256(data).hexdigest()
found = {}
def record(name, raw, path, line, form):
    body = ' '.join(re.sub(r'^\s*(?:///|\*)\s?', '', raw, flags=re.M).split())
    if len(body) < 12 or len(body) > 70000:
        return
    normalized = token.sub(lambda m: mapped.get(m.group(), m.group().lower()), body)
    norm_words = ' '.join(re.findall(r'[a-z0-9_]+', normalized))
    rank = (form == 'declaration', len(body))
    if name in found and tuple(found[name]['rank']) >= rank:
        return
    found[name] = dict(file=str(path), line=line, rank=rank, form=form,
                       comment_sha256=sha(body.encode()), normalized_sha256=sha(norm_words.encode()),
                       topics=[k for k, pat in themes.items() if re.search(pat, body, re.I)])
for filename, checksum in headers.items():
    path = Path(filename)
    raw = path.read_bytes()
    assert sha(raw) == checksum
    text = raw.decode(errors='replace')
    for m in enum_comment.finditer(text):
        if m[1] in names:
            record(m[1], m[2], path, text.count('\n', 0, m.start()) + 1, 'enumerator')
    for m in blocks.finditer(text):
        first = m.start()
        if text[text.rfind('\n', 0, first)+1:first].strip() or text[first:first+4] in ('/**<','/*!<'):
            continue
        tail = text[m.end():m.end()+2200]
        pre = re.split(r';|\{|/\*|//|^\s*#(?:if|endif|define)', tail, maxsplit=1, flags=re.M)[0]
        seen = set(definition.findall(pre.split('(', 1)[0] + '(')) & names if '(' in pre else set()
        if not seen:
            before = pre.partition('(')[0]
            seen = (set(token.findall(before)) & names) if re.search(r'\b(?:struct|enum|class)\s+\w+\s*$', before) else set()
        if len(seen) == 1:
            name = seen.pop()
            descriptor = m[1] or m[2] or m[3]
            record(name, descriptor, path, text.count('\n', 0, first)+1, 'declaration')
Path(destination).write_text(json.dumps(dict(side=side, script_sha256=sha(Path(__file__).read_bytes()),
    headers_manifest_sha256=sha(Path(header_manifest).read_bytes()), rows=found), separators=(',', ':'))+'\n')
print(side, len(found), 'names with attached SDK comments')
