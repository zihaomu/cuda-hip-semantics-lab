"""Build a project-relative GitHub Pages site, without publishing the audit tree."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

UI = Path(__file__).resolve().parent
ASSETS = ('data.js', 'data.en.js', 'cases.js', 'app.js', 'chips.js', 'style.css', 'logo.svg')
LANDING = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>CUDA → HIP · Semantics Lab</title>
  <meta name="description" content="Explore five CUDA to HIP porting experiments and 260 findings on two GPUs.">
  <link rel="alternate" hreflang="en" href="en/">
  <link rel="alternate" hreflang="zh-CN" href="zh/">
  <script>
    const lang = navigator.language.toLowerCase().startsWith('zh') ? 'zh' : 'en';
    location.replace(lang + '/' + location.search + location.hash);
  </script>
</head>
<body>
  <h1>CUDA → HIP · Semantics Lab</h1>
  <p><a href="en/">English</a> · <a href="zh/" lang="zh-CN">简体中文</a></p>
</body>
</html>
"""


def build(output):
    subprocess.run([sys.executable, str(UI / 'build_data.py'), '--check'], check=True)
    output.mkdir(parents=True, exist_ok=True)
    if any(f.name != '.git' for f in output.iterdir()):
        raise SystemExit('Choose an empty directory for the generated site.')
    (output / '.nojekyll').touch()
    (output / 'index.html').write_text(LANDING, encoding='utf-8')
    for filename in ASSETS:
        shutil.copyfile(UI / filename, output / filename)
    for lang, source, other, switch in [('en', 'en.html', 'index.html', 'zh'),
                                         ('zh', 'index.html', 'en.html', 'en')]:
        page = (UI / source).read_text(encoding='utf-8')
        page = page.replace('<html lang=', '<html data-pages lang=')
        page = page.replace(f'href="{other}"', f'href="../{switch}/"')
        suffix = '.zh-CN' if lang == 'zh' else ''
        page = page.replace(f'href="../full_audit/behavior_and_contract{suffix}.csv"', 'href="#index"')
        page = page.replace('</head>', '''  <link rel="alternate" hreflang="en" href="../en/">
  <link rel="alternate" hreflang="zh-CN" href="../zh/">
</head>''')
        for asset in ASSETS:
            digest = hashlib.sha256((output / asset).read_bytes()).hexdigest()[:12]
            page = page.replace(f'="{asset}"', f'="../{asset}?v={digest}"')
        folder = output / lang
        folder.mkdir()
        (folder / 'index.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    build(parser.parse_args().output)
