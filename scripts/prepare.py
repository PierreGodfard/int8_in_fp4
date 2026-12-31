"""Prepare isolated serving trees. No parameters, tokenizer or model are downloaded."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ENGINES = ('fp4', 'previous', 'native', 'pilot-attn', 'pilot-536', 'pilot-537')

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check(name):
    if name not in ENGINES:
        raise ValueError(f'Unknown engine {name}')
    base = ROOT / 'src' / ('native' if name == 'native' else 'fp4')
    overlay = ROOT / 'src' / name
    meta = json.loads((overlay / 'variant517.json').read_text())
    for path, expected in meta['files'].items():
        source = overlay / path
        if not source.is_file():
            source = base / path
        if digest(source) != expected:
            raise ValueError(f'{name} has unexpected source bytes in {path}')
    return base, overlay, meta

def prepare(name, dest, tokenizer, arch):
    base, overlay, meta = check(name)
    dest.mkdir(parents=True)
    for path in list(meta['files']) + ['variant517.json']:
        source = overlay / path
        if not source.is_file():
            source = base / path
        (dest/path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest/path)
    for adapter in ('fixed.py', 'cached.py'):
        shutil.copy2(ROOT / 'bench' / adapter, dest/adapter)
    if tokenizer is not None:
        (dest/'tokenizer').symlink_to(tokenizer.resolve(strict=True), target_is_directory=True)
    if arch:
        subprocess.run(['nvcc','-O3','-arch='+arch,'-shared','-Xcompiler','-fPIC',
                        'selector.cu','-o','liblaw_a.so'], cwd=dest, check=True)

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='Verify all snapshots without building')
    p.add_argument('--output',type=Path)
    p.add_argument('--tokenizer',type=Path)
    p.add_argument('--arch',choices=['sm_103','sm_100'])
    p.add_argument('--engine',choices=ENGINES,default='fp4')
    a=p.parse_args()
    if a.check:
        for name in ENGINES:
            print(name, len(check(name)[-1]['files']), 'files verified')
    else:
        if not (a.output and a.tokenizer and a.arch):
            p.error('Building requires --arch, --output and --tokenizer')
        prepare(a.engine,a.output,a.tokenizer,a.arch)
