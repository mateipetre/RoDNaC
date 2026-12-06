#!/usr/bin/env python3
"""Recalculate human evaluation from the four private JSONL files."""
import argparse, subprocess, sys, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--e01',type=Path,default=ROOT/'private/E01.jsonl');p.add_argument('--e02',type=Path,default=ROOT/'private/E02.jsonl');p.add_argument('--input',type=Path,default=ROOT/'private/input.jsonl');p.add_argument('--key',type=Path,default=ROOT/'private/key.jsonl');p.add_argument('--out',type=Path,default=ROOT/'private/human_recomputed');a=p.parse_args()
    for path in (a.e01,a.e02,a.input,a.key):
        if not path.is_file():p.error(f'Missing: {path}. See README.md.')
    expected='2bba3fbd85752f2251d1c1ddf3168c1bb7140898d7343288bcd5b4ad780dfc5a'
    if hashlib.sha256(a.input.read_bytes()).hexdigest()!=expected:p.error('Wrong input JSONL: fingerprint does not match these evaluations.')
    for script in ('rodnac_human_metrics.py','rodnac_human_coverage.py'):
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),str(a.e01),str(a.e02),'--input',str(a.input),'--key',str(a.key),'--out',str(a.out)],check=True)
    files=sorted((ROOT/'data/human_snapshot').glob('*'))
    mismatches=[x.name for x in files if not (a.out/x.name).is_file() or x.read_text(encoding='utf-8-sig')!=(a.out/x.name).read_text(encoding='utf-8-sig')]
    if mismatches:raise SystemExit('Differences against frozen aggregate snapshot: '+', '.join(mismatches))
    print('OK: all',len(files),'aggregate files match frozen snapshot (line endings normalised).')
    print('Private output:',a.out)
if __name__=='__main__':main()
