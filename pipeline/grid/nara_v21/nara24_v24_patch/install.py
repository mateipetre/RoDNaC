#!/usr/bin/env python3
import argparse, datetime, hashlib, json, os, shutil, tempfile
from pathlib import Path

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');args=p.parse_args();root=Path(args.root).resolve(); package=Path(__file__).resolve().parent
    manifest=json.loads((package/'manifest.json').read_text()); changes=[]; mismatches=[]
    for r in manifest:
        dst=root/r['path']; src=package/'payload'/r['path']
        if sha(src)!=r['patched_sha256']: raise SystemExit('Corrupt patch payload: '+r['path'])
        if dst.exists() and sha(dst)==r['patched_sha256']: continue
        actual=sha(dst) if dst.is_file() else None
        if actual!=r['original_sha256'] or (dst.exists() and not dst.is_file()): mismatches.append(r['path']); continue
        changes.append((src,dst,r['path']))
    if mismatches: raise SystemExit('Source differs from supplied job 315673 archive; no changes made: '+', '.join(mismatches))
    if not changes: print('NARA v2.4 already installed.'); return
    backup=root/'backups'/('before_nara24_v24_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')); backup.mkdir(parents=True,exist_ok=False)
    for src,dst,rel in changes:
        if dst.exists(): (backup/rel).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,backup/rel)
    (backup/'installation_manifest.json').write_text(json.dumps(manifest,indent=2))
    installed=[]
    try:
        for src,dst,rel in changes:
            dst.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(prefix='.nara24_patch_',dir=dst.parent);os.close(fd);tmp=Path(tmp)
            try:
                shutil.copyfile(src,tmp)
                if dst.exists(): os.chmod(tmp,dst.stat().st_mode & 0o777)
                os.replace(tmp,dst);installed.append((dst,rel))
            finally: tmp.unlink(missing_ok=True)
    except BaseException:
        for dst,rel in reversed(installed):
            if (backup/rel).exists(): shutil.copy2(backup/rel,dst)
            else: dst.unlink(missing_ok=True)
        raise
    print('SUCCESS: NARA v2.4 robust 24h profile installed.')
    print('Backup:',backup)
    print('Run: python -m unittest discover -s tests -v')
if __name__=='__main__':main()
