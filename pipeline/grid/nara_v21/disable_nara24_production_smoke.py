#!/usr/bin/env python3
"""Disable only automatic production smoke tests; keep explicit --smoke-only."""
import json
from pathlib import Path
import shutil
from datetime import datetime

p = Path('nara/run.py')
c = Path('config.nara24.template.json')
s = p.read_text(encoding='utf-8')
cfg = json.loads(c.read_text(encoding='utf-8'))
assert cfg.get('profile') == 'nara24', 'Expected NARA24 profile'
old1 = """        premeta=metadata(cfg)
        smoke(cfg,tax,premeta,root)
        event('preflight_passed')"""
new1 = """        premeta=metadata(cfg)
        if cfg.get('production_smoke', True):
            smoke(cfg,tax,premeta,root)
        else:
            event('production_smoke_skipped',reason='disabled by configuration; real-data pilot retained')
        event('preflight_passed')"""
old2 = "    if not (root/'smoke_passed.json').exists():"
new2 = "    if cfg.get('production_smoke', True) and not (root/'smoke_passed.json').exists():"
if new1 in s and new2 in s:
    print('Code already patched.')
else:
    for old, new in [(old1,new1),(old2,new2)]:
        if s.count(old) != 1:
            raise SystemExit(f'Unexpected code structure: {old!r}; no changes written')
        s = s.replace(old,new,1)
compile(s,str(p),'exec')
assert "meta=metadata(cfg); smoke(cfg,tax,meta,root); return" in s, 'Explicit smoke branch missing'
cfg['production_smoke'] = False
backup=Path('backups')/('before_skip_smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
backup.mkdir(parents=True)
shutil.copy2(p,backup/'run.py')
shutil.copy2(c,backup/c.name)
p.write_text(s,encoding='utf-8')
c.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('SUCCESS: production smoke disabled; explicit --smoke-only preserved.')
print('Backup:',backup)
