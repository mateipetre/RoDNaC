#!/usr/bin/env python3
"""NARA24: no external reference set, no automatic veracity judgments.
Apply to NARA24 with production smoke disabled. Backup all changed files.
"""
import argparse, datetime, json, shutil, textwrap, re, subprocess
from pathlib import Path
MARK = '# NARA24 reference-free production v2.3'

def replace(s, old, new):
    if s.count(old)!=1: raise RuntimeError(f'Unexpected code structure: {old[:150]!r}; no changes written')
    return s.replace(old,new,1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); a=ap.parse_args(); root=Path(a.root).resolve()
    names=['nara/data.py','nara/run.py','nara/report.py','launch_nara24.sh','nara/monitor24.py','config.nara24.template.json']
    files={p:(root/p).read_text(encoding='utf-8') for p in names}
    cfg=json.loads(files[names[-1]])
    if cfg.get('profile')!='nara24' or cfg.get('production_smoke') is not False: raise SystemExit('Expected NARA24 with production_smoke=false.')
    if cfg.get('external_factchecks') is False and all(MARK in files[p] for p in names[:-1]):
        print('Already patched.'); return
    if any(MARK in files[p] for p in names[:-1]): raise SystemExit('Partial patch detected; restore backups first.')
    # Do not call alignment code or read reference file in no-reference mode.
    d=files['nara/data.py']
    start=d.index('    q=enc.full([f[\'claim_ro\'] for f in facts]);')
    end=d.index('    bins=defaultdict(list)',start)
    old=d[start:end]
    new='''    # NARA24 reference-free production v2.3
    if not cfg.get('external_factchecks',True):
        matches={}; candidates=[]
        writej(root/'factcheck_alignment_audit.json',{'status':'not_run','reason':'external references excluded','reference_records':0,'aligned_articles':None})
        event('factcheck_alignment_skipped',reason='external references excluded')
    else:
'''+textwrap.indent(old,'    ')
    d=d[:start]+new+d[end:]
    # Protect helper against accidental empty-reference verification.
    d=replace(d,'def prepare_verification(cfg,root,claims,facts,enc):\n',"def prepare_verification(cfg,root,claims,facts,enc):\n    if not cfg.get('external_factchecks',True): raise RuntimeError('External verification disabled: do not generate unsupported verdicts')\n")
    files['nara/data.py']=d
    r=files['nara/run.py']
    r=replace(r,"facts=load_factchecks(cfg['paths']['factchecks'],cfg); store.freeze", "facts=load_factchecks(cfg['paths']['factchecks'],cfg) if cfg.get('external_factchecks',True) else []; store.freeze")
    r=replace(r,"    start_wall=args.started_at or time.time();", "    # NARA24 reference-free production v2.3\n    if not cfg.get('external_factchecks',True):\n        event('external_factchecks_disabled',reason='unvalidated reference set excluded')\n        writej(root/'verification_status.json',{'status':'not_run','reason':'no independently validated external reference set','automatic_veracity_metrics':False})\n    start_wall=args.started_at or time.time();")
    start=r.index('        enc=Encoder(cfg)\n        if (root/\'verification_items.jsonl\').exists():')
    end=r.index('        enc=Encoder(cfg)\n        if (root/\'narrative_items.jsonl\').exists():', start)
    old=r[start:end]
    # gc and torch required even when skipping verify.
    new='''        import torch, gc
        if not cfg.get('external_factchecks',True):
            vr=[]
            event('verification_skipped',reason='no validated external evidence; all extracted claims remain unverified')
        else:
'''+textwrap.indent(old,'    ')
    r=r[:start]+new+r[end:]
    r=replace(r,"writej(root/'compute_status.json',{'status':'compute_finished','human_validation':'pending'})", "writej(root/'compute_status.json',{'status':'compute_finished','human_validation':'pending','external_verification':'enabled' if cfg.get('external_factchecks',True) else 'not_run'})")
    files['nara/run.py']=r
    p=files['nara/report.py']
    p=replace(p,"    if all((root/f'closed_{s}_items.json').exists() for s in stages) and not (root/'human'/'private_key.jsonl').exists(): human_export(allrows,cfg,root)", "    # NARA24 reference-free production v2.3\n    required_stages=stages if cfg.get('external_factchecks',True) else ('claim','narrative')\n    if all((root/f'closed_{s}_items.json').exists() for s in required_stages) and not (root/'human'/'private_key.jsonl').exists(): human_export(allrows,cfg,root)")
    p=replace(p,"    for stage,n in [('claim',cfg['human_articles']),('verify',cfg['human_claims']),('narrative',cfg['human_clusters'])]:", "    plan=[('claim',cfg['human_articles']),('narrative',cfg['human_clusters'])]\n    if cfg.get('external_factchecks',True): plan.insert(1,('verify',cfg['human_claims']))\n    for stage,n in plan:")
    p=replace(p,"'human_validation':'not implied by structural validity'", "'human_validation':'not implied by structural validity','external_verification':'enabled' if cfg.get('external_factchecks',True) else 'not_run','automatic_veracity_metrics_available':bool(cfg.get('external_factchecks',True) and (root/'verification_gold_private.jsonl').exists())")
    files['nara/report.py']=p
    l=files['launch_nara24.sh']
    l=replace(l,"    if cfg['min_factchecks']<50: raise SystemExit('Production needs >=50 curated factchecks')\n    facts=load_factchecks(cfg['paths']['factchecks'],cfg)","    # NARA24 reference-free production v2.3\n    if cfg.get('external_factchecks',True):\n        if cfg['min_factchecks']<50: raise SystemExit('Production needs >=50 curated factchecks')\n        facts=load_factchecks(cfg['paths']['factchecks'],cfg)\n    else:\n        facts=[]")
    l=replace(l,"    print('Curated reference records structurally validated:',len(facts))\n    print('Human review and reference accuracy must have been confirmed independently.')", "    if cfg.get('external_factchecks',True):\n        print('Curated reference records structurally validated:',len(facts))\n        print('Human review and reference accuracy must have been confirmed independently.')\n    else:\n        print('External factchecks disabled: claim and narrative annotation only; no automatic veracity metrics.')")
    files['launch_nara24.sh']=l
    m=files['nara/monitor24.py']
    m=replace(m,"    sm=path/'smoke_results.jsonl'", "    # NARA24 reference-free production v2.3\n    config=path/'config.json'\n    if config.exists():\n        try:\n            c=json.loads(config.read_text())\n            if c.get('external_factchecks') is False: print('EXTERNAL VERIFICATION: disabled / not assessed')\n            if c.get('production_smoke') is False and not (path/'smoke_results.jsonl').exists(): print('PRODUCTION SMOKE: skipped by config')\n        except (OSError,ValueError): pass\n    sm=path/'smoke_results.jsonl'")
    files['nara/monitor24.py']=m
    cfg.update(external_factchecks=False,min_factchecks=0,min_aligned_articles=0,verification_items=0,verify_stage_hours=0,claim_stage_hours=14,narrative_stage_hours=5,human_claims=0)
    # Keep original file untouched. Config explicitly has no reference input.
    cfg['paths']['factchecks']=None
    files['config.nara24.template.json']=json.dumps(cfg,ensure_ascii=False,indent=2)+'\n'
    for name in names:
        if name.endswith('.py'): compile(files[name],name,'exec')
    subprocess.run(['bash','-n'],input=files['launch_nara24.sh'],text=True,check=True)
    # Existing validator ensures narratives cannot claim verified status without evidence.
    backend=(root/'nara/backend.py').read_text(encoding='utf-8')
    if "raise ValueError('no external factual support')" not in backend: raise RuntimeError('Expected strict narrative factual support validator not found.')
    backup=root/'backups'/('before_reference_free_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for name in names:
        dest=backup/name; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(root/name,dest)
    for name in names:
        dest=root/name; dest.write_text(files[name],encoding='utf-8')
    print('SUCCESS: reference-free NARA24 enabled. External verification skipped, not scored.')
    print('Original references untouched. Claim/narrative validators, model settings and watch preserved.')
    print('Backup:',backup)
    print('Claim hours:',cfg['claim_stage_hours'],'Narrative hours:',cfg['narrative_stage_hours'],'Internal wall hours:',cfg['wall_hours'])
if __name__=='__main__': main()
