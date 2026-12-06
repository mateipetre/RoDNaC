#!/usr/bin/env python3
"""Install the 24h profile in an existing NARA v2.1 tree; guarded, backup before writes."""
import argparse, datetime, json, re, shutil, sys
from pathlib import Path

MARK='# NARA24 profile v2.2'

def replace_once(s, old, new):
    if s.count(old)!=1: raise RuntimeError(f'Unexpected code structure: {old[:110]!r}; no changes written')
    return s.replace(old,new,1)

def patch(root):
    files={p:(root/p).read_text(encoding='utf-8') for p in ['nara/backend.py','nara/run.py','nara/data.py','nara/prompts.py','nara/smoke.py']}
    if any(MARK in s for s in files.values()): raise RuntimeError('NARA24 marker already present; do not install twice')
    b=files['nara/backend.py']
    b=replace_once(b,"            t=time.monotonic(); raw=None; response={}; status='failed'", "            # NARA24 profile v2.2: identical retry policy across all conditions.\n            retry_temperature=cfg.get('retry_temperature',0.0) if k>1 else 0.0\n            retry_seed=cfg['seed']+k-1 if k>1 and cfg.get('retry_temperature',0.0)>0 else cfg['seed']\n            t=time.monotonic(); raw=None; response={}; status='failed'")
    b=replace_once(b,"'temperature':0,'top_p':1,'seed':cfg['seed']", "'temperature':retry_temperature,'top_p':1,'seed':retry_seed")
    b=replace_once(b,"stage=stage,attempt=k,status=status,error=error,prompt_utf8_bytes=", "stage=stage,attempt=k,temperature=retry_temperature,seed=retry_seed,status=status,error=error,prompt_utf8_bytes=")
    files['nara/backend.py']=b
    p=files['nara/prompts.py']
    if '# NARA prompt clarification v2.1a' not in p:
        extra='''# NARA24 profile v2.2: shared clarifications, not additional demonstrations.
INSTRUCTIONS['claim'] += """ Parcurge întregul segment, inclusiv începutul, mijlocul și finalul. Extrage separat afirmațiile factuale explicite chiar dacă sunt fictive sau neconfirmate. Prioritatea verificării nu este un filtru de extragere. Verifică dacă ai omis afirmații distincte."""
INSTRUCTIONS['narrative'] += """ Evaluează existența interpretării comune independent de taxonomie. Afirmațiile pot descrie manifestări diferite ale aceleiași interpretări; un topic comun nu este suficient. Pentru mapped lista taxonomy_mapping trebuie să conțină cel puțin o etichetă aplicabilă exact. Pentru unmapped sau out_of_scope lista trebuie să fie []. Other nu este o etichetă generică. Lipsa unei etichete nu înseamnă lipsa narațiunii."""

'''
        p=replace_once(p,'def cexample(',extra+'def cexample(')
    files['nara/prompts.py']=p
    d=files['nara/data.py']
    # Preserve the existing full-corpus audit, metadata and source-year changes.
    anchor="    q='''WITH r AS ("
    extra='''    # NARA24 profile v2.2: separate reference documents from sampling.
    excluded_urls=sorted({u.split('#')[0] for f in facts for u in (f['factcheck_url'],f['evidence_url'])})
    con.execute('CREATE TEMP TABLE nara24_reference_urls(url VARCHAR)')
    if excluded_urls:
        con.executemany('INSERT INTO nara24_reference_urls VALUES (?)',[(u,) for u in excluded_urls])
    con.execute("""CREATE VIEW nara24_eligible AS SELECT * FROM articles a
        WHERE lower(coalesce(a.source_group,'')) <> 'factcheck'
          AND NOT regexp_matches(lower(coalesce(a.domain,'')), '(^|[.])(factual[.]ro|veridica[.]ro|misreport[.]ro)$')
          AND NOT EXISTS (SELECT 1 FROM nara24_reference_urls e WHERE split_part(a.url,'#',1)=e.url)""")
'''
    d=replace_once(d,anchor,extra+anchor)
    d,n=re.subn(r'FROM (?:eligible_articles|articles) WHERE length\(text\)>=100','FROM nara24_eligible WHERE length(text)>=100',d)
    if n!=1: raise RuntimeError('Unexpected sampling query')
    d,n=re.subn(r'SELECT \* FROM (?:eligible_articles|articles) WHERE split_part\(url','SELECT * FROM nara24_eligible WHERE split_part(url',d)
    if n!=1: raise RuntimeError('Unexpected exact URL query')
    # Keep source year if previous patch exists; add it to original otherwise.
    if "source_year" not in d:
        d=replace_once(d,"title=col('title')", "title=col('title'); year=col('year')")
        d=replace_once(d,'AS publication_date, cast({title}', 'AS publication_date, try_cast({year} AS INTEGER) AS source_year, cast({title}')
        d=replace_once(d,"coalesce(substr(publication_date,1,4),'undated')", "coalesce(cast(source_year AS VARCHAR),substr(publication_date,1,4),'unknown_year')")
    files['nara/data.py']=d
    r=files['nara/run.py']
    # Save state even when preflight/preparation fails; wrapper marks failures outside main try.
    r=replace_once(r,"    if (root/'article_order.jsonl').exists(): articles=readjl(root/'article_order.jsonl')", "    # NARA24 profile v2.2: run GPU checks before the expensive preparation.\n    if cfg.get('profile')=='nara24':\n        event('preflight_start')\n        from .smoke import smoke\n        premeta=metadata(cfg)\n        smoke(cfg,tax,premeta,root)\n        event('preflight_passed')\n        if time.monotonic()>=overall-3600: raise RuntimeError('Insufficient time after preflight')\n    event('benchmark_preparation_start')\n    if (root/'article_order.jsonl').exists(): articles=readjl(root/'article_order.jsonl')")
    r=replace_once(r,"    store.freeze('article_order_hash',digest(articles))", "    store.freeze('article_order_hash',digest(articles))\n    event('benchmark_preparation_done',articles=len(articles))")
    r=replace_once(r,"        export(store,cfg,root)\n        from .topics import topics", "        event('reporting_start')\n        export(store,cfg,root)\n        event('topic_stage_start')\n        from .topics import topics")
    # Export eligible 200 before the cumulative quality gate (still mark any failed run incomplete).
    old="""        if stage=='claim' and cfg.get('paths',{}).get('output'):
            from .report import early_human_export
            early_human_export(closed,cfg,Path(cfg['paths']['output']))
"""
    r=replace_once(r,old,'')
    r=replace_once(r,"        for model in cfg['models']:\n            for v in VARIANTS:",old+"        for model in cfg['models']:\n            for v in VARIANTS:")
    # Per-stage block deadlines: keep existing conservative forecast; one full pilot block (12).
    files['nara/run.py']=r
    s=files['nara/smoke.py']
    # Audit each completed canary immediately, even when a later one throws.
    s=replace_once(s,'    b=Backend(cfg,tax,meta); records=[]','    # NARA24 profile v2.2: persist every canary as it completes.\n    import threading\n    b=Backend(cfg,tax,meta); records=[]; lock=threading.Lock()\n    writejl(root/\'smoke_results.jsonl\',[])')
    s=replace_once(s,"                    event('canary',model=model,variant=v,stage=stage,valid=valid,semantic=semantic,gpu=gpu)","                    with lock:\n                        records.append(rows[-1]); writejl(root/'smoke_results.jsonl',records)\n                    event('canary',model=model,variant=v,stage=stage,valid=valid,semantic=semantic,gpu=gpu)")
    s=replace_once(s,'        for f in futures: records.extend(f.result())','        for f in futures: f.result()')
    files['nara/smoke.py']=s
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8'))
    if len(cfg.get('models',[]))!=4 or len(set(cfg['models']))!=4 or len(cfg.get('ports',[]))!=2: raise RuntimeError('Expected four distinct models and two servers')
    if cfg.get('min_factchecks',0)<50 or cfg.get('min_aligned_articles',0)<25: raise RuntimeError('Restore production factcheck thresholds in config.json first; never use smoke config for production')
    cfg.update(profile='nara24',wall_hours=23.5,gpu_hours_budget=48,claim_stage_hours=12,verify_stage_hours=3,narrative_stage_hours=4,pilot_articles=12,block_size=12,min_articles=48,target_articles=300,verification_items=100,narrative_items=50,human_articles=25,human_claims=50,human_clusters=20,early_human_articles=25,topic_sample=1000,parallel_requests_per_gpu=4,max_attempts=3,retry_temperature=.15)
    cfg['columns']['year']='year'
    cfg['paths']['output']='runs/nara24_TEMPLATE_DO_NOT_RUN'
    if 'smoke' in cfg['paths']['factchecks'].lower(): raise RuntimeError('Production config references smoke factchecks')
    for p,s in files.items(): compile(s,str(root/p),'exec')
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    backup=root/'backups'/('before_nara24_'+stamp); backup.mkdir(parents=True)
    for p in files:
        dst=backup/p; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(root/p,dst)
    shutil.copy2(root/'config.json',backup/'config.json')
    for p,s in files.items(): (root/p).write_text(s,encoding='utf-8')
    (root/'config.nara24.template.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    kit=Path(__file__).resolve().parent
    for src,dest in [('launch_nara24.sh','launch_nara24.sh'),('run_nara24.sbatch','slurm/run_nara24.sbatch'),('monitor24.py','nara/monitor24.py')]:
        shutil.copy2(kit/src,root/dest)
    print('Installed profile; backup:',backup)
    print('Original config.json preserved. Use launch_nara24.sh; never run template directly.')

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--root',default='.'); args=a.parse_args(); patch(Path(args.root).resolve())
