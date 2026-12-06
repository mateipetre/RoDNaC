#!/usr/bin/env python3
"""Prepare (do not submit) an isolated NARA v2.4 run excluding a prior pool."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import shlex


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def key(row):
    result = (row['id'], row['url'].split('#', 1)[0], row['text_hash'])
    if not all(isinstance(x, str) and x for x in result):
        raise ValueError('Missing id, URL or text_hash in previous pool')
    return result


def sha(data):
    return hashlib.sha256(data).hexdigest()


def patch_sampling(code):
    marker = "    q='''WITH r AS (SELECT *, row_number() OVER"
    where = 'FROM nara24_eligible WHERE length(text)>=100'
    dedup = "        if h in seen or r['id'] in ids or u in urls: continue"
    ret = '    return out\n\nclass Encoder:'
    for m in (marker, where, dedup, ret):
        if code.count(m) != 1:
            raise ValueError('Unexpected data.py structure; refusing to patch: '+m)
    extra = '''    # Parallel extension: frozen exclusions from the first experiment.
    import hashlib
    exclusion_path=Path(cfg['paths']['prior_pool_exclusions'])
    exclusion_bytes=exclusion_path.read_bytes()
    if hashlib.sha256(exclusion_bytes).hexdigest()!=cfg['prior_pool_exclusions_sha256']:
        raise RuntimeError('Previous pool exclusion manifest changed')
    prior=[json.loads(line) for line in exclusion_bytes.decode('utf-8').splitlines() if line.strip()]
    if not prior: raise RuntimeError('Empty previous pool exclusion manifest')
    prior_ids={x['id'] for x in prior}; prior_urls={x['url'] for x in prior}; prior_hashes={x['text_hash'] for x in prior}
    con.execute('CREATE TEMP TABLE nara24_prior_ids(id VARCHAR)')
    con.execute('CREATE TEMP TABLE nara24_prior_urls(url VARCHAR)')
    con.executemany('INSERT INTO nara24_prior_ids VALUES (?)', [(i,) for i in sorted(prior_ids)])
    con.executemany('INSERT INTO nara24_prior_urls VALUES (?)', [(u,) for u in sorted(prior_urls)])
    event('prior_pool_exclusions_loaded', count=len(prior), source_job=cfg['prior_job_id'])
'''
    code=code.replace(marker, extra+marker, 1)
    code=code.replace(where, "FROM nara24_eligible a WHERE NOT EXISTS (SELECT 1 FROM nara24_prior_ids p WHERE p.id=a.id) AND NOT EXISTS (SELECT 1 FROM nara24_prior_urls p WHERE p.url=split_part(a.url,'#',1)) AND length(text)>=100", 1)
    code=code.replace(dedup, "        if h in prior_hashes or r['id'] in prior_ids or u in prior_urls: continue\n"+dedup, 1)
    code=code.replace(ret, "    if any(r['id'] in prior_ids or r['url'].split('#',1)[0] in prior_urls or r['text_hash'] in prior_hashes for r in out): raise RuntimeError('Prior pool overlap detected')\n    event('parallel_pool_disjoint', count=len(out), prior_pool=len(prior))\n"+ret, 1)
    compile(code, 'nara/data.py', 'exec')
    return code


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',default='.')
    ap.add_argument('--run',help='First run directory; defaults to .nara24_latest')
    ap.add_argument('--dest',help='New project directory; must not exist')
    a=ap.parse_args()
    root=Path(a.root).resolve()
    run=Path(a.run or (root/'.nara24_latest').read_text().strip())
    if not run.is_absolute(): run=root/run
    run=run.resolve()
    jid=(run/'job_id.txt').read_text().strip()
    if not jid.isdigit(): raise ValueError('Invalid first job ID')
    dest=Path(a.dest).expanduser().resolve() if a.dest else root.parent/f'nara_v24_parallel_{jid}'
    if dest.exists() or dest==root or root in dest.parents:
        raise ValueError('Destination must be new and outside first project')
    cfg=json.loads((run/'config_snapshot.json').read_text())
    if not cfg.get('compact_wire') or not cfg.get('robust_production') or cfg.get('external_factchecks') is not False or cfg.get('production_smoke') is not False:
        raise ValueError('Expected reference-free NARA v2.4 production config')
    if len(cfg['models'])!=4: raise ValueError('Expected four models')
    pool=read_jsonl(run/'pool.jsonl'); order=read_jsonl(run/'article_order.jsonl')
    if not pool or not order: raise ValueError('First pool and article order must be complete')
    rows=sorted(set(map(key,pool)))
    if not set(map(key,order)).issubset(set(rows)): raise ValueError('First article order is not a subset of its pool')
    source=(root/'nara/data.py').read_text()
    patched=patch_sampling(source)
    corpus=Path(cfg['paths']['corpus']); tax=Path(cfg['paths']['taxonomy'])
    corpus=(root/corpus).resolve() if not corpus.is_absolute() else corpus.resolve()
    tax=(root/tax).resolve() if not tax.is_absolute() else tax.resolve()
    if not corpus.is_file() or not tax.is_file() or not (root/'.venv/bin/activate').is_file():
        raise ValueError('Missing shared corpus, taxonomy or virtual environment')
    # Verify live taxonomy against the snapshot used by the first experiment.
    if json.loads(tax.read_text())!=json.loads((run/'taxonomy_snapshot.json').read_text()):
        raise ValueError('Current taxonomy differs from first experiment snapshot')
    manifest=''.join(json.dumps(dict(zip(('id','url','text_hash'),r)),ensure_ascii=False,sort_keys=True)+'\n' for r in rows).encode()
    dest.mkdir(mode=0o700)
    try:
        for name in ('nara','slurm','tests'):
            shutil.copytree(root/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(root/'launch_nara24.sh',dest/'launch_nara24.sh')
        # Original unit tests load config.json, not the production template.
        legacy=json.loads((root/'config.json').read_text())
        legacy['paths']['output']='runs/LEGACY_CONFIG_DO_NOT_RUN'
        (dest/'config.json').write_text(json.dumps(legacy,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (dest/'.venv').symlink_to(root/'.venv',target_is_directory=True)
        (dest/'input').mkdir()
        (dest/'input/articles.parquet').symlink_to(corpus)
        shutil.copy2(run/'taxonomy_snapshot.json',dest/'input/taxonomy.json')
        (dest/'input/prior_pool_exclusions.jsonl').write_bytes(manifest)
        (dest/'nara/data.py').write_text(patched,encoding='utf-8')
        cfg['paths'].update(corpus='input/articles.parquet',taxonomy='input/taxonomy.json',output='runs/nara24_TEMPLATE_DO_NOT_RUN',prior_pool_exclusions='input/prior_pool_exclusions.jsonl')
        cfg['prior_pool_exclusions_sha256']=sha(manifest); cfg['prior_job_id']=jid; cfg['prior_run']=str(run)
        (dest/'config.nara24.template.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('Prepared independent project:',dest)
        print('First job:',jid,'| excluded pool:',len(rows),'| planned first articles:',len(order))
        print('No job submitted; original project and results unchanged.')
        print('cd '+shlex.quote(str(dest)))
    except BaseException:
        shutil.rmtree(dest)
        raise

if __name__=='__main__':
    main()
