#!/usr/bin/env python3
"""Prepare an isolated NARA v2.4 extension excluding all explicitly specified prior pools."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import shlex
import re
import unicodedata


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
    event('prior_pool_exclusions_loaded', count=len(prior), source_jobs=cfg['prior_job_ids'])
'''
    code=code.replace(marker, extra+marker, 1)
    code=code.replace(where, "FROM nara24_eligible a WHERE NOT EXISTS (SELECT 1 FROM nara24_prior_ids p WHERE p.id=a.id) AND NOT EXISTS (SELECT 1 FROM nara24_prior_urls p WHERE p.url=split_part(a.url,'#',1)) AND length(text)>=100", 1)
    code=code.replace(dedup, "        if h in prior_hashes or r['id'] in prior_ids or u in prior_urls: continue\n"+dedup, 1)
    code=code.replace(ret, "    if any(r['id'] in prior_ids or r['url'].split('#',1)[0] in prior_urls or r['text_hash'] in prior_hashes for r in out): raise RuntimeError('Prior pool overlap detected')\n    event('parallel_pool_disjoint', count=len(out), prior_pool=len(prior))\n"+ret, 1)
    compile(code, 'nara/data.py', 'exec')
    return code


def locate(project, job):
    if not job.isdigit(): raise ValueError('Invalid job ID: '+job)
    project=Path(project).expanduser().resolve()
    hits=[p.parent for p in (project/'runs').glob('*/job_id.txt') if p.read_text().strip()==job]
    if len(hits)!=1: raise ValueError(f'Expected exactly one run for {job} in {project}; got {len(hits)}')
    return project,hits[0]


def experimental_config(cfg):
    return {k:v for k,v in cfg.items() if k!='paths' and not k.startswith('prior_')}


def norm_hash(text):
    return sha(' '.join(unicodedata.normalize('NFC',text).translate(str.maketrans('şţŞŢ','șțȘȚ')).split()).casefold().encode())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',required=True,help='Unmodified v2.4 original project')
    ap.add_argument('--prior',nargs=2,action='append',required=True,metavar=('PROJECT','JOB'),help='Repeat for every prior experiment, first original project')
    ap.add_argument('--dest',required=True)
    ap.add_argument('--node',help='Optional specific H100 node; otherwise scheduler chooses')
    a=ap.parse_args()
    root=Path(a.root).expanduser().resolve(); dest=Path(a.dest).expanduser().resolve()
    if dest.exists() or dest==root or root in dest.parents: raise ValueError('Destination must be new and outside original project')
    if len(a.prior)<2: raise ValueError('Specify at least two prior experiments')
    if a.node and not re.fullmatch(r'dgxh100-precis-wn[0-9]+',a.node): raise ValueError('Expected H100 node name')
    jobs=[j for _,j in a.prior]
    if len(set(jobs))!=len(jobs): raise ValueError('Duplicate prior job ID')
    projects_runs=[locate(p,j) for p,j in a.prior]
    if projects_runs[0][0]!=root: raise ValueError('First prior project must be the original --root')
    run=projects_runs[0][1]
    cfg=json.loads((run/'config_snapshot.json').read_text())
    if not cfg.get('compact_wire') or not cfg.get('robust_production') or cfg.get('external_factchecks') is not False or cfg.get('production_smoke') is not False: raise ValueError('Expected reference-free NARA v2.4 production config')
    if len(cfg['models'])!=4: raise ValueError('Expected four models')
    corpus=Path(cfg['paths']['corpus']); tax=Path(cfg['paths']['taxonomy'])
    corpus=(root/corpus).resolve() if not corpus.is_absolute() else corpus.resolve()
    tax=(root/tax).resolve() if not tax.is_absolute() else tax.resolve()
    if not corpus.is_file() or not tax.is_file() or not (root/'.venv/bin/activate').is_file(): raise ValueError('Missing shared corpus, taxonomy or virtual environment')
    taxonomy=json.loads((run/'taxonomy_snapshot.json').read_text())
    if json.loads(tax.read_text())!=taxonomy: raise ValueError('Current taxonomy differs from first experiment snapshot')
    rows=set(); prior_ids=set(); prior_urls=set(); prior_hashes=set(); provenance=[]
    for (project,r),jid in zip(projects_runs,jobs):
        c=json.loads((r/'config_snapshot.json').read_text())
        if experimental_config(c)!=experimental_config(cfg): raise ValueError(f'Experimental parameters differ in {jid}; inspect before pooling')
        if json.loads((r/'taxonomy_snapshot.json').read_text())!=taxonomy: raise ValueError(f'Taxonomy differs in {jid}')
        cp=Path(c['paths']['corpus']); cp=(project/cp).resolve() if not cp.is_absolute() else cp.resolve()
        if cp!=corpus: raise ValueError(f'Corpus path differs in {jid}: {cp}')
        # Atomic files written by NARA; only read them, never alter active runs.
        pool_path=r/'pool.jsonl'; order_path=r/'article_order.jsonl'
        pool_bytes=pool_path.read_bytes(); order_bytes=order_path.read_bytes()
        pool=[json.loads(line) for line in pool_bytes.decode('utf-8').splitlines() if line.strip()]
        order=[json.loads(line) for line in order_bytes.decode('utf-8').splitlines() if line.strip()]
        if not pool or not order: raise ValueError(f'Empty pool/order in {jid}')
        if any(norm_hash(x['text'])!=x['text_hash'] for x in pool): raise ValueError(f'Invalid pool text hash in {jid}')
        keys=set(map(key,pool)); order_keys=set(map(key,order))
        if len(keys)!=len(pool) or not order_keys.issubset(keys): raise ValueError(f'Inconsistent pool/order in {jid}')
        ids={x[0] for x in keys}; urls={x[1] for x in keys}; hashes={x[2] for x in keys}
        overlap=(len(ids&prior_ids),len(urls&prior_urls),len(hashes&prior_hashes))
        if any(overlap): raise ValueError(f'Existing pools overlap (id, URL, hash) in {jid}: {overlap}')
        prior_ids.update(ids); prior_urls.update(urls); prior_hashes.update(hashes); rows.update(keys)
        provenance.append(dict(job_id=jid,project=str(project),run=str(r),pool_count=len(pool),order_count=len(order),pool_sha256=sha(pool_bytes),order_sha256=sha(order_bytes)))
        print(f'Prior job {jid}: pool={len(pool)}, planned={len(order)}, previous overlap={overlap}')
    patched=patch_sampling((root/'nara/data.py').read_text())
    manifest=''.join(json.dumps(dict(zip(('id','url','text_hash'),r)),ensure_ascii=False,sort_keys=True)+'\n' for r in sorted(rows)).encode()
    dest.mkdir(mode=0o700)
    try:
        for name in ('nara','slurm','tests'):
            shutil.copytree(root/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copy2(root/'launch_nara24.sh',dest/'launch_nara24.sh')
        if a.node:
            sb=dest/'slurm/run_nara24.sbatch'; script=sb.read_text(); marker='#SBATCH --partition=dgxh100\n'
            if script.count(marker)!=1 or '#SBATCH --nodelist' in script: raise ValueError('Unexpected SLURM script; refusing node patch')
            sb.write_text(script.replace(marker,marker+f'#SBATCH --nodelist={a.node}\n',1))
        legacy=json.loads((root/'config.json').read_text()); legacy['paths']['output']='runs/LEGACY_CONFIG_DO_NOT_RUN'
        (dest/'config.json').write_text(json.dumps(legacy,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (dest/'.venv').symlink_to(root/'.venv',target_is_directory=True)
        (dest/'input').mkdir(); (dest/'input/articles.parquet').symlink_to(corpus)
        shutil.copy2(run/'taxonomy_snapshot.json',dest/'input/taxonomy.json')
        (dest/'input/prior_pool_exclusions.jsonl').write_bytes(manifest)
        (dest/'input/prior_pool_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
        (dest/'nara/data.py').write_text(patched,encoding='utf-8')
        cfg['paths'].update(corpus='input/articles.parquet',taxonomy='input/taxonomy.json',output='runs/nara24_TEMPLATE_DO_NOT_RUN',prior_pool_exclusions='input/prior_pool_exclusions.jsonl')
        cfg['prior_pool_exclusions_sha256']=sha(manifest); cfg['prior_job_ids']=jobs; cfg['prior_runs']=[str(r) for _,r in projects_runs]
        (dest/'config.nara24.template.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('Prepared independent project:',dest)
        print('Cumulative excluded pool:',len(rows),'| jobs:',','.join(jobs))
        print('Node:',a.node or 'scheduler choice (dgxh100)')
        print('No job submitted; prior projects and results unchanged.')
        print('cd '+shlex.quote(str(dest)))
    except BaseException:
        shutil.rmtree(dest); raise

if __name__=='__main__':
    main()
