#!/usr/bin/env python3
"""NARA 2.5 multi-GPU claims-first orchestration; never edits a prior run."""
import argparse, collections, contextlib, copy, csv, fcntl, hashlib, json, os, random, re, shutil, socket, sqlite3, subprocess, sys, time, uuid
from pathlib import Path

HERE=Path(__file__).resolve().parent
TERMINAL={'valid','invalid','failed'}
VARIANTS={'one_shot','few_shot'}

def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def lines(p):
    with Path(p).open(encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]
def atomic(p,b):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with t.open('xb') as f: f.write(b); f.flush(); os.fsync(f.fileno())
    os.replace(t,p)
def write(p,x): atomic(p,(json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def jl(p,rows): atomic(p,b''.join((json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode() for x in rows))
def key(r):
    k=(r['id'],r['url'].split('#',1)[0],r['text_hash'])
    if not all(isinstance(s,str) and s for s in k): raise ValueError('Missing reservation key')
    return k
def manifest(keys): return [dict(zip(('id','url','text_hash'),k)) for k in sorted(keys)]
class Keys:
    def __init__(self): self.sets=[set(),set(),set()]; self.rows=[]
    def add(self,rows):
        for r in rows:
            k=key(r)
            if any(v in s for s,v in zip(self.sets,k)): raise ValueError('Pool overlap by id/url/hash: '+repr(k))
            for s,v in zip(self.sets,k): s.add(v)
            self.rows.append(k)
    def __len__(self): return len(self.rows)

@contextlib.contextmanager
def lock(path,deadline=None):
    with Path(path).open('a') as f:
        while True:
            try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); break
            except BlockingIOError:
                if deadline and time.time()>=deadline: raise TimeoutError('Reservation lock deadline')
                time.sleep(2)
        try: yield
        finally: fcntl.flock(f,fcntl.LOCK_UN)

def replace_once(p,old,new):
    s=p.read_text();
    if s.count(old)!=1: raise RuntimeError(f'Unexpected v2.4 code: {p}: {old[:80]}')
    s=s.replace(old,new,1); compile(s,str(p),'exec') if p.suffix=='.py' else None; p.write_text(s)

def digest_map(p,models):
    x=read(p); d={m:x[m]['digest'] for m in models}
    if not all(isinstance(v,str) and v for v in d.values()): raise ValueError('Missing model digest: '+str(p))
    return d

def init(a):
    ws=Path(a.workspace).expanduser().resolve(); root=Path(a.root).expanduser().resolve()
    if ws.exists() or ws==root or root in ws.parents: raise ValueError('Workspace must be new, outside original project')
    ws.mkdir(mode=0o700,parents=True)
    try:
        cmd=[sys.executable,str(HERE/'prepare_nara24_cumulative.py'),'--root',str(root),'--dest',str(ws/'base')]
        for p,j in a.prior: cmd+=['--prior',p,j]
        subprocess.run(cmd,check=True)
        base=ws/'base'; cfg=read(base/'config.nara24.template.json'); provenance=read(base/'input/prior_pool_provenance.json')
        expected=None
        for x in provenance:
            p=Path(x['run'])/'model_metadata.json'
            if not p.exists(): raise ValueError('Prior model metadata not yet available: '+str(p))
            m=digest_map(p,cfg['models'])
            if expected is not None and m!=expected: raise ValueError('Previous model digest mismatch: '+str(p))
            expected=m
        # No prompt, schema, backend generation or segmentation changes. Only add model identity check.
        replace_once(base/'nara/backend.py','    return out\n',"    if cfg.get('nara25_expected_digests') and {m:x['digest'] for m,x in out.items()}!=cfg['nara25_expected_digests']:\n        raise RuntimeError('Model digest differs from original NARA experiments')\n    return out\n")
        # Reserve full article-level annotation time; global topics and narratives explicitly deferred.
        anchor="    unload(); event('verification_skipped',reason='no independently validated external evidence')"
        replace_once(base/'nara/robust.py',anchor,'''    if cfg.get('nara25_claims_first'):
        unload()
        summary={'status':'compute_finished_partial','human_validation':'pending','external_verification':'not_run','narrative_stage':'deferred_global','topic_stage':'deferred_global','closed_claim_articles':closed,'common_valid_claim_articles':common,'claims':len(claims),'early_human_ready':early,'early_human_all_attempts_ready':all_attempts,'closed_narrative_items':0,'issues':issues,'claim_condition_quality':cq,'narrative_condition_quality':[]}
        writej(root/'completion_summary.json',summary); writej(root/'compute_status.json',summary)
        event('claims_first_finished',closed_claim_articles=closed,common_valid_claim_articles=common,claims=len(claims),issues=len(issues))
        return
'''+anchor)
        # Share the actual job start, not the later worker start; keep original CUDA guard and cleanup.
        sb=base/'slurm/run_nara24.sbatch'
        replace_once(sb,'cd "${SLURM_SUBMIT_DIR:-$PWD}"','cd "${NARA_WORKER_DIR:?}"')
        replace_once(sb,'START=$(date +%s)','START=${NARA_JOB_START:?}')
        # Original run lock, 2-device guard, context warning checks and per-worker cleanup retained.
        for name in ('nara25.py','batch.sbatch','prepare_nara24_cumulative.py','test_nara25.py','README.md'):
            shutil.copy2(HERE/name,ws/name)
        (ws/'registry').mkdir(); (ws/'batches').mkdir()
        baseline=base/'input/prior_pool_exclusions.jsonl'
        k=Keys(); k.add(lines(baseline))
        code={p.name:sha(p.read_bytes()) for p in (base/'nara').glob('*.py')}
        write(ws/'workspace.json',{'version':'2.5-claims-first','root':str(root),'prior':provenance,'baseline_sha256':sha(baseline.read_bytes()),'expected_digests':expected,'code_sha256':code,'template_sha256':sha((base/'config.nara24.template.json').read_bytes())})
        print(f'Workspace ready: {ws}; previous reserved articles: {len(k)}. No jobs submitted.')
    except BaseException:
        shutil.rmtree(ws); raise

def check_workspace(ws):
    w=read(ws/'workspace.json'); base=ws/'base'; p=base/'input/prior_pool_exclusions.jsonl'
    if sha(p.read_bytes())!=w['baseline_sha256']: raise ValueError('Baseline changed')
    if sha((base/'config.nara24.template.json').read_bytes())!=w['template_sha256']: raise ValueError('Template changed')
    if {p.name:sha(p.read_bytes()) for p in (base/'nara').glob('*.py')}!=w['code_sha256']: raise ValueError('Code changed; create a new audited workspace')
    return w

def reservations(ws):
    w=check_workspace(ws); k=Keys(); k.add(lines(ws/'base/input/prior_pool_exclusions.jsonl')); records=[]
    for p in sorted((ws/'registry').glob('*.json')):
        rec=read(p); rows=rec['keys']; actual=sha(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())
        if actual!=rec['keys_sha256']: raise ValueError('Registry changed: '+str(p))
        k.add(rows); records.append(rec)
    return k,records

def select_order(pool,cfg):
    # Exact reference-free ordering logic from data.prepare, without unused embedding pass.
    bins=collections.defaultdict(list)
    for x in pool:
        r=dict(x); r['factcheck_candidates']=[]; r['sampling_stratum']=r['source_type']; bins[r['sampling_stratum']].append(r)
    rng=random.Random(cfg['seed'])
    for b in bins.values(): rng.shuffle(b)
    order=[]; keys=['general_interest','specialised_and_other','factcheck_candidate']
    while any(bins[k] for k in keys) and len(order)<cfg['target_articles']:
        for k in keys:
            if bins[k] and len(order)<cfg['target_articles']: order.append(bins[k].pop())
    if len(order)<cfg['min_articles']: raise RuntimeError('Insufficient sample')
    return order

def choose_ports(count):
    socks=[]
    try:
        for _ in range(count):
            s=socket.socket(); s.bind(('127.0.0.1',0)); socks.append(s)
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks: s.close()

def make_worker(ws,batch,i,ports,start,corpus_func=None):
    # Caller holds cross-job lock. Commit reservation before any inference starts.
    base=ws/'base'; w=check_workspace(ws); k,records=reservations(ws); plan=read(batch/'plan.json')
    worker=batch/f'worker_{i:02d}'; worker.mkdir(mode=0o700); run=worker/'run'; run.mkdir()
    (worker/'nara').symlink_to(base/'nara',target_is_directory=True); (worker/'.venv').symlink_to(base/'.venv',target_is_directory=True)
    cfg=read(base/'config.nara24.template.json'); cfg.update(ports=ports,target_articles=plan['target'],claim_stage_hours=20,narrative_stage_hours=0,nara25_claims_first=True,nara25_expected_digests=w['expected_digests'])
    cfg['paths'].update(corpus=str((base/'input/articles.parquet').resolve()),taxonomy=str(base/'input/taxonomy.json'),output=str(run),prior_pool_exclusions=str(worker/'exclusions.jsonl'))
    jl(worker/'exclusions.jsonl',manifest(k.rows)); cfg['prior_pool_exclusions_sha256']=sha((worker/'exclusions.jsonl').read_bytes()); cfg['prior_job_ids']=list(dict.fromkeys([x['job_id'] for x in w['prior']]+[str(x['job_id']) for x in records])); cfg['prior_runs']=[x['run'] for x in w['prior']]+[x['run'] for x in records]
    write(run/'config.json',cfg); atomic(run/'job_id.txt',(str(plan['job_id'])+'\n').encode())
    if corpus_func is None:
        sys.path.insert(0,str(base)); from nara.data import corpus as corpus_func
    pool=corpus_func(cfg,[]); new=Keys(); new.add(pool); k.add(pool) # independent overlap check, including intra-pool duplicates
    order=select_order(pool,cfg); jl(run/'pool.jsonl',pool); jl(run/'article_order.jsonl',order)
    rows=manifest(new.rows); rec={'job_id':plan['job_id'],'batch':batch.name,'worker':i,'run':str(run),'pool_count':len(pool),'planned_articles':len(order),'keys':rows,'keys_sha256':sha(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()),'pool_sha256':sha((run/'pool.jsonl').read_bytes()),'order_sha256':sha((run/'article_order.jsonl').read_bytes())}
    write(ws/'registry'/f'{batch.name}_w{i:02d}.json',rec)
    write(run/'reservation.json',{z:v for z,v in rec.items() if z!='keys'}); write(run/'compute_status.json',{'status':'reserved','human_validation':'pending'})
    print(f'{worker.name}: {len(pool)} reserved, {len(order)} planned, ports {ports}, overlap=0',flush=True)
    return worker

def available_gpus(node):
    info=subprocess.check_output(['scontrol','show','node',node,'-o'],text=True)
    state=re.search(r'(?:^|\s)State=(\S+)',info)
    if not state or state.group(1).split('+')[0] not in ('IDLE','MIXED','ALLOCATED') or any(x in state.group(1) for x in ('DRAIN','FAIL','DOWN','MAINT','NOT_RESPOND','POWER')):
        raise RuntimeError('Node is not available for automatic selection: '+(state.group(1) if state else 'unknown'))
    def gpus(field):
        x=re.search(r'(?:^|\s)'+field+r'=([^\s]*)',info)
        if not x: raise RuntimeError('Missing '+field)
        m=re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)',x.group(1)); return int(m.group(1)) if m else 0
    return min(8,max(0,gpus('CfgTRES')-gpus('AllocTRES')))

def submit(a):
    ws=Path(a.workspace).resolve(); check_workspace(ws)
    if not re.fullmatch(r'dgxh100-precis-wn0[123]',a.node): raise ValueError('H100 only; expected dgxh100-precis-wn01/02/03')
    if a.target<30 or a.target>1200: raise ValueError('target must be 30..1200 per worker')
    if a.gpus=='auto':
        free=available_gpus(a.node); a.gpus=2*(free//2)
        if a.gpus<2: raise RuntimeError(f'Only {free} unallocated GPUs; cannot launch a two-GPU worker')
        print(f'Unallocated GPU snapshot: {free}; requesting {a.gpus} (scheduler decides actual start)')
    else: a.gpus=int(a.gpus)
    n=a.gpus//2; batch=ws/'batches'/('batch_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]); batch.mkdir(mode=0o700)
    plan={'node':a.node,'gpus':a.gpus,'workers':n,'target':a.target,'job_id':None,'ollama_models':os.environ.get('OLLAMA_MODELS',str(Path.home()/'rodnac/models/ollama'))}; write(batch/'plan.json',plan)
    cmd=['sbatch','--parsable','--account=prof','--partition=dgxh100','--nodes=1','--ntasks=1',f'--nodelist={a.node}',f'--gres=gpu:{a.gpus}',f'--cpus-per-task={16*n}',f'--mem={96*n}G','--time=1-00:00:00',f'--chdir={ws}',f'--output={batch}/slurm-%j.out',f'--error={batch}/slurm-%j.err',str(ws/'batch.sbatch'),str(ws),str(batch)]
    if a.dry_run:
        import shlex; print(shlex.join(cmd)); shutil.rmtree(batch); return
    # Prevent rapid duplicate submissions by this launcher (does not alter old SLURM jobs).
    with lock(ws/'submit.lock'):
        jobs=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i'],text=True).splitlines()
        if len(jobs)>=2:
            shutil.rmtree(batch)
            raise RuntimeError('Two or more jobs already queued/running; do not submit another')
        jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
        if not jid.isdigit(): raise RuntimeError('Unexpected sbatch response: '+jid)
        # Batch may start before sbatch returns; worker uses actual SLURM ID, not this field.
        atomic(batch/'submitted_job_id.txt',(jid+'\n').encode())
    print(f'JOB={jid}\nBATCH={batch}\nMonitor: python {ws}/nara25.py monitor --workspace {ws}')

def run_batch(a):
    ws=Path(a.workspace).resolve(); batch=Path(a.batch).resolve(); w=check_workspace(ws); plan=read(batch/'plan.json'); jid=os.environ['SLURM_JOB_ID']; start=int(os.environ['NARA_JOB_START']); plan['job_id']=jid; write(batch/'plan.json',plan)
    if batch.parent!=ws/'batches' or not jid.isdigit(): raise RuntimeError('Invalid batch context')
    if os.environ.get('SLURM_JOB_PARTITION')!='dgxh100': raise RuntimeError('H100 partition required')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',OLLAMA_MODELS=plan['ollama_models'])
    if not Path(plan['ollama_models'],'manifests').is_dir(): raise RuntimeError('Missing Ollama model manifests')
    if not shutil.which('ollama'): raise RuntimeError('Ollama not in PATH')
    ports=choose_ports(plan['gpus']); processes=[]; errors=[]
    for i in range(1,plan['workers']+1):
        try:
            with lock(ws/'registry.lock',start+3600):
                if time.time()>start+3600: raise TimeoutError('Reservation startup exceeds 60min; no further workers started')
                worker=make_worker(ws,batch,i,ports[2*i-2:2*i],start)
            env=dict(os.environ,NARA_WORKER_DIR=str(worker),NARA_CONFIG=str(worker/'run/config.json'),NARA_VENV=str(worker/'.venv'))
            # srun assigns devices; do not invent global GPU indices.
            cmd=['srun','--exclusive','--exact','--nodes=1','--ntasks=1','--cpus-per-task=16','--mem=96G','--gres=gpu:2','--kill-on-bad-exit=0','bash',str(ws/'base/slurm/run_nara24.sbatch')]
            log=(worker/'step.log').open('wb'); p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT); log.close(); processes.append((worker,p))
        except Exception as e:
            errors.append({'worker':i,'error':repr(e)}); print(f'Worker {i} preparation failed: {e!r}',flush=True)
            # A registry or sampling problem must not be bypassed by launching later workers.
            break
    results=[]
    for worker,p in processes:
        code=p.wait(); status_path=worker/'run/compute_status.json'; state=read(status_path) if status_path.exists() else {}
        results.append({'worker':worker.name,'exit_code':code,'status':state.get('status','unknown'),'closed_claim_articles':state.get('closed_claim_articles'),'claims':state.get('claims')})
    good=sum(x['exit_code']==0 and x['status'] in ('compute_finished','compute_finished_partial') for x in results)
    write(batch/'batch_summary.json',{'job_id':jid,'requested_workers':plan['workers'],'finished_workers':good,'workers':results,'preparation_errors':errors,'status':'claims_phase_finished' if good==plan['workers'] else 'partial_or_failed','narrative_stage':'deferred_global'})
    return 0 if good==plan['workers'] else 1

def monitor(a):
    ws=Path(a.workspace).resolve(); total=collections.Counter();
    for batch in sorted((ws/'batches').glob('batch_*')):
        plan=read(batch/'plan.json'); jid=plan.get('job_id') or ((batch/'submitted_job_id.txt').read_text().strip() if (batch/'submitted_job_id.txt').exists() else '?')
        print(f'\nJOB {jid} {plan["node"]} GPUs={plan["gpus"]} {batch.name}')
        for worker in sorted(batch.glob('worker_*')):
            run=worker/'run'; p=run/'compute_status.json'; state=read(p).get('status') if p.exists() else 'preparing'; db=run/'experiment.sqlite'; counts=collections.Counter(); complete=0
            if db.exists():
                try:
                    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True,timeout=2) as c:
                        counts.update(dict(c.execute("SELECT status,count(*) FROM tasks WHERE stage='claim' GROUP BY status"))); complete=c.execute("SELECT count(*) FROM (SELECT item FROM tasks WHERE stage='claim' GROUP BY item HAVING count(*)=8 AND sum(status IN ('valid','invalid','failed'))=8)").fetchone()[0]
                except sqlite3.Error as e: print(' DB busy:',e)
            total.update(counts); total['complete_articles']+=complete
            early=run/'early_human/evaluatori_200_all_attempts.jsonl'
            print(f' {worker.name}: {state} | complete={complete} | valid={counts["valid"]} invalid={counts["invalid"]} failed={counts["failed"]} pending={counts["pending"]} | human200={early.exists()}')
        if (batch/'batch_summary.json').exists(): print(' BATCH:',read(batch/'batch_summary.json')['status'])
    print('\nTOTAL v2.5:',dict(total))

def collect(a):
    ws=Path(a.workspace).resolve(); w=check_workspace(ws); dest=Path(a.dest).expanduser().resolve();
    if dest.exists(): raise ValueError('Destination must be new')
    # Registry snapshot is read under lock; raw run databases are never changed.
    with lock(ws/'registry.lock'): _,records=reservations(ws)
    # Snapshot active jobs to avoid reading a status written just before final context checks.
    active=set(subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i'],text=True).splitlines())
    runs=[(str(x['job_id']),Path(x['run'])) for x in w['prior']]+[(f'{x["job_id"]}/w{x["worker"]}',Path(x['run'])) for x in records]
    frozen={str(x['run']):x for x in w['prior']+records}
    sys.path.insert(0,str(ws/'base')); from nara.data import claims_from
    expected=set((m,v) for m in w['expected_digests'] for v in VARIANTS); dest.mkdir(mode=0o700,parents=True); seen=set(); taskids=set(); condition=collections.Counter(); manifest_rows=[]; skipped=[]; nc=0
    try:
        with (dest/'closed_claim_tasks.jsonl').open('w',encoding='utf-8') as out,(dest/'claims.jsonl').open('w',encoding='utf-8') as claims,(dest/'all_terminal_claim_tasks.jsonl').open('w',encoding='utf-8') as terminal:
            for label,run in runs:
                if label.split('/')[0] in active:
                    skipped.append({'run':str(run),'status':'active','reason':'SLURM job still present in queue'}); continue
                status=read(run/'compute_status.json').get('status') if (run/'compute_status.json').exists() else None
                if status not in ('compute_finished','compute_finished_partial') or any(p.stat().st_size for p in run.glob('context_backend_warnings_*.txt')):
                    skipped.append({'run':str(run),'status':status,'reason':'not finalized or context warnings'}); continue
                fr=frozen[str(run)]
                if any(sha((run/f'{name}.jsonl').read_bytes())!=fr[hashkey] for name,hashkey in [('pool','pool_sha256'),('article_order','order_sha256')]): raise RuntimeError('Frozen pool/order changed '+str(run))
                if digest_map(run/'model_metadata.json',w['expected_digests'])!=w['expected_digests']: raise RuntimeError('Model mismatch '+str(run))
                with sqlite3.connect((run/'experiment.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
                    db.row_factory=sqlite3.Row
                    items=db.execute("SELECT item FROM tasks WHERE stage='claim' GROUP BY item ORDER BY item")
                    for (item,) in items:
                        rows=[dict(r) for r in db.execute("SELECT * FROM tasks WHERE stage='claim' AND item=? ORDER BY model,variant",(item,))]
                        if item in seen: raise RuntimeError('Duplicate article '+item)
                        seen.add(item); closed=len(rows)==8 and {(r['model'],r['variant']) for r in rows}==expected and all(r['status'] in TERMINAL for r in rows)
                        for r in rows:
                            if r['id'] in taskids: raise RuntimeError('Duplicate task '+r['id'])
                            taskids.add(r['id']); condition[(r['model'],r['variant'],r['status'],'all')]+=1
                            row={**r,'source_run':str(run),'source_job_worker':label,'all_8_terminal':closed}
                            if r['status'] in TERMINAL: terminal.write(json.dumps(row,ensure_ascii=False)+'\n')
                            if closed: out.write(json.dumps(row,ensure_ascii=False)+'\n'); condition[(r['model'],r['variant'],r['status'],'closed')]+=1
                        if closed:
                            nc+=1
                            for c in claims_from(rows): claims.write(json.dumps({**c,'source_job_worker':label},ensure_ascii=False)+'\n')
                manifest_rows.append({'job_worker':label,'run':str(run),'status':status})
        with (dest/'coverage.csv').open('w',newline='',encoding='utf-8') as f:
            wr=csv.writer(f); wr.writerow(['model','variant','status','denominator','count']); wr.writerows([(*k,v) for k,v in sorted(condition.items())])
        write(dest/'summary.json',{'closed_articles':nc,'closed_tasks':nc*8,'included_runs':manifest_rows,'skipped_runs':skipped,'human_validation':'pending','narrative_stage':'requires separate global analysis','claims':'structurally valid claims from closed articles, not fact-checked'})
        print('Consolidated',nc,'closed articles; skipped runs',len(skipped),'; output',dest)
    except BaseException:
        # Keep a visible failure marker instead of presenting a partial merge as final.
        write(dest/'FAILED.json',{'status':'incomplete_merge_do_not_use'}); raise

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    x=sub.add_parser('init'); x.add_argument('--root',required=True); x.add_argument('--workspace',required=True); x.add_argument('--prior',action='append',nargs=2,required=True); x.set_defaults(fn=init)
    x=sub.add_parser('submit'); x.add_argument('--workspace',required=True); x.add_argument('--node',required=True); x.add_argument('--gpus',choices=['auto','2','4','6','8'],required=True); x.add_argument('--target',type=int,default=600); x.add_argument('--dry-run',action='store_true'); x.set_defaults(fn=submit)
    x=sub.add_parser('run-batch'); x.add_argument('--workspace',required=True); x.add_argument('--batch',required=True); x.set_defaults(fn=run_batch)
    x=sub.add_parser('monitor'); x.add_argument('--workspace',required=True); x.set_defaults(fn=monitor)
    x=sub.add_parser('collect'); x.add_argument('--workspace',required=True); x.add_argument('--dest',required=True); x.set_defaults(fn=collect)
    a=p.parse_args(); result=a.fn(a); return result or 0
if __name__=='__main__': raise SystemExit(main())
