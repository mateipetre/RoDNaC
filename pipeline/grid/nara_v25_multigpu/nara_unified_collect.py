#!/usr/bin/env python3
"""NARA 2.4 robust + 2.5 claims-first: offline, non-destructive recovery and paper bundle.
Run only after ALL selected jobs have left squeue. Python standard library only.
"""
import argparse, collections as C, contextlib, csv, hashlib, json, os, re, shutil, sqlite3, subprocess, sys, unicodedata
from pathlib import Path

TERMINAL={'valid','invalid','failed'}
VARIANTS={'one_shot','few_shot'}
KNOWN={'315807','315844','316033','316177','316535','316549'}
WARNING=re.compile(r'truncating (input|prompt)|truncated (input|prompt)|context shift',re.I)
FROZEN=('taxonomy_snapshot.json','demonstrations.json','wire_demonstrations.json','schemas.json')
IGNORE={'paths','ports','target_articles','claim_stage_hours','narrative_stage_hours','nara25_claims_first','nara25_expected_digests'}
NAMES=('all_tasks','all_attempts','metadata','all_terminal_claim_tasks','closed_claim_tasks','valid_claim_tasks_all','claim_annotations','claim_annotations_closed','claims_all_valid','claims','articles','quarantine_terminal_tasks','pending_claim_tasks','partial_claim_records','narrative_tasks_legacy','narrative_annotations_legacy','verification_tasks_legacy','context_coverage','article_manifest')

def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def digest(x): return hashlib.sha256((x if isinstance(x,str) else canon(x)).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def jl(p):
    with p.open(encoding='utf-8') as f:
        for s in f:
            if s.strip(): yield json.loads(s)
def write(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).translate(str.maketrans('şţŞŢ','șțȘȚ')).split())
def keys(x): return (x['id'],x['url'].split('#',1)[0],x['text_hash'])
def cfgsig(x): return {k:v for k,v in x.items() if k not in IGNORE and not k.startswith('prior_')}
def production(x): return x.get('compact_wire') is True and x.get('robust_production') is True and x.get('external_factchecks') is False and x.get('production_smoke') is False

def discover(ws,root):
    w=read(ws/'workspace.json'); refs={}; notes=[]; expected=set(KNOWN); batches=[]
    def add(ref):
        p=Path(ref['run']).resolve(); ref={**ref,'run':str(p),'job_id':str(ref['job_id'])}
        if p in refs:
            if refs[p]['job_id']!=ref['job_id']: raise ValueError(f'Conflicting job IDs for {p}')
            refs[p].update({k:v for k,v in ref.items() if v is not None})
        else: refs[p]=ref
        expected.add(ref['job_id'])
    for r in w['prior']: add({**r,'version':'2.4'})
    for p in sorted((ws/'registry').glob('*.json')):
        r=read(p); r['registry_file']=str(p); add({**r,'version':'2.5'})
        if digest(r['keys'])!=r['keys_sha256']: refs[Path(r['run']).resolve()]['registry_issue']='Registry keys checksum mismatch'
    for b in sorted((ws/'batches').glob('batch_*')):
        if not (b/'plan.json').exists(): notes.append(f'Batch missing plan: {b}'); continue
        plan=read(b/'plan.json'); jid=plan.get('job_id')
        if not jid and (b/'submitted_job_id.txt').exists(): jid=(b/'submitted_job_id.txt').read_text().strip()
        if not jid: notes.append(f'Batch has no submitted job ID: {b}'); continue
        jid=str(jid); expected.add(jid); batches.append((b,jid,plan))
        for i in range(1,int(plan['workers'])+1):
            p=b/f'worker_{i:02d}'/'run'; rp=p.resolve()
            if rp not in refs:
                notes.append(f'Job {jid} worker {i} missing reservation; exists={p.exists()}')
                if p.exists(): add({'run':str(p),'job_id':jid,'worker':i,'version':'2.5','registry_issue':'Worker directory not registered'})
    # Discover additional v2.4 production runs, not old smoke/legacy methodologies.
    for project in sorted({root/'nara_v21',*root.glob('nara_v24_*')}):
        for j in sorted((project/'runs').glob('*/job_id.txt')):
            p=j.parent.resolve(); jid=j.read_text().strip()
            if p in refs: continue
            try:
                cfg=read(p/'config_snapshot.json')
                if not production(cfg): continue
                if (p/'compute_status.json').exists() and read(p/'compute_status.json').get('status')=='smoke_passed': continue
                add({'run':str(p),'project':str(project),'job_id':jid,'version':'2.4','discovered':True})
            except Exception as e: notes.append(f'Unclassified run {p}: {e}')
    return w,sorted(refs.values(),key=lambda x:(int(x['job_id']),int(x.get('worker',0)),x['run'])),expected,batches,notes

def snapshot(src,dst):
    # Recover a hot rollback journal only in the copy, never in the original.
    sides=[src,Path(str(src)+'-journal'),Path(str(src)+'-wal')]
    def state(): return {p:(p.stat().st_size,p.stat().st_mtime_ns) for p in sides if p.exists()}
    before=state()
    if src not in before: raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True,exist_ok=True)
    for p in before: shutil.copy2(p,dst.parent/p.name)
    if state()!=before: raise RuntimeError(f'Source changed during copy: {src}')
    with contextlib.closing(sqlite3.connect(dst,timeout=60)) as db:
        if db.execute('PRAGMA integrity_check').fetchall()!=[('ok',)]: raise RuntimeError(f'SQLite integrity check failed: {src}')
        # If a WAL existed, checkpoint only the copy to make the backup portable.
        if db.execute('PRAGMA journal_mode').fetchone()[0]=='wal': db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
    return dst

def archive(src,dst,skip_embeddings=False):
    skipped=[]
    if not src.is_dir(): return skipped
    for p in sorted(src.rglob('*')):
        if p.is_symlink() or not p.is_file(): continue
        rel=p.relative_to(src)
        if p.name.startswith('experiment.sqlite') or p.name.endswith('.tmp') or '__pycache__' in rel.parts: continue
        if skip_embeddings and p.suffix in ('.npy','.npz'): skipped.append(str(rel)); continue
        q=dst/rel; q.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,q)
    return skipped

def backend_issues(run,jid):
    issues=[]
    for i in range(2):
        p=run/f'ollama_gpu{i}_{jid}.log'
        if not p.is_file() or not p.stat().st_size: issues.append(f'Missing backend log {p.name}'); continue
        with p.open(encoding='utf-8',errors='replace') as f: n=sum(bool(WARNING.search(s)) for s in f)
        if n: issues.append(f'{p.name}: {n} context warning lines')
    for p in run.glob('context_backend_warnings_*.txt'):
        if p.stat().st_size: issues.append(f'Nonempty context warning file {p.name}')
    return issues

def check_valid(p,d):
    text=p['text']; end=0
    if not isinstance(d,dict) or d.get('context_coverage')!=1 or not isinstance(d.get('claims'),list): raise ValueError('Missing full coverage/claims')
    segs=d['context_segments']
    if not segs: raise ValueError('No context segments')
    if d.get('chunk_count')!=len(segs) or d.get('chunks_completed')!=len(segs): raise ValueError('Segment counts differ')
    for seg in sorted(segs,key=lambda s:s['start']):
        a,b=seg['start'],seg['end']
        if not (0<=a<=end and a<b<=len(text)) or seg.get('completed') is not True or digest(text[a:b])!=seg['text_sha256']: raise ValueError('Context segment not completed or inconsistent')
        end=max(end,b)
    if end!=len(text): raise ValueError('Context union incomplete')
    for c in d['claims']:
        check_claim(text,c)
        for k in ('normalised_claim_ro','publisher_stance','checkability','claim_type','checkworthiness_level'):
            if k not in c: raise ValueError('Missing claim field '+k)

def check_claim(text,c):
    for a,b,k in [('start_offset','end_offset','claim_span'),('evidence_start','evidence_end','evidence_quote')]:
        if not 0<=c[a]<c[b]<=len(text) or text[c[a]:c[b]]!=c[k]: raise ValueError('Nonverbatim '+k)

def unique_claims(rows):
    # EXACT original NARA data.claims_from key and ID, preserving legacy links.
    seen={}
    for r,p,d in rows:
        for c in d['claims']:
            cid=digest((p['id'],norm(c['normalised_claim_ro']).casefold(),c['evidence_start'],c['evidence_end'],c['publisher_stance']))[:24]
            if cid not in seen:
                seen[cid]={'id':cid,'publication_id':p['id'],'domain':p['domain'],'date':p.get('publication_date'),'source_year':p.get('source_year'),'url':p['url'],'claim':c['normalised_claim_ro'],'evidence':c['evidence_quote'],'stance':c['publisher_stance'],'checkability':c['checkability'],'origins':[]}
            seen[cid]['origins'].append({'model':r['model'],'variant':r['variant'],'task_id':r['id']})
    return seen.values()

def table(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader()
        for r in rows: w.writerow({k:canon(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--workspace',required=True); ap.add_argument('--dest',required=True); ap.add_argument('--rodnac-root'); ap.add_argument('--jobs',nargs='+',help='Optional subset; default all discovered production jobs'); ap.add_argument('--skip-embeddings',action='store_true'); ap.add_argument('--extra',action='append',default=[],help='Additional completed result directory, archived separately (not pooled)'); ap.add_argument('--inventory',action='store_true',help='Only print discovered runs, without copying'); a=ap.parse_args()
    ws=Path(a.workspace).expanduser().resolve(); root=Path(a.rodnac_root).expanduser().resolve() if a.rodnac_root else ws.parent; dest=Path(a.dest).expanduser().resolve()
    w,refs,expected,batches,notes=discover(ws,root)
    if a.jobs: expected=set(a.jobs); refs=[r for r in refs if r['job_id'] in expected]; batches=[b for b in batches if b[1] in expected]
    if a.inventory:
        print(json.dumps({'jobs':sorted(expected),'runs':[{k:v for k,v in r.items() if k!='keys'} for r in refs],'notes':notes},ensure_ascii=False,indent=2)); return
    if not refs: raise SystemExit('No matching production runs')
    active=set(subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i'],text=True,timeout=60).split())
    if active&expected: raise SystemExit('Stop or wait for these jobs first: '+str(sorted(active&expected)))
    if dest.exists() or ws==dest or ws in dest.parents or any(Path(r['run']) in dest.parents or Path(r['run'])==dest for r in refs): raise SystemExit('New destination outside original workspace/runs required')
    extras=[Path(x).expanduser().resolve() for x in a.extra]
    if any(not x.is_dir() or x==dest or x in dest.parents or dest in x.parents for x in extras): raise SystemExit('Extra directories must exist and not contain/overlap destination')
    baseline=Path(w['prior'][0]['run']); basecfg=read(baseline/'config_snapshot.json'); sig=cfgsig(basecfg); expected_digests=w['expected_digests']; expected_conditions={(m,v) for m in expected_digests for v in VARIANTS}
    frozen={n:read(baseline/n) for n in FROZEN}
    os.umask(0o077); dest.mkdir(parents=True); write(dest/'INCOMPLETE.json',{'status':'collecting_do_not_use'}); (dest/'provenance').mkdir(); (dest/'paper_tables').mkdir()
    for n in ('workspace.json','nara25.py','batch.sbatch','README.md','nara25_autosubmit.py','autosubmit.log'):
        if (ws/n).is_file(): shutil.copy2(ws/n,dest/'provenance'/n)
    archive(ws/'registry',dest/'provenance/registry')
    for b,jid,plan in batches:
        bd=dest/'provenance/batches'/b.name; bd.mkdir(parents=True)
        for p in b.iterdir():
            if p.is_file() and not p.is_symlink(): shutil.copy2(p,bd/p.name)
    for cmd,name in [(['sacct','-j',','.join(sorted(expected)),'-P','--format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,AllocTRES,MaxRSS,NodeList'],'slurm_accounting.txt'),(['squeue','-u',os.environ['USER']],'squeue_at_cutoff.txt')]:
        try:
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=60); (dest/'provenance'/name).write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        except Exception as e: notes.append(f'{name}: {e}')
    counts=C.Counter(); coverage=C.Counter(); started=C.Counter(); labels=C.Counter(); source=C.Counter(); context_rows=[]; attempt_stats=C.defaultdict(C.Counter); narr_stats=C.Counter(); reports=[]; global_keys=[{}, {}, {}]; seen_task=set(); projects=set(); seen_jobs=set()
    with contextlib.ExitStack() as stack:
        out={n:stack.enter_context((dest/(n+'.jsonl')).open('w',encoding='utf-8')) for n in NAMES}
        def emit(n,r): out[n].write(json.dumps(r,ensure_ascii=False)+'\n'); counts[n]+=1
        for ref in refs:
            run=Path(ref['run']); jid=ref['job_id']; label=jid+(f'_w{int(ref["worker"]):02d}' if 'worker' in ref else ''); seen_jobs.add(jid)
            if any(r['run_id']==label for r in reports): raise RuntimeError('Duplicate run label: '+label)
            issues=[]; report={'run_id':label,'job_id':jid,'version':ref['version'],'run':str(run),'issues':issues,'counts':{}}; reports.append(report); rc=C.Counter()
            if ref.get('registry_issue'): issues.append(ref['registry_issue'])
            provenance={'run_id':label,'job_id':jid,'nara_version':ref['version']}
            rd=dest/'runs'/label; rd.mkdir(parents=True)
            report['skipped_embeddings']=archive(run,rd,a.skip_embeddings)
            # Keep source project code and SLURM wrappers (not corpus, .venv, or models).
            project=Path(ref.get('project',run.parent.parent)) if ref['version']=='2.4' else ws/'base'
            if project not in projects:
                projects.add(project); pd=dest/'provenance/projects'/project.name; pd.mkdir(parents=True,exist_ok=True)
                for name in ('nara','slurm','tests','input'):
                    if name=='input':
                        for fn in ('taxonomy.json','prior_pool_provenance.json','prior_pool_exclusions.jsonl'):
                            p=project/name/fn
                            if p.is_file() and not p.is_symlink(): (pd/name).mkdir(exist_ok=True); shutil.copy2(p,pd/name/fn)
                    else: archive(project/name,pd/name)
                for p in project.glob('*'):
                    if p.is_file() and not p.is_symlink() and (p.suffix in ('.py','.sh','.json','.md') or p.name.startswith('slurm-')): shutil.copy2(p,pd/p.name)
            if ref['version']=='2.5':
                for name in ('step.log','exclusions.jsonl'):
                    p=run.parent/name
                    if p.is_file(): shutil.copy2(p,rd/('worker_'+name))
            try:
                dbpath=snapshot(run/'experiment.sqlite',rd/'experiment.sqlite'); report['sqlite_integrity']='ok'
            except Exception as e:
                issues.append(str(e)); report['disposition']='missing_or_unreadable_sqlite'; print(label,issues,flush=True); continue
            pool={}; order={}; pool_text={}; order_text={}
            try:
                cfg=read(rd/'config_snapshot.json')
                if not production(cfg) or cfgsig(cfg)!=sig: issues.append('Experimental configuration differs from robust v2.4 baseline')
                for n,x in frozen.items():
                    if read(rd/n)!=x: issues.append('Frozen artifact differs: '+n)
                meta=read(rd/'model_metadata.json')
                if {m:meta[m]['digest'] for m in expected_digests}!=expected_digests: issues.append('Model digest mismatch')
                for fn,k in [('pool.jsonl','pool_sha256'),('article_order.jsonl','order_sha256')]:
                    if ref.get(k) and sha(rd/fn)!=ref[k]: issues.append('Frozen manifest checksum mismatch: '+fn)
                local=[set(),set(),set()]; overlaps=[]
                for x in jl(rd/'pool.jsonl'):
                    k=keys(x)
                    if digest(norm(x['text']).casefold())!=k[2]: raise ValueError('Pool text hash mismatch: '+k[0])
                    if any(v in s for v,s in zip(k,local)): raise ValueError('Duplicate key inside pool: '+k[0])
                    for v,s in zip(k,local): s.add(v)
                    for i,v in enumerate(k):
                        if v in global_keys[i]: overlaps.append((i,v,global_keys[i][v]))
                    pool[k[0]]=k; pool_text[k[0]]=digest(x['text'])
                if ref.get('keys') and set(map(keys,ref['keys']))!=set(pool.values()): issues.append('Registry key set differs from actual pool')
                if overlaps: issues.append(f'Pool overlap with earlier run: {len(overlaps)} keys; examples {overlaps[:3]}')
                for x in jl(rd/'article_order.jsonl'):
                    k=keys(x)
                    if pool.get(k[0])!=k or k[0] in order or digest(x['text'])!=pool_text.get(k[0]): raise ValueError('Order manifest mismatch: '+k[0])
                    order[k[0]]=k; order_text[k[0]]=digest(x['text'])
                if not issues:
                    for k in pool.values():
                        for i,v in enumerate(k): global_keys[i][v]=label
                report['pool_count']=len(pool); report['order_count']=len(order)
            except Exception as e: issues.append('Manifest/compatibility: '+repr(e))
            try:
                if (rd/'compute_status.json').exists(): report['compute_status']=read(rd/'compute_status.json').get('status')
                if report.get('compute_status')=='context_warning_requires_review': issues.append('Run explicitly marked context_warning_requires_review')
                issues.extend(backend_issues(rd,jid))
            except Exception as e: issues.append('Backend audit: '+repr(e))
            with contextlib.closing(sqlite3.connect(dbpath.as_uri()+'?mode=ro',uri=True)) as db:
                db.row_factory=sqlite3.Row
                tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if not {'tasks','attempts','metadata'}<=tables:
                    issues.append('Missing expected SQLite tables'); report['disposition']='incomplete_database_schema'; continue
                md={row['key']:json.loads(row['value']) for row in db.execute('SELECT * FROM metadata')}
                for row in db.execute('SELECT * FROM metadata'): emit('metadata',{**dict(row),**provenance})
                try:
                    if md.get('config')!=read(rd/'config_snapshot.json'): issues.append('SQLite frozen config mismatch')
                    if md.get('taxonomy')!=read(rd/'taxonomy_snapshot.json'): issues.append('SQLite frozen taxonomy mismatch')
                    if md.get('model_metadata')!=read(rd/'model_metadata.json'): issues.append('SQLite frozen model metadata mismatch')
                    if md.get('article_order_hash')!=digest(list(jl(rd/'article_order.jsonl'))): issues.append('SQLite frozen article order mismatch')
                    recorded=md.get('code',{}); current={p.name:digest(p.read_text()) for p in (project/'nara').glob('*.py')}
                    report['frozen_code_matches_current']=bool(recorded) and current==recorded
                    if not report['frozen_code_matches_current']: notes.append(label+': archived project source differs from frozen SQLite code hashes; review provenance')
                except Exception as e: issues.append('SQLite frozen metadata: '+repr(e))
                attempted_ids=set()
                for row in db.execute('SELECT a.*, t.stage AS task_stage,t.model AS task_model,t.variant AS task_variant FROM attempts a LEFT JOIN tasks t ON a.task_id=t.id ORDER BY a.id'):
                    rr=dict(row); attempted_ids.add(rr['task_id']); emit('all_attempts',{**rr,**provenance}); rc['saved_attempts']+=1
                    k=(label,rr['task_stage'] or 'unknown',rr['task_model'] or 'unknown',rr['task_variant'] or 'unknown',rr['status'] or 'unknown'); stats=attempt_stats[k]; stats['calls']+=1; stats['retries']+=int((rr.get('attempt') or 0)>1)
                    for field in ('seconds','input_tokens','output_tokens'):
                        if isinstance(rr.get(field),(int,float)): stats[field+'_sum']+=rr[field]; stats[field+'_observed']+=1
                for row in db.execute("SELECT * FROM tasks WHERE stage!='claim' ORDER BY id"):
                    r={**dict(row),**provenance,'review_issues':issues}; emit('all_tasks',r)
                    if r['stage']=='narrative':
                        emit('narrative_tasks_legacy',r)
                        narr_stats[(label,r['model'],r['variant'],r['status'],'task','all')]+=1
                        try:
                            d=json.loads(r['result']) if r['result'] else {}; p=json.loads(r['payload']); members={c['id']:c for c in p.get('claims',[])}
                            for i,x in enumerate(d.get('narratives',[])):
                                ids=[c['claim_id'] for c in x.get('supporting_claims',[])]; supporting=[members[c] for c in ids if c in members]
                                nr={**x,**provenance,'task_id':r['id'],'local_item_id':r['item'],'model':r['model'],'variant':r['variant'],'status':r['status'],'narrative_index':i,'publication_count':len({c['publication_id'] for c in supporting}),'domain_count':len({c['domain'] for c in supporting}),'review_issues':issues}; emit('narrative_annotations_legacy',nr)
                                if r['status']=='valid' and not issues:
                                    narr_stats[(label,r['model'],r['variant'],'valid','narrative','all')]+=1
                                    for mapping in x.get('taxonomy_mapping',[]): narr_stats[(label,r['model'],r['variant'],'valid','taxonomy_mapping',canon(mapping))]+=1
                        except Exception as e: notes.append(f'{label} narrative {r["id"]}: {e}')
                    elif r['stage']=='verify': emit('verification_tasks_legacy',r)
                # Process one article at a time; even a partly planned pilot can contribute valid rows.
                items=db.execute("SELECT DISTINCT item FROM tasks WHERE stage='claim' ORDER BY item")
                for (item,) in items:
                    rows=[dict(r) for r in db.execute("SELECT * FROM tasks WHERE stage='claim' AND item=? ORDER BY model,variant",(item,))]
                    cond={(r['model'],r['variant']) for r in rows}; group=list(issues); rc['db_articles']+=1
                    if not cond<=expected_conditions or len(cond)!=len(rows): group.append('Unexpected or duplicate condition')
                    if item not in order: group.append('Article not in order manifest')
                    if any(r['id'] in seen_task for r in rows): group.append('Duplicate task ID across included runs')
                    parsed=[]; good=[]; eligible=[]
                    for r in rows:
                        err=list(group); p=d=None
                        try:
                            p=json.loads(r['payload']); d=json.loads(r['result']) if r['result'] is not None else None
                            if p['id']!=item or keys(p)!=order.get(item) or digest(p['text'])!=order_text.get(item): raise ValueError('Payload differs from reserved article')
                            if r['id']!=digest(['claim',item,r['model'],r['variant']])[:32]: raise ValueError('Task ID mismatch')
                            if r['status']=='valid': check_valid(p,d)
                        except Exception as e: err.append(str(e))
                        parsed.append((r,p,d,err))
                        if not err and r['status'] in TERMINAL: eligible.append(r)
                        if not err and r['status']=='valid': good.append((r,p,d))
                    closed=(cond==expected_conditions and len(rows)==8 and len(eligible)==8)
                    if closed: rc['closed_articles']+=1
                    if closed and len(good)==8: rc['common_valid_articles']+=1
                    if good:
                        rc['articles_with_valid_outputs']+=1; p=good[0][1]; emit('articles',{**p,**provenance,'all_8_terminal':closed,'valid_outputs':len(good)})
                        source[(p.get('source_group'),p.get('source_year'))]+=1
                    emit('article_manifest',{'publication_id':item,**provenance,'planned_rows':len(rows),'expected_conditions':8,'eligible_terminal':len(eligible),'valid_outputs':len(good),'all_8_terminal':closed,'review_issues':group})
                    if not group: seen_task.update(r['id'] for r in rows)
                    for r,p,d,err in parsed:
                        st=r['status']; rr={**r,**provenance,'all_8_terminal':closed,'review_issues':err}; emit('all_tasks',rr)
                        coverage[(label,r['model'],r['variant'],'raw',st)]+=1
                        begun=bool(r.get('started_count') or r['id'] in attempted_ids or st in TERMINAL)
                        for cohort in ['raw']+(['quarantine'] if err else ['eligible']+(['closed'] if closed else [])):
                            started[(r['model'],r['variant'],cohort)]+=int(begun)
                        if err: coverage[(label,r['model'],r['variant'],'quarantine',st)]+=1
                        else:
                            coverage[(label,r['model'],r['variant'],'eligible',st)]+=1
                            if closed: coverage[(label,r['model'],r['variant'],'closed',st)]+=1
                        if st in TERMINAL:
                            rc['raw_terminal_tasks']+=1
                            if err: emit('quarantine_terminal_tasks',rr); rc['quarantined_terminal_tasks']+=1
                            else:
                                emit('all_terminal_claim_tasks',rr); rc['terminal_tasks']+=1
                                if closed: emit('closed_claim_tasks',rr)
                                if st=='valid': emit('valid_claim_tasks_all',rr); rc['valid_tasks']+=1
                        else: emit('pending_claim_tasks',rr); rc['nonterminal_tasks']+=1
                        if isinstance(d,dict) and p:
                            ctx={**provenance,'task_id':r['id'],'publication_id':item,'model':r['model'],'variant':r['variant'],'status':st,'article_chars':len(p.get('text','')),'context_mode':d.get('context_mode'),'context_coverage':d.get('context_coverage'),'chunk_count':d.get('chunk_count'),'chunks_completed':d.get('chunks_completed'),'input_tokens_by_segment':[s.get('input_tokens') for s in d.get('context_segments',[])],'review_issues':err}; emit('context_coverage',ctx); context_rows.append(ctx)
                            for i,c in enumerate(d.get('claims',[]) if isinstance(d.get('claims'),list) else []):
                                if not isinstance(c,dict): continue
                                try: check_claim(p['text'],c); exact=True
                                except Exception: exact=False
                                cr={**c,**provenance,'publication_id':item,'task_id':r['id'],'model':r['model'],'variant':r['variant'],'output_status':st,'claim_index':i,'exact_spans':exact,'all_8_terminal':closed,'review_issues':err}
                                if st=='valid' and not err:
                                    emit('claim_annotations',cr)
                                    if closed: emit('claim_annotations_closed',cr)
                                    for k in ('claim_type','publisher_stance','checkworthiness_level','checkability'):
                                        labels[(r['model'],r['variant'],k,canon(c.get(k)))]+=1
                                    for marker in c.get('potential_markers',[]): labels[(r['model'],r['variant'],'potential_marker',canon(marker))]+=1
                                    for role in c.get('entity_framing',[]):
                                        labels[(r['model'],r['variant'],'entity_main_role',canon(role.get('main_role')))]+=1
                                        for fine in role.get('fine_grained_roles',[]): labels[(r['model'],r['variant'],'entity_fine_role',canon(fine))]+=1
                                else: emit('partial_claim_records',cr)
                    for c in unique_claims(good):
                        x={**c,**provenance,'source_job_worker':label,'all_8_terminal':closed}; emit('claims_all_valid',x)
                        if closed: emit('claims',x)
            report['counts']=dict(rc); report['disposition']='quarantined' if issues else 'recovered'; print(label,report['disposition'],dict(rc),'issues=',issues,flush=True)
    # Additional historical EDA/figures are separate reference material, never mixed with new annotation counts.
    for i,p in enumerate(extras,1): archive(p,dest/'historical_reference'/f'{i:02d}_{p.name}',a.skip_embeddings)
    t=dest/'paper_tables'; cov=[dict(run_id=k[0],model=k[1],variant=k[2],cohort=k[3],status=k[4],count=v) for k,v in sorted(coverage.items())]; table(t/'coverage_by_run.csv',cov,['run_id','model','variant','cohort','status','count'])
    agg=C.Counter()
    for (_,m,v,c,s),n in coverage.items(): agg[m,v,c,s]+=n
    covrows=[]
    for m,v,c in sorted({k[:3] for k in agg}):
        sts={s:n for (mm,vv,cc,s),n in agg.items() if (mm,vv,cc)==(m,v,c)}; total=sum(sts.values()); terminal=sum(sts.get(s,0) for s in TERMINAL); valid=sts.get('valid',0)
        covrows.append(dict(model=m,variant=v,cohort=c,planned_db_rows=total,started_task_rows=started[m,v,c],terminal=terminal,valid=valid,invalid=sts.get('invalid',0),failed=sts.get('failed',0),nonterminal=total-terminal,valid_per_terminal=valid/terminal if terminal else None,valid_per_planned=valid/total if total else None))
    table(t/'coverage.csv',covrows,['model','variant','cohort','planned_db_rows','started_task_rows','terminal','valid','invalid','failed','nonterminal','valid_per_terminal','valid_per_planned']); shutil.copy2(t/'coverage.csv',dest/'coverage.csv')
    table(t/'label_distribution.csv',[dict(model=k[0],variant=k[1],dimension=k[2],label=json.loads(k[3]),count=v) for k,v in sorted(labels.items())],['model','variant','dimension','label','count'])
    table(t/'article_source_year.csv',[dict(source_group=k[0],source_year=k[1],articles=v) for k,v in sorted(source.items(),key=lambda x:str(x[0]))],['source_group','source_year','articles'])
    table(t/'context_coverage.csv',context_rows,['run_id','job_id','nara_version','task_id','publication_id','model','variant','status','article_chars','context_mode','context_coverage','chunk_count','chunks_completed','input_tokens_by_segment','review_issues'])
    table(t/'attempt_diagnostics.csv',[dict(run_id=k[0],stage=k[1],model=k[2],variant=k[3],status=k[4],**dict(v)) for k,v in sorted(attempt_stats.items())],['run_id','stage','model','variant','status','calls','retries','seconds_sum','seconds_observed','input_tokens_sum','input_tokens_observed','output_tokens_sum','output_tokens_observed'])
    table(t/'legacy_narrative_distribution.csv',[dict(run_id=k[0],model=k[1],variant=k[2],status=k[3],dimension=k[4],label=k[5],count=v) for k,v in sorted(narr_stats.items())],['run_id','model','variant','status','dimension','label','count'])
    table(t/'run_summary.csv',[dict(run_id=r['run_id'],job_id=r['job_id'],nara_version=r['version'],disposition=r.get('disposition'),pool_count=r.get('pool_count'),order_count=r.get('order_count'),compute_status=r.get('compute_status'),issues=r['issues'],**r['counts']) for r in reports],['run_id','job_id','nara_version','disposition','pool_count','order_count','compute_status','db_articles','closed_articles','common_valid_articles','articles_with_valid_outputs','raw_terminal_tasks','terminal_tasks','valid_tasks','nonterminal_tasks','quarantined_terminal_tasks','saved_attempts','issues'])
    human=[]
    for r in reports:
        rd=dest/'runs'/r['run_id']
        for p in sorted(rd.glob('early_human/evaluatori_*.jsonl')):
            priv=p.with_name(p.name.replace('evaluatori_','researcher_key_')); q={'run_id':r['run_id'],'public':str(p.relative_to(dest)),'key':str(priv.relative_to(dest)),'key_exists':priv.exists()}
            try:
                public=list(jl(p)); key=list(jl(priv)); ids=[x['blind_id'] for x in public]; kids=[x['blind_id'] for x in key]; q.update(outputs=len(ids),articles=len({x['publication_id'] for x in public}),unique_ids=len(set(ids)),matching_keys=set(ids)==set(kids) and len(ids)==len(kids)==len(set(ids))==len(set(kids)),sha256=sha(p))
            except Exception as e: q['error']=str(e)
            human.append(q)
    write(dest/'human_export_index.json',human)
    summary={'status':'recovery_finished_with_issues' if notes or expected-seen_jobs or any(r['issues'] for r in reports) or counts['quarantine_terminal_tasks'] else 'recovery_finished','counts':{**{n:counts[n] for n in NAMES},'articles_with_valid_outputs':counts['articles'],'closed_articles':sum(r['counts'].get('closed_articles',0) for r in reports),'common_valid_articles':sum(r['counts'].get('common_valid_articles',0) for r in reports),'raw_terminal_tasks':sum(r['counts'].get('raw_terminal_tasks',0) for r in reports),'valid_tasks':counts['valid_claim_tasks_all'],'claims_closed':counts['claims'],'saved_attempts':counts['all_attempts']},'requested_jobs':sorted(expected),'missing_jobs':sorted(expected-seen_jobs),'runs':reports,'discovery_notes':notes,'human_exports':len(human),'baseline':str(baseline),'expected_model_digests':expected_digests,'external_verification':'not_run','human_validation':'not implied; separate evaluator exports required','global_narrative_analysis':'not_run; legacy cluster IDs local to run','cutoff':'committed SQLite state after jobs stopped','coverage_denominator':'database task rows (not entire reserved pool); started_task_rows counts started_count, saved attempts, or terminal state; attempts count segment-level/retry calls, not distinct tasks; closed cohort only exactly eight eligible terminal outcomes','extra_reference_directories':[str(p) for p in extras]}
    write(dest/'summary.json',summary); (dest/'INCOMPLETE.json').unlink(); print(json.dumps({k:v for k,v in summary.items() if k not in ('runs','expected_model_digests')},ensure_ascii=False,indent=2)); print('OUTPUT',dest)

if __name__=='__main__': main()
