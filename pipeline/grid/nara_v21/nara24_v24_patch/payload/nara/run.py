import argparse, concurrent.futures as cf, logging, os, sys, time, threading, random, json, shutil, platform
from pathlib import Path
from collections import Counter, defaultdict
from .core import *
from .backend import Backend, metadata
from .data import *
from .prompts import render, SCHEMAS, EXAMPLES


def run_block(store,backend,cfg,stage,block,deadline):
    """Two independent GPU queues. One model loaded per GPU; bounded concurrent HTTP calls.
    Only this coordinator writes to SQLite; all work is checkpointed after each task.
    """
    todo=[r for r in store.rows(stage,block) if r['status']=='pending'];
    if not todo: return True
    groups={m:[r for r in todo if r['model']==m] for m in cfg['models']}; started=time.monotonic(); total=len(todo); done=0; streak=Counter(); stop=threading.Event()
    # Each lane starts next model after prior finishes, avoiding simultaneous model loads on one GPU.
    import queue
    results=queue.Queue(); workers=[]
    def lane(port,models):
        try:
            for m in models:
                rows=groups[m]; event('model_start',stage=stage,block=block,model=m,port=port,pending=len(rows)); start=time.monotonic(); n=0
                with cf.ThreadPoolExecutor(max_workers=cfg['parallel_requests_per_gpu']) as pool:
                    it=iter(rows); futures={}
                    def submit():
                        if stop.is_set() or time.monotonic()>=deadline: return False
                        try: row=next(it)
                        except StopIteration: return False
                        futures[pool.submit(backend.task,row,port,deadline)]=row; return True
                    for _ in range(cfg['parallel_requests_per_gpu']): submit()
                    while futures:
                        ready,_=cf.wait(futures,timeout=10,return_when=cf.FIRST_COMPLETED)
                        for f in ready:
                            row=futures.pop(f)
                            try: res=f.result()
                            except Exception as e: res=('failed',None,repr(e),[],0)
                            n+=1; results.put((row,res)); status=res[0]
                            event('model_progress',stage=stage,block=block,model=m,variant=row['variant'],item=row['item'],completed=n,planned=len(rows),eta_model_seconds=round((time.monotonic()-start)/n*(len(rows)-n)),status=status)
                            submit()
                if stop.is_set() or time.monotonic()>=deadline: break
                # Explicitly unload to avoid interference with the next model.
                import requests
                try: requests.post(f'http://127.0.0.1:{port}/api/generate',json={'model':m,'keep_alive':0},timeout=30).raise_for_status()
                except Exception as e: event('unload_warning',model=m,error=str(e))
        finally: results.put(None)
    for i,port in enumerate(cfg['ports']):
        t=threading.Thread(target=lane,args=(port,cfg['models'][i::2]),daemon=True); t.start(); workers.append(t)
    finished=0
    while finished<len(workers):
        try: item=results.get(timeout=15)
        except queue.Empty:
            event('heartbeat',stage=stage,block=block,done=done,remaining=total-done,deadline_seconds=max(0,round(deadline-time.monotonic()))); continue
        if item is None: finished+=1; continue
        row,(status,result,error,attempts,seconds)=item
        # Backend commits each completed call immediately, even before article completion.
        store.finish(row['id'],status,result,error,seconds); done+=1
        m=row['model']
        # Invalid model output is an observed experimental failure, not a dead GPU.
        if cfg.get('robust_production'):
            streak[m]=streak[m]+1 if status=='failed' else (0 if status in ('valid','invalid') else streak[m])
        else: streak[m]=0 if status=='valid' else (streak[m]+1 if status!='pending' else streak[m])
        event('task_complete',stage=stage,block=block,task_id=row['id'],model=m,variant=row['variant'],item=row['item'],status=status,error=error,seconds=round(seconds,2),calls=len(attempts),claims=len(result.get('claims',[])) if result else None,coverage=result.get('context_coverage') if result else None,done=done,planned=total,eta_block_seconds=round((time.monotonic()-started)/done*(total-done)))
        if status!='pending' and streak[m]>=cfg['max_consecutive_failures']:
            stop.set(); event('circuit_breaker',model=m,reason='consecutive failures',count=streak[m])
    if stop.is_set(): raise RuntimeError('Circuit breaker: investigate logs, do not continue a systematically failing model')
    return not any(r['status']=='pending' for r in store.rows(stage,block))


def stage_run(store,backend,cfg,stage,deadline,min_items=1):
    rows=store.rows(stage); blocks=sorted({r['block'] for r in rows}); start=time.monotonic()
    for b in blocks:
        if time.monotonic()>=deadline: break
        t=time.monotonic(); complete=run_block(store,backend,cfg,stage,b,deadline)
        audit=store.audit(stage); remaining_tasks=sum(x['pending'] for x in audit); terminal_tasks=sum(x['terminal'] for x in audit); event('coverage',stage=stage,block=b,elapsed=round(time.monotonic()-t),conditions=audit,eta_stage_seconds=round((time.monotonic()-start)*remaining_tasks/max(1,terminal_tasks)))
        if not complete: break
        # Assess only complete blocks, including terminal invalid outputs.
        closed=[r for r in store.rows(stage) if r['block']<=b]
        if stage=='claim' and cfg.get('paths',{}).get('output'):
            from .report import early_human_export, balanced_attempt_export
            early_human_export(closed,cfg,Path(cfg['paths']['output']))
            if cfg.get('robust_production'): balanced_attempt_export(closed,cfg,Path(cfg['paths']['output']))
        for model in cfg['models']:
            for v in VARIANTS:
                sel=[r for r in closed if r['model']==model and r['variant']==v]
                if sel and sum(r['status']=='valid' for r in sel)/len(sel)<cfg['min_valid_rate']:
                    if cfg.get('robust_production'): event('quality_warning',stage=stage,model=model,variant=v,valid=sum(r['status']=='valid' for r in sel),terminal=len(sel),threshold=cfg['min_valid_rate'])
                    else: raise RuntimeError(f'Quality gate failed {stage} {model} {v}; inspect attempts')
        elapsed=time.monotonic()-t
        if elapsed>1 and b!=blocks[-1] and time.monotonic()+elapsed*1.25>deadline: event('budget_stop_before_next_block',stage=stage,block=b); break
    rows=store.rows(stage); by=defaultdict(list)
    for r in rows: by[r['item']].append(r)
    closed_blocks={b for b in blocks if all(r['status'] in TERMINAL for r in rows if r['block']==b)}
    closed=[i for i,v in by.items() if len(v)==8 and all(r['status'] in TERMINAL for r in v) and (cfg.get('robust_production') or v[0]['block'] in closed_blocks)]
    if len(closed)<min_items:
        if cfg.get('robust_production'): event('stage_shortfall',stage=stage,closed=len(closed),minimum=min_items)
        else: raise RuntimeError(f'{stage} only {len(closed)} closed items; minimum {min_items}')
    common=[i for i,v in by.items() if len(v)==8 and all(r['status']=='valid' for r in v)]
    event('stage_done',stage=stage,closed=len(closed),common_valid=len(common),planned_items=len(by),stage_budget_remaining_seconds=max(0,round(deadline-time.monotonic())))
    return [r for r in rows if r['item'] in closed]


def pilot(store,backend,cfg,articles,deadline):
    store.plan('claim',articles[:cfg['pilot_articles']],cfg['models'],cfg['block_size'])
    t=time.monotonic()
    existing=store.db.execute("SELECT value FROM metadata WHERE key='selected_n'").fetchone()
    if existing: rows=[r for r in store.rows('claim') if r['item'] in {a['id'] for a in articles[:cfg['pilot_articles']]}]
    else: rows=stage_run(store,backend,cfg,'claim',deadline,cfg['pilot_articles'])
    duration=time.monotonic()-t
    for m in cfg['models']:
        for v in VARIANTS:
            subset=[r for r in rows if r['model']==m and r['variant']==v]; valid=[r for r in subset if r['status']=='valid']; with_claims=sum(bool(json.loads(r['result'])['claims']) for r in valid)
            if not valid or with_claims/len(valid)<cfg['min_pilot_claim_rate']:
                if cfg.get('robust_production'): event('pilot_quality_warning',model=m,variant=v,valid=len(valid),nonempty=with_claims,terminal=len(subset))
                else: raise RuntimeError(f'Pilot empty-claim rate too high: {m} {v}')
    # Actual batch wall time measured only on first run; resume uses stored pilot duration.
    previous=store.db.execute("SELECT value FROM metadata WHERE key='pilot_seconds'").fetchone()
    if previous: duration=json.loads(previous[0])
    else: store.freeze('pilot_seconds',duration)
    event('pilot_completed' if cfg.get('robust_production') else 'pilot_passed',duration_seconds=duration,articles=cfg['pilot_articles'],valid=sum(r['status']=='valid' for r in rows),terminal=len(rows)); return duration


def main():
    a=argparse.ArgumentParser(); a.add_argument('--config',default='config.json'); a.add_argument('--prepare-only',action='store_true'); a.add_argument('--audit-only',action='store_true'); a.add_argument('--smoke-only',action='store_true'); a.add_argument('--started-at',type=float,default=None); args=a.parse_args(); cfg=readj(args.config); root=Path(cfg['paths']['output']); root.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(root/'events.jsonl',encoding='utf-8')]);
    from .report import export
    store=Store(root/'experiment.sqlite')
    if args.audit_only: export(store,cfg,root); return
    # Prevent silent config or code drift on resume.
    store.freeze('config',cfg); store.freeze('code', {p.name:digest(p.read_text()) for p in Path(__file__).parent.glob('*.py')}); tax=load_tax(cfg['paths']['taxonomy']); facts=load_factchecks(cfg['paths']['factchecks'],cfg) if cfg.get('external_factchecks',True) else []; store.freeze('taxonomy',tax); store.freeze('factchecks',facts)
    writej(root/'config_snapshot.json',cfg); writej(root/'taxonomy_snapshot.json',tax); writejl(root/'factchecks_private.jsonl',facts); writej(root/'demonstrations.json',EXAMPLES); writej(root/'schemas.json',SCHEMAS)
    if cfg.get('compact_wire'):
        from .compact import _claim_examples,_narr_examples,CLAIM_RULES,NARR_RULES
        writej(root/'wire_demonstrations.json',{'claim':_claim_examples(),'narrative':_narr_examples(),'rules':{'claim':CLAIM_RULES,'narrative':NARR_RULES}})
    # NARA24 reference-free production v2.3
    if not cfg.get('external_factchecks',True):
        event('external_factchecks_disabled',reason='unvalidated reference set excluded')
        writej(root/'verification_status.json',{'status':'not_run','reason':'no independently validated external reference set','automatic_veracity_metrics':False})
    start_wall=args.started_at or time.time(); remaining=cfg['wall_hours']*3600-(time.time()-start_wall); overall=time.monotonic()+remaining-600
    if remaining<=600: raise RuntimeError('Insufficient remaining walltime')
    if args.smoke_only:
        from .smoke import smoke
        meta=metadata(cfg); smoke(cfg,tax,meta,root); return
    # NARA24 profile v2.2: run GPU checks before the expensive preparation.
    if cfg.get('profile')=='nara24':
        event('preflight_start')
        from .smoke import smoke
        premeta=metadata(cfg)
        if cfg.get('production_smoke', True):
            smoke(cfg,tax,premeta,root)
        else:
            event('production_smoke_skipped',reason='disabled by configuration; real-data pilot retained')
        event('preflight_passed')
        if time.monotonic()>=overall-3600: raise RuntimeError('Insufficient time after preflight')
    event('benchmark_preparation_start')
    if (root/'article_order.jsonl').exists(): articles=readjl(root/'article_order.jsonl')
    else: articles=prepare(cfg,root,facts)
    store.freeze('article_order_hash',digest(articles))
    event('benchmark_preparation_done',articles=len(articles))
    if args.prepare_only: return
    meta=metadata(cfg); store.freeze('model_metadata',meta); writej(root/'model_metadata.json',meta)
    import requests, subprocess
    versions={'python':sys.version,'ollama':requests.get(f'http://127.0.0.1:{cfg["ports"][0]}/api/version',timeout=10).json(),'gpu':subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],capture_output=True,text=True).stdout,'pip_freeze':subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True).stdout}; writej(root/'runtime.json',versions)
    backend=Backend(cfg,tax,meta,root/'experiment.sqlite')
    if cfg.get('production_smoke', True) and not (root/'smoke_passed.json').exists():
        from .smoke import smoke
        smoke(cfg,tax,meta,root)
    if cfg.get('robust_production') and not cfg.get('external_factchecks',True):
        from .robust import execute_reference_free
        try: execute_reference_free(store,backend,cfg,root,articles,overall)
        except BaseException as e:
            event('run_failed',error=repr(e)); writej(root/'compute_status.json',{'status':'incomplete','error':repr(e),'human_validation':'pending'}); raise
        finally:
            try: export(store,cfg,root)
            except Exception as e: event('report_error',error=repr(e)); raise
        return
    try:
        # Reserve time for verification/narratives/embeddings; pilot size independent of outcomes.
        claim_deadline=min(overall-(cfg['verify_stage_hours']+cfg['narrative_stage_hours']+3)*3600,time.monotonic()+cfg['claim_stage_hours']*3600)
        if claim_deadline<=time.monotonic(): raise RuntimeError('No claim stage time budget')
        d=pilot(store,backend,cfg,articles,claim_deadline)
        prev=store.db.execute("SELECT value FROM metadata WHERE key='selected_n'").fetchone()
        if prev: n=json.loads(prev[0])
        else:
            # Estimate conservatively from wall-clock pilot, cap to target, use common blocks.
            projected=cfg['pilot_articles']+int(max(0,claim_deadline-time.monotonic())/max(d,1)*cfg['pilot_articles']*.70)
            if projected<cfg['min_articles']: raise RuntimeError(f'Pilot projects only {projected} articles under budget. Tune throughput before production.')
            n=min(len(articles),cfg['target_articles'],max(cfg['min_articles'],projected//cfg['block_size']*cfg['block_size'])); store.freeze('selected_n',n)
        writejl(root/'benchmark_articles.jsonl',articles[:n]); store.plan('claim',articles[:n],cfg['models'],cfg['block_size']); event('experiment_plan',selected=n,conditions=8,claim_tasks=n*8)
        if (root/'claims.jsonl').exists():
            claims=readjl(root/'claims.jsonl'); closed_ids=set(readj(root/'closed_claim_items.json')); claimrows=[r for r in store.rows('claim') if r['item'] in closed_ids]
        else:
            claimrows=stage_run(store,backend,cfg,'claim',claim_deadline,cfg['min_articles']); claims=claims_from(claimrows); writej(root/'closed_claim_items.json',sorted({r['item'] for r in claimrows})); writejl(root/'claims.jsonl',claims)
        if not claims: raise RuntimeError('No valid claims')
        from .report import early_human_export
        if not early_human_export(claimrows,cfg,root): raise RuntimeError('Cannot export 200 balanced nonempty outputs: fewer than 25 common valid articles. Inspect logs.')
        # Unload all LLMs before GPU embedding to release memory.
        for port in cfg['ports']:
            for m in cfg['models']:
                try: requests.post(f'http://127.0.0.1:{port}/api/generate',json={'model':m,'keep_alive':0},timeout=15)
                except Exception: pass
        import torch, gc
        if not cfg.get('external_factchecks',True):
            vr=[]
            event('verification_skipped',reason='no validated external evidence; all extracted claims remain unverified')
        else:
            enc=Encoder(cfg)
            if (root/'verification_items.jsonl').exists(): vi=readjl(root/'verification_items.jsonl')
            else: vi=prepare_verification(cfg,root,claims,facts,enc)
            store.freeze('verification_items',vi); store.plan('verify',vi,cfg['models'],min(cfg['block_size'],25)); del enc
            import torch, gc; gc.collect(); torch.cuda.empty_cache()
            if (root/'closed_verify_items.json').exists():
                closed_ids=set(readj(root/'closed_verify_items.json')); vr=[r for r in store.rows('verify') if r['item'] in closed_ids]
            else:
                vr=stage_run(store,backend,cfg,'verify',min(overall-(cfg['narrative_stage_hours']+2)*3600,time.monotonic()+cfg['verify_stage_hours']*3600),min(50,len(vi))); writej(root/'closed_verify_items.json',sorted({r['item'] for r in vr}))
        enc=Encoder(cfg)
        if (root/'narrative_items.jsonl').exists(): ni=readjl(root/'narrative_items.jsonl')
        else: ni=prepare_narratives(cfg,root,claims,enc,vr)
        store.freeze('narrative_items',ni); store.plan('narrative',ni,cfg['models'],10); del enc; gc.collect(); torch.cuda.empty_cache()
        if (root/'closed_narrative_items.json').exists():
            closed_ids=set(readj(root/'closed_narrative_items.json')); nr=[r for r in store.rows('narrative') if r['item'] in closed_ids]
        else:
            nr=stage_run(store,backend,cfg,'narrative',min(overall-3600,time.monotonic()+cfg['narrative_stage_hours']*3600),min(20,len(ni))); writej(root/'closed_narrative_items.json',sorted({r['item'] for r in nr}))
        event('reporting_start')
        export(store,cfg,root)
        event('topic_stage_start')
        from .topics import topics
        if time.monotonic()<overall-1200: topics(cfg,root,overall)
        else: event('topic_stage_not_run',reason='walltime; run separate topic job'); raise RuntimeError('Topic evaluation incomplete')
        event('compute_finished',claim_tasks=len(claimrows),verification_tasks=len(vr),narrative_tasks=len(nr),human_validation='pending')
        writej(root/'compute_status.json',{'status':'compute_finished','human_validation':'pending','external_verification':'enabled' if cfg.get('external_factchecks',True) else 'not_run'})
    except BaseException as e:
        event('run_failed',error=repr(e)); writej(root/'compute_status.json',{'status':'incomplete','error':repr(e),'human_validation':'pending'}); raise
    finally:
        try: export(store,cfg,root)
        except Exception as e: event('report_error',error=repr(e)); raise
if __name__=='__main__': main()
