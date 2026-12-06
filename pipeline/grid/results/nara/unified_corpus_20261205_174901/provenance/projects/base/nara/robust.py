"""Reference-free production. Preserve results, distinguish completed vs partial goals."""
import time, json, gc
from collections import defaultdict, Counter
from .core import *


def complete_items(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['item']].append(r)
    return {i for i,rs in groups.items() if len(rs)==8 and all(r['status'] in TERMINAL for r in rs)}

def quality(rows,cfg):
    by=defaultdict(list)
    for r in rows: by[(r['model'],r['variant'])].append(r)
    return [{'model':m,'variant':v,'terminal':len(by[m,v]),'valid':sum(r['status']=='valid' for r in by[m,v]),'valid_rate':sum(r['status']=='valid' for r in by[m,v])/max(1,len(by[m,v]))} for m in cfg['models'] for v in VARIANTS]

def execute_reference_free(store,backend,cfg,root,articles,overall):
    from .run import pilot,stage_run
    from .data import claims_from,Encoder,prepare_narratives
    from .report import export,early_human_export,balanced_attempt_export
    from .topics import topics
    import requests, torch
    issues=[]
    def issue(stage,reason,**kw):
        issues.append({'stage':stage,'reason':reason,**kw}); event('stage_warning',stage=stage,reason=reason,**kw)
    def mark(stage,**kw): writej(root/'compute_status.json',{'status':stage,'human_validation':'pending',**kw})
    def unload():
        for port in cfg['ports']:
            try:
                loaded=requests.get(f'http://127.0.0.1:{port}/api/ps',timeout=10).json().get('models',[])
                for x in loaded:
                    requests.post(f'http://127.0.0.1:{port}/api/generate',json={'model':x['name'],'keep_alive':0},timeout=15).raise_for_status()
            except Exception as e: event('unload_warning',port=port,error=str(e))
        gc.collect(); torch.cuda.empty_cache()
    claim_deadline=min(overall-(cfg['narrative_stage_hours']+3)*3600,time.monotonic()+cfg['claim_stage_hours']*3600)
    if claim_deadline<=time.monotonic(): raise RuntimeError('No claim stage time budget')
    mark('claim_pilot')
    duration=pilot(store,backend,cfg,articles,claim_deadline)
    pilot_rows=store.rows('claim')
    useful_pilot=any(r['status']=='valid' or (r.get('result') and json.loads(r['result']).get('claims')) for r in pilot_rows)
    # Use the measured rate to report an estimate, not as a fatal minimum or hard cap.
    projected=cfg['pilot_articles']+int(max(0,claim_deadline-time.monotonic())/max(duration,1)*cfg['pilot_articles']*.70)
    n=min(len(articles),cfg['target_articles']); store.freeze('selected_n',n)
    writejl(root/'benchmark_articles.jsonl',articles[:n]); store.plan('claim',articles[:n],cfg['models'],cfg['block_size'])
    event('experiment_plan',selected=n,projected=projected,conditions=8,claim_tasks=n*8)
    mark('claim_annotation',projected_articles=projected)
    # A bad pilot is evidence, not a reason to discard other models. The hard infrastructure circuit breaker still applies.
    if (root/'closed_claim_items.json').exists():
        ids=set(readj(root/'closed_claim_items.json')); claimrows=[r for r in store.rows('claim') if r['item'] in ids]
    elif useful_pilot:
        claimrows=stage_run(store,backend,cfg,'claim',claim_deadline,cfg['min_articles']); writej(root/'closed_claim_items.json',sorted({r['item'] for r in claimrows}))
    else:
        issue('claim','pilot produced no valid outputs or salvageable claims; stopped new annotation calls')
        rows=store.rows('claim'); ids=complete_items(rows); claimrows=[r for r in rows if r['item'] in ids]; writej(root/'closed_claim_items.json',sorted(ids))
    claims=claims_from(claimrows); writejl(root/'claims.jsonl',claims)
    cq=quality(claimrows,cfg); closed=len(complete_items(claimrows)); common=len({i for i in complete_items(claimrows) if all(r['status']=='valid' for r in claimrows if r['item']==i)})
    if closed<n: issue('claim','target not fully processed within budget',closed=closed,planned=n)
    if closed<cfg['min_articles']: issue('claim','minimum complete articles not met',closed=closed,minimum=cfg['min_articles'])
    if any(x['valid_rate']<cfg['min_valid_rate'] for x in cq): issue('claim','condition validity target not met',conditions=cq)
    early=early_human_export(claimrows,cfg,root); all_attempts=balanced_attempt_export(claimrows,cfg,root)
    if not early: issue('human_export','fewer than 25 common valid nonempty articles')
    event('claim_checkpoint',closed_articles=closed,common_valid_articles=common,claims=len(claims),early_human_ready=early)
    export(store,cfg,root)
    if cfg.get('nara25_claims_first'):
        unload()
        summary={'status':'compute_finished_partial','human_validation':'pending','external_verification':'not_run','narrative_stage':'deferred_global','topic_stage':'deferred_global','closed_claim_articles':closed,'common_valid_claim_articles':common,'claims':len(claims),'early_human_ready':early,'early_human_all_attempts_ready':all_attempts,'closed_narrative_items':0,'issues':issues,'claim_condition_quality':cq,'narrative_condition_quality':[]}
        writej(root/'completion_summary.json',summary); writej(root/'compute_status.json',summary)
        event('claims_first_finished',closed_claim_articles=closed,common_valid_claim_articles=common,claims=len(claims),issues=len(issues))
        return
    unload(); event('verification_skipped',reason='no independently validated external evidence')
    nr=[]; ni=[]
    if claims and time.monotonic()<overall-3600:
        mark('narrative_preparation')
        enc=None
        try:
            if (root/'narrative_items.jsonl').exists(): ni=readjl(root/'narrative_items.jsonl')
            else: enc=Encoder(cfg); ni=prepare_narratives(cfg,root,claims,enc,[])
        except Exception as e:
            issue('narrative_preparation',repr(e)); ni=[]
        finally:
            del enc; gc.collect(); torch.cuda.empty_cache()
        if ni:
            store.freeze('narrative_items',ni); store.plan('narrative',ni,cfg['models'],min(cfg['block_size'],6)); mark('narrative_annotation')
            if (root/'closed_narrative_items.json').exists():
                ids=set(readj(root/'closed_narrative_items.json')); nr=[r for r in store.rows('narrative') if r['item'] in ids]
            else: nr=stage_run(store,backend,cfg,'narrative',min(overall-3600,time.monotonic()+cfg['narrative_stage_hours']*3600),min(20,len(ni)))
        if len(complete_items(nr))<len(ni): issue('narrative','planned narrative items not fully processed',planned=len(ni),closed=len(complete_items(nr)))
        if len(complete_items(nr))<20: issue('narrative','fewer than 20 complete narrative candidates',available=len(ni),closed=len(complete_items(nr)))
        nq=quality(nr,cfg)
        if nr and any(x['valid_rate']<cfg['min_valid_rate'] for x in nq): issue('narrative','condition validity target not met',conditions=nq)
    else: issue('narrative','no complete valid claims or insufficient time')
    writej(root/'closed_narrative_items.json',sorted({r['item'] for r in nr}))
    unload(); mark('reporting'); export(store,cfg,root)
    # Topic modelling is supplementary; a failure cannot erase valid LLM annotation results.
    if time.monotonic()<overall-1200:
        mark('topic_modelling')
        try: topics(cfg,root,overall)
        except Exception as e: issue('topics',repr(e))
    else: issue('topics','insufficient walltime; run separate topic job')
    summary={'status':'compute_finished_partial' if issues else 'compute_finished','human_validation':'pending','external_verification':'not_run','closed_claim_articles':closed,'common_valid_claim_articles':common,'claims':len(claims),'early_human_ready':early,'early_human_all_attempts_ready':all_attempts,'closed_narrative_items':len(complete_items(nr)),'issues':issues,'claim_condition_quality':cq,'narrative_condition_quality':quality(nr,cfg)}
    writej(root/'completion_summary.json',summary); writej(root/'compute_status.json',summary); event(summary['status'],closed_claim_articles=closed,common_valid_claim_articles=common,early_human_ready=early,issues=len(issues))
