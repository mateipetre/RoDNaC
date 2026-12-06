"""Export all counts from SQLite, and blinded human evaluation tasks. No LLM judge."""
from .core import *
from collections import defaultdict, Counter
import csv, random

def csvout(path,rows,fields=None):
    rows=list(rows); keys=fields or list(dict.fromkeys(k for r in rows for k in r));
    if not keys: return
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows({k:canonical(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)

def export(store,cfg,root):
    import pandas as pd
    tables=root/'tables'; tables.mkdir(exist_ok=True); allrows=store.rows(); stages=('claim','verify','narrative')
    csvout(tables/'coverage.csv',[x for s in stages for x in store.audit(s)])
    attempts=[dict(r) for r in store.db.execute('SELECT * FROM attempts ORDER BY id')]; csvout(tables/'attempts_diagnostics.csv',[{k:v for k,v in r.items() if k!='raw'} for r in attempts]); writejl(root/'attempts_raw.jsonl',attempts)
    csvout(tables/'task_manifest.csv',[{k:v for k,v in r.items() if k not in ('payload','result')} for r in allrows]); writejl(root/'task_results.jsonl',allrows)
    for stage in stages:
        data=[r for r in allrows if r['stage']==stage]; csvout(tables/f'{stage}_tasks.csv',[{k:v for k,v in r.items() if k!='payload'} for r in data])
    claims=[]; narratives=[]; verifies=[]; quality=defaultdict(Counter); labels=Counter()
    for r in allrows:
        if r['result'] is None: continue
        x=json.loads(r['result']); p=json.loads(r['payload']); base={k:r[k] for k in ('id','item','model','variant','status')}; k=(r['model'],r['variant'])
        if r['stage']=='claim':
            if r['status']=='valid': quality[k]['valid_articles']+=1; quality[k]['empty_articles']+=int(not x['claims']); quality[k]['covered_articles']+=int(x['context_coverage']==1)
            for c in x['claims']:
                strict=p['text'][c['evidence_start']:c['evidence_end']]==c['evidence_quote']; claims.append({**base,**c,'strict_exact_match':strict,'normalised_exact_match':norm(c['evidence_quote']) in norm(p['text'])});
                if r['status']=='valid':
                    quality[k]['claims']+=1; quality[k]['strict']+=int(strict); quality[k]['normalised']+=int(norm(c['evidence_quote']) in norm(p['text'])); labels[('claim_type',r['model'],r['variant'],c['claim_type'])]+=1; labels[('stance',r['model'],r['variant'],c['publisher_stance'])]+=1; labels[('checkworthiness',r['model'],r['variant'],c['checkworthiness_level'])]+=1
        elif r['stage']=='verify':
            verifies.append({**base,**x}); labels[('veracity',r['model'],r['variant'],x['veracity_label'])]+=1
        else:
            for n in x['narratives']:
                member={c['id']:c for c in p['claims']}; ids=[c['claim_id'] for c in n['supporting_claims']]; narratives.append({**base,**n,'publication_count':len({member[i]['publication_id'] for i in ids}),'domain_count':len({member[i]['domain'] for i in ids}),'endorsing_publications':len({member[i]['publication_id'] for i in ids if member[i]['stance']=='endorses'})})
    csvout(tables/'claim_annotations.csv',claims); csvout(tables/'verification_annotations.csv',verifies); csvout(tables/'narrative_annotations.csv',narratives)
    for name,data in [('claim_annotations',claims),('verification_annotations',verifies),('narrative_annotations',narratives)]:
        if data:
            try:
                df=pd.DataFrame(data); mapper=lambda x:canonical(x) if isinstance(x,(dict,list)) else x; df=df.map(mapper) if hasattr(df,'map') else df.applymap(mapper); df.to_parquet(root/f'{name}.parquet',index=False)
            except Exception as e:
                event('parquet_export_warning',table=name,error=repr(e))
                # CSV and raw JSONL above remain authoritative and available.
    csvout(tables/'label_distribution.csv',[dict(dimension=d,model=m,variant=v,label=l,count=n) for (d,m,v,l),n in sorted(labels.items())]); csvout(tables/'claim_structural_quality.csv',[{'model':k[0],'variant':k[1],**dict(v),'strict_rate':v['strict']/max(1,v['claims']),'normalised_rate':v['normalised']/max(1,v['claims'])} for k,v in quality.items()])
    # Original independent gold claim benchmark; not automatic labels for matched articles.
    if (root/'verification_gold_private.jsonl').exists():
        from sklearn.metrics import f1_score,accuracy_score
        gold={x['id']:x['verdict'] for x in readjl(root/'verification_gold_private.jsonl')}; by=defaultdict(dict)
        for r in verifies:
            if r['item'] in gold and r['status']=='valid': by[(r['model'],r['variant'])][r['item']]=r['veracity_label']
        common=set.intersection(*(set(v) for v in by.values())) if len(by)==8 else set(); met=[]
        for k,v in by.items():
            ids=sorted(common); ys=[gold[i] for i in ids]; ps=[v[i] for i in ids]; met.append({'model':k[0],'variant':k[1],'gold_planned':len(gold),'valid_gold':len(v),'matched_gold':len(ids),'macro_f1':f1_score(ys,ps,average='macro',zero_division=0) if ids else None,'accuracy':accuracy_score(ys,ps) if ids else None})
        csvout(tables/'verification_gold_metrics.csv',met)
        if common:
            from sklearn.metrics import cohen_kappa_score
            import itertools
            csvout(tables/'inter_model_veracity_agreement.csv',[{'condition_a':str(a),'condition_b':str(b),'n':len(common),'kappa':cohen_kappa_score([by[a][i] for i in sorted(common)],[by[b][i] for i in sorted(common)])} for a,b in itertools.combinations(by,2)])
    # Freeze human export once all three stages contain rows, do not overwrite completed annotation files.
    # NARA24 reference-free production v2.3
    required_stages=stages if cfg.get('external_factchecks',True) else ('claim','narrative')
    if all((root/f'closed_{s}_items.json').exists() for s in required_stages) and not (root/'human'/'private_key.jsonl').exists(): human_export(allrows,cfg,root)
    contexts=[]
    for r in allrows:
        if r['stage']=='claim' and r['result']:
            x=json.loads(r['result']); p=json.loads(r['payload'])
            contexts.append({'task_id':r['id'],'item':r['item'],'model':r['model'],'variant':r['variant'],'status':r['status'],'context_mode':x.get('context_mode'),'article_chars':len(p['text']),'article_utf8_bytes':len(p['text'].encode()),'coverage':x.get('context_coverage'),'segments':x.get('chunk_count'),'segments_completed':x.get('chunks_completed'),'input_tokens_by_segment':[c.get('input_tokens') for c in x.get('context_segments',[])],'segment_offsets':[[c['start'],c['end']] for c in x.get('context_segments',[])]})
    csvout(tables/'context_coverage.csv',contexts)
    common=[]
    for stage in stages:
        by=defaultdict(list)
        for r in allrows:
            if r['stage']==stage: by[r['item']].append(r)
        common.append({'stage':stage,'items_planned':len(by),'items_all_terminal':sum(len(v)==8 and all(x['status'] in TERMINAL for x in v) for v in by.values()),'items_all_valid':sum(len(v)==8 and all(x['status']=='valid' for x in v) for v in by.values())})
    csvout(tables/'common_coverage.csv',common)
    summary={s:dict(Counter(r['status'] for r in allrows if r['stage']==s)) for s in stages}; writej(root/'experiment_audit.json',{'tasks':summary,'inference_calls_logged':len(attempts),'retry_calls_logged':sum(r['attempt']>1 for r in attempts),'claim_records':len(claims),'valid_claim_records':sum(x['status']=='valid' for x in claims),'partial_claim_records':sum(x['status']!='valid' for x in claims),'narrative_records':len(narratives),'valid_narrative_records':sum(x['status']=='valid' for x in narratives),'human_validation':'not implied by structural validity','external_verification':'enabled' if cfg.get('external_factchecks',True) else 'not_run','automatic_veracity_metrics_available':bool(cfg.get('external_factchecks',True) and (root/'verification_gold_private.jsonl').exists())})

def human_export(rows,cfg,root):
    h=root/'human'; h.mkdir(exist_ok=True); rng=random.Random(cfg['seed']); keys=[]; samples=[]; refs=[]
    article_map={x['id']:x for x in readjl(root/'benchmark_articles.jsonl')}
    claim_map={x['id']:x for x in readjl(root/'claims.jsonl')}
    plan=[('claim',cfg['human_articles']),('narrative',cfg['human_clusters'])]
    if cfg.get('external_factchecks',True): plan.insert(1,('verify',cfg['human_claims']))
    for stage,n in plan:
        by=defaultdict(list); closed=set(readj(root/f'closed_{stage}_items.json'))
        for r in rows:
            if r['stage']==stage and r['item'] in closed: by[r['item']].append(r)
        ids=sorted(i for i,v in by.items() if len(v)==8 and all(x['status']=='valid' for x in v)); rng.shuffle(ids)
        if stage=='claim' and (root/'early_human'/'researcher_key_200.jsonl').exists():
            early=list(dict.fromkeys(x['publication_id'] for x in readjl(root/'early_human'/'researcher_key_200.jsonl')))
            ids=early+[i for i in ids if i not in set(early)]
        for i in ids[:n]:
            p=json.loads(by[i][0]['payload']); source_ids=([i] if stage=='claim' else ([claim_map[i]['publication_id']] if stage=='verify' and i in claim_map else ([c['publication_id'] for c in p['claims']] if stage=='narrative' else []))); originals=[{k:article_map[j].get(k) for k in ('id','url','text','publication_date','title')} for j in dict.fromkeys(source_ids) if j in article_map]; refs.append({'stage':stage,'item':i,'input':p,'original_articles':originals});
            for r in by[i]:
                blind=digest([cfg['seed'],'early' if stage=='claim' else 'blind',r['id']])[:20]; keys.append({'blind_id':blind,'task_id':r['id'],'model':r['model'],'variant':r['variant'],'stage':stage,'item':i}); samples.append({'blind_id':blind,'stage':stage,'item':i,'input':p,'original_articles':originals,'prediction':json.loads(r['result'])})
    rng.shuffle(samples); writejl(h/'private_key.jsonl',keys); (h/'private_key.jsonl').chmod(0o600); writejl(h/'reference_inputs.jsonl',refs); writejl(h/'blind_tasks.jsonl',samples)
    # Both reviewers receive identical IDs. Reference gold is entered BEFORE seeing predictions.
    for reviewer in ('R1','R2','R3'):
        csvout(h/f'{reviewer}_ratings.csv',[{'blind_id':x['blind_id'],'stage':x['stage'],'item':x['item'],'claim_correctness':'','normalisation':'','evidence_grounding':'','stance_correctness':'','checkworthiness_correctness':'','entity_framing_correctness':'','veracity_correctness':'','narrative_coherence':'','membership':'','faithfulness':'','recurrence':'','specificity':'','factual_grounding':'','taxonomy_correctness':'','accepted':'','external_urls':'','rationale_ro':''} for x in samples]);
        writejl(h/f'{reviewer}_reference_template.jsonl',[{'stage':x['stage'],'item':x['item'],'gold_claims':[],'gold_veracity':None,'gold_narratives':[],'reviewed':False,'external_urls':[],'rationale_ro':''} for x in refs]);
    writejl(h/'adjudicated_matches_template.jsonl',[{'blind_id':x['blind_id'],'claim_pairs':[],'narratives':[]} for x in samples])
    factref={r['id']:{'source':r['source'],'factcheck_url':r['factcheck_url'],'evidence_url':r['evidence_url'],'original_urls':r.get('original_urls',[])} for r in readjl(root/'factchecks_private.jsonl')}
    writej(h/'external_evidence_links.json',factref)
    writej(h/'sample_counts.json',dict(Counter(x['stage'] for x in samples)))


def early_human_export(rows,cfg,root):
    """Exactly 200 article-level annotation outputs (25 articles x 8 conditions).
    Freeze first eligible common block, keep all extracted claims in each output.
    No model name or prompt identity in the public file. JSONL avoids Excel's cell limit.
    """
    import os
    n=cfg.get('early_human_articles',25); h=root/'early_human'; h.mkdir(exist_ok=True)
    pub=h/'evaluatori_200.jsonl'; priv=h/'researcher_key_200.jsonl'
    if pub.exists():
        if not priv.exists(): raise RuntimeError('Early human private key missing')
        return True
    by=defaultdict(list)
    for r in rows:
        if r['stage']=='claim': by[r['item']].append(r)
    ids=sorted(i for i,v in by.items() if len(v)==8 and all(x['status']=='valid' and json.loads(x['result']).get('context_coverage')==1 and json.loads(x['result']).get('claims') for x in v))
    if len(ids)<n: return False
    rng=random.Random(cfg['seed']); rng.shuffle(ids); samples=[]; keys=[]
    for i in ids[:n]:
        for r in by[i]:
            p=json.loads(r['payload']); pred=json.loads(r['result']); blind=digest([cfg['seed'],'early',r['id']])[:20]
            segments=[{**{k:v for k,v in ch.items() if k!='input_tokens'},'text':p['text'][ch['start']:ch['end']]} for ch in pred['context_segments']]
            focus=rng.randrange(len(pred['claims']))
            assert all(digest(x['text'])==x['text_sha256'] for x in segments)
            # Keep full original text and exact slices; all claims remain visible. No model metadata.
            samples.append({'blind_id':blind,'publication_id':i,'article_url':p.get('url'),'title_metadata':p.get('title'),'publication_date':p.get('publication_date'),'original_article_text':p['text'],'llm_context_segments':segments,'context_mode':pred['context_mode'],'context_coverage':pred['context_coverage'],'annotation':pred['claims'],'focus_claim_index':focus,'focus_claim':pred['claims'][focus],'evaluation':{'claim_correctness':None,'normalisation':None,'evidence_grounding':None,'stance_correctness':None,'checkworthiness_correctness':None,'entity_framing_correctness':None,'framing_correctness':None,'external_urls':[],'factcheck_results':[],'rationale_ro':''}})
            keys.append({'blind_id':blind,'publication_id':i,'task_id':r['id'],'model':r['model'],'variant':r['variant'],'context_mode':pred['context_mode'],'focus_claim_index':focus,'input_tokens_by_segment':[ch.get('input_tokens') for ch in pred['context_segments']]})
    rng.shuffle(samples); keymap={k['blind_id']:k for k in keys}; keys=[keymap[x['blind_id']] for x in samples]
    assert len(samples)==n*8 and len({x['blind_id'] for x in samples})==n*8
    writejl(priv,keys); os.chmod(priv,0o600); writejl(pub,samples)
    event('early_human_ready',articles=n,outputs=len(samples),public=str(pub),private=str(priv))
    return True


def balanced_attempt_export(rows,cfg,root):
    """Separate blinded sample including invalid/empty outputs. Not the 200-valid dataset."""
    n=cfg.get('early_human_articles',25); h=root/'early_human'; h.mkdir(exist_ok=True)
    pub=h/'evaluatori_200_all_attempts.jsonl'; priv=h/'researcher_key_200_all_attempts.jsonl'
    if pub.exists() and priv.exists(): return True
    by=defaultdict(list)
    for r in rows:
        if r['stage']=='claim': by[r['item']].append(r)
    ids=sorted(i for i,v in by.items() if len(v)==8 and all(x['status'] in TERMINAL for x in v))
    if len(ids)<n: return False
    rng=random.Random(cfg['seed']); rng.shuffle(ids); samples=[]; keys=[]
    for i in ids[:n]:
        for r in by[i]:
            p=json.loads(r['payload']); pred=json.loads(r['result']) if r['result'] else {}; claims=pred.get('claims',[]); blind=digest([cfg['seed'],'all_attempts',r['id']])[:20]
            segs=[{**{k:v for k,v in c.items() if k!='input_tokens'},'text':p['text'][c['start']:c['end']]} for c in pred.get('context_segments',[])]
            focus=rng.randrange(len(claims)) if claims else None
            samples.append({'blind_id':blind,'publication_id':i,'article_url':p.get('url'),'original_article_text':p['text'],'llm_context_segments':segs,'output_status':r['status'],'context_coverage':pred.get('context_coverage'),'annotation':claims,'focus_claim_index':focus,'focus_claim':claims[focus] if focus is not None else None,'evaluation':{'claim_correctness':None,'omitted_claims':[],'evidence_grounding':None,'stance_correctness':None,'external_urls':[],'factcheck_results':[],'rationale_ro':''}})
            keys.append({'blind_id':blind,'publication_id':i,'task_id':r['id'],'model':r['model'],'variant':r['variant'],'status':r['status']})
    rng.shuffle(samples); km={k['blind_id']:k for k in keys}; keys=[km[s['blind_id']] for s in samples]
    writejl(priv,keys); priv.chmod(0o600); writejl(pub,samples)
    event('early_human_all_attempts_ready',articles=n,outputs=len(samples),valid=sum(s['output_status']=='valid' for s in samples),public=str(pub))
    return True
