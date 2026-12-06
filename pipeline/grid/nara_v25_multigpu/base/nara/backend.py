import time, json, requests, traceback
from .core import *
from .prompts import render, SCHEMAS
from jsonschema import ValidationError
from .compact import request as wire_request, decode as wire_decode, PartialResult, RETRY_SUFFIX, fragments, prefix_records

def validate_result(stage,x,p,tax):
    jsvalidate(x,SCHEMAS[stage])
    if stage=='claim':
        if x['no_relevant_claims']==bool(x['claims']): raise ValueError('inconsistent empty flag')
        for c in x['claims']:
            if c['claim_span'] not in p['text'] or c['evidence_quote'] not in p['text']: raise ValueError('non-verbatim span/quote')
            if c['checkability'] and c['checkworthiness_level']=='not_checkable': raise ValueError('inconsistent checkability level')
            if not c['checkability'] and (c['check_worthy'] or c['checkworthiness_level']!='not_checkable'): raise ValueError('inconsistent checkability')
            for e in c['entity_framing']:
                if e['evidence_quote'] not in p['text'] or e['entity_mention'] not in p['text']: raise ValueError('entity grounding')
                if not set(e['fine_grained_roles'])<=set(tax['entity_roles'][e['main_role']]): raise ValueError('invalid entity role')
    elif stage=='verify':
        ids={e['id'] for e in p['evidence']}
        if not set(x['evidence_ids'])<=ids: raise ValueError('unknown evidence ID')
        if x['veracity_label'] in ('supported','refuted','misleading') and not x['evidence_ids']: raise ValueError('ungrounded verdict')
    else:
        if x['narrative_found']!=bool(x['narratives']): raise ValueError('inconsistent narrative flag')
        cs={c['id']:c for c in p['claims']}
        for n in x['narratives']:
            ids=[s['claim_id'] for s in n['supporting_claims']]
            if len(set(ids))!=len(ids) or not set(ids)<=cs.keys(): raise ValueError('invalid membership IDs')
            if len({cs[i]['publication_id'] for i in ids})<3 or len({norm(cs[i]['claim']).casefold() for i in ids})<3: raise ValueError('insufficient distinct support')
            if set(n['excluded_claim_ids'])!=cs.keys()-set(ids): raise ValueError('excluded IDs not complement')
            if not set(n['taxonomy_mapping'])<=set(tax['narratives']): raise ValueError('unknown taxonomy label')
            if bool(n['taxonomy_mapping'])!=(n['taxonomy_status']=='mapped'): raise ValueError('taxonomy status inconsistent')
            if n['factual_status']!='mixed_or_unverified' and len({cs[i]['publication_id'] for i in ids if cs[i].get('verification')==n['factual_status']})<2: raise ValueError('no external factual support')
    return x

def prompt_bound(stage,variant,payload,tax,cfg=None):
    # Conservative UTF-8 byte budget, includes the rendered instructions and examples.
    prompt, _, _ = wire_request(stage,variant,payload,tax,cfg or {})
    return len((prompt+ (RETRY_SUFFIX if (cfg or {}).get('compact_wire') else '')).encode('utf-8')) + 1024

def claim_context_plan(text,cfg,tax):
    """One common segmentation for all models AND both prompting variants.
    Try the entire stored article first. Split only if the longest prompt cannot fit.
    No source characters are discarded, and the exact submitted strings are recorded.
    """
    limit=cfg.get('context_safety_tokens',cfg['context_tokens'])-cfg['output_tokens']['claim']
    def fits(t):
        return all(prompt_bound('claim',v,{'text':t},tax,cfg)<=limit for v in VARIANTS)
    if (not cfg.get('compact_wire') or len(text.encode())<=cfg['chunk_bytes']) and fits(text): return [{'start':0,'end':len(text),'text':text}]
    size=cfg['chunk_bytes']; overlap=cfg['overlap_chars']
    while size>=512:
        if cfg.get('compact_wire'):
            from .compact import common_segments
            chunks=common_segments(text,size,min(overlap,size//8))
        else: chunks=split_text(text,size,min(overlap,size//8))
        if all(fits(c['text']) for c in chunks): return chunks
        size=int(size*.75)
    raise ValueError('Cannot fit common article segments with frozen prompt/output budget')

class Backend:
    def __init__(self,cfg,tax,metadata,dbpath=None):
        self.c=cfg; self.tax=tax; self.meta=metadata; self.dbpath=dbpath; self._gpu_checked=set()
    def call(self,port,model,stage,variant,payload,call_id,attempt_offset=0,task_id=None,deadline=float('inf')):
        cfg=self.c; base_prompt,schema,contract=wire_request(stage,variant,payload,self.tax,cfg)
        def prompt_for(k): return base_prompt+(RETRY_SUFFIX if contract is not None and k>1 else '')
        def decode_raw(raw): return wire_decode(stage,json.loads(raw),payload,self.tax,schema,contract,validate_result)
        def decode_prefix(raw):
            obj=prefix_records(stage,raw) if contract is not None else None
            if obj is None: return None
            try: return wire_decode(stage,obj,payload,self.tax,schema,contract,validate_result)
            except PartialResult as e: return e.result
            except Exception: return None
        # Conservative UTF-8 byte upper-bound plus template/schema reserve. No silent truncation permitted.
        reserve=cfg['output_tokens'][stage]; bound=prompt_bound(stage,variant,payload,self.tax,cfg)
        if bound+reserve>cfg.get('context_safety_tokens',cfg['context_tokens']): raise ValueError(f'input budget exceeded ({bound}+{reserve}); split inputs or increase verified context')
        records=[]; result=None; error=None; best_partial=None; best_error=None
        # Restore completed calls after interruption without resubmitting them.
        if self.dbpath and task_id:
            db=sqlite3.connect(self.dbpath,timeout=60); db.row_factory=sqlite3.Row
            try: previous=[dict(r) for r in db.execute('SELECT * FROM attempts WHERE task_id=? AND call_id=? ORDER BY id',(task_id,call_id))]
            finally: db.close()
            if any(r['prompt_hash']!=digest(prompt_for(r['attempt'])) for r in previous): raise RuntimeError('Prompt changed during resume')
            for old in previous:
                if old['status']=='valid': return decode_raw(old['raw']),[old],None
                if contract is not None and old.get('raw') and 'generation token limit reached' in (old.get('error') or ''):
                    partial=decode_prefix(old['raw'])
                    if partial is not None and (best_partial is None or len(partial.get('claims',partial.get('narratives',[])))>len(best_partial.get('claims',best_partial.get('narratives',[])))): best_partial=partial; best_error=old['error']
                if contract is not None and old.get('raw') and 'invalid records:' in (old.get('error') or ''):
                    try: decode_raw(old['raw'])
                    except PartialResult as e:
                        if best_partial is None or len(e.result.get('claims',e.result.get('narratives',[])))>len(best_partial.get('claims',best_partial.get('narratives',[]))): best_partial=e.result; best_error=old['error']
                    except Exception: pass
            if previous: attempt_offset=max(r['attempt'] for r in previous); error=previous[-1]['error']; records.extend(previous)
        for k in range(attempt_offset+1,cfg['max_attempts']+1):
            if time.monotonic()+5>=deadline: return None,records,'deadline'
            # NARA24 profile v2.2: identical retry policy across all conditions.
            retry_temperature=cfg.get('retry_temperature',0.0) if k>1 else 0.0
            retry_seed=cfg['seed']+k-1 if k>1 and cfg.get('retry_temperature',0.0)>0 else cfg['seed']
            prompt=prompt_for(k)
            actual_reserve=min(reserve,cfg.get('initial_output_tokens',{}).get(stage,reserve)) if contract is not None and k==1 else reserve
            t=time.monotonic(); raw=None; response={}; status='failed'
            try:
                body={'model':model,'messages':[{'role':'user','content':prompt}], 'format':schema,'stream':False,'keep_alive':'10m','options':{'temperature':retry_temperature,'top_p':1,'seed':retry_seed,'num_ctx':cfg['context_tokens'],'num_predict':actual_reserve}}
                if 'thinking' in self.meta[model].get('capabilities',[]) or self.meta[model].get('thinking'): body['think']=False
                r=requests.post(f'http://127.0.0.1:{port}/api/chat',json=body,timeout=(10,min(cfg['request_timeout_seconds'],max(5,deadline-time.monotonic())))); r.raise_for_status(); response=r.json(); raw=response['message']['content']; status='invalid'
                if cfg.get('require_model_gpu') and (port,model) not in self._gpu_checked:
                    ps=requests.get(f'http://127.0.0.1:{port}/api/ps',timeout=10); ps.raise_for_status()
                    resident=[x for x in ps.json().get('models',[]) if x.get('name')==model or x.get('model')==model]
                    if not any(x.get('size_vram',0)>0 for x in resident):
                        status='failed'; raise RuntimeError('Model not GPU resident')
                    self._gpu_checked.add((port,model)); event('model_gpu_resident',model=model,port=port,size_vram=resident[0].get('size_vram'),size=resident[0].get('size'))
                if response.get('prompt_eval_count',0)<=0 or response.get('prompt_eval_count',0)+reserve>cfg.get('context_safety_tokens',cfg['context_tokens']): raise ValueError('context accounting failed')
                if response.get('done_reason')=='length':
                    partial=decode_prefix(raw)
                    if partial is not None and (best_partial is None or len(partial.get('claims',partial.get('narratives',[])))>len(best_partial.get('claims',best_partial.get('narratives',[])))): best_partial=partial; best_error='ValueError: generation token limit reached; complete prefix records preserved as partial'
                    raise ValueError('generation token limit reached')
                result=decode_raw(raw); status='valid'; error=None
            except PartialResult as e:
                error=f'{type(e).__name__}: {e}'[:2000]
                if best_partial is None or len(e.result.get('claims',e.result.get('narratives',[])))>len(best_partial.get('claims',best_partial.get('narratives',[]))): best_partial=e.result; best_error=error
            except Exception as e: error=f'{type(e).__name__}: {e}'[:2000]
            records.append(dict(prompt_utf8_bytes=len(prompt.encode()),call_id=call_id,attempt=k,status=status,error=error,seconds=time.monotonic()-t,prompt_hash=digest(prompt),input_tokens=response.get('prompt_eval_count'),output_tokens=response.get('eval_count'),raw=raw))
            if self.dbpath and task_id:
                db=sqlite3.connect(self.dbpath,timeout=60)
                try:
                    a=records[-1]
                    with db: db.execute('INSERT INTO attempts(task_id,call_id,attempt,status,error,seconds,prompt_hash,input_tokens,output_tokens,raw,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(task_id,a['call_id'],a['attempt'],a['status'],a.get('error'),a['seconds'],a.get('prompt_hash'),a.get('input_tokens'),a.get('output_tokens'),a.get('raw'),time.time()))
                finally: db.close()
            event('inference_attempt',task_id=task_id,call_id=call_id,model=model,variant=variant,stage=stage,attempt=k,temperature=retry_temperature,seed=retry_seed,output_budget=actual_reserve,done_reason=response.get('done_reason'),thinking_chars=len(response.get('message',{}).get('thinking') or ''),status=status,error=error,prompt_utf8_bytes=len(prompt.encode()),input_tokens=response.get('prompt_eval_count'),output_tokens=response.get('eval_count'),seconds=round(time.monotonic()-t,2))
            if status=='valid': return result,records,None
            if k<cfg['max_attempts']: time.sleep(min(2**k,8))
        return best_partial,records,(best_error or error or 'attempt budget exhausted')
    def task(self,row,port,deadline=float('inf')):
        start=time.monotonic()
        if self.dbpath:
            db=sqlite3.connect(self.dbpath,timeout=60)
            try:
                with db: db.execute('UPDATE tasks SET started_count=started_count+1, started_at=coalesce(started_at,?) WHERE id=?',(time.time(),row['id']))
            finally: db.close()
        p=json.loads(row['payload']); stage=row['stage']; model=row['model']; variant=row['variant']; records=[]
        try:
            if stage=='claim':
                chunks=claim_context_plan(p['text'],self.c,self.tax); claims=[]; failures=[]; completed=[]
                for j,ch in enumerate(chunks):
                    result,rec,err=self.call(port,model,stage,variant,{'text':ch['text']},f'chunk_{j}',task_id=row['id'],deadline=deadline); records.extend(rec)
                    if err=='deadline': return 'pending',None,'deadline; resume',records,time.monotonic()-start
                    if err: failures.append({'chunk':j,'error':err})
                    else: completed.append(ch)
                    if result is None: continue
                    for c in result['claims']:
                        span_offset=c.pop('_span_start',None); evidence_offset=c.pop('_evidence_start',None)
                        c['start_offset']=ch['start']+(ch['text'].index(c['claim_span']) if span_offset is None else span_offset); c['end_offset']=c['start_offset']+len(c['claim_span']); c['evidence_start']=ch['start']+(ch['text'].index(c['evidence_quote']) if evidence_offset is None else evidence_offset); c['evidence_end']=c['evidence_start']+len(c['evidence_quote']); claims.append(c)
                dedup={}
                for c in claims: dedup.setdefault((norm(c['normalised_claim_ro']).casefold(),c['start_offset'],c['end_offset']),c)
                out={'claims':list(dedup.values()),'chunk_count':len(chunks),'chunks_completed':len(completed),'context_coverage':covered(completed,len(p['text']))/len(p['text']),'failures':failures,'context_mode':'full_article' if len(chunks)==1 else 'segmented_full_coverage','article_chars':len(p['text']),'article_utf8_bytes':len(p['text'].encode()),'context_segments':[{'start':ch['start'],'end':ch['end'],'text_sha256':digest(ch['text']),'utf8_bytes':len(ch['text'].encode()),'completed':ch in completed,**({'wire_fragment_offsets':[[f['id'],f['start'],f['end']] for f in fragments(ch['text'])]} if self.c.get('compact_wire') else {}),'input_tokens':next((a.get('input_tokens') for a in reversed(records) if a['call_id']==f'chunk_{j}' and a['status']=='valid'),None)} for j,ch in enumerate(chunks)]}
                return ('valid' if not failures else ('failed' if not completed and records and all(a['status']=='failed' for a in records) else 'invalid'),out,canonical(failures) if failures else None,records,time.monotonic()-start)
            result,records,error=self.call(port,model,stage,variant,p,'main',task_id=row['id'],deadline=deadline);
            if error=='deadline': return 'pending',None,'deadline; resume',records,time.monotonic()-start
            return ('valid' if result is not None and not error else ('invalid' if result is not None or any(r['status']=='invalid' for r in records) else 'failed'),result,error,records,time.monotonic()-start)
        except Exception as e: return 'failed',None,f'{type(e).__name__}: {e}',records,time.monotonic()-start

def metadata(cfg):
    out={}; port=cfg['ports'][0]; base=f'http://127.0.0.1:{port}'
    tags={x['name']:x for x in requests.get(base+'/api/tags',timeout=15).json()['models']}
    for m in cfg['models']:
        if m not in tags: raise RuntimeError(f'Model missing: {m}; prepare Ollama cache')
        r=requests.post(base+'/api/show',json={'model':m},timeout=30); r.raise_for_status(); x=r.json(); x['digest']=tags[m]['digest']; out[m]=x
        ctx=[v for k,v in x.get('model_info',{}).items() if k.endswith('.context_length') and isinstance(v,int)]
        if ctx and min(ctx)<cfg['context_tokens']: raise RuntimeError(f'{m} context too small: {ctx}')
    quant={x.get('details',{}).get('quantization_level','unknown') for x in out.values()}
    if 'unknown' in quant or (len(quant)>1 and not cfg['allow_mixed_quantization']): raise RuntimeError(f'Quantisation mismatch/unknown: {quant}. Use comparable tags or explicitly permit and report.')
    for port in cfg['ports']:
        other={x['name']:x['digest'] for x in requests.get(f'http://127.0.0.1:{port}/api/tags',timeout=15).json()['models']}
        for m in cfg['models']:
            if other.get(m)!=out[m]['digest']: raise RuntimeError(f'Model mismatch on server {port}: {m}')
    if cfg.get('nara25_expected_digests') and {m:x['digest'] for m,x in out.items()}!=cfg['nara25_expected_digests']:
        raise RuntimeError('Model digest differs from original NARA experiments')
    return out
