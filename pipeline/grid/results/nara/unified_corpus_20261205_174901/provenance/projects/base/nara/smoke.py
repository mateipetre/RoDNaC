"""Real GPU canary across all eight conditions and all three tasks. Synthetic, excluded from research results."""
from .core import *
from .backend import Backend,claim_context_plan
from concurrent.futures import ThreadPoolExecutor
import requests

def smoke(cfg,tax,meta,root):
    p={'claim':{'text':'În localitatea fictivă V, consiliul a aprobat o majorare de 7% a taxei. Raportul ședinței menționează 12 voturi favorabile.'},'verify':{'claim':'Taxa a crescut cu 7%.','evidence':[{'id':'E1','text':'Hotărârea consiliului stabilește o majorare a taxei cu 7%.'}]},'narrative':{'claims':[{'id':f'CANARY{i}','publication_id':f'P{i}','domain':f'd{i}.invalid','claim':s,'evidence':s,'stance':'endorses','verification':'unverified'} for i,s in enumerate(['Conducerea imaginară ascunde cheltuielile.','Consiliul fictiv nu publică facturile.','Administrația imaginară păstrează secrete contractele.'],1)],'candidate_type':'canary'}}
    # NARA24 profile v2.2: persist every canary as it completes.
    import threading
    b=Backend(cfg,tax,meta); records=[]; lock=threading.Lock()
    writejl(root/'smoke_results.jsonl',[])
    # Canary for long context: two known assertions separated by neutral filler.
    head='La început, consiliul localității fictive a aprobat taxa de 17 la sută.'
    tail='La final, consiliul localității fictive a anulat proiectul ZEBRA-583.'
    filler=' Paragraf de separare fără informații factuale relevante.'
    longtext=head+filler*80+' '+tail
    if not cfg.get('compact_wire') and len(claim_context_plan(longtext,cfg,tax))!=1: raise RuntimeError('Long-context canary does not fit configured common budget')
    p['claim_long']={'text':longtext}
    def lane(port,models):
        rows=[]
        for model in models:
            for v in VARIANTS:
                for stage,payload in p.items():
                    actual_stage='claim' if stage=='claim_long' else stage
                    if stage=='claim_long' and cfg.get('compact_wire'):
                        status,result,error,attempts,_=b.task({'id':'canary','payload':canonical(payload),'stage':'claim','model':model,'variant':v},port,time.monotonic()+cfg['request_timeout_seconds']*cfg['max_attempts']*len(claim_context_plan(longtext,cfg,tax))+30)
                        if status!='valid': result=None
                    else: result,attempts,error=b.call(port,model,actual_stage,v,payload,'canary',deadline=time.monotonic()+cfg['request_timeout_seconds']*cfg['max_attempts']+30)
                    valid=result is not None
                    semantic=valid and (bool(result['claims']) if stage in ('claim','claim_long') else (result['veracity_label']=='supported' if stage=='verify' else result['narrative_found']))
                    if valid and stage=='claim_long':
                        evidence=' '.join(c['evidence_quote'] for c in result['claims']); semantic=semantic and '17 la sută' in evidence and 'ZEBRA-583' in evidence
                    ps=requests.get(f'http://127.0.0.1:{port}/api/ps',timeout=15).json().get('models',[]); gpu=any(x.get('name')==model and x.get('size_vram',0)>0 for x in ps)
                    rows.append({'model':model,'variant':v,'stage':stage,'valid':valid,'semantic_canary_pass':semantic,'gpu_resident':gpu,'result':result,'attempts':attempts,'error':error})
                    with lock:
                        records.append(rows[-1]); writejl(root/'smoke_results.jsonl',records)
                    event('canary',model=model,variant=v,stage=stage,valid=valid,semantic=semantic,gpu=gpu)
            requests.post(f'http://127.0.0.1:{port}/api/generate',json={'model':model,'keep_alive':0},timeout=30)
        return rows
    with ThreadPoolExecutor(2) as ex:
        futures=[ex.submit(lane,port,cfg['models'][i::2]) for i,port in enumerate(cfg['ports'])]
        for f in futures: f.result()
    writejl(root/'smoke_results.jsonl',records)
    if len(records)!=32 or any(not r['semantic_canary_pass'] or not r['gpu_resident'] for r in records): raise RuntimeError('GPU canary failed; inspect smoke_results.jsonl and model logs. Do not start production.')
    writej(root/'smoke_passed.json',{'conditions':8,'tasks':32,'scope':'synthetic canary, not semantic validation of RoDNaC','model_digests':{k:v['digest'] for k,v in meta.items()}})
