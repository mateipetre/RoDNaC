#!/usr/bin/env python3
"""NARA global analysis: frozen consolidated corpus, no new claim extraction."""
import argparse, csv, hashlib, json, os, random, re, sys, time, unicodedata, logging, math, sqlite3, importlib.metadata
from collections import Counter, defaultdict
from pathlib import Path

def jl(p):
    with Path(p).open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def canon(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def digest(x): return hashlib.sha256((x if isinstance(x,str) else canon(x)).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).translate(str.maketrans('şţŞŢ','șțȘȚ')).split()).casefold()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):
    p=Path(p); q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8'); q.replace(p)
def jwrite(p,rows):
    p=Path(p); q=p.with_suffix(p.suffix+'.tmp')
    with q.open('w',encoding='utf-8') as f:
        for r in rows: f.write(canon(r)+'\n')
    q.replace(p)
def table(p,rows,fields):
    p=Path(p); q=p.with_suffix(p.suffix+'.tmp')
    with q.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    q.replace(p)
def event(s,**kw): print(canon(dict(event=s,**kw)),flush=True)

def load_inputs(root,out):
    articles={}
    for r in jl(root/'articles.jsonl'):
        if r['id'] in articles: raise ValueError('duplicate article '+r['id'])
        if not isinstance(r['text'],str) or not r['text'].strip(): raise ValueError('empty article')
        articles[r['id']]=r
    claims=[]; ids=set(); reps={}; links=[]; rejected=[]; reasons=Counter()
    for c in jl(root/'claims_all_valid.jsonl'):
        if c['id'] in ids: raise ValueError('duplicate claim ID '+c['id'])
        ids.add(c['id']); p=articles.get(c['publication_id']); why=[]
        if p is None: why.append('missing_article')
        else:
            if c.get('domain')!=p['domain']: why.append('domain_mismatch')
            if not isinstance(c.get('evidence'),str) or not c['evidence'].strip() or c['evidence'] not in p['text']: why.append('evidence_mismatch_or_empty')
        if not isinstance(c.get('claim'),str) or not norm(c['claim']): why.append('empty_or_invalid_normalised_claim')
        if why:
            reasons.update(why); rejected.append({'claim_id':c['id'],'reasons':why,'record':c}); continue
        claims.append(c)
        k=(c['publication_id'],norm(c['claim']),c['stance'])
        if k not in reps: reps[k]=c
        links.append({'claim_id':c['id'],'representative_id':reps[k]['id']})
    jwrite(out/'excluded_claims.jsonl',rejected)
    write(out/'input_audit.json',{'input_claims':len(ids),'included_claims':len(claims),'excluded_claims':len(rejected),'exclusion_reasons':dict(reasons),'representatives':len(reps),'articles':len(articles),'mode':'deadline_primary_only'})
    event('claim_audit',included=len(claims),excluded=len(rejected),reasons=dict(reasons))
    if not claims: raise ValueError('No eligible claims')
    # Stop on unexpected material loss; inspect audit before proceeding.
    if len(rejected)/len(ids)>0.01: raise ValueError('More than 1% of claims excluded; inspect input_audit.json and excluded_claims.jsonl')
    return articles,claims,list(reps.values()),links

def pair_stats(root,out):
    from scipy.stats import binomtest
    by=defaultdict(dict); expected={(m,v) for m in ['qwen3:8b','gemma4:e4b','ministral-3:8b','llama3.1:8b'] for v in ['one_shot','few_shot']}
    for r in jl(root/'closed_claim_tasks.jsonl'):
        k=(r['model'],r['variant']); b=by[r['item']]
        if k in b or r['status'] not in ('valid','invalid','failed'): raise ValueError('bad closed cohort')
        b[k]=r['status']=='valid'
    if not by or any(set(b)!=expected for b in by.values()): raise ValueError('closed cohort missing condition')
    rows=[]
    for m in sorted({m for m,v in expected}):
        c=Counter((b[m,'one_shot'],b[m,'few_shot']) for b in by.values()); n=len(by); b=c[True,False]; d=c[False,True]
        rows.append(dict(model=m,n=n,both_valid=c[True,True],one_only=b,few_only=d,neither=c[False,False],one_rate=(b+c[True,True])/n,few_rate=(d+c[True,True])/n,delta=(d-b)/n,p_exact=binomtest(b,b+d,.5).pvalue if b+d else 1.0))
    prev=0
    for i,r in enumerate(sorted(rows,key=lambda r:r['p_exact'])):
        prev=max(prev,min(1,r['p_exact']*(len(rows)-i))); r['p_holm']=prev
    table(out/'paired_prompting.csv',rows,list(rows[0])); return rows

def encode_cached(enc,texts,ids,path,batch=256):
    import numpy as np
    key=digest([(i,digest(t)) for i,t in zip(ids,texts)])
    meta=path.with_suffix('.json')
    if path.exists() and meta.exists() and read(meta)=={'key':key,'rows':len(ids)}:
        z=np.load(path); assert len(z)==len(ids); return z
    blocks=[]
    for i in range(0,len(texts),batch):
        z=enc.full(texts[i:i+batch]); blocks.append(z.astype('float32')); event('embedding_progress',file=path.name,done=min(i+batch,len(texts)),total=len(texts))
    z=np.concatenate(blocks); assert np.isfinite(z).all(); tmp=path.with_suffix('.tmp.npy'); np.save(tmp,z); tmp.replace(path); write(meta,{'key':key,'rows':len(ids)}); return z

def cluster_metrics(z,l):
    import numpy as np
    from sklearn.metrics import silhouette_score
    keep=np.where(l>=0)[0]; n=len(set(l[keep])); sil=None
    if n>=2 and len(keep)>n:
        rng=np.random.default_rng(42); sample=rng.choice(keep,min(3000,len(keep)),replace=False)
        if 1<len(set(l[sample]))<len(sample): sil=float(silhouette_score(z[sample],l[sample],metric='euclidean'))
    return dict(clusters=n,noise=int((l<0).sum()),noise_ratio=float((l<0).mean()),silhouette_umap_sample=sil)

def make_candidates(buckets,cfg,tax,limit):
    from nara.backend import prompt_bound
    rng=random.Random(cfg['seed']); pos=[]; eligible={}; stats=Counter()
    def compact(c): return {**{k:c.get(k) for k in ('id','publication_id','domain','date','source_year','claim','evidence','stance')},'verification':'unverified'}
    def fits(item): return max(prompt_bound('narrative',v,item,tax,cfg) for v in ('one_shot','few_shot'))+cfg['output_tokens']['narrative']<=cfg['context_safety_tokens']
    for k,b in sorted(buckets.items()):
        if k<0: continue
        stats['clusters_total']+=1
        short=[c for c in b if len(c['claim'].encode())<=450 and len(c['evidence'].encode())<=900]
        stats['long_claim_records_excluded_from_synthesis']+=len(b)-len(short)
        # Diverse articles and distinct wording, with a round robin across domains.
        rng.shuffle(short); bydom=defaultdict(list)
        for c in short: bydom[c['domain']].append(c)
        seen_pub=set(); seen_word=set(); picked=[]
        while any(bydom.values()):
            for d in sorted(bydom):
                if not bydom[d]: continue
                c=bydom[d].pop(); w=norm(c['claim'])
                if c['publication_id'] in seen_pub or w in seen_word: continue
                seen_pub.add(c['publication_id']); seen_word.add(w); picked.append(c)
        if len(picked)<3: stats['clusters_insufficient_support']+=1; continue
        eligible[k]=picked
        # First window is one per cluster; remaining windows may be sampled subsequently.
        for i in range(0,len(picked),8):
            cs=picked[i:i+8]
            if len(cs)<3: continue
            item={'id':f'GLOBAL_CL{k}_{i//8}','cluster_id':k,'candidate_type':'semantic_cluster','claims':[compact(c) for c in cs]}
            if fits(item): pos.append(item)
            else: stats['prompt_budget_excluded']+=1
    # Deterministic randomized coverage of clusters, prefer one per cluster.
    rng.shuffle(pos); pos.sort(key=lambda i:int(i['id'].rsplit('_',1)[1])); chosen=pos[:int(limit*.8)]; neg=[]
    # Controls are NOT assumed gold negatives.
    ks=list(eligible); signatures=set()
    for i in range(limit*30):
        if len(neg)>=limit-len(chosen) or len(ks)<3: break
        cs=[rng.choice(eligible[k]) for k in rng.sample(ks,min(5,len(ks)))]; cs=list({c['publication_id']:c for c in cs}.values())
        if len(cs)<3 or len({norm(c['claim']) for c in cs})<3: continue
        sig=tuple(sorted(c['id'] for c in cs))
        if sig in signatures: continue
        signatures.add(sig); item={'id':f'GLOBAL_MIX{len(neg)}','cluster_id':None,'candidate_type':'mixed_cluster_control','claims':[compact(c) for c in cs]}
        if fits(item): neg.append(item)
    items=chosen+neg; rng.shuffle(items); stats.update(eligible_positive_windows=len(pos),selected_positive=len(chosen),selected_controls=len(neg)); return items,dict(stats)

def topic_analysis(articles,emb,short_emb,out,seed):
    import numpy as np, umap, hdbscan
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import adjusted_rand_score
    ids=list(articles); texts=[articles[i]['text'] for i in ids]
    # Romanian function words: explicitly frozen, used only for c-TF-IDF, not embeddings.
    stop='a ai al ale am ar as avea au ca care ce cea cei cele cu cum da dar de din dintre doar după ea ei el ele era este e fi fost iar în își la le lor lui mai mi ne nici nu o pe pentru prin s sa sau se și şi sunt te un una unei unui va vă voi'.split()
    write(out/'topic_stopwords.json',stop)
    analyzer=CountVectorizer(stop_words=stop,min_df=2,ngram_range=(1,1)).build_analyzer()
    tokenized=[analyzer(t) for t in texts]
    try:
        from gensim.corpora import Dictionary
        from gensim.models import CoherenceModel
        dictionary=Dictionary(tokenized)
    except ImportError as e: raise RuntimeError('gensim required for coherence') from e
    rows=[]; primary=None
    def fit(size,s,representation):
        model=BERTopic(embedding_model=None,umap_model=umap.UMAP(n_neighbors=15,n_components=5,min_dist=0,metric='cosine',random_state=s),hdbscan_model=hdbscan.HDBSCAN(min_cluster_size=size,min_samples=10,prediction_data=True),vectorizer_model=CountVectorizer(stop_words=stop,min_df=2,ngram_range=(1,1)),calculate_probabilities=False,verbose=False)
        l,_=model.fit_transform(texts,embeddings=representation); return model,np.array(l)
    for tag,size,representation in [("BGE_full",s,emb) for s in (30,)]+[("BGE_128_baseline",30,short_emb)]:
        m,l=fit(size,seed,representation); counts=Counter(map(int,l)); words=[[w for w,_ in (m.get_topic(k) or [])[:10] if w in dictionary.token2id] for k in counts if k>=0]; words=[w for w in words if len(w)>=2]; flat=[w for ws in words for w in ws]
        r=dict(representation=tag,min_cluster_size=size,documents=len(ids),topics=len(counts)-int(-1 in counts),outlier_ratio=counts.get(-1,0)/len(ids),topic_diversity=len(set(flat))/len(flat) if flat else None,c_v=None,c_npmi=None,seed_stability_ari=None)
        if words:
            for metric in ('c_v','c_npmi'):
                x=float(CoherenceModel(topics=words,texts=tokenized,dictionary=dictionary,coherence=metric,processes=1).get_coherence()); r[metric]=x if math.isfinite(x) else None
        if size==30:
            primary=dict(zip(ids,map(int,l))) if tag=='BGE_full' else primary
            tag_suffix='' if tag=='BGE_full' else '_128'
            current=dict(zip(ids,map(int,l)))
            table(out/('article_topics'+tag_suffix+'.csv'),[dict(publication_id=i,topic_id=current[i],domain=articles[i]['domain'],source_year=articles[i].get('source_year'),source_group=articles[i].get('source_group')) for i in ids],['publication_id','topic_id','domain','source_year','source_group'])
            table(out/('topic_sizes'+tag_suffix+'.csv'),[dict(topic_id=k,count=v,words=', '.join(w for w,_ in (m.get_topic(k) or [])[:10])) for k,v in counts.most_common()],['topic_id','count','words'])
        rows.append(r); table(out/'topic_metrics.csv',rows,list(r)); event('topic_result',**r)
    return primary

def verify_code(base,project):
    with sqlite3.connect(f"file:{base/'experiment.sqlite'}?mode=ro",uri=True) as db:
        frozen=json.loads(db.execute("SELECT value FROM metadata WHERE key='code'").fetchone()[0])
    current={p.name:digest(p.read_text()) for p in (project/'nara').glob('*.py')}
    if frozen!=current: raise RuntimeError('Baseline NARA source differs from frozen code; restore exact project version before running')
    return current

def prepare(a):
    import numpy as np, torch, umap,hdbscan
    from sklearn.metrics import adjusted_rand_score
    from nara.data import Encoder,load_tax
    root=Path(a.corpus).resolve(); out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    base=Path(a.baseline).resolve(); code=verify_code(base,Path(a.base).resolve()); cfg=read(base/'config_snapshot.json'); tax=load_tax(base/'taxonomy_snapshot.json'); assert cfg['compact_wire'] and not cfg['external_factchecks']
    # Freeze input hashes, settings and source before reusing checkpoints.
    names=['claims_all_valid.jsonl','claims.jsonl','articles.jsonl','claim_annotations.jsonl','closed_claim_tasks.jsonl','summary.json']
    manifest={'input':{n:sha(root/n) for n in names},'baseline_config':sha(base/'config_snapshot.json'),'taxonomy':sha(base/'taxonomy_snapshot.json'),'script':sha(Path(__file__)),'nara_code':code,'packages':{p:importlib.metadata.version(p) for p in ('numpy','torch','sentence-transformers','umap-learn','hdbscan','bertopic','gensim','scikit-learn')},'candidate_limit':a.candidates,'cohort':'maximal_audited','analysis_mode':'deadline_primary_only','sensitivity_refits':'not_run','seed':cfg['seed'],'cluster_primary':{'min_cluster_size':5,'min_samples':3,'neighbors':15,'dimensions':10},'dedup':'article + normalized wording + stance'}
    mp=out/'analysis_manifest.json'
    if mp.exists() and read(mp)!=manifest: raise RuntimeError('Frozen analysis changed: use new output')
    write(mp,manifest); write(out/'compute_status.json',{'status':'preparing'}); write(out/'config_snapshot.json',cfg); write(out/'taxonomy_snapshot.json',tax)
    articles,claims,reps,links=load_inputs(root,out); event('input_audited',articles=len(articles),claims=len(claims),representatives=len(reps)); pair_stats(root,out)
    if not torch.cuda.is_available(): raise RuntimeError('GPU required for embedding stage')
    enc=Encoder(cfg); ids=[c['id'] for c in reps]; e=encode_cached(enc,[c['claim'] for c in reps],ids,out/'claim_embeddings.npy'); aids=list(articles); ae=encode_cached(enc,[articles[i]['text'] for i in aids],aids,out/'article_embeddings.npy'); 
    class ShortEncoder:
        def full(self,texts): return enc.encode(texts)
    original_len=enc.model.max_seq_length; enc.model.max_seq_length=128
    short=encode_cached(ShortEncoder(),[articles[i]['text'] for i in aids],aids,out/'article_embeddings_128.npy'); enc.model.max_seq_length=original_len; del enc; torch.cuda.empty_cache()
    jwrite(out/'representative_links.jsonl',links); jwrite(out/'representatives.jsonl',reps); write(out/'embedding_row_ids.json',{'claims':ids,'articles':aids})
    seed=cfg['seed']; zpath=out/'claim_umap.npy'; z=np.load(zpath) if zpath.exists() else umap.UMAP(n_neighbors=15,n_components=10,metric='cosine',random_state=seed,low_memory=True).fit_transform(e)
    np.save(zpath,z); metrics=[]; primary=None
    for size,ms in [(5,3)]:
        l=hdbscan.HDBSCAN(min_cluster_size=size,min_samples=ms,core_dist_n_jobs=8).fit_predict(z); r=dict(min_cluster_size=size,min_samples=ms,**cluster_metrics(z,l)); metrics.append(r); event('cluster_result',**r)
        if size==5: primary=l
    table(out/'claim_cluster_metrics.csv',metrics,['min_cluster_size','min_samples','clusters','noise','noise_ratio','silhouette_umap_sample','seed_stability_ari','shared_nonnoise_rows','shared_nonnoise_ari'])
    buckets=defaultdict(list); labels={}
    for c,l in zip(reps,primary): buckets[int(l)].append(c); labels[c['id']]=int(l)
    jwrite(out/'claim_cluster_membership.jsonl',({**x,'cluster_id':labels[x['representative_id']]} for x in links));
    summary=[]; temporal=[]; sources=[]
    for k,b in sorted(buckets.items()):
        pubs={c['publication_id'] for c in b}; domains={articles[i]['domain'] for i in pubs}; years=Counter(articles[i].get('source_year') for i in pubs); groups=Counter(articles[i].get('source_group') for i in pubs)
        summary.append(dict(cluster_id=k,representatives=len(b),distinct_articles=len(pubs),distinct_domains=len(domains),dated_articles=sum(v for y,v in years.items() if y is not None),unknown_year=years.get(None,0),recurring_candidate=k>=0 and len(pubs)>=3 and len(domains)>=2))
        for y,n in years.items(): temporal.append(dict(cluster_id=k,source_year=y,distinct_articles=n))
        for g,n in groups.items(): sources.append(dict(cluster_id=k,source_group=g,distinct_articles=n))
    table(out/'cluster_summary.csv',summary,list(summary[0])); table(out/'cluster_year.csv',temporal,['cluster_id','source_year','distinct_articles']); table(out/'cluster_source.csv',sources,['cluster_id','source_group','distinct_articles'])
    # Join full annotation records using the exact collector key; counts are annotation-level, not prevalence.
    orig_to_rep={x['claim_id']:x['representative_id'] for x in links}; counts=Counter(); missing=0; excluded_ids={r['claim_id'] for r in jl(out/'excluded_claims.jsonl')}; skipped_annotations=0
    for r in jl(root/'claim_annotations.jsonl'):
        cid=digest((r['publication_id'],norm(r['normalised_claim_ro']),r['evidence_start'],r['evidence_end'],r['publisher_stance']))[:24]
        if cid in excluded_ids: skipped_annotations+=1; continue
        if cid not in orig_to_rep: missing+=1; continue
        cl=labels[orig_to_rep[cid]]
        for field in ('claim_type','publisher_stance','checkworthiness_level'):
            counts[cl,field,r[field]]+=1
        for m in r.get('potential_markers',[]): counts[cl,'potential_marker',str(m)]+=1
        for fr in r.get('entity_framing',[]):
            counts[cl,'main_role',fr['main_role']]+=1
            for role in fr.get('fine_grained_roles',[]): counts[cl,'fine_role',role]+=1
    write(out/'annotation_join_audit.json',{'excluded_claim_annotations':skipped_annotations,'unmatched_annotations':missing})
    if missing: raise ValueError(f'{missing} annotation records did not join to original claims')
    table(out/'cluster_annotation_labels.csv',[dict(cluster_id=k,field=f,label=l,annotation_count=n) for (k,f,l),n in counts.items()],['cluster_id','field','label','annotation_count'])
    items,stats=make_candidates(buckets,cfg,tax,a.candidates); jwrite(out/'narrative_items.jsonl',items); write(out/'candidate_sampling.json',stats)
    if not items: raise RuntimeError('No eligible candidate windows; inspect clusters')
    topics=topic_analysis(articles,ae,short,out,seed); ct=Counter(); pairs=set()
    for c,l in zip(reps,primary):
        if l>=0: pairs.add((int(l),c['publication_id']))
    for l,p in pairs: ct[l,topics[p]]+=1
    table(out/'cluster_topic_links.csv',[dict(cluster_id=l,topic_id=t,distinct_articles=n) for (l,t),n in sorted(ct.items())],['cluster_id','topic_id','distinct_articles'])
    # Sensitivity: same fit, restrict membership to closed articles; not an independent refit.
    closed={c['id'] for c in jl(root/'claims.jsonl')}; byc=Counter(labels[x['representative_id']] for x in links if x['claim_id'] in closed)
    table(out/'cluster_closed_sensitivity.csv',[dict(cluster_id=k,closed_claim_records=n) for k,n in sorted(byc.items())],['cluster_id','closed_claim_records'])
    write(out/'compute_status.json',{'status':'prepared','articles':len(articles),'claim_records':len(claims),'representatives':len(reps),'candidates':len(items),'factual_verification':'not_run'})

def synthesis(a):
    verify_code(Path(a.baseline).resolve(),Path(a.base).resolve())
    from nara.core import Store,TERMINAL
    from nara.data import load_tax
    from nara.backend import Backend,metadata
    from nara.run import stage_run
    out=Path(a.out).resolve(); prep=read(out/'compute_status.json'); assert prep['status'] in ('prepared','synthesis_finished','synthesis_partial')
    manifest=read(out/'analysis_manifest.json');
    if manifest['script']!=sha(Path(__file__)) or any(sha(Path(a.corpus)/n)!=h for n,h in manifest['input'].items()): raise RuntimeError('Frozen inputs changed')
    cfg=read(out/'config_snapshot.json'); tax=load_tax(out/'taxonomy_snapshot.json'); cfg['ports']=[int(p) for p in a.ports.split(',')]; cfg['paths']['output']=str(out); cfg['robust_production']=True
    meta=metadata(cfg); expected=read(Path(a.corpus)/'summary.json')['expected_model_digests']
    if {m:x['digest'] for m,x in meta.items()}!=expected: raise RuntimeError('Model digest mismatch')
    write(out/'narrative_model_metadata.json',meta); items=list(jl(out/'narrative_items.jsonl')); store=Store(out/'global_narrative.sqlite'); store.freeze('config',cfg); store.freeze('items',items); store.freeze('taxonomy',tax); store.freeze('model_digests',expected)
    store.plan('narrative',items,cfg['models'],5); logging.basicConfig(level=logging.INFO,format='%(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(out/'narrative_events.jsonl',encoding='utf-8')]); backend=Backend(cfg,tax,meta,dbpath=str(out/'global_narrative.sqlite'))
    error=None
    try: stage_run(store,backend,cfg,'narrative',time.monotonic()+a.hours*3600,min_items=1)
    except Exception as e: error=repr(e)
    finally:
        export_narratives(out,store,cfg,items,prep,error)

    if error: raise RuntimeError(error)

def export_narratives(out,store,cfg,items,prep,error=None):
    from nara.core import TERMINAL
    warning=any(re.search(r'truncating|truncated|context shift',p.read_text(errors='replace'),re.I) for p in out.glob('ollama_global_*.log'))
    if warning: (out/'CONTEXT_WARNING_REVIEW_REQUIRED').touch()
    rows=store.rows('narrative'); jwrite(out/'global_narrative_tasks.jsonl',rows); by=defaultdict(list)
    for r in rows: by[r['item']].append(r)
    closed={k for k,v in by.items() if len(v)==8 and all(r['status'] in TERMINAL for r in v)}
    itemmap={x['id']:x for x in items}; narratives=[]; blind=[]
    for r in rows:
        if r['status']!='valid': continue
        item=itemmap[r['item']]; cs={c['id']:c for c in item['claims']}
        for i,n in enumerate(json.loads(r['result'])['narratives']):
            members=[cs[s['claim_id']] for s in n['supporting_claims']]; nid=digest([r['id'],i])[:24]
            x={**n,'narrative_id':nid,'task_id':r['id'],'candidate_id':r['item'],'cluster_id':item['cluster_id'],'candidate_type':item['candidate_type'],'model':r['model'],'variant':r['variant'],'all_8_terminal':r['item'] in closed,'distinct_articles':len({c['publication_id'] for c in members}),'distinct_domains':len({c['domain'] for c in members})}; narratives.append(x)
        # Include valid empty and invalid outputs in review separately; no model information.
    for r in rows:
        if r['status'] not in TERMINAL: continue
        item=itemmap[r['item']]; blind.append({'blind_id':digest(['global_review',r['id']])[:24],'candidate_id':r['item'],'claims':item['claims'],'output_status':r['status'],'output':json.loads(r['result']) if r['result'] else None})
    random.Random(cfg['seed']).shuffle(blind); jwrite(out/'global_narratives.jsonl',narratives); jwrite(out/'narrative_human_review.jsonl',blind); jwrite(out/'narrative_private_key.jsonl',({'blind_id':digest(['global_review',r['id']])[:24],'task_id':r['id'],'model':r['model'],'variant':r['variant'],'candidate_id':r['item']} for r in rows if r['status'] in TERMINAL)); os.chmod(out/'narrative_private_key.jsonl',0o600)
    support=[]; types=Counter(); labels=Counter()
    for n in narratives:
        item=itemmap[n['candidate_id']]; cs={c['id']:c for c in item['claims']}
        types[n['candidate_type'],n['taxonomy_status']]+=1
        for label in n['taxonomy_mapping']: labels[label]+=1
        for link in n['supporting_claims']:
            c=cs[link['claim_id']]; support.append(dict(narrative_id=n['narrative_id'],candidate_id=n['candidate_id'],claim_id=c['id'],publication_id=c['publication_id'],domain=c['domain'],source_year=c['source_year'],stance=c['stance'],relation=link['relation']))
    table(out/'narrative_support.csv',support,['narrative_id','candidate_id','claim_id','publication_id','domain','source_year','stance','relation'])
    table(out/'narrative_taxonomy.csv',[dict(label=k,annotation_count=v) for k,v in labels.most_common()],['label','annotation_count'])
    table(out/'narrative_scope.csv',[dict(candidate_type=k,taxonomy_status=t,annotation_count=v) for (k,t),v in types.items()],['candidate_type','taxonomy_status','annotation_count'])
    topicmap={}
    if (out/'article_topics.csv').exists():
        with (out/'article_topics.csv').open(encoding='utf-8',newline='') as f: topicmap={r['publication_id']:r['topic_id'] for r in csv.DictReader(f)}
    links=Counter((nid,topicmap[p]) for nid,p in {(r['narrative_id'],r['publication_id']) for r in support} if p in topicmap)
    table(out/'narrative_topic_links.csv',[dict(narrative_id=n,topic_id=t,distinct_articles=v) for (n,t),v in links.items()],['narrative_id','topic_id','distinct_articles'])
    compare=[]
    for k in sorted(by):
        rr=by[k]; good=[r for r in rr if r['status']=='valid']; found=sum(bool(json.loads(r['result'])['narratives']) for r in good)
        compare.append(dict(candidate_id=k,candidate_type=itemmap[k]['candidate_type'],all_8_terminal=k in closed,valid_outputs=len(good),valid_found=found,valid_empty=len(good)-found,invalid=sum(r['status']=='invalid' for r in rr),failed=sum(r['status']=='failed' for r in rr),pending=sum(r['status']=='pending' for r in rr)))
    table(out/'candidate_agreement.csv',compare,['candidate_id','candidate_type','all_8_terminal','valid_outputs','valid_found','valid_empty','invalid','failed','pending'])
    audit=store.audit('narrative'); table(out/'narrative_coverage.csv',audit,list(audit[0])); write(out/'compute_status.json',{**prep,'status':'synthesis_finished' if len(closed)==len(items) and not error else 'synthesis_partial','closed_candidates':len(closed),'terminal_tasks':sum(r['status'] in TERMINAL for r in rows),'valid_tasks':sum(r['status']=='valid' for r in rows),'narrative_records':len(narratives),'error':error,'human_validation':'pending','context_warning_requires_review':warning})

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='cmd',required=True)
    for name in ('prepare','synthesis','audit','export'):
        q=s.add_parser(name); q.add_argument('--corpus',required=True); q.add_argument('--out',required=True); q.add_argument('--base',required=True); q.add_argument('--baseline',required=True)
        if name=='prepare': q.add_argument('--candidates',type=int,default=50,choices=range(5,501))
        if name=='synthesis': q.add_argument('--ports',required=True); q.add_argument('--hours',type=float,default=20)
    a=p.parse_args(); sys.path.insert(0,str(Path(a.base).resolve()))
    if a.cmd=='audit':
        out=Path(a.out); out.mkdir(parents=True,exist_ok=True); articles,claims,reps,links=load_inputs(Path(a.corpus),out); print(canon(dict(articles=len(articles),claims=len(claims),representatives=len(reps)))); pair_stats(Path(a.corpus),out)
    elif a.cmd=='prepare': prepare(a)
    elif a.cmd=='export':
        from nara.core import Store
        out=Path(a.out).resolve(); assert (out/'global_narrative.sqlite').is_file(), 'No narrative database to recover'; store=Store(out/'global_narrative.sqlite'); cfg=read(out/'config_snapshot.json'); items=list(jl(out/'narrative_items.jsonl')); prep=read(out/'compute_status.json'); export_narratives(out,store,cfg,items,prep)
    else: synthesis(a)
if __name__=='__main__': main()
