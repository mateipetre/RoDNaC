import csv, random, re, math, os
from collections import defaultdict, Counter
from pathlib import Path
from urllib.parse import urlsplit
from .core import *

def load_tax(path):
    t=readj(path)
    if set(t['entity_roles'])!={'Protagonist','Antagonist','Innocent'} or any(not v for v in t['entity_roles'].values()): raise ValueError('Missing official entity roles')
    if sum(map(len,t['entity_roles'].values()))!=22: raise ValueError('Expected 22 official entity roles')
    if len(t['narratives'])<80 or len(set(t['narratives']))!=len(t['narratives']): raise ValueError('Taxonomy appears incomplete; use official full fine-grained labels')
    if set(t.get('hierarchy',{}))!=set(t['narratives']): raise ValueError('Missing complete taxonomy hierarchy')
    if not t.get('source') or not t.get('reviewed_by'): raise ValueError('Taxonomy provenance / manual verification required')
    return t

def load_factchecks(path,cfg):
    rows=readjl(path); out=[]; ids=set()
    for r in rows:
        for k in ('id','claim_ro','evidence_text','evidence_url','factcheck_url','verdict','source','reviewed_by'):
            if not isinstance(r.get(k),str) or not r[k].strip(): raise ValueError(f'Factcheck missing {k}: {r.get("id")}')
        if r['id'] in ids: raise ValueError('duplicate factcheck id')
        ids.add(r['id'])
        if r['verdict'] not in ('supported','refuted','misleading','insufficient_evidence','not_checkable'): raise ValueError('invalid verdict')
        if any(urlsplit(r[k]).scheme not in ('http','https') or not urlsplit(r[k]).netloc for k in ('evidence_url','factcheck_url')): raise ValueError('Invalid factcheck URL')
        if len(r['evidence_text'].encode())>3000: raise ValueError('Evidence excerpt too large; curate a concise excerpt')
        out.append(r)
    if len(out)<cfg['min_factchecks']: raise ValueError('Not enough curated factchecks')
    return out

def source_type(g):
    if g=='news_mainstream': return 'general_interest'
    if g in {'economic','showbiz','politics','sport','local_news','culture','science','technology','health','education','government','factcheck','opinion','investigative','forum'}: return 'specialised_and_other'
    return 'unknown'

def corpus(cfg,facts=()):
    import duckdb
    c=cfg['columns']; path=cfg['paths']['corpus']; con=duckdb.connect(); con.execute('SET threads=4'); con.execute("SET memory_limit='8GB'"); con.execute('SET preserve_insertion_order=false')
    con.read_parquet(path,union_by_name=True).create_view('raw')
    names={r[0] for r in con.execute('DESCRIBE raw').fetchall()}
    def col(k,required=False):
        s=c.get(k)
        if s in names: return '"'+s.replace('"','""')+'"'
        if required: raise ValueError(f'Missing configured column {k}={s}; available: {sorted(names)}')
        return 'NULL'
    idcol=col('id'); text=col('text',True); url=col('url',True); group=col('group',True); date=col('date'); domain=col('domain'); title=col('title'); year=col('year')
    con.execute(f'''CREATE VIEW articles AS SELECT coalesce(cast({idcol} AS VARCHAR),sha256(cast({url} AS VARCHAR)||cast({text} AS VARCHAR))) AS id, cast({text} AS VARCHAR) AS text, cast({url} AS VARCHAR) AS url, cast({domain} AS VARCHAR) AS domain, cast({group} AS VARCHAR) AS source_group, cast(try_cast({date} AS DATE) AS VARCHAR) AS publication_date, try_cast({year} AS INTEGER) AS source_year, cast({title} AS VARCHAR) AS title FROM raw WHERE {text} IS NOT NULL AND {url} IS NOT NULL''')
    # Audit full configured publication table; do not silently infer dates from crawl year.
    audit=con.execute('''SELECT source_group,count(*) records,count(publication_date) dated, count(source_year) with_year, count(*)-count(source_year) missing_year,median(length(text)) median_all,median(length(text)) FILTER(WHERE publication_date IS NOT NULL) median_dated,median(length(text)) FILTER(WHERE publication_date IS NULL) median_undated FROM articles GROUP BY source_group ORDER BY source_group''').fetchdf()
    audit['year_availability']=audit['with_year']/audit['records']; audit['dated_fraction']=audit['dated']/audit['records']; audit.to_csv(Path(cfg['paths']['output'])/'corpus_audit.csv',index=False)
    con.execute("SELECT source_group,source_year AS year,count(*) AS records,median(length(text)) AS median_chars FROM articles WHERE source_year IS NOT NULL GROUP BY 1,2 ORDER BY 1,2").fetchdf().to_csv(Path(cfg['paths']['output'])/'corpus_yearly.csv',index=False)
    # NARA: exclude factcheck reference documents
    excluded = [
        (f['factcheck_url'].split('#')[0],)
        for f in facts
    ]

    con.execute(
        'CREATE TEMP TABLE excluded_factcheck_urls(url VARCHAR)'
    )

    if excluded:
        con.executemany(
            'INSERT INTO excluded_factcheck_urls VALUES (?)',
            excluded
        )

    con.execute('''
        CREATE VIEW eligible_articles AS
        SELECT *
        FROM articles AS a
        WHERE coalesce(a.source_group, '') <> 'factcheck'
          AND NOT EXISTS (
              SELECT 1
              FROM excluded_factcheck_urls AS e
              WHERE split_part(a.url, '#', 1) = e.url
          )
    ''')

    # Hash-order within each editorial/date stratum. Pool bounded; full text not truncated.
    # NARA24 profile v2.2: separate reference documents from sampling.
    excluded_urls=sorted({u.split('#')[0] for f in facts for u in (f['factcheck_url'],f['evidence_url'])})
    con.execute('CREATE TEMP TABLE nara24_reference_urls(url VARCHAR)')
    if excluded_urls:
        con.executemany('INSERT INTO nara24_reference_urls VALUES (?)',[(u,) for u in excluded_urls])
    con.execute("""CREATE VIEW nara24_eligible AS SELECT * FROM articles a
        WHERE lower(coalesce(a.source_group,'')) <> 'factcheck'
          AND NOT regexp_matches(lower(coalesce(a.domain,'')), '(^|[.])(factual[.]ro|veridica[.]ro|misreport[.]ro)$')
          AND NOT EXISTS (SELECT 1 FROM nara24_reference_urls e WHERE split_part(a.url,'#',1)=e.url)""")
    # Parallel extension: frozen exclusions from the first experiment.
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
    q='''WITH r AS (SELECT *, row_number() OVER (PARTITION BY source_group, coalesce(cast(source_year AS VARCHAR),'unknown_year') ORDER BY hash(id, ?)) AS rn FROM nara24_eligible a WHERE NOT EXISTS (SELECT 1 FROM nara24_prior_ids p WHERE p.id=a.id) AND NOT EXISTS (SELECT 1 FROM nara24_prior_urls p WHERE p.url=split_part(a.url,'#',1)) AND length(text)>=100 AND length(trim(url))>0) SELECT * EXCLUDE(rn) FROM r ORDER BY rn,hash(id,?) LIMIT ?'''
    cur=con.execute(q,[cfg['seed'],cfg['seed'],cfg['candidate_pool']]); keys=[x[0] for x in cur.description]; raw=[dict(zip(keys,r)) for r in cur.fetchall()]
    # Exact original URLs are looked up across the whole corpus, not only the random pool.
    urls_exact=list(dict.fromkeys(u.split('#')[0] for f in facts for u in f.get('original_urls',[])))
    if urls_exact:
        cur=con.execute("SELECT * FROM nara24_eligible WHERE split_part(url,'#',1) IN (SELECT unnest(?))",[urls_exact]); keys=[x[0] for x in cur.description]; extra=[dict(zip(keys,r)) for r in cur.fetchall()]; raw=extra+raw; event('original_url_retrieval',requested=len(urls_exact),matched=len(extra))
    seen=set(); ids=set(); urls=set(); out=[]
    for r in raw:
        h=digest(norm(r['text']).casefold()); u=r['url'].split('#')[0]
        if h in prior_hashes or r['id'] in prior_ids or u in prior_urls: continue
        if h in seen or r['id'] in ids or u in urls: continue
        seen.add(h); ids.add(r['id']); urls.add(u); r['domain']=r['domain'] or urlsplit(u).netloc; r['source_type']=source_type(r['source_group']); r['text_hash']=h; out.append(r)
    if any(r['id'] in prior_ids or r['url'].split('#',1)[0] in prior_urls or r['text_hash'] in prior_hashes for r in out): raise RuntimeError('Prior pool overlap detected')
    event('parallel_pool_disjoint', count=len(out), prior_pool=len(prior))
    return out

class Encoder:
    def __init__(self,cfg,model=None):
        from sentence_transformers import SentenceTransformer
        import torch
        self.c=cfg; self.model=SentenceTransformer(model or cfg['embedding_model'],device='cuda:0' if torch.cuda.is_available() else 'cpu',local_files_only=True); self.tokenizer=self.model.tokenizer
    def encode(self,texts):
        return self.model.encode(texts,batch_size=self.c['embedding_batch_size'],normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True)
    def full(self,texts,baseline=False):
        import numpy as np
        if baseline: return self.encode(texts)
        maxlen=min(self.c['embedding_chunk_tokens'],int(self.model.max_seq_length)-8); overlap=min(self.c['embedding_overlap_tokens'],maxlen//4); pieces=[]; owners=[]; weights=[]
        for i,t in enumerate(texts):
            # Offset mappings preserve original text, every tokenizer token belongs to a window.
            enc=self.tokenizer(t,add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False); offsets=enc['offset_mapping']; n=len(offsets); start=0; last=0
            if not n: pieces.append(t); owners.append(i); weights.append(1); continue
            while start<n:
                end=min(n,start+maxlen); left=0 if start==0 else offsets[start][0]; right=len(t) if end==n else offsets[end][0]; piece=t[left:right]
                # Tokenizer may tokenize differently at a new boundary; fail rather than trim.
                if len(self.tokenizer(piece,add_special_tokens=True,truncation=False)['input_ids'])>self.model.max_seq_length: raise RuntimeError('Embedding chunk exceeds context')
                pieces.append(piece); owners.append(i); weights.append(end-last); last=end
                if end==n: break
                start=end-overlap
        e=self.encode(pieces); out=np.zeros((len(texts),e.shape[1]),dtype='float32')
        for j,i in enumerate(owners): out[i]+=e[j]*weights[j]
        out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12); return out

def prepare(cfg,root,facts):
    import numpy as np
    from sklearn.neighbors import NearestNeighbors
    pool=corpus(cfg,facts); event('candidate_pool',count=len(pool)); enc=Encoder(cfg)
    embeddings=enc.full([r['text'] for r in pool]); np.save(root/'pool_embeddings.npy',embeddings); writejl(root/'pool.jsonl',pool)
    # NARA24 reference-free production v2.3
    if not cfg.get('external_factchecks',True):
        matches={}; candidates=[]
        writej(root/'factcheck_alignment_audit.json',{'status':'not_run','reason':'external references excluded','reference_records':0,'aligned_articles':None})
        event('factcheck_alignment_skipped',reason='external references excluded')
    else:
        q=enc.full([f['claim_ro'] for f in facts]); nn=NearestNeighbors(n_neighbors=min(10,len(pool)),metric='cosine').fit(embeddings); dist,idx=nn.kneighbors(q)
        matches={}; candidates=[]
        exact={r['url'].split('#')[0]:j for j,r in enumerate(pool)}
        for i,f in enumerate(facts):
            links=f.get('original_urls',[])
            for u in links:
                if u.split('#')[0] in exact:
                    j=exact[u.split('#')[0]]; matches.setdefault(j,[]).append({'factcheck_id':f['id'],'score':1.0,'method':'original_url'}); candidates.append({'article_id':pool[j]['id'],'factcheck_id':f['id'],'score':1.0,'method':'original_url'})
            for d,j in zip(dist[i],idx[i]):
                score=float(1-d)
                if score>=cfg['alignment_threshold']:
                    matches.setdefault(int(j),[]).append({'factcheck_id':f['id'],'score':score,'method':'semantic_candidate'}); candidates.append({'article_id':pool[j]['id'],'factcheck_id':f['id'],'score':score,'method':'semantic_candidate'})
        writejl(root/'factcheck_alignment_candidates.jsonl',candidates)
        # No automatic gold labels from source/domain or embedding similarity.
        if len(matches)<cfg['min_aligned_articles']: raise RuntimeError(f'Only {len(matches)} factcheck-alignment candidates. Increase pool or supply original URLs; do not lower threshold blindly.')
    bins=defaultdict(list)
    for j,r in enumerate(pool):
        r['factcheck_candidates']=matches.get(j,[]); r['sampling_stratum']='factcheck_candidate' if j in matches else r['source_type']; bins[r['sampling_stratum']].append(r)
    rng=random.Random(cfg['seed'])
    for b in bins.values(): rng.shuffle(b)
    order=[]; keys=['general_interest','specialised_and_other','factcheck_candidate']
    # Equal where available; record actual stratum counts, never claim random corpus prevalence.
    while any(bins[k] for k in keys) and len(order)<cfg['target_articles']:
        for k in keys:
            if bins[k] and len(order)<cfg['target_articles']: order.append(bins[k].pop())
    if len(order)<cfg['min_articles']: raise RuntimeError('insufficient sample')
    writejl(root/'article_order.jsonl',order); event('sample_prepared',counts=dict(Counter(r['sampling_stratum'] for r in order)))
    return order

def claims_from(rows):
    out=[]; seen={}
    for r in rows:
        if r['status']!='valid': continue
        p=json.loads(r['payload']); data=json.loads(r['result'])
        for c in data['claims']:
            key=(p['id'],norm(c['normalised_claim_ro']).casefold(),c['evidence_start'],c['evidence_end'],c['publisher_stance']); cid=digest(key)[:24]
            if cid not in seen:
                v={'id':cid,'publication_id':p['id'],'domain':p['domain'],'date':p['publication_date'],'source_year':p.get('source_year'),'url':p['url'],'claim':c['normalised_claim_ro'],'evidence':c['evidence_quote'],'stance':c['publisher_stance'],'checkability':c['checkability'],'origins':[]}; seen[cid]=v; out.append(v)
            seen[cid]['origins'].append({'model':r['model'],'variant':r['variant'],'task_id':r['id']})
    return out

def prepare_verification(cfg,root,claims,facts,enc):
    if not cfg.get('external_factchecks',True): raise RuntimeError('External verification disabled: do not generate unsupported verdicts')
    import numpy as np
    rng=random.Random(cfg['seed']); shuffled=claims.copy(); rng.shuffle(shuffled)
    # Common fixed verification benchmark: curated gold claims plus actual extracted claims.
    gold=facts.copy(); rng.shuffle(gold); gold=gold[:cfg['verification_items']//2]
    items=[{'id':'FC_'+f['id'],'claim':f['claim_ro'],'evidence':[{'id':f['id'],'text':f['evidence_text']}]} for f in gold]
    writejl(root/'verification_gold_private.jsonl',[{'id':'FC_'+f['id'],'verdict':f['verdict'],'evidence_url':f['evidence_url'],'factcheck_url':f['factcheck_url']} for f in gold])
    checkable=[x for x in shuffled if x['checkability']]; selected=checkable[:max(0,cfg['verification_items']-len(items))]
    if selected:
        a=enc.full([c['claim'] for c in selected]); b=enc.full([f['claim_ro'] for f in facts]); scores=a@b.T
        for i,c in enumerate(selected):
            ix=np.argsort(scores[i])[-2:][::-1]; ev=[{'id':facts[j]['id'],'text':facts[j]['evidence_text']} for j in ix if scores[i,j]>=cfg['alignment_threshold']]
            items.append({'id':c['id'],'claim':c['claim'],'evidence':ev})
    writejl(root/'verification_items.jsonl',items); return items

def prepare_narratives(cfg,root,claims,enc,verification_rows):
    import numpy as np, umap, hdbscan
    if len(claims)<15:
        if cfg.get('robust_production'): event('narrative_candidates_shortfall',reason='too few claims'); writejl(root/'narrative_items.jsonl',[]); return []
        raise RuntimeError('Too few claims for clustering')
    # Collapse identical wording per publication, but preserve origins in the full claims inventory.
    unique={}
    for c in claims: unique.setdefault((c['publication_id'],norm(c['claim']).casefold()),c)
    cs=list(unique.values()); e=enc.full([c['claim'] for c in cs]); np.save(root/'claim_embeddings.npy',e)
    z=umap.UMAP(n_neighbors=min(15,len(cs)-1),n_components=min(10,len(cs)-2),metric='cosine',random_state=cfg['seed']).fit_transform(e)
    labels=hdbscan.HDBSCAN(min_cluster_size=5,min_samples=3).fit_predict(z); buckets=defaultdict(list)
    for c,l in zip(cs,labels): buckets[int(l)].append(c)
    writejl(root/'claim_clusters.jsonl',[{'cluster':k,'claim_ids':[x['id'] for x in v]} for k,v in sorted(buckets.items())]); event('claim_clustering',clusters=len(buckets)-int(-1 in buckets),noise=len(buckets.get(-1,[])))
    # Only unanimous externally grounded LLM verdicts are passed as provisional metadata; NOT human truth.
    votes=defaultdict(list)
    for r in verification_rows:
        if r['status']=='valid': votes[r['item']].append(json.loads(r['result'])['veracity_label'])
    def compact(c):
        v=votes[c['id']]; return {**{k:c[k] for k in ('id','publication_id','domain','date','source_year','claim','evidence','stance')},'verification':v[0] if len(v)==8 and len(set(v))==1 else 'unverified'}
    rng=random.Random(cfg['seed']); items=[]
    for k,b in sorted(buckets.items()):
        if k<0: continue
        # Window size bounded to retain a usable context. Every window has unique publications where possible.
        rng.shuffle(b); by=defaultdict(list)
        for c in b: by[c['publication_id']].append(c)
        order=[]
        while any(by.values()):
            for v in by.values():
                if v: order.append(v.pop())
        for i in range(0,len(order),8):
            window=order[i:i+8]
            if len({c['publication_id'] for c in window})<3: continue
            # For long evidence, exclude entire candidate from this controlled subset rather than trim silently.
            window=[c for c in window if len(c['evidence'].encode())<=900 and len(c['claim'].encode())<=450]
            if len({c['publication_id'] for c in window})>=3: items.append({'id':f'CL{k}_{i//8}','claims':[compact(c) for c in window],'candidate_type':'semantic_cluster'})
    rng.shuffle(items); positive=items[:max(1,int(cfg['narrative_items']*.8))]
    # Hard negatives are candidates only; human gold determines if they actually contain a narrative.
    negatives=[]; eligible=[b for k,b in buckets.items() if k>=0 and b]
    if len(eligible)>=3:
        for i in range(cfg['narrative_items']-len(positive)):
            x=[rng.choice(b) for b in rng.sample(eligible,min(5,len(eligible)))]; x=[c for c in x if len(c['evidence'].encode())<=900 and len(c['claim'].encode())<=450]
            if len({c['publication_id'] for c in x})>=3: negatives.append({'id':f'MIX{i}','claims':[compact(c) for c in x],'candidate_type':'mixed_cluster_control'})
    allitems=positive+negatives; rng.shuffle(allitems)
    if not positive:
        if cfg.get('robust_production'):
            event('narrative_candidates_shortfall',reason='no eligible recurring claim cluster'); writejl(root/'narrative_items.jsonl',[]); return []
        raise RuntimeError('No eligible recurring claim cluster; inspect extraction and clustering; do not fabricate narratives')
    from .backend import prompt_bound
    tax=load_tax(cfg['paths']['taxonomy']); filtered=[]; dropped=[]
    for item in allitems:
        if prompt_bound('narrative','few_shot',item,tax,cfg)+cfg['output_tokens']['narrative']<=cfg.get('context_safety_tokens',cfg['context_tokens']): filtered.append(item)
        else: dropped.append(item['id'])
    writej(root/'narrative_budget_exclusions.json',dropped)
    if len(filtered)<20:
        if cfg.get('robust_production'): event('narrative_candidates_shortfall',available=len(filtered),target=20)
        else: raise RuntimeError(f'Only {len(filtered)} budget-compatible narrative inputs; need at least 20.')
    writejl(root/'narrative_items.jsonl',filtered); return filtered
