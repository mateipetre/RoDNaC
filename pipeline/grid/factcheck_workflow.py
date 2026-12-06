"""Retrieve candidates only. No automatic verification, truth labels or web fetching."""
import argparse, csv, gzip, hashlib, json, unicodedata
from pathlib import Path
from urllib.parse import urlsplit, urlencode
from collections import defaultdict

DOMAINS={'factual.ro','veridica.ro','misreport.ro'}
FOCUS_SHA='2bba3fbd85752f2251d1c1ddf3168c1bb7140898d7343288bcd5b4ad780dfc5a'

def jl(p):
    p=Path(p)
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt',encoding='utf-8-sig') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def savejl(p,rows):
    with Path(p).open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')

def csvout(p,rows,fields):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def norm(s): return ' '.join(unicodedata.normalize('NFC',str(s or '')).split())
def host(u):
    try: return (urlsplit(u).hostname or '').lower().removeprefix('www.')
    except (ValueError,TypeError): return ''
def searchlink(q): return 'https://www.google.com/search?'+urlencode({'q':'(site:factual.ro OR site:veridica.ro OR site:misreport.ro) '+q})
def audit_json(p,d): Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def extract(a):
    import duckdb
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect(); con.execute('SET threads=4'); con.execute("SET memory_limit='4GB'")
    con.read_parquet(str(a.publications)).create_view('pub')
    con.read_parquet(str(a.canonical)).create_view('can')
    # Join through the canonical text hash; retain all source publication IDs and URLs.
    con.execute("""CREATE TEMP TABLE refpub AS SELECT publication_id, domain, source_group, year, canonical_url, text_hash FROM pub WHERE lower(regexp_replace(coalesce(domain,''),'^www[.]','')) IN ('factual.ro','veridica.ro','misreport.ro')""")
    counts=con.execute('SELECT count(*),count(DISTINCT publication_id),count(DISTINCT text_hash) FROM refpub').fetchone()
    if counts[0]!=counts[1]: raise ValueError('Duplicate publication IDs in reference subset')
    q="""WITH matched AS (SELECT canonical_id,text_hash,text, row_number() OVER(PARTITION BY text_hash ORDER BY canonical_id) AS rn FROM can WHERE text_hash IN (SELECT text_hash FROM refpub)) SELECT p.publication_id,p.domain,p.source_group,p.year AS source_year,p.canonical_url AS url,p.text_hash,c.canonical_id,c.text FROM refpub p LEFT JOIN matched c ON p.text_hash=c.text_hash AND c.rn=1 ORDER BY p.publication_id"""
    cur=con.execute(q); names=[x[0] for x in cur.description]; rows=[dict(zip(names,x)) for x in cur.fetchall()]
    for r in rows:
        for k in ('publication_id','canonical_id','text_hash'):
            if r[k] is not None: r[k]=str(r[k])
    good=[r for r in rows if norm(r['text']) and r['url'] and host(r['url']) in DOMAINS]
    bad=[r for r in rows if r not in good]
    savejl(root/'factcheck_reference_publications.jsonl',good)
    savejl(root/'unusable_reference_publications.jsonl',bad)
    summary={'selected_publications':counts[0],'distinct_text_hashes':counts[2],'usable_publications':len(good),'unusable_publications':len(bad),'expected_publications_from_paper_snapshot':1125,'count_matches_paper_snapshot':counts[0]==1125,'method':'publication domain filter + canonical text_hash join; one canonical text per hash; preserve publication URLs'}
    audit_json(root/'reference_audit.json',summary); print(json.dumps(summary,indent=2))
    if not good: raise ValueError('No usable reference documents')

FIELDS=['candidate_id','cohort','publication_id','rodnac_url','claim_id','blind_ids','claim_ro','source_evidence','source_year','publisher_stance','source_status','factcheck_publication_id','factcheck_url','factcheck_headline','factcheck_preview','retrieval_score','rank','search_url','review_decision','published_claim_ro','original_verdict','mapped_verdict','factcheck_publication_date','evidence_excerpt','date_checked','reviewed_by','reviewer_notes']

def focus_rows(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=FOCUS_SHA: raise ValueError('Wrong blinded input: expected exact evaluated dataset fingerprint')
    groups={}
    for x in jl(path):
        c=x['focus_claim']; claim=norm(c['normalised_claim_ro']); k=(x['publication_id'],claim)
        if k not in groups:
            groups[k]={'cohort':'human_focus','publication_id':x['publication_id'],'rodnac_url':x['article_url'],'claim_id':'','blind_ids':[], 'claim_ro':claim,'source_evidence':c['evidence_quote'],'source_year':'','publisher_stance':c['publisher_stance'],'source_status':[]}
        groups[k]['blind_ids'].append(x['blind_id']); groups[k]['source_status'].append(x['output_status'])
    for r in groups.values():
        r['blind_ids']=';'.join(r['blind_ids']); r['source_status']=';'.join(r['source_status']); r['search_url']=searchlink(r['claim_ro'])
    return list(groups.values())

def full_rows(path,excluded):
    for x in jl(path):
        if x['id'] in excluded or not norm(x['claim']) or x.get('checkability') is not True: continue
        yield {'cohort':'supplemental_corpus','publication_id':x['publication_id'],'rodnac_url':x['url'],'claim_id':x['id'],'blind_ids':'','claim_ro':norm(x['claim']),'source_evidence':x['evidence'],'source_year':x.get('source_year'),'publisher_stance':x['stance'],'source_status':'valid'}

def rank(a):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    refs=list(jl(a.refs)); refs=[r for r in refs if norm(r['text']) and host(r['url']) in DOMAINS]
    if not refs: raise ValueError('No usable reference docs')
    # Collapse text duplicates for retrieval only; preserve alias URLs for provenance.
    refs=sorted(refs,key=lambda r:r['publication_id']); groups=defaultdict(list)
    for r in refs: groups[r['text_hash']].append(r)
    csvout(root/'reference_aliases.csv',[{'representative_publication_id':v[0]['publication_id'],'publication_id':r['publication_id'],'url':r['url'],'text_hash':h} for h,v in groups.items() for r in v],['representative_publication_id','publication_id','url','text_hash'])
    refs=[v[0] for v in groups.values()]
    def headline(r): return next((norm(line) for line in r['text'].splitlines() if norm(line)), '')[:250]
    def rep(r): return headline(r)+' '+norm(r['text'])[:1200]
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),strip_accents='unicode',lowercase=True,sublinear_tf=True,max_features=60000,dtype=np.float32)
    X=vec.fit_transform([rep(r) for r in refs]); XT=X.T.tocsr()
    def pair(r,j,score,order):
        f=refs[j]; rid=hashlib.sha256(json.dumps([r['cohort'],r['publication_id'],r['claim_ro'],f['publication_id']],ensure_ascii=False).encode()).hexdigest()[:20]
        return {**r,'candidate_id':rid,'factcheck_publication_id':f['publication_id'],'factcheck_url':f['url'],'factcheck_headline':headline(f),'factcheck_preview':norm(f['text'])[:500],'retrieval_score':f'{score:.6f}','rank':order,'search_url':searchlink(r['claim_ro']),'review_decision':'pending'}
    focus=focus_rows(a.focus); csvout(root/'human_focus_search.csv',focus,['publication_id','rodnac_url','blind_ids','claim_ro','source_evidence','source_status','search_url'])
    scores=(vec.transform([r['claim_ro'] for r in focus])@XT).toarray(); pairs=[]
    for r,ss in zip(focus,scores):
        inds=np.argsort(-ss,kind='stable')[:a.top_k]
        for rank_i,j in enumerate(inds,1):
            if ss[j]>0: pairs.append(pair(r,int(j),float(ss[j]),rank_i))
    pairs.sort(key=lambda r:(-float(r['retrieval_score']),r['candidate_id'])); csvout(root/'review_human_focus.csv',pairs,FIELDS)
    summary={'reference_publications':sum(map(len,groups.values())),'distinct_reference_texts':len(refs),'human_outputs':sum(len(r['blind_ids'].split(';')) for r in focus),'human_unique_publication_claim_pairs':len(focus),'human_candidate_pairs':len(pairs),'ranking':'cosine TF-IDF char 3–5 grams, accent-folded; first nonempty text line (headline proxy) and first 1200 chars of reference text; lexical retrieval only','automatic_verification':False}
    if a.claims:
        if not a.excluded: raise ValueError('--excluded is required with --claims (global audit exclusions)')
        ex={r['claim_id'] for r in jl(a.excluded)}
        # For each reference document retain its best scoring claim. This is a targeted/enriched sample, not a population estimate.
        best=[None]*len(refs); n=0; batch=[]
        def process(batch):
            nonlocal n
            sim=(vec.transform([r['claim_ro'] for r in batch])@XT).toarray()
            for j in range(len(refs)):
                i=int(np.argmax(sim[:,j])); sc=float(sim[i,j]); r=batch[i]
                if sc<=0: continue
                if r['rodnac_url'].split('#')[0]==refs[j]['url'].split('#')[0] or host(r['rodnac_url']) in DOMAINS: continue
                if best[j] is None or sc>best[j][0]: best[j]=(sc,r)
            n+=len(batch)
        for r in full_rows(a.claims,ex):
            batch.append(r)
            if len(batch)>=256: process(batch); batch=[]
        if batch: process(batch)
        order=sorted([(j,v) for j,v in enumerate(best) if v],key=lambda t:(-t[1][0],t[0])); supp=[]
        used=set()
        for j,(sc,r) in order:
            if r['publication_id'] in used: continue
            used.add(r['publication_id']); supp.append(pair(r,j,sc,len(supp)+1))
            if len(supp)>=a.supplement_limit: break
        csvout(root/'review_supplemental_corpus.csv',supp,FIELDS); summary.update(supplemental_checkable_claim_records_screened=n,supplemental_candidates=len(supp),global_audit_exclusions=len(ex),supplement_limit=a.supplement_limit)
    audit_json(root/'retrieval_audit.json',summary); print(json.dumps(summary,ensure_ascii=False,indent=2))


def summarize(a):
    rows=[]
    for p in a.reviews:
        with open(p,encoding='utf-8-sig',newline='') as f: rows.extend(csv.DictReader(f))
    ids=[r['candidate_id'] for r in rows]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate candidate IDs')
    decisions={'pending','equivalent','partial','different','unavailable','not_a_factcheck'}
    mapped={'supported','refuted','misleading','insufficient_evidence','not_checkable','other'}
    for r in rows:
        d=r['review_decision'].strip().lower()
        if d not in decisions: raise ValueError('Unexpected review_decision: '+d)
        if d!='pending' and not all(norm(r[k]) for k in ('reviewed_by','date_checked')): raise ValueError('Reviewed row missing reviewer/date: '+r['candidate_id'])
        if d=='equivalent' and (not all(norm(r[k]) for k in ('published_claim_ro','original_verdict','mapped_verdict','factcheck_publication_date','evidence_excerpt','reviewer_notes')) or r['mapped_verdict'] not in mapped): raise ValueError('Confirmed row missing details: '+r['candidate_id'])
    from collections import Counter
    summary={}; confirmed=[]
    for cohort in sorted({r['cohort'] for r in rows}):
        rr=[r for r in rows if r['cohort']==cohort]; c=Counter(r['review_decision'].strip().lower() for r in rr); eq=[r for r in rr if r['review_decision'].strip().lower()=='equivalent']; confirmed.extend(eq)
        summary[cohort]={'candidate_pairs':len(rr),'reviewed_pairs':len(rr)-c['pending'],'decisions':dict(c),'confirmed_unique_publication_claim_pairs':len({(r['publication_id'],r['claim_ro']) for r in eq}),'confirmed_factcheck_urls':len({r['factcheck_url'] for r in eq}),'confirmed_blind_ids':len({b for r in eq for b in r['blind_ids'].split(';') if b})}
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True); csvout(root/'confirmed_alignments.csv',confirmed,FIELDS); audit_json(root/'alignment_summary.json',summary); print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    x=sub.add_parser('extract'); x.add_argument('--publications',required=True); x.add_argument('--canonical',required=True); x.add_argument('--out',required=True); x.set_defaults(fn=extract)
    x=sub.add_parser('rank'); x.add_argument('--refs',required=True); x.add_argument('--focus',required=True); x.add_argument('--claims'); x.add_argument('--excluded'); x.add_argument('--top-k',type=int,default=3); x.add_argument('--supplement-limit',type=int,default=60); x.add_argument('--out',required=True); x.set_defaults(fn=rank)
    x=sub.add_parser('summarize'); x.add_argument('--reviews',nargs='+',required=True); x.add_argument('--out',required=True); x.set_defaults(fn=summarize)
    a=p.parse_args(); a.fn(a)
