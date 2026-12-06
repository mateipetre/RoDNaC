#!/usr/bin/env python3
"""Reproduce descriptive paired evaluator metrics; no generated judgements.
Run: python rodnac_human_metrics.py E01.jsonl E02.jsonl --input evaluatori_200_all_attempts.jsonl --out human_metrics
Optional --key researcher_key_200_all_attempts.jsonl adds per-condition tables.
"""
import argparse, csv, hashlib, json, math
from pathlib import Path
from collections import Counter, defaultdict
from urllib.parse import urlparse

def load(p,k):
    out={}
    for line in Path(p).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            r=json.loads(line); i=r[k]
            if i in out: raise ValueError(f'Duplicate {k}: {i}')
            out[i]=r
    return out

def metric(pairs, ordinal=False):
    if not pairs:return dict(n=0,agreement=None,kappa=None)
    a,b=zip(*pairs); n=len(a); ca,cb=Counter(a),Counter(b)
    cost=(lambda x,y: abs(x-y)/2) if ordinal else (lambda x,y: int(x!=y))
    obs=sum(cost(x,y) for x,y in pairs)/n
    exp=sum(cost(x,y)*nx*ny for x,nx in ca.items() for y,ny in cb.items())/n**2
    return dict(n=n,agreement=sum(x==y for x,y in pairs)/n,kappa=1-obs/exp if exp>0 else None)

def table(path,rows):
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with path.open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('e01');p.add_argument('e02');p.add_argument('--input',required=True);p.add_argument('--key');p.add_argument('--out',required=True);a=p.parse_args()
    A,B=[load(x,'blind_id') for x in (a.e01,a.e02)];I=load(a.input,'blind_id');assert set(A)==set(B)==set(I)
    fp='sha256:'+hashlib.sha256(Path(a.input).read_bytes()).hexdigest()
    ids=sorted(A); K=load(a.key,'blind_id') if a.key else None
    if K is not None:assert set(K)==set(ids)
    for i in ids:
        x,y,z=A[i],B[i],I[i]
        for r in (x,y):
            assert r['completed'] and r['gold_locked'] and r['dataset_fingerprint']==fp
            assert all(r[k]==z[k] for k in ('publication_id','focus_claim_index','output_status','context_coverage'))
            e=r['evaluation'];assert e['omissions_checked'];g={q['gold_id'] for q in r['gold_claims']}
            assert len(e['claim_reviews'])==len(z['annotation']) and set(c['claim_index'] for c in e['claim_reviews'])==set(range(len(z['annotation'])))
            assert all(set(c['gold_ids'])<=g for c in e['claim_reviews'])
            assert len(e['factcheck_results'])==1 and e['factcheck_results'][0]['claim_index']==z['focus_claim_index']
        if K:assert K[i]['publication_id']==z['publication_id']
    assert len({A[i]['evaluator_id'] for i in ids})==len({B[i]['evaluator_id'] for i in ids})==1 and A[ids[0]]['evaluator_id']!=B[ids[0]]['evaluator_id']
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    groups={'all':ids,'valid':[i for i in ids if I[i]['output_status']=='valid'],'invalid':[i for i in ids if I[i]['output_status']=='invalid']}
    if K:
        for i in ids:groups.setdefault(K[i]['model']+'|'+K[i]['variant'],[]).append(i)
        assert len([k for k in groups if '|' in k])==8
        for k,v in groups.items():
            if '|' in k:assert len(v)==25 and len({I[i]['publication_id'] for i in v})==25
    score_rows=[];claim_rows=[];verdict_rows=[];confusions=[];source_rows=[]
    for group,idx in groups.items():
        for scope in ('whole_scores','focus_scores'):
            for k in A[ids[0]]['evaluation'][scope]:
                raw=[(A[i]['evaluation'][scope][k],B[i]['evaluation'][scope][k]) for i in idx]
                pairs=[(x,y) for x,y in raw if x in (0,1,2) and y in (0,1,2)]
                r=dict(group=group,scope=scope,criterion=k,**metric(pairs,True),na_e01=sum(x=='NA' for x,y in raw),na_e02=sum(y=='NA' for x,y in raw),na_mismatch=sum((x=='NA')!=(y=='NA') for x,y in raw))
                for j in (0,1):
                    for v in (0,1,2):r[f'e0{j+1}_score_{v}']=sum(x[j]==v for x in pairs)
                    r[f'e0{j+1}_mean']=sum(x[j] for x in pairs)/len(pairs) if pairs else None
                score_rows.append(r)
        cp=[];vp=[]
        for i in idx:
            ca,cb=[{c['claim_index']:c['status'] for c in d[i]['evaluation']['claim_reviews']} for d in (A,B)]
            cp.extend((ca[k],cb[k]) for k in sorted(ca));vp.append(tuple(d[i]['evaluation']['factcheck_results'][0]['verdict'] for d in (A,B)))
        for name,pairs,target in [('claim_status',cp,claim_rows),('factual_verdict',vp,verdict_rows)]:
            r=dict(group=group,**metric(pairs));
            for j in (0,1):
                for k,v in Counter(x[j] for x in pairs).items():r[f'e0{j+1}_{k}']=v
            target.append(r)
            if group=='all':
                for (x,y),n in sorted(Counter(pairs).items()):confusions.append(dict(metric=name,e01=x,e02=y,count=n))
    for i in ids:
        for d in (A,B):
            r=d[i];f=r['evaluation']['factcheck_results'][0]
            for s in f['sources']:
                source_rows.append(dict(blind_id=i,publication_id=r['publication_id'],evaluator=r['evaluator_id'],claim=I[i]['focus_claim']['normalised_claim_ro'],verdict=f['verdict'],url=s['url'],domain=urlparse(s['url']).netloc,evidence_as_recorded=s['evidence_text'],consulted_on=s['consulted_on']))
    gold_counts=[]
    for d in (A,B):
        g=defaultdict(set)
        for r in d.values():g[r['publication_id']].add(json.dumps(r['gold_claims'],sort_keys=True,ensure_ascii=False))
        assert all(len(v)==1 for v in g.values());gold_counts.append(sum(len(json.loads(next(iter(v)))) for v in g.values()))
    both=anys=0
    for i in ids:
        u,v=[bool(d[i]['evaluation']['factcheck_results'][0]['sources']) for d in (A,B)];both+=u and v;anys+=u or v
    summary=dict(dataset_fingerprint=fp,instances=len(ids),evaluators=2,articles=len({I[i]['publication_id'] for i in ids}),annotation_records=sum(len(I[i]['annotation']) for i in ids),output_status=dict(Counter(I[i]['output_status'] for i in ids)),gold_inventory_sizes=gold_counts,focal_verdict_pairs=len(ids),focal_text_article_distinct=len({(I[i]['publication_id'],I[i]['focus_claim']['normalised_claim_ro']) for i in ids}),both_evaluators_recorded_source=both,at_least_one_recorded_source=anys,source_references=len(source_rows),key_supplied=bool(K),notes=['Linear weighted Cohen kappa for 0/1/2; N/A excluded pairwise. Nominal kappa for individual claim status and factual verdict. Undefined kappa exported blank.','Sources are transcribed from evaluators, not independently verified. Gold IDs are evaluator-local; no adjudicated precision/recall/F1 computed.','Multiple outputs per article are dependent. No significance inference assuming 200 independent articles.'])
    for name,rows in [('ordinal_agreement.csv',score_rows),('claim_status_agreement.csv',claim_rows),('factual_verdict_agreement.csv',verdict_rows),('confusion_counts.csv',confusions),('external_sources_as_recorded.csv',source_rows)]:table(out/name,rows)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
