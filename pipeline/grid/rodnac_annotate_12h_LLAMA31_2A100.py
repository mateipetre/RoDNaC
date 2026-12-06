#!/usr/bin/env python3
"""RoDNaC additional time-bounded single-family annotation, two independent Ollama/A100 servers (one model, partitioned claims).

Research notes: candidate-level (one atomic claim per candidate), NOT entire-article coverage.
No retrieval-based fact checking. Selection uses publication/source/year metadata, NOT keyword labels.
Resume is safe ONLY with unchanged input selection, prompt/schema/config and model digests.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, time, os, threading
from pathlib import Path
from collections import Counter
import requests

LABELS = ['reliable','misleading','false_claim','conspiracy','propaganda','synthetic_ai_misinformation']
MODELS = ['qwen3:8b','gemma4:e4b','ministral-3:8b','llama3.1:8b']
TECHNIQUES=['loaded_language','name_calling','scapegoating','fear_appeal','polarisation','hidden_coordinator_claim','other']
AREAS=['eu_foreign_policy','global_conflicts','elections_democracy','economy_inflation','trust_institutions','conspiracy_elites','national_identity','migration']
PROTO='rodnac_v4_four_family_2026_11'
SCHEMA={'type':'object','properties':{
 'is_atomic_checkable_claim':{'type':'boolean'},
 'claim_checkability':{'type':'string','enum':['checkable','non_checkable','context_insufficient']},
 'normalised_claim':{'type':'string'}, 'evidence_quote':{'type':'string'},
 'claim_attribution':{'type':'string'},'actors':{'type':'string'},
 'alleged_mechanism':{'type':'string'},'interpretative_frame':{'type':'string'},'consequence':{'type':'string'},
 'stance':{'type':'string','enum':['asserts','reports_attributed','denies','questions','uncertain']},
 'verification_status':{'type':'string','enum':['not_checked','supported','refuted','mixed','insufficient_evidence']},
 'label_hypotheses':{'type':'object','properties':{k:{'type':['boolean','null']} for k in LABELS},'required':LABELS},
 'label_rationales':{'type':'object','properties':{k:{'type':'string'} for k in LABELS},'required':LABELS},
 'rhetorical_techniques':{'type':'array','items':{'type':'string','enum':TECHNIQUES}},
 'rhetorical_evidence_spans':{'type':'array','items':{'type':'string'}},
 'external_evidence_needed':{'type':'boolean'},'external_evidence_url':{'type':'string'},
 'confidence_in_extraction':{'type':'number'},'confidence_in_label_hypotheses':{'type':'number'},
 'abstain':{'type':'boolean'},'uncertainty_reason':{'type':'string'},
 'narrative_summary':{'type':'string'}, 'narrative_area':{'type':'string','enum':AREAS+['other','uncertain']}
}}
SCHEMA['required']=list(SCHEMA['properties'])
SYSTEM='''You are a careful Romanian-language academic annotator.
Think carefully internally, but provide ONLY concise structured JSON decisions and evidence.
1. Extract exactly ONE atomic claim from the Romanian excerpt. A claim can be
checkable even when its truth is currently unknown. Do not combine assertions.
Distinguish author assertion, attributed speech, denials, questions. If anaphora
or missing context prevents faithful extraction, abstain and mark context_insufficient.
2. evidence_quote MUST be an EXACT continuous substring of the excerpt, never corrected.
Keep actor, causal mechanism, framing and consequence separate. Do not hallucinate.
3. The six poster labels are non-exclusive THREE-VALUED hypotheses: true/false/null.
For reliable and false_claim use null unless INDEPENDENT external evidence is
explicitly supplied (none is supplied here). Misleading is normally null in a
context-free excerpt. No invented external URLs. AI provenance unknown => null.
4. Detect OBSERVABLE rhetoric: polarisation, loaded language, name-calling,
scapegoating, fear appeals, covert coordination. Set propaganda or conspiracy
true only as explicitly grounded DISCOURSE HYPOTHESIS with exact evidence spans;
not as factual falsehood or definitive intent. Do not treat criticism alone as
propaganda or conspiracy. Use false if evidence clearly absent and null if uncertain.
5. Describe plausible narrative as actor, asserted causal mechanism and frame;
return other/uncertain if no grounded narrative. Topic proximity is NOT
narrative equivalence. Explain uncertain outcomes, abstain when needed.
6. Confidence numbers are subjective uncertainty signals, NOT calibrated
probabilities. Respond in valid JSON following the supplied schema.'''



def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.home()/'rodnac')
    p.add_argument('--input', type=Path, default=None, help='Curated Parquet or CSV; if omitted, use candidate_parts with explicit --index-fallback')
    p.add_argument('--index-fallback', action='store_true', help='Allow metadata-diversity selection from candidate index (not population-representative)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--n', type=int, default=12000, help='Maximum distinct claim candidates in the frozen selection')
    p.add_argument('--min-selected', type=int, default=12000, help='Abort before inference if fewer unique candidates could be selected')
    p.add_argument('--sample-pool', type=int, default=150000, help='Candidate-index hash pool for stratification; not the full corpus')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-hours', type=float, default=10.9, help='New requests stop after this many hours; independent of SLURM time')
    p.add_argument('--timeout', type=int, default=210)
    p.add_argument('--max-output', type=int, default=1200)
    p.add_argument('--num-ctx', type=int, default=4096)
    p.add_argument('--excerpt-chars', type=int, default=1800)
    p.add_argument('--batch', type=int, default=32, help='Per-model chunk, alternating on same GPU')
    p.add_argument('--checkpoint-minutes', type=int, default=20)
    p.add_argument('--max-consecutive-errors', type=int, default=8)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--think', action='store_true')
    p.add_argument('--model', default='llama3.1:8b', choices=MODELS)
    p.add_argument('--servers', default='http://127.0.0.1:11434,http://127.0.0.1:11435')
    p.add_argument('--exclude-selection', type=Path, required=True, help='Frozen selected_claims.parquet from the first 2-GPU experiment')
    return p.parse_args()

def selected_digest(df):
    h=hashlib.sha256()
    for row in df.itertuples(index=False):
        h.update(str(row.claim_id).encode()); h.update(b'\0')
        h.update(hashlib.sha256(str(row.candidate_claim).encode()).digest())
    return h.hexdigest()

def sample_candidates(a, out):
    import duckdb, pandas as pd
    saved=out/'selected_claims.parquet'
    if saved.is_file():
        print('RESUME: Loading frozen selection:',saved,flush=True)
        df=pd.read_parquet(saved)
        if len(df)!=a.n:
            raise ValueError(f'Frozen selection size {len(df)} differs from --n {a.n}. Use a fresh --output or regenerate selection.')
        return df, 'frozen_previous_selection'
    db=duckdb.connect()
    db.execute("SET memory_limit='4GB'"); db.execute('SET threads=4')
    if a.input:
        path=a.input.expanduser().resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        print('Using curated input:',path,flush=True)
        if path.suffix.lower()=='.csv':
            df=pd.read_csv(path)
        elif path.suffix.lower()=='.parquet':
            df=db.execute('SELECT * FROM read_parquet(?)',[str(path)]).df()
        else: raise ValueError('Input must be CSV or Parquet')
        selection_type='curated_input'
    else:
        if not a.index_fallback:
            raise RuntimeError('Specify --input with a curated claim selection or --index-fallback for a metadata-diversity sample')
        parts=a.root/'results/nara/unified/full_corpus/candidate_parts'
        paths=sorted(parts.glob('part_*.parquet'))
        if not paths:raise FileNotFoundError('No part_*.parquet in '+str(parts))
        print(f'WARNING: Metadata-based selection from {len(paths)} candidate-index parts. Not a probability sample of the full article corpus.',flush=True)
        df=db.execute('SELECT * FROM read_parquet(?) ORDER BY hash(claim_id, ?) LIMIT ?',
                      [[str(p) for p in paths],a.seed,a.sample_pool]).df()
        selection_type='metadata_diversity_index_fallback'
    db.close()
    if not {'claim_id','candidate_claim'}.issubset(df.columns):
        raise ValueError('Input must contain claim_id and candidate_claim')
    for col in ['publication_id','grp','source_domain','year','macro_area_id','macro_top1']:
        if col not in df.columns:df[col]=None
    df=df.dropna(subset=['claim_id','candidate_claim']).copy()
    df['claim_id']=df['claim_id'].astype('string').str.strip()
    df['candidate_claim']=df['candidate_claim'].astype('string').str.strip()
    df=df[df['candidate_claim'].str.len().between(25,4000)].copy()
    df=df.drop_duplicates('claim_id')
    # Explicitly exclude both claim IDs and publication IDs from the first experiment.
    prior_path=a.exclude_selection.expanduser().resolve()
    if not prior_path.is_file():
        raise FileNotFoundError(f'First experiment selection not found: {prior_path}')
    prior=pd.read_parquet(prior_path)
    if 'claim_id' not in prior.columns:
        raise ValueError('Prior selection lacks claim_id')
    prior_claims=set(prior['claim_id'].dropna().astype('string').str.strip())
    prior_pubs=set()
    if 'publication_id' in prior.columns:
        prior_pubs=set(prior['publication_id'].dropna().astype('string').str.strip()) - {'', 'nan'}
    before=len(df)
    df=df[~df['claim_id'].isin(prior_claims)].copy()
    if prior_pubs:
        df=df[~df['publication_id'].astype('string').str.strip().isin(prior_pubs)].copy()
    print(f'EXCLUSION: {before-len(df)} candidate rows removed from current pool; prior claims={len(prior_claims)}, prior publications={len(prior_pubs)}',flush=True)
    a.prior_digest=hashlib.sha256(prior_path.read_bytes()).hexdigest()
    # Important: never assign topics based on manually chosen keywords.
    # Any existing macro_area_id/macro_top1 is retained AS INPUT METADATA only,
    # never used as a sampling stratum or a claimed gold label.
    df['strat_area']=df['macro_area_id'].astype('string').fillna(df['macro_top1'].astype('string')).fillna('unassigned').astype(str)
    df['strat_grp']=df['grp'].astype('string').str.strip().replace('',pd.NA).fillna('unknown').astype(str)
    df['strat_year']=df['year'].astype('string').str.strip().replace('',pd.NA).fillna('unknown').astype(str)
    df['strat_domain']=df['source_domain'].astype('string').str.strip().str.lower().replace('',pd.NA).fillna('unknown').astype(str)
    # Every publication contributes at most one candidate. If publication_id
    # is missing, fall back to claim_id, and report missingness in diagnostics.
    pub=df['publication_id'].astype('string').str.strip()
    has_pub=pub.notna() & pub.str.len().gt(0) & pub.ne('nan')
    df['_pubkey']=pub.where(has_pub, 'claim:'+df['claim_id'])
    # Shuffle deterministically, then keep one candidate per publication.
    df=df.sample(frac=1,random_state=a.seed).drop_duplicates('_pubkey')
    df=df.drop(columns=['_pubkey'])
    # Round-robin by SOURCE GROUP x YEAR x DOMAIN, with a deterministic
    # within-stratum shuffle. This prioritises diversity, NOT population
    # proportionality or representative coverage.
    df['_rank']=df.groupby(['strat_grp','strat_year','strat_domain'],dropna=False).cumcount()
    df=df.sort_values(['_rank','strat_grp','strat_year','strat_domain','claim_id'])
    selected=df.head(a.n).drop(columns=['_rank']).copy()
    if len(selected)<a.n:
        print(f'WARNING: available {len(selected)} distinct publications, requested {a.n}',flush=True)
    print('Source groups:',selected['strat_grp'].value_counts().head(20).to_dict(),flush=True)
    print('Years:',selected['strat_year'].value_counts().head(20).to_dict(),flush=True)
    print('Distinct domains:',selected['strat_domain'].nunique(),flush=True)
    print('Pre-existing macro-area metadata (NOT used for selection):',selected['strat_area'].value_counts().head(20).to_dict(),flush=True)
    print('Distinct publications:',selected['publication_id'].nunique(dropna=True),'claims:',len(selected),flush=True)
    diagnostics={
        'source_groups':selected['strat_grp'].value_counts(dropna=False),
        'years':selected['strat_year'].value_counts(dropna=False),
        'domains':selected['strat_domain'].value_counts(dropna=False),
        'preexisting_macro_area_metadata':selected['strat_area'].value_counts(dropna=False),
    }
    for name,counts in diagnostics.items():
        counts.rename_axis('value').reset_index(name='n').to_csv(out/f'selection_{name}.csv',index=False)
    (out/'selection_notes.txt').write_text(
        'Candidate-claim-level, metadata-diversity working sample; NOT a random probability sample of 4.7M articles.\n'
        'No keyword-defined topical inclusion criterion. One candidate per publication_id when available.\n'
        'Strata: grp x year x source_domain, deterministic shuffling, one-per-stratum round-robin.\n'
        'If metadata is missing, unknown is used. Pre-existing macro-area is retained but NOT used for sampling.\n'
        'Never infer corpus-level prevalence from this sample without design weights.\n',encoding='utf-8')
    selected.to_parquet(saved,index=False)
    return selected,selection_type

def call_model(server,model,excerpt,a):
 prompt=('One example: "Toți hoții au prăduit țara" may be loaded rhetoric, '
         'but is not proved false. A political attribution is not endorsement. '
         'Return one atomic claim with exact evidence.\n\n'
         'EXACT ROMANIAN EXCERPT:\n'+excerpt)
 payload={'model':model,'messages':[{'role':'system','content':SYSTEM},
                                    {'role':'user','content':prompt}],
          'format':SCHEMA,'stream':False,'think':a.think,
          'options':{'temperature':0,'num_ctx':a.num_ctx,'num_predict':a.max_output},'keep_alive':'10m'}
 r=requests.post(server.rstrip('/')+'/api/chat',json=payload,timeout=(15,a.timeout))
 if r.status_code!=200: raise RuntimeError(f'HTTP {r.status_code}: {r.text[:300]}')
 body=r.json()
 if not body.get('done') or body.get('done_reason')=='length': raise ValueError('Incomplete / length-truncated response')
 ans=json.loads(body.get('message',{}).get('content',''))
 if not isinstance(ans,dict):raise ValueError('Annotation is not a JSON object')
 missing=[k for k in SCHEMA['required'] if k not in ans]
 if missing:raise ValueError(f'Missing fields: {missing}')
 if set(ans.get('label_hypotheses',{})) != set(LABELS):raise ValueError('Taxonomy labels incomplete')
 if set(ans.get('label_rationales',{})) != set(LABELS):raise ValueError('Rationales incomplete')
 if ans['verification_status'] in ('supported','refuted','mixed'):
  raise ValueError('Unsupported factual verification status: no external evidence supplied')
 if any(ans['label_hypotheses'].get(k) is True for k in ('reliable','false_claim','misleading','synthetic_ai_misinformation')):
  raise ValueError('Unsupported factual/provenance label without independent evidence')
 spans=ans.get('rhetorical_evidence_spans',[])
 if not isinstance(spans,list):raise ValueError('Invalid evidence spans')
 exact=bool(ans.get('evidence_quote') and ans['evidence_quote'] in excerpt)
 span_exact=all(isinstance(s,str) and s and s in excerpt for s in spans)
 if not exact and not ans.get('abstain'):raise ValueError('Non-exact evidence_quote without abstention')
 if not span_exact:raise ValueError('Rhetorical evidence not exact')
 if (ans['label_hypotheses'].get('propaganda') is True or
     ans['label_hypotheses'].get('conspiracy') is True) and not spans:
  raise ValueError('Positive rhetoric label without grounded span')
 return ans,{'evidence_exact':exact,'rhetorical_spans_exact':span_exact,
             'eval_count':body.get('eval_count'),
             'eval_duration_s':round((body.get('eval_duration') or 0)/1e9,2),
             'load_duration_s':round((body.get('load_duration') or 0)/1e9,2)}



def read_success(path):
    done=set()
    if not path.exists():return done
    with path.open(encoding='utf-8',errors='replace') as f:
        for line in f:
            try:
                r=json.loads(line)
                if r.get('protocol')==PROTO and r.get('status')=='ok':done.add(str(r['claim_id']))
            except (ValueError,KeyError):pass
    return done

def atomic_json(path,payload):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    os.replace(tmp,path)

def run_lane(models,server,selected,a,out,deadline,lane_id):
    # Alternating model blocks avoids the old problem where a slow first model
    # consumes the whole wall-time budget before the second model gets any claims.
    status={m:{'ok':0,'errors':0,'streak':0,'disabled':False} for m in models}
    completed={m:read_success(out/'logs'/(m.replace(':','_')+'.jsonl')) for m in models}
    for m in models:
        print(f'RESUME gpu{lane_id} {m}: {len(completed[m])} already successful',flush=True)
    rows=list(selected.itertuples(index=False))
    for start in range(0,len(rows),a.batch):
        if time.monotonic()>=deadline:break
        batch=rows[start:start+a.batch]
        for model in models:
            if time.monotonic()>=deadline:break
            if status[model]['disabled']:continue
            log=out/'logs'/(model.replace(':','_')+f'_gpu{lane_id}.jsonl')
            with log.open('a',encoding='utf-8') as f:
                for row in batch:
                    if time.monotonic()>=deadline:break
                    if str(row.claim_id) in completed[model]:continue
                    excerpt=str(row.candidate_claim)[:a.excerpt_chars]
                    rec={'protocol':PROTO,'model':model,'gpu_lane':lane_id,'variant':'one_shot',
                         'claim_id':str(row.claim_id),'publication_id':str(row.publication_id),
                         'macro_area_id':str(row.strat_area),'grp':str(row.strat_grp),
                         'source_domain':str(row.source_domain),'year':str(row.year),
                         'excerpt_sha256':hashlib.sha256(excerpt.encode()).hexdigest()}
                    start_call=time.monotonic()
                    try:
                        ann,metrics=call_model(server,model,excerpt,a)
                        rec.update(status='ok',annotation=ann,**metrics)
                        completed[model].add(str(row.claim_id))
                        status[model]['ok']+=1;status[model]['streak']=0
                    except Exception as exc:
                        rec.update(status='error',error=repr(exc)[:900])
                        status[model]['errors']+=1;status[model]['streak']+=1
                    rec['elapsed_s']=round(time.monotonic()-start_call,2)
                    f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush()
                    if status[model]['ok']+status[model]['errors']<=5 or (status[model]['ok']+status[model]['errors'])%25==0:
                        print(f'{model}: +{status[model]["ok"]} ok / +{status[model]["errors"]} errors | last={rec["elapsed_s"]}s',flush=True)
                    if status[model]['streak']>=a.max_consecutive_errors:
                        print(f'ERROR CIRCUIT BREAKER: {model} after {status[model]["streak"]} consecutive errors; review logs',flush=True)
                        status[model]['disabled']=True
                        break
    return status

def export_snapshot(out,selected,models):
    import pandas as pd
    entries=[]; attempts=[]
    for model in models:
        paths=sorted((out/'logs').glob(model.replace(':','_')+'_gpu*.jsonl'))
        for path in paths:
            if not path.exists():continue
            for line in path.read_text(encoding='utf-8',errors='replace').splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('protocol')!=PROTO:continue
                attempts.append({k:r.get(k) for k in ['claim_id','model','gpu_lane','status','elapsed_s','error','eval_count','eval_duration_s']})
                if r.get('status')!='ok':continue
                ann=r.get('annotation') or {}
                item={k:r.get(k) for k in ['claim_id','publication_id','model','gpu_lane','variant','macro_area_id','grp','source_domain','year','evidence_exact','rhetorical_spans_exact','elapsed_s','eval_count','eval_duration_s']}
                for k in ['normalised_claim','evidence_quote','claim_attribution','actors','alleged_mechanism','interpretative_frame','consequence','stance','claim_checkability','verification_status','narrative_summary','narrative_area','abstain','uncertainty_reason','confidence_in_extraction','confidence_in_label_hypotheses']:
                    item[k]=ann.get(k)
                item.update({k:(ann.get('label_hypotheses') or {}).get(k) for k in LABELS})
                for k in ['label_rationales','rhetorical_techniques','rhetorical_evidence_spans']:
                    item[k+'_json']=json.dumps(ann.get(k),ensure_ascii=False)
                entries.append(item)
    ann=pd.DataFrame(entries)
    if not ann.empty:
        ann=ann.drop_duplicates(['claim_id','model','variant'],keep='last')
        # Atomic replacement so copied output is not half-written.
        temp=out/'annotations_model_level_unverified.parquet.tmp'
        ann.to_parquet(temp,index=False);os.replace(temp,out/'annotations_model_level_unverified.parquet')
        temp=out/'annotations_model_level_unverified.csv.tmp'
        ann.to_csv(temp,index=False,encoding='utf-8-sig');os.replace(temp,out/'annotations_model_level_unverified.csv')
    if attempts:
        df=pd.DataFrame(attempts)
        temp=out/'attempts_diagnostics.csv.tmp'
        df.to_csv(temp,index=False);os.replace(temp,out/'attempts_diagnostics.csv')
    cov=[]
    for m in models:
        got=int((ann.model==m).sum()) if not ann.empty else 0
        cov.append({'model':m,'expected':len(selected),'completed_ok':got,'completion_rate':round(got/len(selected),5) if len(selected) else 0})
    pd.DataFrame(cov).to_csv(out/'coverage.csv',index=False)
    print('CHECKPOINT:',len(ann),'successful annotations for',','.join(models),flush=True)
    return cov


def main():
    a=parse_args()
    a.root=a.root.expanduser().resolve()
    a.output=a.output.expanduser().resolve()
    a.exclude_selection=a.exclude_selection.expanduser().resolve()
    if not a.exclude_selection.is_file():
        raise FileNotFoundError(f'First job selection missing: {a.exclude_selection}')
    if not (1 <= a.n <= 200000): raise ValueError('--n outside 1..200000')
    if not (1 <= a.min_selected <= a.n): raise ValueError('--min-selected outside 1..n')
    if not (1 <= a.batch <= 512): raise ValueError('--batch outside 1..512')
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'logs').mkdir(exist_ok=True)
    import pandas as pd
    prior=pd.read_parquet(a.exclude_selection)
    if 'claim_id' not in prior.columns:raise ValueError('Prior selected_claims.parquet lacks claim_id')
    prior_claims=set(prior['claim_id'].dropna().astype('string').str.strip())
    prior_pub=set(prior['publication_id'].dropna().astype('string').str.strip())-{'','nan'} if 'publication_id' in prior.columns else set()
    prior_digest=hashlib.sha256(a.exclude_selection.read_bytes()).hexdigest()
    selected,source_kind=sample_candidates(a,a.output)
    # Validate disjointness even on resume from a frozen second selection.
    overlap_claim=set(selected['claim_id'].astype('string').str.strip()) & prior_claims
    overlap_pub=set(selected['publication_id'].dropna().astype('string').str.strip()) & prior_pub if 'publication_id' in selected.columns else set()
    if overlap_claim or overlap_pub:
        raise RuntimeError(f'Selections overlap: {len(overlap_claim)} claims / {len(overlap_pub)} publications. No inference started.')
    if len(selected)<a.min_selected:
        raise RuntimeError(f'Only {len(selected)} eligible candidate claims after excluding first job; need {a.min_selected}. Increase --sample-pool.')
    sha=selected_digest(selected)
    models=[a.model]
    manifest_path=a.output/'run_manifest.json'
    manifest={'protocol':PROTO,'models':models,'model_digests':{},'selection_kind':source_kind,
              'selection_sha256':sha,'selection_size':len(selected),'gpu_lanes':2,'input':str(a.input) if a.input else None,
              'excluded_selection_path':str(a.exclude_selection),'excluded_selection_file_sha256':prior_digest,
              'requested_n':a.n,'min_selected':a.min_selected,'seed':a.seed,'batch':a.batch,'sample_pool':a.sample_pool,
              'max_hours':a.max_hours,'timeout':a.timeout,'max_output':a.max_output,
              'num_ctx':a.num_ctx,'think':a.think,'excerpt_chars':a.excerpt_chars,
              'system_prompt_sha256':hashlib.sha256(SYSTEM.encode()).hexdigest(),
              'schema_sha256':hashlib.sha256(json.dumps(SCHEMA,sort_keys=True).encode()).hexdigest(),
              'annotation_is_unverified':True}
    comparable=['models','selection_sha256','selection_size','gpu_lanes','seed','batch','timeout','max_output',
                'num_ctx','think','excerpt_chars','system_prompt_sha256','schema_sha256','excluded_selection_file_sha256']
    if manifest_path.exists():
        existing=json.loads(manifest_path.read_text(encoding='utf-8'))
        differences=[k for k in comparable if existing.get(k)!=manifest.get(k)]
        if differences:raise RuntimeError('Unsafe resume: settings differ: '+str(differences))
    print('Selection:',len(selected),'source:',source_kind,'digest:',sha[:16],flush=True)
    print('Previous selection EXCLUDED:',len(prior_claims),'claim IDs; shared publications:',len(overlap_pub),flush=True)
    if a.dry_run:
        print('DRY RUN complete (no Ollama needed, no requests).',flush=True)
        return
    endpoints=[x.strip().rstrip('/') for x in a.servers.split(',') if x.strip()]
    if len(endpoints)!=2 or len(set(endpoints))!=2:
        raise ValueError('Provide exactly two distinct Ollama endpoints')
    digests=[]
    for endpoint in endpoints:
        rsp=requests.get(endpoint+'/api/tags',timeout=20)
        rsp.raise_for_status()
        tags={m['name']:m.get('digest') for m in rsp.json()['models']}
        if a.model not in tags:
            raise RuntimeError(f'Model {a.model} missing on {endpoint}')
        digests.append(tags[a.model])
    if digests[0]!=digests[1]:
        raise RuntimeError('Different model digests on the two Ollama servers')
    manifest['model_digests']={a.model:digests[0]}
    if manifest_path.exists():
        prev=json.loads(manifest_path.read_text(encoding='utf-8'))
        if prev.get('model_digests') and prev['model_digests']!=manifest['model_digests']:
            raise RuntimeError('Unsafe resume: model digest changed')
    else:
        atomic_json(manifest_path,manifest)
    partitions=[selected.iloc[::2].copy(),selected.iloc[1::2].copy()]
    for lane,part in enumerate(partitions):
        print(f'GPU lane {lane}: {len(part)} DISTINCT claims on {endpoints[lane]}',flush=True)
    deadline=time.monotonic()+a.max_hours*3600
    print(f'ANNOTATION START | model={a.model} | time budget h={a.max_hours} | maximum claims={len(selected)}',flush=True)
    futures=[]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for lane in (0,1):
                futures.append(pool.submit(run_lane,[a.model],endpoints[lane],partitions[lane],a,a.output,deadline,lane))
            active=set(futures)
            while active:
                done,active=concurrent.futures.wait(active,timeout=a.checkpoint_minutes*60,
                                                     return_when=concurrent.futures.FIRST_COMPLETED)
                coverage=export_snapshot(a.output,selected,models)
                if time.monotonic() >= deadline and active:
                    print('Deadline reached; workers will stop starting new requests.',flush=True)
            statuses=[f.result() for f in futures]
    finally:
        coverage=export_snapshot(a.output,selected,models)
    print('FINAL STATUS:',statuses,flush=True)
    print('FINAL COVERAGE:',coverage,flush=True)
    print('Results folder:',a.output,flush=True)

if __name__=='__main__': main()
