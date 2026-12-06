#!/usr/bin/env python3
"""RoDNaC v4 independent GPU annotation; does NOT fact-check without external evidence.

Requirements: pip install duckdb pandas pyarrow requests
Run --help for CLI. Input preferred: atlas_8areas/parquet/llm_review_sample_v2_pilot.parquet,
or --input /path/to/selection.parquet. If no explicit selection exists, a bounded
pilot is sampled from the existing part_*.parquet candidate index.
"""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, json, os, random, sys, time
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

def args_parser():
 p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
 p.add_argument('--root',type=Path,default=Path.home()/'rodnac')
 p.add_argument('--input',type=Path,help='Parquet/CSV selected claim candidates (preferred)')
 p.add_argument('--output',type=Path,help='Separate versioned output directory')
 p.add_argument('--profile',choices=['pilot','extended'],default='pilot')
 p.add_argument('--n',type=int,help='Primary-model claims: default 12 pilot / 200 extended')
 p.add_argument('--validation-n',type=int,help='All four models on common subset: default 12 / 40')
 p.add_argument('--sample-pool',type=int,default=6000,help='Bounded index candidates if no selected input')
 p.add_argument('--seed',type=int,default=42)
 p.add_argument('--servers',default='http://127.0.0.1:11434,http://127.0.0.1:11435')
 p.add_argument('--models',default=','.join(MODELS),help='Four comma-separated Ollama tags')
 p.add_argument('--timeout',type=int,default=180)
 p.add_argument('--max-output',type=int,default=1100)
 p.add_argument('--num-ctx',type=int,default=4096)
 p.add_argument('--excerpt-chars',type=int,default=1800)
 p.add_argument('--max-consecutive-errors',type=int,default=3)
 p.add_argument('--max-hours',type=float,default=2.0,help='Wall-clock stop for new requests, not a hard runtime guarantee')
 p.add_argument('--allow-index-fallback',action='store_true',help='Allow weaker direct sampling from candidate index, if no curated sample exists')
 p.add_argument('--think',action='store_true',help='Enable model thinking where supported; benchmark separately (can increase latency)')
 p.add_argument('--dry-run',action='store_true')
 return p.parse_args()

def read_candidates(a):
 import duckdb, pandas as pd
 root=a.root.expanduser().resolve()
 preferred=root/'results/nara/atlas_8areas/parquet/llm_review_sample_v2_pilot.parquet'
 path=a.input or (preferred if preferred.is_file() else None)
 db=duckdb.connect()
 db.execute("SET memory_limit='3GB'")
 db.execute('SET threads=2')
 if path:
  path=Path(path).expanduser().resolve()
  if not path.exists(): raise FileNotFoundError(path)
  print('Selected input:',path,flush=True)
  if path.suffix=='.csv': df=pd.read_csv(path)
  else: df=db.execute('SELECT * FROM read_parquet(?)',[str(path)]).df()
 else:
  if not a.allow_index_fallback:
   raise RuntimeError('No curated selection found. Run earlier notebook to export llm_review_sample_v2_pilot.parquet, '
                      'provide --input, or explicitly use --allow-index-fallback (weaker selection).')
  parts=root/'results/nara/unified/full_corpus/candidate_parts'
  paths=sorted(parts.glob('part_*.parquet'))
  if not paths: raise FileNotFoundError(f'No index parts in {parts}')
  # Bounded deterministic hash sample without materialising the index in RAM.
  print('FALLBACK: deterministic hash sample from raw candidate index; weak lexical area stratification.',flush=True)
  df=db.execute('SELECT * FROM read_parquet(?) ORDER BY hash(claim_id, ?) LIMIT ?',
                [[str(p) for p in paths],a.seed,a.sample_pool]).df()
  stems={
   'eu_foreign_policy':['uniunea european','bruxell','nato','sancțiun','politic extern'],
   'global_conflicts':['ucrain','războ','razbo','gaza','palestin','israel','sudan','genocid'],
   'elections_democracy':['aleger','electoral','prezidențial','vot','candidat'],
   'economy_inflation':['inflaț','inflati','preț','pretur','salari','deficit'],
   'trust_institutions':['justiț','guvern','parlament','corupț','instituți'],
   'conspiracy_elites':['conspiraț','ocult','statul paralel','elita global'],
   'national_identity':['identitat','patriot','suveran','tradiți','național'],
   'migration':['migra','imigra','refugiat','diaspor','azil']}
  def weak_area(txt):
   text=str(txt).lower()
   scores={k:sum(term in text for term in ts) for k,ts in stems.items()}
   return max(scores,key=scores.get) if max(scores.values())>0 else 'unknown'
  df['macro_area_id']=df['candidate_claim'].map(weak_area)
  print('Weak screening areas:',df.macro_area_id.value_counts().to_dict(),flush=True)
 if 'candidate_claim' not in df.columns or 'claim_id' not in df.columns:
  raise ValueError('Input needs candidate_claim and claim_id columns; found '+repr(df.columns.tolist()))
 for col in ['publication_id','grp','source_domain','year','macro_area_id','macro_top1']:
  if col not in df.columns: df[col]=None
 df=df.dropna(subset=['claim_id','candidate_claim']).copy()
 df['claim_id']=df.claim_id.astype(str)
 df['candidate_claim']=df.candidate_claim.astype(str)
 df=df[df.candidate_claim.str.strip().str.len().between(25,4000)]
 df=df.drop_duplicates('claim_id')
 a.n = a.n if a.n is not None else (12 if a.profile=='pilot' else 200)
 a.validation_n = a.validation_n if a.validation_n is not None else (12 if a.profile=='pilot' else 40)
 if a.n<=0 or a.validation_n<=0: raise ValueError('n and validation-n must be positive')
 # Normalize nullable numeric/string strata BEFORE filling missing text values.
 # Pandas nullable Int64 cannot accept the string 'unknown' directly.
 df['strat_area']=(df['macro_area_id'].astype('string')
                    .fillna(df['macro_top1'].astype('string'))
                    .fillna('unknown').astype(str))
 df['strat_grp']=df['grp'].astype('string').fillna('unknown').astype(str)
 df['strat_year']=df['year'].astype('string').fillna('unknown').astype(str)
 # Round-robin across available topic/group/year strata (deterministic).
 df=df.sample(frac=1,random_state=a.seed)
 df['_rank']=df.groupby(['strat_area','strat_grp','strat_year'],dropna=False).cumcount()
 df=df.sort_values(['_rank','strat_area','strat_grp','strat_year','claim_id'])
 primary=df.head(a.n).drop(columns=['_rank'])
 validation=primary.sample(n=min(len(primary),a.validation_n),random_state=a.seed)
 return primary,validation,path

def load_ok(path,protocol):
 done=set()
 if not path.exists(): return done
 with path.open(encoding='utf-8') as h:
  for ln in h:
   try:
    v=json.loads(ln)
    if v.get('status')=='ok' and v.get('protocol')==protocol: done.add(str(v['claim_id']))
   except (ValueError,KeyError): pass
 return done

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

def worker(model,server,subset,a,out,deadline):
 log=out/'logs'/f'{model.replace(":","_")}.jsonl'
 done=load_ok(log,PROTO)
 pending=subset[~subset.claim_id.isin(done)]
 ok=errors=0;failure_streak=0
 with log.open('a',encoding='utf-8') as h:
  for row in pending.itertuples(index=False):
   if time.monotonic()>=deadline:
    print(f'{model} wall-clock stop, remaining records stay pending',flush=True);break
   excerpt=str(row.candidate_claim)[:a.excerpt_chars]
   rec={'protocol':PROTO,'model':model,'variant':'one_shot',
        'claim_id':str(row.claim_id),'publication_id':str(row.publication_id),
        'macro_area_id':str(row.strat_area),'grp':str(row.strat_grp),
        'source_domain':str(row.source_domain),'year':str(row.year),
        'excerpt_sha256':hashlib.sha256(excerpt.encode()).hexdigest()}
   t=time.monotonic()
   try:
    annotation,met=call_model(server,model,excerpt,a)
    rec.update(status='ok',annotation=annotation,**met)
    ok+=1;failure_streak=0
   except Exception as ex:
    rec.update(status='error',error=repr(ex)[:700]);errors+=1;failure_streak+=1
   rec['elapsed_s']=round(time.monotonic()-t,2)
   h.write(json.dumps(rec,ensure_ascii=False)+'\n');h.flush()
   print(f'{model}: {ok} ok / {errors} errors | last={rec["elapsed_s"]}s | {rec["claim_id"]}',flush=True)
   if failure_streak>=a.max_consecutive_errors:
    print(f'{model}: CIRCUIT BREAKER after {failure_streak} failures; inspect server logs',flush=True)
    break
 return {'model':model,'success_new':ok,'errors_new':errors,'remaining_before_run':len(pending),'log':str(log)}

def export_outputs(out,primary,validation,models):
 import pandas as pd
 rows=[]; attempts=[]
 for model in models:
  path=out/'logs'/f'{model.replace(":","_")}.jsonl'
  if not path.exists():continue
  with path.open(encoding='utf-8') as f:
   for line in f:
    try:r=json.loads(line)
    except ValueError:continue
    if r.get('protocol')!=PROTO:continue
    attempts.append({k:r.get(k) for k in ['claim_id','model','status','elapsed_s','error','eval_count','eval_duration_s']})
    if r.get('status')!='ok':continue
    a=r.get('annotation') or {}
    item={k:r.get(k) for k in ['claim_id','publication_id','model','variant','macro_area_id','grp','source_domain','year','evidence_exact','rhetorical_spans_exact','elapsed_s','eval_count','eval_duration_s']}
    for k in ['normalised_claim','evidence_quote','claim_attribution','actors','alleged_mechanism','interpretative_frame','consequence','stance','claim_checkability','verification_status','narrative_summary','narrative_area','abstain','uncertainty_reason','confidence_in_extraction','confidence_in_label_hypotheses']:
     item[k]=a.get(k)
    item.update({k:(a.get('label_hypotheses') or {}).get(k) for k in LABELS})
    for k in ['label_rationales','rhetorical_techniques','rhetorical_evidence_spans']:
     item[k+'_json']=json.dumps(a.get(k),ensure_ascii=False)
    rows.append(item)
 ann=pd.DataFrame(rows)
 if len(ann):
  ann=ann.drop_duplicates(['claim_id','model','variant'],keep='last')
  ann.to_parquet(out/'annotations_model_level_unverified.parquet',index=False)
  ann.to_csv(out/'annotations_model_level_unverified.csv',index=False,encoding='utf-8-sig')
 attempts=pd.DataFrame(attempts)
 if len(attempts):attempts.to_csv(out/'attempts_diagnostics.csv',index=False)
 coverage=[]
 for m in models:
  expected= len(primary) if m==models[0] else len(validation)
  got=int(((ann.model==m).sum())) if len(ann) else 0
  coverage.append({'model':m,'expected':expected,'completed_ok':got,'completion_rate':got/expected if expected else None})
 pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
 print('Exported validated JSON outputs:',len(ann),'coverage:',coverage,flush=True)
 return coverage

def main():
 a=args_parser();a.root=a.root.expanduser().resolve()
 models=[m.strip() for m in a.models.split(',') if m.strip()]
 if len(models)!=4 or len(set(models))!=4:raise ValueError('Provide exactly four distinct model tags')
 servers=[s.strip() for s in a.servers.split(',') if s.strip()]
 if len(servers)!=2:raise ValueError('Provide exactly two Ollama server endpoints')
 primary,validation,source=read_candidates(a)
 out=(a.output or (a.root/'results/nara/grid_annotation_v4_four_models')).expanduser().resolve()
 out.mkdir(parents=True,exist_ok=True);(out/'logs').mkdir(exist_ok=True)
 primary.to_parquet(out/'selected_primary_claims.parquet',index=False)
 validation.to_parquet(out/'selected_four_model_validation_claims.parquet',index=False)
 manifest={'protocol':PROTO,'models':models,'input':str(source) if source else 'explicit_candidate_index_fallback',
           'n_primary':len(primary),'n_four_model_validation':len(validation),'seed':a.seed,
           'narrative_labels_are_unverified':True,'max_hours':a.max_hours,
           'think':a.think,'timeout_s':a.timeout,'max_output_tokens':a.max_output,
           'system_prompt_sha256':hashlib.sha256(SYSTEM.encode()).hexdigest(),
           'schema_sha256':hashlib.sha256(json.dumps(SCHEMA,sort_keys=True).encode()).hexdigest(),
           'model_versions':'See ollama list /api/show; capture via server metadata separately'}
 (out/'run_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 print('Output:',out,'primary claims:',len(primary),'shared comparison claims:',len(validation),flush=True)
 if a.dry_run:
  print('DRY RUN: no LLM requests made.');return
 for endpoint in servers:
  rr=requests.get(endpoint.rstrip('/')+'/api/tags',timeout=15);rr.raise_for_status()
  available={m.get('name') for m in rr.json().get('models',[])}
  missing=[m for m in models if m not in available]
  if missing:raise RuntimeError(f'Models missing from {endpoint}: {missing}. Pull on this server first.')
 # Assign entire models, not simultaneous models on the same GPU, avoiding VRAM contention.
 # Worker 0: primary Qwen then Gemma; worker 1: Ministral then Llama.
 deadline=time.monotonic()+a.max_hours*3600
 def lane(assignments,server):
  output=[]
  for ix in assignments:
   subset=primary if ix==0 else validation
   output.append(worker(models[ix],server,subset,a,out,deadline))
  return output
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
  jobs=[executor.submit(lane,[0,1],servers[0]),executor.submit(lane,[2,3],servers[1])]
  for job in concurrent.futures.as_completed(jobs):
   print('Lane completed:',job.result(),flush=True)
 coverage=export_outputs(out,primary,validation,models)
 if not all(c['completed_ok']==c['expected'] for c in coverage):
  print('WARNING: incomplete output; DO NOT interpret missing as negative. Re-run to resume.',flush=True)
  raise SystemExit(5)
 else:print('All scheduled annotation combinations completed; still NOT human or fact-check validated.',flush=True)

if __name__=='__main__':main()
