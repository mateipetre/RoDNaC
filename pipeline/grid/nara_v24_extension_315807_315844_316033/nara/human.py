"""Score adjudicated human references and independent blind ratings. Never infer gold via a model."""
import argparse, csv, itertools, math
from collections import defaultdict, Counter
from pathlib import Path
from .core import *
from .report import csvout

def f1(tp,fp,fn): return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--gold',required=True,help='adjudicated reference JSONL'); p.add_argument('--matches',required=True,help='adjudicated output alignments JSONL'); p.add_argument('--r1',required=True); p.add_argument('--r2',required=True); p.add_argument('--r3',required=True); args=p.parse_args(); root=Path(args.run); h=root/'human'; out=root/'tables';
    import numpy as np
    from sklearn.metrics import f1_score,cohen_kappa_score,accuracy_score
    import krippendorff
    key={x['blind_id']:x for x in readjl(h/'private_key.jsonl')}; tasks={x['blind_id']:x for x in readjl(h/'blind_tasks.jsonl')}; gold={(x['stage'],x['item']):x for x in readjl(args.gold)}; match={x['blind_id']:x for x in readjl(args.matches)}
    def ratings(path):
        with open(path,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f));
        d={x['blind_id']:x for x in rows}
        if len(d)!=len(rows) or set(d)!=set(key): raise ValueError('Ratings must contain exactly all blind IDs once')
        return d
    raters=[ratings(args.r1),ratings(args.r2),ratings(args.r3)]
    if set(match)!=set(key): raise ValueError('Adjudicated matches must cover all blind tasks')
    if any((x['stage'],x['item']) not in gold or not gold[(x['stage'],x['item'])]['reviewed'] for x in key.values()): raise ValueError('Missing adjudicated reference')
    fields={'claim':['claim_correctness','normalisation','evidence_grounding','stance_correctness','checkworthiness_correctness','entity_framing_correctness'],'verify':['veracity_correctness','factual_grounding'],'narrative':['narrative_coherence','membership','faithfulness','recurrence','specificity','factual_grounding','taxonomy_correctness']}
    def val(r,k):
        s=r[k].strip().lower()
        if s in ('na','n/a','not_applicable'): return float('nan')
        if s not in ('0','1','2'): raise ValueError(f'Incomplete/invalid rating {r["blind_id"]} {k}')
        return float(s)
    agreement=[]; by=defaultdict(list); metrics=[]; pair_rows=[]
    for stage,fs in fields.items():
        ids=[i for i,x in key.items() if x['stage']==stage]
        for k in fs:
            matrix=np.array([[val(r[i],k) for i in ids] for r in raters]); alpha=float('nan')
            if len(ids)>1:
                try: alpha=krippendorff.alpha(reliability_data=matrix,level_of_measurement='ordinal',value_domain=[0.,1.,2.])
                except ValueError: pass
            for u,v in itertools.combinations(range(len(raters)),2):
                a,b=matrix[u],matrix[v]; mask=~np.isnan(a)&~np.isnan(b)
                if mask.sum()>1:
                    agreement.append({'stage':stage,'dimension':k,'rater_pair':f'R{u+1}-R{v+1}','paired':int(mask.sum()),'ordinal_alpha_all_three':alpha,'weighted_kappa':cohen_kappa_score(a[mask],b[mask],weights='quadratic',labels=[0,1,2]),'exact_agreement':float((a[mask]==b[mask]).mean())})
    for i,k in key.items(): by[(k['stage'],k['model'],k['variant'])].append(i)
    for (stage,model,variant),ids in sorted(by.items()):
        tp=fp=fn=0; gold_y=[]; pred_y=[]; cw_y=[]; cw_p=[]; st_y=[]; st_p=[]; role_true=set();role_pred=set();tax_true=set();tax_pred=set(); memberships=[]; accepts=[]; acceptance_gold=[]; acceptance_pred=[]; gold_members=[]; grounding=[]; q=[]
        for i in ids:
            t=tasks[i]; p=t['prediction']; g=gold[(stage,t['item'])]; a=match[i]
            if stage=='claim':
                # Explicit human semantic alignment, one-to-one; unmatched outputs are FP, unmatched references FN.
                gc=g['gold_claims']; pc=p['claims']; pairs=a['claim_pairs']; gi=[x['gold_index'] for x in pairs]; pi=[x['pred_index'] for x in pairs]
                if len(set(gi))!=len(gi) or len(set(pi))!=len(pi) or any(j<0 or j>=len(gc) for j in gi) or any(j<0 or j>=len(pc) for j in pi): raise ValueError('Invalid one-to-one claim alignment')
                tp+=len(pairs);fp+=len(pc)-len(pairs);fn+=len(gc)-len(pairs)
                for x in pairs:
                    j,l=x['gold_index'],x['pred_index']; gg=gc[j]; pp=pc[l]; cw_y.append(gg['check_worthy']);cw_p.append(pp['check_worthy']);st_y.append(gg['publisher_stance']);st_p.append(pp['publisher_stance']);
                    for e in gg.get('entity_framing',[]):
                        for role in e['fine_grained_roles']: role_true.add((i,j,norm(e['entity_mention']).casefold(),role))
                    for e in pp.get('entity_framing',[]):
                        for role in e['fine_grained_roles']: role_pred.add((i,j,norm(e['entity_mention']).casefold(),role))
                pair_rows.append({'stage':stage,'item':t['item'],'model':model,'variant':variant,'tp':len(pairs),'fp':len(pc)-len(pairs),'fn':len(gc)-len(pairs)})
            elif stage=='verify': gold_y.append(g['gold_veracity']);pred_y.append(p['veracity_label']);pair_rows.append({'stage':stage,'item':t['item'],'model':model,'variant':variant,'correct':int(g['gold_veracity']==p['veracity_label'])})
            else:
                acceptance_gold.append(bool(g['gold_narratives']));acceptance_pred.append(p['narrative_found']);
                for j,nn in enumerate(g['gold_narratives']):
                    for label in nn['taxonomy_mapping']: tax_true.add((i,label))
                for nn in p['narratives']:
                    for label in nn['taxonomy_mapping']: tax_pred.add((i,label))
                # An adjudicator records exactly which predicted member IDs are valid and textually grounded per output narrative.
                ns=a['narratives'];
                if len(ns)!=len(p['narratives']): raise ValueError('Missing narrative-level adjudication')
                for j,nn in enumerate(p['narratives']):
                    support={x['claim_id'] for x in nn['supporting_claims']}; valid=set(ns[j]['valid_member_ids']); grounded=set(ns[j]['grounded_member_ids'])
                    if not grounded<=valid<=support: raise ValueError('Invalid adjudication member IDs')
                    memberships.append(len(valid)/len(support));grounding.append(len(grounded)/len(support));accepts.append(bool(ns[j]['accepted']))
                pair_rows.append({'stage':stage,'item':t['item'],'model':model,'variant':variant,'correct':int(acceptance_gold[-1]==acceptance_pred[-1])})
            scores=[val(r,k) for k in fields[stage] for r in (rr[i] for rr in raters)]; finite=[s for s in scores if not np.isnan(s)];
            if finite:q.append(sum(finite)/(2*len(finite)))
        m={'stage':stage,'model':model,'variant':variant,'n':len(ids),'mean_human_quality':float(np.mean(q)) if q else None}
        for k in fields[stage]:
            vals=[val(r[i],k) for i in ids for r in raters]; vals=[v for v in vals if not np.isnan(v)]; m[k+'_mean']=float(np.mean(vals)) if vals else None
        if stage=='claim': m.update(tp=tp,fp=fp,fn=fn,claim_precision=tp/(tp+fp) if tp+fp else None,claim_recall=tp/(tp+fn) if tp+fn else None,claim_f1=f1(tp,fp,fn),checkworthy_f1=f1_score(cw_y,cw_p,zero_division=0) if cw_y else None,stance_macro_f1=f1_score(st_y,st_p,average='macro',zero_division=0) if st_y else None,entity_role_micro_f1=f1(len(role_true&role_pred),len(role_pred-role_true),len(role_true-role_pred)))
        if stage=='verify':m.update(veracity_macro_f1=f1_score(gold_y,pred_y,average='macro',zero_division=0),accuracy=accuracy_score(gold_y,pred_y))
        if stage=='narrative':m.update(narrative_presence_f1=f1_score(acceptance_gold,acceptance_pred,zero_division=0),membership_precision=float(np.mean(memberships)) if memberships else None,grounding_rate=float(np.mean(grounding)) if grounding else None,acceptance_rate=float(np.mean(accepts)) if accepts else None,taxonomy_micro_f1=f1(len(tax_true&tax_pred),len(tax_pred-tax_true),len(tax_true-tax_pred)))
        metrics.append(m)
    csvout(out/'human_metrics.csv',metrics);csvout(out/'human_agreement.csv',agreement);csvout(out/'human_paired_items.csv',pair_rows)
    # Paired article/cluster bootstrap of few-shot minus one-shot; no independent-claim pseudo-replication.
    deltas=[]; rng=np.random.default_rng(42)
    for stage in fields:
        for model in sorted({k['model'] for k in key.values()}):
            a={r['item']:r for r in pair_rows if r['stage']==stage and r['model']==model and r['variant']=='one_shot'}; b={r['item']:r for r in pair_rows if r['stage']==stage and r['model']==model and r['variant']=='few_shot'}; ids=sorted(a.keys()&b.keys())
            if not ids: continue
            def score(v,sel):
                if stage=='claim':return f1(*(sum(v[ids[j]][k] for j in sel) for k in ('tp','fp','fn'))) or 0
                return sum(v[ids[j]]['correct'] for j in sel)/len(sel)
            d=[score(b,ix)-score(a,ix) for ix in (rng.integers(0,len(ids),size=len(ids)) for _ in range(2000))]; allix=range(len(ids));deltas.append({'stage':stage,'model':model,'n':len(ids),'metric':'claim_f1' if stage=='claim' else 'accuracy','few_minus_one':score(b,allix)-score(a,allix),'ci_low':float(np.quantile(d,.025)),'ci_high':float(np.quantile(d,.975))})
    csvout(out/'paired_prompt_bootstrap.csv',deltas)
if __name__=='__main__':main()
