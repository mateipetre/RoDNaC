"""Score the 200 focused claim evaluations; not claim extraction recall or gold veracity F1."""
import argparse,itertools
from collections import defaultdict, Counter
from pathlib import Path
from .core import readjl
from .report import csvout
FIELDS=['claim_correctness','normalisation','evidence_grounding','stance_correctness','checkworthiness_correctness','entity_framing_correctness','framing_correctness']
VERDICTS={'supported','refuted','misleading','insufficient_evidence','not_checkable'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--ratings',nargs=3,required=True);a=p.parse_args();root=Path(a.run);h=root/'early_human';key={x['blind_id']:x for x in readjl(h/'researcher_key_200.jsonl')};data={x['blind_id']:x for x in readjl(h/'evaluatori_200.jsonl')}
    import numpy as np,krippendorff
    from sklearn.metrics import cohen_kappa_score
    rs=[]
    for path in a.ratings:
        rows=readjl(path); d={x['blind_id']:x for x in rows}
        if len(rows)!=200 or set(d)!=set(key):raise ValueError(f'Incomplete/duplicate ratings in {path}')
        for i,x in d.items():
            if any(str(x.get(k)) not in ('0','1','2','N/A') for k in FIELDS):raise ValueError(f'Invalid rating {i}')
            if x.get('factcheck_verdict') not in VERDICTS or not x.get('checked_at') or not x.get('factcheck_rationale'):raise ValueError(f'Missing factual check {i}')
            if x['factcheck_verdict'] in {'supported','refuted','misleading'} and not x.get('external_urls'):raise ValueError(f'Missing external URLs {i}')
        rs.append(d)
    ids=list(key); out=[]; agree=[]; facts=[]
    for field in FIELDS:
        arr=np.array([[float(r[i][field]) if str(r[i][field])!='N/A' else np.nan for i in ids] for r in rs]);
        try:alpha=krippendorff.alpha(reliability_data=arr,level_of_measurement='ordinal',value_domain=[0.,1.,2.])
        except ValueError:alpha=float('nan')
        for u,v in itertools.combinations(range(3),2):
            mask=np.isfinite(arr[u])&np.isfinite(arr[v]);agree.append({'criterion':field,'rater_pair':f'R{u+1}-R{v+1}','n':int(mask.sum()),'alpha_three':alpha,'weighted_kappa':cohen_kappa_score(arr[u,mask],arr[v,mask],weights='quadratic',labels=[0,1,2]) if mask.any() else None,'exact_agreement':float((arr[u,mask]==arr[v,mask]).mean()) if mask.any() else None})
        for model,variant in sorted({(x['model'],x['variant']) for x in key.values()}):
            ix=[j for j,i in enumerate(ids) if (key[i]['model'],key[i]['variant'])==(model,variant)]; vals=arr[:,ix].flatten();valid=vals[np.isfinite(vals)];out.append({'model':model,'variant':variant,'criterion':field,'outputs':len(ix),'ratings':len(valid),'not_applicable':len(vals)-len(valid),'mean_0_2':float(valid.mean()) if len(valid) else None,'score_0':int((valid==0).sum()),'score_1':int((valid==1).sum()),'score_2':int((valid==2).sum())})
    # Fact-check label agreement is nominal and the focal claims may differ across conditions.
    vnames=sorted(VERDICTS); matrix=np.array([[vnames.index(r[i]['factcheck_verdict']) for i in ids] for r in rs]);
    try: alpha_nom=krippendorff.alpha(reliability_data=matrix,level_of_measurement='nominal',value_domain=list(range(len(vnames))))
    except ValueError: alpha_nom=float('nan')
    for u,v in itertools.combinations(range(3),2): agree.append({'criterion':'factcheck_verdict','rater_pair':f'R{u+1}-R{v+1}','n':len(ids),'alpha_three_nominal':alpha_nom,'kappa':cohen_kappa_score(matrix[u],matrix[v]),'exact_agreement':float((matrix[u]==matrix[v]).mean())})
    for i in ids:
        row={'blind_id':i,'publication_id':key[i]['publication_id'],'model':key[i]['model'],'variant':key[i]['variant'],'focus_claim':data[i]['focus_claim']['normalised_claim_ro']};row.update({f'R{j+1}_verdict':r[i]['factcheck_verdict'] for j,r in enumerate(rs)});row['unanimous']=len({r[i]['factcheck_verdict'] for r in rs})==1;facts.append(row)
    t=root/'tables';t.mkdir(exist_ok=True);csvout(t/'early_focal_quality.csv',out);csvout(t/'early_focal_agreement.csv',agree);csvout(t/'early_factcheck_adjudication_queue.csv',facts)
if __name__=='__main__':main()
