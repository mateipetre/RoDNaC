"""Descriptive coverage and model overlap against evaluator-specific reference inventories.
No adjudication, no claim of factual-label agreement or semantic gold-standard F1.
"""
import argparse, csv, json, itertools, statistics
from collections import defaultdict, Counter
from pathlib import Path

def read(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    d={r["blind_id"]:r for r in rows}
    assert len(d)==len(rows)
    return d

def write(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("e01");p.add_argument("e02")
    p.add_argument("--key",required=True);p.add_argument("--input",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    K,I=read(a.key),read(a.input)
    import hashlib
    fingerprint="sha256:"+hashlib.sha256(Path(a.input).read_bytes()).hexdigest()
    rows=[];overlap=[]
    evaluators=[]
    for path in (a.e01,a.e02):
        D=read(path);assert set(D)==set(K)==set(I)
        assert len({r["evaluator_id"] for r in D.values()})==1
        e=next(iter(D.values()))["evaluator_id"];evaluators.append(e)
        reference={};sets=defaultdict(dict)
        for bid,r in D.items():
            k,z=K[bid],I[bid]
            assert r["completed"] and r["gold_locked"] and r["dataset_fingerprint"]==fingerprint
            assert k["publication_id"]==r["publication_id"]==z["publication_id"]
            assert k["status"]==r["output_status"]==z["output_status"]
            pid=r["publication_id"];ev=r["evaluation"]
            gold={x["gold_id"]:x["claim_ro"] for x in r["gold_claims"]}
            assert gold and len(gold)==len(r["gold_claims"])
            if pid in reference: assert reference[pid]==gold
            reference[pid]=gold
            cr=ev["claim_reviews"]
            assert len(cr)==len(z["annotation"]) and {x["claim_index"] for x in cr}==set(range(len(cr)))
            assert all(set(x["gold_ids"])<=set(gold) for x in cr)
            assert all(x["status"] in ("correct","partial","incorrect") for x in cr)
            mapped={g for x in cr if x["status"] in ("correct","partial") for g in x["gold_ids"]}
            strict={g for x in cr if x["status"]=="correct" for g in x["gold_ids"]}
            counts=Counter(x["status"] for x in cr)
            rows.append(dict(evaluator=e,model=k["model"],variant=k["variant"],publication_id=pid,
                output_status=r["output_status"],claims=len(cr),correct=counts["correct"],
                partial=counts["partial"],incorrect=counts["incorrect"],refs=len(gold),
                mapped=len(mapped),strict_mapped=len(strict),coverage=len(mapped)/len(gold),
                strict_coverage=len(strict)/len(gold),focus_correctness=ev["focus_scores"]["claim_correctness"],
                whole_correctness=ev["whole_scores"]["claim_correctness"]))
            assert k["model"] not in sets[(pid,k["variant"])]
            sets[(pid,k["variant"])][k["model"]]=mapped
        for (pid,var),s in sets.items():
            assert len(s)==4
            for (m1,s1),(m2,s2) in itertools.combinations(sorted(s.items()),2):
                overlap.append(dict(evaluator=e,publication_id=pid,variant=var,model1=m1,model2=m2,
                    intersection=len(s1&s2),union=len(s1|s2),
                    jaccard=len(s1&s2)/len(s1|s2) if s1|s2 else None))
    assert len(set(evaluators))==2
    dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    def group(data,keys):
        g=defaultdict(list)
        for r in data:g[tuple(r[k] for k in keys)].append(r)
        return g
    for name,keys in [("model_condition",["evaluator","model","variant"]),("model",["evaluator","model"]),("prompt",["evaluator","variant"])]:
        result=[]
        for k,v in sorted(group(rows,keys).items()):
            r=dict(zip(keys,k));r.update(outputs=len(v),claims=sum(x["claims"] for x in v),valid_outputs=sum(x["output_status"]=="valid" for x in v))
            for s in ("correct","partial","incorrect"):r[s]=sum(x[s] for x in v)
            for s in ("coverage","strict_coverage","focus_correctness","whole_correctness"):
                r["mean_"+s]=statistics.mean(x[s] for x in v)
            result.append(r)
        write(dest/("human_"+name+".csv"),result)
    for name,keys in [("prompt",["evaluator","variant"]),("model_pair",["evaluator","variant","model1","model2"])]:
        result=[]
        for k,v in sorted(group(overlap,keys).items()):
            j=[x["jaccard"] for x in v if x["jaccard"] is not None]
            r=dict(zip(keys,k));r.update(pairs=len(v),nonempty_union_pairs=len(j),mean_jaccard=statistics.mean(j) if j else None,median_jaccard=statistics.median(j) if j else None)
            result.append(r)
        write(dest/("model_overlap_"+name+".csv"),result)
if __name__=="__main__":main()
