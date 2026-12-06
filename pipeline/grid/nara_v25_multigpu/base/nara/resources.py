"""Prepare official taxonomy and curated external evidence from tabular source material."""
import argparse,csv,json
from pathlib import Path
from .core import writej,writejl
ROLES={'Protagonist':['Guardian','Martyr','Peacemaker','Rebel','Underdog','Virtuous'],'Antagonist':['Instigator','Conspirator','Tyrant','Foreign Adversary','Traitor','Spy','Saboteur','Corrupt','Incompetent','Terrorist','Deceiver','Bigot'],'Innocent':['Forgotten','Exploited','Victim','Scapegoat']}
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True); t=s.add_parser('taxonomy');t.add_argument('--labels',required=True,help='UTF-8 TSV: domain, narrative, subnarrative, one row per official leaf');t.add_argument('--reviewed-by',required=True);t.add_argument('--out',required=True);f=s.add_parser('factchecks');f.add_argument('--csv',required=True);f.add_argument('--out',required=True);a=p.parse_args()
    if a.cmd=='taxonomy':
        with open(a.labels,encoding='utf-8-sig',newline='') as fp: rows=list(csv.DictReader(fp,delimiter='\t'))
        labels=[]; hierarchy={}
        for r in rows:
            d,n,sub=(r[k].strip() for k in ('domain','narrative','subnarrative'))
            if d not in ('URW','CC') or not n or not sub:raise ValueError('Invalid official taxonomy row')
            leaf=f'{d}: {n}: {sub}';labels.append(leaf);hierarchy[leaf]=f'{d}: {n}'
        if len(set(labels))!=len(labels) or len(labels)<80 or set(r['domain'].strip() for r in rows)!={'CC','URW'}:raise ValueError('Incomplete/duplicate taxonomy')
        writej(a.out,{'source':'https://propaganda.math.unipd.it/semeval2025task10/','reviewed_by':a.reviewed_by,'entity_roles':ROLES,'narratives':labels,'hierarchy':hierarchy})
    else:
        with open(a.csv,encoding='utf-8-sig',newline='') as fp: rows=list(csv.DictReader(fp))
        for r in rows:r['original_urls']=[s.strip() for s in r.get('original_urls','').split('|') if s.strip()]
        writejl(a.out,rows)
if __name__=='__main__':main()
