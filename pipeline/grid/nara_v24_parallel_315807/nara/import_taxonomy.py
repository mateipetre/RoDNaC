"""Import the official labels from figures 1–2. No hand-invented narrative labels."""
import argparse, csv, io, re
from pathlib import Path
import requests
from .resources import ROLES
from .core import writej, digest
URL='https://propaganda.math.unipd.it/semeval2025task10/NARRATIVE-TAXONOMIES.pdf'

def parse_pages(pages):
    groups={}; count={}
    for domain,text in zip(('URW','CC'),pages):
        parent=None; child_count=0; group_count=0
        for raw in text.splitlines():
            line=' '.join(raw.split()).replace('’',"'")
            if not line or line.isdigit(): continue
            if line.startswith('Figure '): break
            if line=='Other' and parent is None: continue
            if line.startswith(('- ', '– ', '− ')):
                if parent is None: raise ValueError('Child without parent')
                groups[(domain,parent)].append(line[2:]); child_count+=1
            else:
                parent=line; groups[(domain,parent)]=[]; group_count+=1
        count[domain]=(group_count,child_count)
    if count!={'URW':(11,38),'CC':(10,36)}: raise ValueError(f'Unexpected official figure extraction: {count}; use manual TSV template and official PDF.')
    # Official task allows parent : Other if no listed subnarrative matches.
    return [(domain,parent,child) for (domain,parent),children in groups.items() for child in [*children,'Other']]

def main():
    p=argparse.ArgumentParser();p.add_argument('--pdf');p.add_argument('--out',default='input/taxonomy.json');p.add_argument('--reviewed-by',required=True,help='Researcher who checks imported labels against source');a=p.parse_args()
    from pypdf import PdfReader
    if a.pdf: data=Path(a.pdf).read_bytes()
    else:
        r=requests.get(URL,timeout=60);r.raise_for_status();data=r.content
    reader=PdfReader(io.BytesIO(data)); rows=parse_pages([reader.pages[i].extract_text() for i in range(2)])
    # Domain-level Other is represented by NARA unmapped/out_of_scope, not an asserted narrative.
    labels=[f'{d}: {n}: {s}' for d,n,s in rows]; hierarchy={f'{d}: {n}: {s}':f'{d}: {n}' for d,n,s in rows}
    writej(a.out,{'source':URL,'source_pdf_sha256':__import__('hashlib').sha256(data).hexdigest(),'reviewed_by':a.reviewed_by,'entity_roles':ROLES,'narratives':labels,'hierarchy':hierarchy})
    path=Path(a.out).with_suffix('.tsv');
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['domain','narrative','subnarrative']);w.writerows(rows)
    print(f'{len(labels)} labels written; compare {path} against official PDF before production.')
if __name__=='__main__':main()
