from pathlib import Path
import json, re, hashlib
import numpy as np
import pandas as pd
import duckdb
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def config():
    c = yaml.safe_load((ROOT/'config/settings.yaml').read_text(encoding='utf-8'))
    c['output'] = ROOT/c['output']; c['database'] = ROOT/c['database']
    for sub in ['tables','figures','reports','models']:
        (c['output']/sub).mkdir(parents=True,exist_ok=True)
    return c

def connect(c):
    if not c['database'].exists():
        raise FileNotFoundError(f"Missing database: {c['database']}")
    return duckdb.connect(str(c['database']),read_only=True)

def schema(con,c):
    table=c['table']
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',table):
        raise ValueError('Unsafe table name')
    cols=set(con.execute(f'DESCRIBE SELECT * FROM "{table}"').df()['column_name'])
    aliases={'source_group':['source_group','group'],'domain':['domain'],'year':['year'],'text':['text','clean_text'],'url':['url','canonical_url'],'article_id':['article_id','raw_id','id'],'title':['title','headline'],'cluster_id':['cluster_id','duplicate_cluster_id']}
    m={k:next((v for v in opts if v in cols),None) for k,opts in aliases.items()}
    if not m['text']: raise ValueError(f'No text column found: {cols}')
    return m

def q(name): return '"'+name.replace('"','""')+'"'

def base_query(c,m):
    fields=[]
    for k in ['source_group','domain','year','text','url','article_id','title','cluster_id']:
        field=q(m[k]) if m[k] else 'NULL'
        fields.append(f'{field} AS {q(k)}')
    return f'SELECT {", ".join(fields)} FROM {q(c["table"])}'

def save(df,c,name):
    p=c['output']/'tables'/f'{name}.csv'; df.to_csv(p,index=False,encoding='utf-8-sig');return p

def fig(c,name):
    plt.tight_layout(); plt.savefig(c['output']/'figures'/f'{name}.svg',bbox_inches='tight');plt.close()

def sample(con,c,m,n=None):
    n=int(n or c['sample_size']); seed=int(c['random_seed'])
    # Deterministic hash-based sampling, avoids ORDER BY random() full sort.
    sql=f'''SELECT * FROM ({base_query(c,m)}) t
      WHERE text IS NOT NULL AND length(trim(text))>0
      ORDER BY hash(coalesce(cast(article_id as varchar),url,text),{seed}) LIMIT {n}'''
    return con.execute(sql).df()

def tokens(s): return re.findall(r'[^\W\d_]+(?:[’\'-][^\W\d_]+)*',str(s).lower(),flags=re.UNICODE)

def plot_bars(df,x,y,c,name,title,top=20):
    d=df.head(top)
    if d.empty:return
    plt.figure(figsize=(10,max(4,len(d)*.3)))
    plt.barh(d[x].astype(str).iloc[::-1],d[y].iloc[::-1]);plt.title(title);plt.xlabel(y);fig(c,name)

def note(c,name,msg): (c['output']/'reports'/f'{name}.md').write_text(msg,encoding='utf-8')
