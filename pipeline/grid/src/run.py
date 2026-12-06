import argparse, re, json, math, itertools, collections, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon
from scipy.stats import mannwhitneyu, ks_2samp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from .common import *

STOP=set('și si sau în in la de din pe cu că ca este sunt un o unei unui pentru prin despre care ce se să sa nu mai al ale a ai au am fi fost după dupa între intre acest aceasta aceste acești acesti lui lor iar dar însă insa tot toate toate'.split())

def profile(con,c,m):
    print('[01] Composition and descriptive profile',flush=True)
    sql=f'''WITH x AS ({base_query(c,m)}) SELECT
    coalesce(source_group,'unknown') source_group,year,
    count(*) n_articles,count(distinct domain) n_domains,
    avg(length(text)) mean_chars,median(length(text)) median_chars,
    quantile_cont(length(text),0.1) p10_chars,quantile_cont(length(text),0.9) p90_chars,
    sum(case when text is null or trim(text)='' then 1 else 0 end) empty_texts
    FROM x GROUP BY 1,2 ORDER BY 1,2'''
    df=con.execute(sql).df();save(df,c,'01_corpus_profile')
    d=df[df.year.notna()].pivot_table(index='year',columns='source_group',values='n_articles',aggfunc='sum').fillna(0)
    if not d.empty:
        d.plot(kind='bar',figsize=(10,5));plt.ylabel('Articles');plt.title('Annual corpus coverage');fig(c,'01_annual_coverage')

def source(con,c,m):
    print('[02] Source ecology',flush=True)
    d=con.execute(f'''WITH x AS ({base_query(c,m)}) SELECT source_group,domain,count(*) n
    FROM x WHERE domain IS NOT NULL GROUP BY 1,2 ORDER BY 1,3 DESC''').df()
    save(d,c,'02_domain_counts');out=[]
    for group,g in d.groupby('source_group'):
        p=g.n.to_numpy(float);p=p/p.sum(); h=-np.sum(p*np.log(p));hhi=np.sum(p*p)
        out.append(dict(group=group,n_domains=len(p),effective_sources=np.exp(h),shannon=h,hhi=hhi,inverse_simpson=1/hhi,top5_share=np.sort(p)[-5:].sum()))
        plot_bars(g.sort_values('n',ascending=False),'domain','n',c,'02_top_domains_'+re.sub(r'\W+','_',str(group)),str(group))
        shares=np.cumsum(np.sort(p)[::-1]);plt.figure(figsize=(8,4));plt.plot(np.arange(1,len(p)+1),shares);plt.xlabel('Top N sources');plt.ylabel('Cumulative article share');plt.ylim(0,1.01);fig(c,'02_concentration_'+re.sub(r'\W+','_',str(group)))
    save(pd.DataFrame(out),c,'02_source_diversity')

def temporal(con,c,m):
    print('[03] Temporal dynamics',flush=True)
    d=con.execute(f'''WITH x AS ({base_query(c,m)}) SELECT source_group,domain,year,count(*) n
      FROM x WHERE year BETWEEN {int(c['min_year'])} AND {int(c['max_year'])}
      GROUP BY 1,2,3''').df();save(d,c,'03_domain_year')
    if d.empty:return
    p=d.pivot_table(index='domain',columns='year',values='n',aggfunc='sum',fill_value=0)
    p=p.loc[p.sum(axis=1).sort_values(ascending=False).head(30).index]
    plt.figure(figsize=(10,9));plt.imshow(np.log1p(p.values),aspect='auto');plt.yticks(range(len(p)),p.index,fontsize=7);plt.xticks(range(len(p.columns)),p.columns);plt.colorbar(label='log(1+articles)');plt.title('Top 30 domains × year');fig(c,'03_domain_year_heatmap')
    # JSD of domain shares, not lexical drift
    rows=[]
    for group,g in d.groupby('source_group'):
        years=sorted(g.year.unique());domains=sorted(g.domain.dropna().unique());distrib={}
        for y in years:
            s=g[g.year==y].set_index('domain').n.reindex(domains,fill_value=0).to_numpy(float);distrib[y]=s/s.sum()
        for y1,y2 in zip(years,years[1:]):
            rows.append(dict(group=group,year1=int(y1),year2=int(y2),jsd_source=float(jensenshannon(distrib[y1],distrib[y2],base=2)**2)))
    save(pd.DataFrame(rows),c,'03_source_distribution_drift')

def quality(con,c,m):
    print('[04] Data quality',flush=True)
    d=con.execute(f'''WITH x AS ({base_query(c,m)}) SELECT source_group,year,count(*) n,
      count(*) FILTER(WHERE text IS NULL OR trim(text)='') missing_text,
      count(*) FILTER(WHERE url IS NULL OR trim(url)='') missing_url,
      count(*) FILTER(WHERE domain IS NULL OR trim(domain)='') missing_domain,
      count(*) FILTER(WHERE year IS NULL) missing_year,
      count(*) FILTER(WHERE length(coalesce(text,''))<300) short_text,
      count(*) FILTER(WHERE regexp_matches(coalesce(text,''),'(?i)cookie|politica de confidențialitate|abonare la newsletter')) possible_boilerplate,
      count(*) FILTER(WHERE regexp_matches(coalesce(text,''),'Ã.|Å.|Â.')) possible_mojibake,
      count(*) FILTER(WHERE regexp_matches(coalesce(text,''),'[ăâîșțĂÂÎȘȚ]')) has_diacritics
      FROM x GROUP BY 1,2 ORDER BY 1,2''').df();save(d,c,'04_quality_audit')
    # Source label conflicts
    d2=con.execute(f'''WITH x AS ({base_query(c,m)}) SELECT domain,count(distinct source_group) n_groups
      FROM x WHERE domain IS NOT NULL GROUP BY domain HAVING count(distinct source_group)>1 ORDER BY n_groups DESC''').df()
    save(d2,c,'04_domain_group_conflicts')

def reuse(con,c,m):
    print('[05] Exact text/URL reuse',flush=True)
    sql=f'''WITH x AS ({base_query(c,m)}), hashed AS (
      SELECT domain,source_group,year,url,
      md5(regexp_replace(trim(coalesce(text,'')),'\\s+',' ','g')) h
      FROM x WHERE text IS NOT NULL AND length(trim(text))>0)
      SELECT h,count(*) occurrences,count(distinct domain) domains,
      count(distinct source_group) groups,min(year) first_year,max(year) last_year
      FROM hashed GROUP BY h HAVING count(*)>1 ORDER BY occurrences DESC'''
    d=con.execute(sql).df();save(d.head(100000),c,'05_duplicate_clusters_exact')
    note(c,'05_reuse_scope',f'Exact normalized-text duplicate clusters: {len(d)}. This is NOT near-duplicate detection, propagation direction, or evidence of misinformation.\n')
    if not d.empty:
        plt.figure(figsize=(8,4));plt.hist(np.log10(d.occurrences),bins=30);plt.xlabel('log10(cluster size)');plt.ylabel('Clusters');fig(c,'05_duplicate_cluster_sizes')

def features(df):
    # Approximate linguistic indicators; not a validated Romanian readability index.
    rows=[]
    for _,r in df.iterrows():
        t=str(r.text);ts=tokens(t);n=len(ts);sents=max(1,len(re.findall(r'[.!?]+',t)))
        rows.append(dict(article_id=r.article_id,source_group=r.source_group,domain=r.domain,year=r.year,
          n_chars=len(t),n_words=n,n_sentences=sents,avg_word_length=np.mean([len(x) for x in ts]) if n else 0,
          words_per_sentence=n/sents,lexical_ttr=len(set(ts))/n if n else 0,
          quote_marks=t.count('„')+t.count('“')+t.count('"'),question_marks=t.count('?'),exclamations=t.count('!'),
          uppercase_ratio=sum(ch.isupper() for ch in t)/max(1,sum(ch.isalpha() for ch in t)),
          digits_per_1000=1000*sum(ch.isdigit() for ch in t)/max(1,len(t)),
          diacritics_per_1000=1000*sum(ch in 'ăâîșțĂÂÎȘȚ' for ch in t)/max(1,len(t)),
          paragraphs=t.count('\n')+1))
    return pd.DataFrame(rows)

def style(con,c,m,df):
    print('[06] Stylometry (sample)',flush=True)
    f=features(df);save(f,c,'06_stylometry_sample')
    for metric in ['n_words','words_per_sentence','lexical_ttr','exclamations','diacritics_per_1000']:
        groups=[g[metric].dropna().to_numpy() for _,g in f.groupby('source_group')]
        if len(groups)<2:continue
        plt.figure(figsize=(8,4));plt.boxplot([np.clip(x,0,np.quantile(x,.99)) for x in groups],tick_labels=[str(x) for x in f.source_group.dropna().unique()][:len(groups)],showfliers=False)
        plt.ylabel(metric);plt.title('Sample only: '+metric);fig(c,'06_'+metric)
    return f

def lexical(con,c,m,df):
    print('[07] Lexical distinctiveness and annual drift (sample)',flush=True)
    x=df.text.fillna('').astype(str).tolist();groups=df.source_group.fillna('unknown').astype(str).to_numpy()
    if len(set(groups))<2:return
    cv=CountVectorizer(lowercase=True,token_pattern=r'(?u)\b[^\W\d_]{3,}\b',stop_words=list(STOP),min_df=max(2,int(len(x)*.0002)),max_features=15000,ngram_range=(1,2))
    X=cv.fit_transform(x);terms=cv.get_feature_names_out();res=[]
    for group in sorted(set(groups)):
        mask=groups==group; a=np.asarray(X[mask].sum(axis=0)).ravel()+.5
        b=np.asarray(X[~mask].sum(axis=0)).ravel()+.5
        log_odds=np.log(a/a.sum())-np.log(b/b.sum())
        z=log_odds/np.sqrt(1/a+1/b)
        for j in np.argsort(-z)[:100]:res.append(dict(group=group,term=terms[j],z_score=z[j],group_count=a[j]-.5,other_count=b[j]-.5))
    save(pd.DataFrame(res),c,'07_distinctive_terms')
    years=pd.to_numeric(df.year,errors='coerce'); valid=sorted(set(years.dropna().astype(int)))
    out=[]
    for y1,y2 in zip(valid,valid[1:]):
        a=np.asarray(X[years==y1].sum(axis=0)).ravel().astype(float)+1
        b=np.asarray(X[years==y2].sum(axis=0)).ravel().astype(float)+1
        out.append(dict(year1=y1,year2=y2,jsd_lexical=float(jensenshannon(a/a.sum(),b/b.sum(),base=2)**2)))
    save(pd.DataFrame(out),c,'07_lexical_drift')

def embeddings(c,df):
    from sentence_transformers import SentenceTransformer
    model=SentenceTransformer(c['embedding_model'])
    texts=df.text.fillna('').astype(str).str.slice(0,3500).tolist()
    return model.encode(texts,batch_size=32,normalize_embeddings=True,show_progress_bar=True)

def semantic(con,c,m,df):
    print('[08] Semantic diversity (optional NLP)',flush=True)
    d=df.head(int(c['semantic_sample'])).copy();e=embeddings(c,d)
    np.save(c['output']/'models'/'08_embeddings.npy',e)
    nn=NearestNeighbors(n_neighbors=min(6,len(e)),metric='cosine').fit(e)
    dist,_=nn.kneighbors(e);d['nearest_cosine_distance']=dist[:,1] if dist.shape[1]>1 else np.nan
    save(d[['article_id','source_group','domain','year','nearest_cosine_distance']],c,'08_nearest_neighbour')
    from sklearn.decomposition import PCA
    p=PCA(n_components=2,random_state=c['random_seed']).fit_transform(e)
    plt.figure(figsize=(9,6))
    for group in d.source_group.fillna('unknown').unique():
        mask=d.source_group.fillna('unknown')==group;plt.scatter(p[mask,0],p[mask,1],s=5,alpha=.4,label=str(group))
    plt.legend();plt.title('Embedding PCA (not a metric of separation)');fig(c,'08_semantic_pca')
    # Deterministic pair sample, not all O(n²) pairs
    rng=np.random.default_rng(c['random_seed']);n=len(e); pairs=rng.integers(0,n,size=(min(20000,10*n),2));pairs=pairs[pairs[:,0]!=pairs[:,1]]
    sim=np.sum(e[pairs[:,0]]*e[pairs[:,1]],axis=1)
    save(pd.DataFrame({'cosine_similarity':sim}),c,'08_pairwise_similarity_sample')
    return d,e

def topic(con,c,m,df,semantic_cache=None):
    print('[09] Topic landscape (optional NLP)',flush=True)
    d=df.head(int(c['topic_sample'])).copy();texts=d.text.fillna('').astype(str).str.slice(0,6000)
    v=TfidfVectorizer(max_features=15000,min_df=3,max_df=.85,stop_words=list(STOP),ngram_range=(1,2))
    X=v.fit_transform(texts)
    k=min(15,max(2,len(d)//100))
    nmf=NMF(n_components=k,random_state=c['random_seed'],max_iter=250)
    weights=nmf.fit_transform(X);d['topic']=weights.argmax(axis=1)
    terms=v.get_feature_names_out();rows=[]
    for i,row in enumerate(nmf.components_):
        rows.append(dict(topic=i,keywords=', '.join(terms[np.argsort(row)[-12:][::-1]])))
    save(pd.DataFrame(rows),c,'09_nmf_topics');save(d[['article_id','source_group','domain','year','topic']],c,'09_topic_assignments')
    t=d.groupby(['source_group','topic'],dropna=False).size().reset_index(name='n');save(t,c,'09_topic_by_group')
    # BERTopic is optional alternative; NMF is deterministic baseline.

def entities(con,c,m,df):
    print('[10] Named entities (optional NLP)',flush=True)
    import spacy
    try: nlp=spacy.load('ro_core_news_sm')
    except OSError:
        note(c,'10_ner_missing','Install a validated Romanian spaCy NER model and set its package name in src/run.py. No entities fabricated.');return
    d=df.head(int(c['ner_sample']));counts=collections.Counter();links=collections.Counter()
    for row,doc in zip(d.itertuples(),nlp.pipe(d.text.fillna('').astype(str).str.slice(0,10000),batch_size=16)):
        ents=set((e.text.strip().lower(),e.label_) for e in doc.ents if len(e.text.strip())>2)
        for e in ents:counts[(str(row.source_group),*e)]+=1
        for a,b in itertools.combinations(sorted(ents)[:50],2):links[(a,b)]+=1
    save(pd.DataFrame([dict(group=g,entity=e,label=l,n=n) for (g,e,l),n in counts.most_common(2000)]),c,'10_entities')
    save(pd.DataFrame([dict(entity1=a[0],label1=a[1],entity2=b[0],label2=b[1],n=n) for (a,b),n in links.most_common(2000)]),c,'10_entity_cooccurrence')

def framing(con,c,m,df):
    print('[11] Framing proxies and headline-body alignment',flush=True)
    rows=[]
    for r in df.itertuples():
        t=str(r.text);parts=t.split('\n',1);title=str(r.title) if pd.notna(r.title) and str(r.title).strip() else parts[0]
        body=parts[1] if len(parts)>1 else ''
        rows.append(dict(article_id=r.article_id,source_group=r.source_group,year=r.year,
           title_candidate=title[:400],title_words=len(tokens(title)),body_words=len(tokens(body)),
           headline_question=int('?' in title),headline_exclamation=int('!' in title),
           headline_uppercase_ratio=sum(x.isupper() for x in title)/max(1,sum(x.isalpha() for x in title)),
           attribution_proxy=len(re.findall(r'\b(?:a declarat|potrivit|a afirmat|conform|a precizat)\b',t.lower())),
           hedging_proxy=len(re.findall(r'\b(?:posibil|probabil|ar putea|se pare|presupus)\b',t.lower()))))
    out=pd.DataFrame(rows);save(out,c,'11_framing_proxies')
    note(c,'11_interpretation','These are descriptive heuristic proxies, NOT validated measures of sensationalism, deception, misinformation, stance, or emotion. Title is assumed to be the first line unless an explicit title field exists. Validate manually.\n')

def robustness(con,c,m,df,f):
    print('[12] Robustness / confounding diagnostics',flush=True)
    if f.empty:return
    d=f.dropna(subset=['source_group','domain']).copy();groups=sorted(d.source_group.unique())
    if len(groups)!=2:return
    metric='words_per_sentence';rng=np.random.default_rng(c['random_seed'])
    # Cluster bootstrap by domain, preserving domain clustering; observational descriptive only.
    domain_stats=d.groupby(['source_group','domain'])[metric].agg(['sum','count']).reset_index()
    reps=[]
    for i in range(int(c['bootstrap_repetitions'])):
        means=[]
        for group in groups:
            g=domain_stats[domain_stats.source_group==group]
            ix=rng.integers(0,len(g),len(g));sampled=g.iloc[ix]
            means.append(sampled['sum'].sum()/sampled['count'].sum())
        reps.append(means[1]-means[0])
    vals=np.array(reps)
    save(pd.DataFrame([dict(metric=metric,group_a=groups[0],group_b=groups[1],difference=float(np.mean(vals)),ci_low=float(np.quantile(vals,.025)),ci_high=float(np.quantile(vals,.975)),n_domains_a=int((domain_stats.source_group==groups[0]).sum()),n_domains_b=int((domain_stats.source_group==groups[1]).sum()))]),c,'12_cluster_bootstrap')
    # Domain leave-one-out sensitivity
    out=[]
    for domain in d.domain.value_counts().head(15).index:
        x=d[d.domain!=domain];means=x.groupby('source_group')[metric].mean()
        if all(g in means for g in groups):out.append(dict(excluded_domain=domain,difference=float(means[groups[1]]-means[groups[0]])))
    save(pd.DataFrame(out),c,'12_leave_one_domain_out')
    # Group-vs-year imbalance
    p=d.groupby(['year','source_group'],dropna=False).size().reset_index(name='n');save(p,c,'12_sample_year_group_balance')
    note(c,'12_limitations','Domain-group nesting prevents clean causal identification of group effects. Bootstrap is a descriptive domain-cluster sensitivity analysis. The pilot sample may not represent the complete corpus.\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--modules',default='all',help='comma-separated 01..12 or all');ap.add_argument('--nlp',action='store_true',help='enable transformer embeddings, NMF topics and spaCy NER');args=ap.parse_args()
    c=config();con=connect(c);m=schema(con,c)
    chosen=set(f'{i:02}' for i in range(1,13)) if args.modules=='all' else set(x.strip().zfill(2) for x in args.modules.split(','))
    print('DB:',c['database'],'table:',c['table'],'columns:',m,flush=True)
    tasks={'01':lambda:profile(con,c,m),'02':lambda:source(con,c,m),'03':lambda:temporal(con,c,m),'04':lambda:quality(con,c,m),'05':lambda:reuse(con,c,m)}
    for k,fn in tasks.items():
        if k in chosen:fn()
    if any(k in chosen for k in ['06','07','08','09','10','11','12']):
        df=sample(con,c,m);print('Pilot sample:',len(df),flush=True)
        f=style(con,c,m,df) if '06' in chosen or '12' in chosen else pd.DataFrame()
        if '07' in chosen:lexical(con,c,m,df)
        if '11' in chosen:framing(con,c,m,df)
        if '12' in chosen:robustness(con,c,m,df,f)
        if args.nlp:
            if '08' in chosen:semantic(con,c,m,df)
            if '09' in chosen:topic(con,c,m,df)
            if '10' in chosen:entities(con,c,m,df)
        else:
            for k in ['08','09','10']:
                if k in chosen:note(c,k+'_not_run','Optional NLP module not executed. Re-run with --nlp after installing requirements-nlp.txt.\n')
    con.close();print('Finished:',c['output'],flush=True)

if __name__=='__main__':main()
