"""Document topic comparison on the same frozen article pool; no forced k."""
from .core import *
from .data import Encoder
from collections import Counter

def topics(cfg,root,deadline):
    import numpy as np, pandas as pd, gc, torch
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel
    import umap,hdbscan
    from sklearn.metrics import adjusted_rand_score
    rows=readjl(root/'pool.jsonl')[:cfg['topic_sample']]; texts=[r['text'] for r in rows]
    analyzer=CountVectorizer(token_pattern=r'(?u)\b\w\w+\b').build_analyzer(); tokenized=[analyzer(t) for t in texts]; dictionary=Dictionary(tokenized)
    results=[]; assignment=[]; sizes=[]; stability={}
    specs=[('MiniLM_128','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',True),('E5_full','intfloat/multilingual-e5-base',False),('BGE_full',cfg['embedding_model'],False)]
    for tag,model,baseline in specs:
        if time.monotonic()>deadline-300: raise RuntimeError('Topic deadline exceeded')
        if tag=='BGE_full': emb=np.load(root/'pool_embeddings.npy')[:len(rows)]
        else:
            encoder=Encoder(cfg,model); emb=encoder.full(texts,baseline); del encoder; gc.collect(); torch.cuda.empty_cache()
        for size in ([15,30,50,100] if tag=='BGE_full' else [30]):
            if time.monotonic()>deadline-180: raise RuntimeError('Topic sensitivity deadline exceeded')
            tm=BERTopic(embedding_model=None,umap_model=umap.UMAP(n_neighbors=15,n_components=5,min_dist=0,metric='cosine',random_state=cfg['seed']),hdbscan_model=hdbscan.HDBSCAN(min_cluster_size=size,min_samples=10,prediction_data=True),vectorizer_model=CountVectorizer(ngram_range=(1,1),min_df=2),nr_topics=None,calculate_probabilities=False,verbose=False)
            labels,_=tm.fit_transform(texts,embeddings=emb); counts=Counter(labels); words=[[w for w,_ in tm.get_topic(k)[:10] if w in dictionary.token2id] for k in sorted(counts) if k!=-1]; words=[w for w in words if len(w)>=2]
            met={}
            for metric in ('c_v','c_npmi'):
                met[metric]=float(CoherenceModel(topics=words,texts=tokenized,dictionary=dictionary,coherence=metric,processes=1).get_coherence()) if words else None
            flat=[w for ws in words for w in ws]; met['topic_diversity']=len(set(flat))/len(flat) if flat else None
            res={'model':tag,'min_cluster_size':size,'documents':len(rows),'topics':len(counts)-int(-1 in counts),'outlier_ratio':counts.get(-1,0)/len(rows),**met}; results.append(res)
            if size==30:
                for r,l in zip(rows,labels): assignment.append({'model':tag,'article_id':r['id'],'topic_id':int(l),'source_type':r['source_type']})
                for k,v in counts.most_common(): sizes.append({'model':tag,'topic_id':int(k),'count':v,'words':', '.join(w for w,_ in (tm.get_topic(k) or [])[:10])})
                # Seed stability, ARI over identical documents, including outliers.
                tm2=BERTopic(embedding_model=None,umap_model=umap.UMAP(n_neighbors=15,n_components=5,min_dist=0,metric='cosine',random_state=cfg['seed']+1),hdbscan_model=hdbscan.HDBSCAN(min_cluster_size=size,min_samples=10),vectorizer_model=CountVectorizer(min_df=2),nr_topics=None,verbose=False); l2,_=tm2.fit_transform(texts,embeddings=emb); res['seed_stability_ari']=float(adjusted_rand_score(labels,l2))
            pd.DataFrame(results).to_csv(root/'topic_metrics.csv',index=False); event('topic_result',**res)
    pd.DataFrame(assignment).to_csv(root/'article_topics.csv',index=False); pd.DataFrame(sizes).to_csv(root/'topic_sizes.csv',index=False)
    pd.DataFrame(assignment).groupby(['model','source_type','topic_id']).size().rename('count').reset_index().to_csv(root/'topic_source_comparison.csv',index=False)
    # Explicit NARA link, on overlapping articles only.
    if (root/'claims.jsonl').exists() and (root/'claim_clusters.jsonl').exists():
        c={x['id']:x for x in readjl(root/'claims.jsonl')}; links=[{'claim_id':i,'cluster_id':r['cluster'],'article_id':c[i]['publication_id']} for r in readjl(root/'claim_clusters.jsonl') for i in r['claim_ids']]; pd.DataFrame(links).merge(pd.DataFrame(assignment),on='article_id',how='left').to_csv(root/'claim_topic_links.csv',index=False)
