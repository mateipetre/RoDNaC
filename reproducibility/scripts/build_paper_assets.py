#!/usr/bin/env python3
"""Build copy-ready tables and print-friendly figures from archived results.
No model inference, no GPU, no new annotations. Run from any directory.
"""
import argparse, csv, json, math, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
MODELS={'qwen3:8b':'Qwen3 8B','gemma4:e4b':'Gemma 4 E4B','ministral-3:8b':'Ministral 3 8B','llama3.1:8b':'Llama 3.1 8B'}
CRITERIA={'claim_correctness':'Claim correctness','normalisation':'Normalisation','evidence_grounding':'Evidence grounding','stance_correctness':'Publisher stance','checkworthiness':'Checkworthiness','entity_framing':'Entity framing','framing_markers':'Framing markers'}

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def N(x):return f'{int(x):,}'
def pct(x):return f'{100*float(x):.2f}%'
def dec(x):return f'{float(x):.3f}' if x not in ('',None) else '—'
def write(p,header,rows,delimiter=','):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=delimiter);w.writerow(header);w.writerows(rows)
def exact(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n) if n else 1.
def save(fig,folder,name):
    fig.savefig(folder/(name+'.png'),dpi=400,facecolor='white',bbox_inches='tight',pad_inches=.05)
    fig.savefig(folder/(name+'.svg'),facecolor='white',bbox_inches='tight',pad_inches=.05)
    plt.close(fig)

def word_tables(tables,path):
    doc=Document(); sec=doc.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Cm(2.5)
    normal=doc.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(11)
    normal.paragraph_format.space_after=Pt(3);normal.paragraph_format.line_spacing=1.05
    for i,(name,caption,header,rows,note) in enumerate(tables):
        if i in (2,4):doc.add_page_break()
        p=doc.add_paragraph(caption);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
        p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(6)
        t=doc.add_table(rows=1,cols=len(header));t.style='Table Grid';t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        weights=[1.6]+[1]*(len(header)-1)
        if name=='table_01_corpus':weights=[2.15,1.0,1.3,1.4,1.4]
        if name=='table_04_human_agreement':weights=[2.1,.65,1,1,.65,1,1]
        if name=='table_05_human_coverage':weights=[1.7,.85,.85,1.1,1.1,1.1,1.1]
        for col,w in zip(t.columns,weights):col.width=Cm(16*w/sum(weights))
        for ri,row in enumerate([header]+rows):
            cells=t.rows[0].cells if ri==0 else t.add_row().cells
            tr=t.rows[ri]._tr.get_or_add_trPr();tr.append(OxmlElement('w:cantSplit'))
            if ri==0:tr.append(OxmlElement('w:tblHeader'))
            for j,(c,v) in enumerate(zip(cells,row)):
                c.width=Cm(16*weights[j]/sum(weights));c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p=c.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2);p.paragraph_format.line_spacing=1.0
                r=p.add_run(str(v));r.font.name='Times New Roman';r.font.size=Pt(10);r.bold=ri==0
                if ri==0:
                    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E9E9E9');c._tc.get_or_add_tcPr().append(sh)
        p=doc.add_paragraph(note);p.paragraph_format.space_after=Pt(9)
        for r in p.runs:r.font.size=Pt(9)
    doc.save(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--human',type=Path,default=ROOT/'data/human_snapshot');p.add_argument('--out',type=Path,default=ROOT/'output');a=p.parse_args()
    C=ROOT/'data/corpus';E=ROOT/'data/experiments';H=a.human;out=a.out
    T=out/'tables';F=out/'figures';S=out/'supplement';
    for d in (T,F,S):d.mkdir(parents=True,exist_ok=True)
    tables=[]
    def add(name,caption,header,rows,note):
        tables.append((name,caption,header,rows,note));write(T/(name+'.csv'),header,rows);write(T/(name+'.tsv'),header,rows,'\t')
    # Corpus: one unit per unique publication. Never average category medians.
    src=read(C/'publication_source_audit.csv'); yearly=read(C/'publication_year_audit.csv'); domain=read(C/'domain_category_mapping.csv'); collection=read(C/'collection_source_audit.csv')
    total=sum(int(r['publications']) for r in src);dated=sum(int(r['with_year']) for r in src);missing=total-dated
    assert total==4366020 and len({r['domain'] for r in domain})==92
    assert sum(int(r['publications']) for r in yearly)==total and sum(int(r['publications']) for r in yearly if r['year'])==dated
    assert sum(int(r['publications']) for r in collection)==total
    main=[r for r in src if r['source_group']=='news_mainstream'];other=[r for r in src if r['source_group']!='news_mainstream']
    def group_row(label,rs):
        n=sum(int(r['publications']) for r in rs);d=sum(int(r['with_year']) for r in rs)
        dom=len({r['domain'] for r in domain if r['source_group'] in {x['source_group'] for x in rs}})
        return [label,N(dom),N(n),f'{N(d)} ({pct(d/n)})',f'{N(n-d)} ({pct((n-d)/n)})']
    add('table_01_corpus','Table 1. Publication-level corpus composition and year availability.', ['Source group','Domains','Publications','Year available','Year missing'], [group_row('General-interest',main),group_row('Specialised and other',other),group_row('Total',src)],'Groups describe editorial focus, not veracity. Fact-checking domains are included in specialised and other sources.')
    write(S/'corpus_editorial_categories.csv',list(src[0]),[list(r.values()) for r in src])
    yr=defaultdict(lambda:[0,0]);
    for r in yearly:
        if r['year']:yr[int(float(r['year']))][0 if r['source_group']=='news_mainstream' else 1]+=int(r['publications'])
    years=sorted(yr);write(S/'annual_publications.csv',['year','general_interest','specialised_other','total'],[[y,*yr[y],sum(yr[y])] for y in years])
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(6.3,2.55),layout='constrained');g=[yr[y][0] for y in years];o=[yr[y][1] for y in years]
    ax.bar(years,g,color='#484848',label='General-interest',width=.7,edgecolor='black',linewidth=.5)
    ax.bar(years,o,bottom=g,color='#eeeeee',hatch='///',edgecolor='#666666',linewidth=.5,label='Specialised and other',width=.7)
    ax.set_ylabel('Publications');ax.set_xticks(years);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{int(x):,}'));ax.set_ylim(0,max(sum(yr[y]) for y in years)*1.24);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=8)
    save(fig,F,'figure_01_dated_publications')
    # Matched prompting comparisons, rederive rates and exact p from discordant counts.
    pair=read(E/'paired_prompting.csv');closed={ (r['model'],r['variant']):r for r in read(E/'coverage.csv') if r['cohort']=='closed'};calc={}
    for r in pair:
        m=r['model'];n=int(r['n']);b,one,few,neither=[int(r[k]) for k in ('both_valid','one_only','few_only','neither')];assert b+one+few+neither==n
        x,y=b+one,b+few
        assert int(closed[m,'one_shot']['valid'])==x and int(closed[m,'few_shot']['valid'])==y
        pv=exact(one,few);assert math.isclose(pv,float(r['p_exact']),rel_tol=1e-10)
        calc[m]=dict(n=n,one=x,few=y,one_only=one,few_only=few,both_valid=b,neither=neither,p=pv)
    prev=0.
    for i,m in enumerate(sorted(calc,key=lambda m:calc[m]['p'])):
        prev=min(1.,max(prev,(len(calc)-i)*calc[m]['p']));calc[m]['holm']=prev
    for r in pair:assert math.isclose(calc[r['model']]['holm'],float(r['p_holm']),rel_tol=1e-10)
    add('table_02_prompting','Table 2. Structural validity on the matched article cohort.', ['Model','One-shot n (%)','Few-shot n (%)','Δ (pp)','Holm p'],[[MODELS[m],f'{N(r["one"])} ({pct(r["one"]/r["n"])})',f'{N(r["few"])} ({pct(r["few"]/r["n"])})',f'{100*(r["few"]-r["one"])/r["n"]:+.2f}',f'{r["holm"]:.2e}'] for m in MODELS for r in [calc[m]]],'Each condition: 2,226 terminal article-level tasks; exact paired McNemar tests, Holm correction across four models. Structural validity is not semantic accuracy.')
    write(S/'paired_prompting_recalculated.csv',['model','n','one_valid','few_valid','both_valid','one_only','few_only','neither','p_exact','p_holm'],[[m,r['n'],r['one'],r['few'],r['both_valid'],r['one_only'],r['few_only'],r['neither'],r['p'],r['holm']] for m,r in calc.items()])
    # Aggregated label distributions use all valid claim annotations, before deduplication.
    labels=defaultdict(Counter)
    for r in read(E/'label_distribution.csv'):labels[r['dimension']][r['label']]+=int(r['count'])
    counts=js(E/'summary.json')['counts'];assert sum(labels['claim_type'].values())==counts['claim_annotations']==sum(labels['publisher_stance'].values())
    write(S/'label_distribution_totals.csv',['dimension','label','count','within_dimension_share'],[[d,l,n,n/sum(c.values())] for d,c in sorted(labels.items()) for l,n in c.most_common()])
    topic={r['representation']:r for r in read(E/'topic_metrics.csv')};a1=topic['BGE_full'];b1=topic['BGE_128_baseline'];assert a1['documents']==b1['documents']=='2242'
    specs=[('Documents','documents',N),('Topics','topics',N),('C_v','c_v',lambda v:f'{float(v):.4f}'),('C_NPMI','c_npmi',lambda v:f'{float(v):.4f}'),('Topic diversity','topic_diversity',dec),('Outlier ratio','outlier_ratio',pct)]
    add('table_03_topics','Table 3. Exploratory BERTopic results on the annotated subset.', ['Metric','BGE-M3 full text','BGE-M3 128 tokens'],[[title,fmt(a1[k]),fmt(b1[k])] for title,k,fmt in specs],'Same 2,242 articles; HDBSCAN minimum cluster size 30. Single seed; lexical preprocessing limitations. The baseline uses BGE-M3, not the earlier MiniLM model.')
    # Human agreement and reference coverage; no pooled semantic accuracy.
    human=js(H/'summary.json');assert human['instances']==200 and human['evaluators']==2 and human['key_supplied']
    ordinal={(r['scope'],r['criterion']):r for r in read(H/'ordinal_agreement.csv') if r['group']=='all'}
    hr=[]
    for k,title in CRITERIA.items():
        f,w=ordinal['focus_scores',k],ordinal['whole_scores',k];hr.append([title,N(f['n']),pct(f['agreement']),dec(f['kappa']),N(w['n']),pct(w['agreement']),dec(w['kappa'])])
    add('table_04_human_agreement','Table 4. Human agreement for focal claims and complete outputs.', ['Criterion','Focal n','Focal agree.','Focal κ','Whole n','Whole agree.','Whole κ'],hr,'Linear-weighted Cohen’s κ for ordinal 0/1/2 ratings. N/A excluded pairwise; — denotes undefined κ. The 200 outputs originate from 25 articles.')
    mrows={(r['evaluator'],r['model']):r for r in read(H/'human_model.csv')};ev=sorted({k[0] for k in mrows});assert len(ev)==2
    rows=[]
    for m in MODELS:
        u,v=[mrows[e,m] for e in ev];assert u['claims']==v['claims'] and u['outputs']==v['outputs']=='50' and u['valid_outputs']==v['valid_outputs']
        rows.append([MODELS[m],N(u['claims']),f'{u["valid_outputs"]}/50',pct(u['mean_coverage']),pct(v['mean_coverage']),pct(u['mean_strict_coverage']),pct(v['mean_strict_coverage'])])
    add('table_05_human_coverage','Table 5. Evaluator-specific reference coverage by model.', ['Model','Claims','Valid outputs','E01 lenient','E02 lenient','E01 strict','E02 strict'],rows,'Mean of 50 output-level coverage ratios per model. Lenient = correct or partial matches; strict = correct only. Includes recoverable claims from invalid outputs; not adjudicated recall.')
    fact=next(r for r in read(H/'factual_verdict_agreement.csv') if r['group']=='all');cs=next(r for r in read(H/'claim_status_agreement.csv') if r['group']=='all');conf=read(H/'confusion_counts.csv')
    verdicts=['supported','refuted','misleading','insufficient_evidence','not_checkable'];rows=[]
    for v in verdicts:rows.append([v.replace('_',' ').capitalize(),N(fact['e01_'+v] or 0),N(fact['e02_'+v] or 0),N(sum(int(r['count']) for r in conf if r['metric']=='factual_verdict' and r['e01']==r['e02']==v))])
    rows.append(['Total',N(fact['n']),N(fact['n']),N(round(float(fact['agreement'])*int(fact['n'])))])
    add('table_06_factual_verdicts','Table 6. Human focal-claim factual verdicts.', ['Verdict','E01','E02','Exact agreement'],rows,f'Nominal Cohen’s κ = {dec(fact["kappa"])}; exact agreement {pct(fact["agreement"])}. Verdicts are evaluator-reported, not independently adjudicated or necessarily matched to published fact-checks.')
    # Human individual claim status: plot separate raters rather than pool.
    statuses=['correct','partial','incorrect'];style=[('#454545',''),('#c7c7c7','///'),('#ffffff','xx')];nn=int(cs['n']);assert nn==human['annotation_records'];fig,ax=plt.subplots(figsize=(6.3,1.85),layout='constrained')
    for j,e in enumerate(['e01','e02']):
        start=0
        for k,(s,(colour,hatch)) in enumerate(zip(statuses,style)):
            count=int(cs[e+'_'+s]);val=100*count/nn
            ax.barh(j,val,left=start,height=.48,color=colour,hatch=hatch,edgecolor='black',linewidth=.6,label=s.capitalize() if j==0 else None)
            ax.text(start+val/2,j,f'{val:.1f}%',ha='center',va='center',fontsize=8,color='white' if k==0 else 'black',bbox=dict(facecolor='white',edgecolor='none',pad=.4) if k>0 else None);start+=val
        assert math.isclose(start,100)
    ax.set_yticks([0,1],['E01','E02']);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Claim records (%)');ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{int(x)}%'));ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False,fontsize=8);ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    save(fig,F,'figure_02_claim_review_status')
    write(S/'claim_status_counts.csv',['evaluator','correct','partial','incorrect','total'],[[e.upper(),*[cs[e+'_'+s] for s in statuses],nn] for e in ['e01','e02']])
    # Provide source-anchored numerical ledger; figures and tables need no GPU.
    valid_context=[r for r in read(E/'context_coverage.csv') if r['status']=='valid'];assert len(valid_context)==counts['valid_claim_tasks_all'];assert all(float(r['context_coverage'])==1. for r in valid_context)
    cv=read(E/'coverage.csv');planned=sum(int(r['planned_db_rows']) for r in cv if r['cohort']=='eligible');started=sum(int(r['started_task_rows']) for r in cv if r['cohort']=='eligible');calls=sum(int(r['calls']) for r in read(E/'attempt_diagnostics.csv') if r['stage']=='claim')
    no_period=sum(int(r['publications']) for r in collection if r['source_file']=='ro_mainstream_no_period.jsonl')
    fact_domains={r['domain']:int(r['publications']) for r in domain if r['source_group']=='factcheck'}
    metadata=js(E/'model_metadata.json');quant={k:{'quantisation':v['details']['quantization_level'],'format':v['details']['format'],'digest':v.get('digest')} for k,v in metadata.items()};assert all(x['quantisation']=='Q4_K_M' for x in quant.values())
    sample=read(E/'article_source_year.csv');sample_n=sum(int(r['articles']) for r in sample);assert sample_n==counts['articles'];sample_general=sum(int(r['articles']) for r in sample if r['source_group']=='news_mainstream');sample_dated=sum(int(r['articles']) for r in sample if r['source_year']);audit=js(E/'input_audit.json');canonical=sum(int(r['records']) for r in read(C/'corpus_audit.csv'))
    ledger={'corpus':{'raw_captures_reported_in_original_pdf':4873633,'publications':total,'canonical_records':canonical,'domains':len({r['domain'] for r in domain}),'editorial_categories':len(src),'with_year':dated,'missing_year':missing,'no_period_collection':no_period,'missing_year_from_no_period_share':no_period/missing,'year_availability_excluding_no_period':dated/(total-no_period),'general_interest_medians':{k:main[0][k] for k in ('median_all_chars','median_dated_chars','median_undated_chars')},'factcheck_domain_counts':fact_domains},'annotation':{'planned_claim_tasks':planned,'started_claim_tasks':started,'claim_calls':calls,'balanced_valid':sum(r['one']+r['few'] for r in calc.values()),'balanced_one_valid':sum(r['one'] for r in calc.values()),'balanced_few_valid':sum(r['few'] for r in calc.values()),'annotated_sample_general_interest':sample_general,'annotated_sample_specialised_other':sample_n-sample_general,'annotated_sample_with_year':sample_dated,'annotated_sample_missing_year':sample_n-sample_dated,**counts,'audit':audit,'valid_context_modes':dict(Counter(r['context_mode'] for r in valid_context)),'claim_types':dict(labels['claim_type']),'publisher_stance':dict(labels['publisher_stance']),'checkworthiness':dict(labels['checkworthiness_level']),'model_metadata':quant},'human':human,'claim_status':cs,'factual_verdict':fact,'model_overlap_prompt':read(H/'model_overlap_prompt.csv'),'notes':['Raw capture total is reported in the submitted PDF; raw crawl files not supplied locally.','Counts from different units are kept separate.','No automatic fact-check verification or narrative synthesis is performed.']}
    (out/'paper_numbers.json').write_text(json.dumps(ledger,indent=2,ensure_ascii=False),encoding='utf-8')
    word_tables(tables,out/'RoDNaC_Paper_Tables.docx')
    (out/'captions.txt').write_text('\n\n'.join([c+'\n'+n for _,c,_,_,n in tables]+['Figure 1. Annual distribution of RoDNaC publications with available year metadata, by editorial source group (n = 1,005,323; 2026 is an incomplete year).','Figure 2. Individual claim-review outcomes for each human evaluator (4,347 claim records per evaluator, including recoverable records from structurally invalid outputs).']),encoding='utf-8')
    # Empty evidence template: no invented matches or verdicts.
    path=S/'published_factcheck_alignment_TEMPLATE.csv'
    if not path.exists():write(path,['publication_id','rodnac_url','claim_ro','factcheck_url','published_claim_ro','original_verdict','mapped_verdict','evidence_excerpt','date_checked','human_match_decision','reviewer_notes'],[])
    print('OK:',out,'—',len(tables),'tables, 2 figures; ledger and supplementary CSVs.')
if __name__=='__main__':main()
