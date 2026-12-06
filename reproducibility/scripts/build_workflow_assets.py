"""Generate the paper workflow diagram and a real, human-reviewed annotation example.
Run from RoDNaC_Local_Paper; no model inference, no GPU, no generated claims.
Dependencies: matplotlib, python-docx (already used in the paper package).
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

EXPECTED = '2bba3fbd85752f2251d1c1ddf3168c1bb7140898d7343288bcd5b4ad780dfc5a'
DEFAULT_ID = '12da0aabbc4592124904'


def load_jsonl(path):
    result = {}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            key = item['blind_id']
            if key in result:
                raise ValueError(f'Duplicate identifier in {path.name}: {key}')
            result[key] = item
    return result


def diagram(numbers, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from matplotlib import rcParams
    rcParams.update({'font.family': 'DejaVu Serif', 'svg.fonttype': 'path',
                     'font.size': 8.5, 'figure.facecolor': 'white'})
    c, a, h = (numbers[k] for k in ('corpus', 'annotation', 'human'))
    fig, ax = plt.subplots(figsize=(16/2.54, 8.5/2.54))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    def box(x, y, w, height, title, body, shade='#ffffff'):
        ax.add_patch(FancyBboxPatch((x, y), w, height,
                     boxstyle='round,pad=0.005,rounding_size=0.013',
                     facecolor=shade, edgecolor='#303030', linewidth=.85))
        ax.text(x+w/2, y+height-.028, title, ha='center', va='top',
                fontsize=9, weight='bold', color='#171717')
        ax.text(x+w/2, y+height-.088, body, ha='center', va='top',
                fontsize=8.2, linespacing=1.27, color='#222222')

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
                      mutation_scale=10, lw=.85, color='#444444',
                      shrinkA=0, shrinkB=0))

    x1, x2, x3, w = .016, .356, .696, .288
    y1, y2, y3, ht = .708, .373, .038, .258
    wide = x2+w-x1
    box(x1,y1,w,ht,'1  Corpus construction',
        f'Common Crawl acquisition\n{c["publications"]:,} publications\n{c["canonical_records"]:,} canonical texts\nSource provenance retained', '#f4f4f4')
    box(x2,y1,w,ht,'2  Sampling & context',
        f'{a["article_manifest"]:,} planned articles\nSource and year strata\nShared text segmentation\nNumbered source fragments', '#f4f4f4')
    box(x3,y1,w,ht,'3  LLM annotation',
        '4 models × 2 prompts\nOne-shot / few-shot\nCompact JSON and span IDs\nRetries and task logging', '#f4f4f4')
    arrow((x1+w+.009,y1+ht/2),(x2-.010,y1+ht/2))
    arrow((x2+w+.009,y1+ht/2),(x3-.010,y1+ht/2))

    box(x3,y2,w,ht,'4  Decode & validate',
        'Reconstruct exact excerpts\nCheck schema, offsets, roles\nCheck segment coverage\nRetain all task outcomes', '#f4f4f4')
    arrow((x3+w/2,y1-.008),(x3+w/2,y2+ht+.010))
    box(x1,y2,wide,ht,'5  Consolidated annotation outputs',
        f'Valid outputs → deduplication and audit\n{a["audit"]["included_claims"]:,} deduplicated claim records\nRecoverable invalid claims kept separately\nArticle-level outputs retained', '#e9e9e9')
    arrow((x3-.010,y2+ht/2),(x1+wide+.009,y2+ht/2))

    box(x3,y3,w,ht,'6a  Structural evaluation',
        f'{a["closed_articles"]:,} matched articles\n8 conditions per article\nPaired prompting tests\nMcNemar / Holm correction')
    box(x1,y3,wide,ht,'6b  Human evaluation',
        f'{h["articles"]} articles / {h["instances"]} annotation outputs\nValid and recoverable invalid outputs\n{h["evaluators"]} independent blinded evaluators\nSemantic quality, coverage and agreement')
    # Structural comparisons use terminal task outcomes, not deduplicated claims.
    arrow((x3+w/2,y2-.008),(x3+w/2,y3+ht+.010))
    # Human evaluation uses article-level outputs retained before claim deduplication.
    arrow((x1+wide/2,y2-.008),(x1+wide/2,y3+ht+.010))
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ('svg','png'):
        fig.savefig(folder/f'workflow_rodnac.{suffix}',dpi=400,facecolor='white')
    plt.close(fig)


def extract_example(args):
    paths = [args.input,args.e01,args.e02,args.key]
    digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise ValueError('Wrong input dataset (SHA-256 mismatch). Use the 2bba3fbd8575 set.')
    inputs,e1,e2,key = map(load_jsonl,paths)
    if not (set(inputs)==set(e1)==set(e2)==set(key)):
        raise ValueError('Input, review and key identifiers differ')
    i = args.blind_id
    r, k, v1, v2 = inputs[i], key[i], e1[i], e2[i]
    for ev in (v1,v2):
        if ev['dataset_fingerprint'] != 'sha256:'+digest or not ev['completed']:
            raise ValueError('Wrong or incomplete human evaluation')
        if ev['publication_id'] != r['publication_id'] or ev['focus_claim_index'] != r['focus_claim_index']:
            raise ValueError('Claim mismatch')
    idx=r['focus_claim_index']; c=r['focus_claim']; text=r['original_article_text']
    if k['publication_id']!=r['publication_id'] or k['status']!=r['output_status']:
        raise ValueError('Key mismatch')
    if r['annotation'][idx] != c:
        raise ValueError('Focal claim differs from indexed annotation')
    for s,e,field in [('start_offset','end_offset','claim_span'),('evidence_start','evidence_end','evidence_quote')]:
        if text[c[s]:c[e]] != c[field]: raise ValueError('Source offset validation failed')
    scores=[]; reviews=[]; verdicts=[]
    for ev in (v1,v2):
        e=ev['evaluation']; scores.append(e['focus_scores'])
        reviews.append(next(x['status'] for x in e['claim_reviews'] if x['claim_index']==idx))
        verdicts.append(next((x['verdict'] for x in e['factcheck_results'] if x['claim_index']==idx),'not recorded'))
    if r['output_status'] != 'valid' or reviews != ['correct','correct'] or any(s.get(f)!=2 for s in scores for f in ('claim_correctness','normalisation','evidence_grounding','stance_correctness','checkworthiness')):
        raise ValueError('Example must be valid and receive both correct judgements and scores of 2 on core criteria')
    return {'publication_id':r['publication_id'],'article_url':r['article_url'],
            'model':k['model'],'variant':k['variant'],'task_id':k['task_id'],
            'output_status':r['output_status'],'context_coverage':r['context_coverage'],
            'claim_index':idx,'annotation':c,'human_claim_status':reviews,
            'human_focal_scores':scores,'human_factual_verdicts_as_recorded':verdicts,
            'input_sha256':digest,
            'note':'Illustrative selected case, not a representative sample. Human factual verdicts are as recorded, not independently verified. Not a published fact-check alignment.'}


def display_rows(example):
    c=example['annotation']; domain=urlparse(example['article_url']).netloc.removeprefix('www.')
    vals=lambda x: json.dumps(x,ensure_ascii=False) if x else '[]'
    yes=lambda x:'true' if x else 'false'
    return [
        ('Source / configuration',f'{domain} | {example["model"]} | {example["variant"].replace("_","-")}'),
        ('Normalised claim (RO)',c['normalised_claim_ro']),
        ('Evidence quotation (RO)',c['evidence_quote']),
        ('Evidence offsets',f'[{c["evidence_start"]}, {c["evidence_end"]}) (characters)'),
        ('Type / publisher stance',f'{c["claim_type"]} / {c["publisher_stance"]}'),
        ('Checkability / checkworthiness',f'{yes(c["checkability"])} / {c["checkworthiness_level"]}; check_worthy: {yes(c["check_worthy"])}'),
        ('Speaker / entities',f'{c["speaker"]} / {vals(c["entities"])}'),
        ('Entity framing / markers',f'{vals(c["entity_framing"])} / {vals(c["potential_markers"])}'),
        ('Output / human claim review',f'{example["output_status"]} / {"; ".join(example["human_claim_status"])}')]


def save_example(example, output):
    import docx
    from docx.shared import Cm, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    output.mkdir(parents=True,exist_ok=True)
    (output/'annotation_example.json').write_text(json.dumps(example,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    rows=display_rows(example)
    with (output/'annotation_example.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter='\t'); writer.writerow(['Field','Recorded value']); writer.writerows(rows)
    d=docx.Document(); sec=d.sections[0];sec.page_width=Cm(21);sec.page_height=Cm(29.7)
    sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Cm(2.5)
    style=d.styles['Normal'];style.font.name='Times New Roman';style.font.size=Pt(11)
    style.paragraph_format.space_after=Pt(0);style.paragraph_format.line_spacing=1.05
    p=d.add_paragraph('Illustrative claim-level annotation (selected human-reviewed output).')
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(6)
    table=d.add_table(rows=0,cols=2); table.style='Table Grid';table.autofit=False
    table.columns[0].width=Cm(4.5);table.columns[1].width=Cm(11.5)
    for index,(field,value) in enumerate([('Field','Recorded value')]+rows):
        cells=table.add_row().cells
        for j,(cell,val) in enumerate(zip(cells,(field,value))):
            cell.width=Cm(4.5 if j==0 else 11.5);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(2);p.paragraph_format.space_before=Pt(2)
            run=p.add_run(val);run.bold=index==0
            if index==0:
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E9E9E9');cell._tc.get_or_add_tcPr().append(sh)
        trpr=table.rows[-1]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
    p=d.add_paragraph('Note: The source quotation and model output are reproduced unchanged. [] denotes an empty list. Both evaluators rated the focal claim correct; this selected example is not representative and does not constitute a published fact-check alignment.')
    p.paragraph_format.space_before=Pt(5);p.runs[0].font.size=Pt(10)
    p=d.add_paragraph('Source URL: '+example['article_url']);p.runs[0].font.size=Pt(10)
    d.save(output/'annotation_example.docx')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--numbers',type=Path,default=Path('output/paper_numbers.json'))
    p.add_argument('--input',type=Path,default=Path('private/input.jsonl'))
    p.add_argument('--e01',type=Path,default=Path('private/E01.jsonl'))
    p.add_argument('--e02',type=Path,default=Path('private/E02.jsonl'))
    p.add_argument('--key',type=Path,default=Path('private/key.jsonl'))
    p.add_argument('--out',type=Path,default=Path('output'))
    p.add_argument('--blind-id',default=DEFAULT_ID,help='Select a different real focal claim; the same validation rules apply.')
    p.add_argument('--only',choices=('all','workflow','example'),default='all')
    a=p.parse_args()
    if a.only in ('all','workflow'):
        diagram(json.loads(a.numbers.read_text(encoding='utf-8-sig')),a.out/'figures')
        print('Workflow written to',a.out/'figures')
    if a.only in ('all','example'):
        ex=extract_example(a); save_example(ex,a.out/'annotation_example')
        print('Verified example written to',a.out/'annotation_example')

if __name__=='__main__':main()
