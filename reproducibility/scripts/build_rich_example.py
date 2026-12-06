"""Export an unchanged claim record and a compact Word/TSV illustration."""
import argparse
import csv
import json
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

DEFAULT_TASK = '6e364a0b64e5412038a931e9ddde544a'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('private/rich_annotation_examples.json'))
    p.add_argument('--out', type=Path, default=Path('output/annotation_example_rich'))
    p.add_argument('--task-id', default=DEFAULT_TASK)
    p.add_argument('--claim-index', type=int, default=5)
    args = p.parse_args()
    records = json.loads(args.input.read_text(encoding='utf-8-sig'))
    matches = [c for c in records if c['task_id']==args.task_id and c['claim_index']==args.claim_index]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one matching claim; found {len(matches)}')
    c = matches[0]
    if c['output_status'] != 'valid' or not c['exact_spans']:
        raise ValueError('Selected record is not marked structurally valid with exact spans')
    if not all(c.get(k) for k in ('speaker','entities','entity_framing','potential_markers')):
        raise ValueError('Selected record lacks a required field')
    if c['evidence_end']-c['evidence_start'] != len(c['evidence_quote']):
        raise ValueError('Evidence length does not match offset interval')
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'annotation_example_rich.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    model_names = {'gemma4:e4b':'Gemma 4 E4B','qwen3:8b':'Qwen3 8B','llama3.1:8b':'Llama 3.1 8B','ministral-3:8b':'Ministral 3 8B'}
    rows = [
        ('Model / prompting', model_names.get(c['model'],c['model'])+' / '+c['variant'].replace('_','-')),
        ('Normalised claim',c['normalised_claim_ro']),
        ('Evidence quotation',c['evidence_quote']),
        ('Evidence offsets',f"[{c['evidence_start']}, {c['evidence_end']})"),
        ('Claim type / stance',c['claim_type']+' / '+c['publisher_stance']),
        ('Checkability / checkworthiness',str(c['checkability']).lower()+' / '+c['checkworthiness_level']),
        ('Checkworthiness rationale',c['checkworthiness_rationale_ro']),
        ('Speaker / entities',c['speaker']+' / '+ '; '.join(c['entities'])),
        ('Entity framing', '; '.join(f"{r['entity_mention']}: {r['main_role']} > {', '.join(r['fine_grained_roles'])}" for r in c['entity_framing'])),
        ('Potential markers', ', '.join(c['potential_markers'])),
        ('Structural validity', c['output_status']),
    ]
    with (args.out/'annotation_example_rich.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f,delimiter='\t').writerows([('Field','Recorded value'),*rows])
    d=Document(); s=d.sections[0]; s.page_width=Cm(21); s.page_height=Cm(29.7)
    s.left_margin=s.right_margin=s.top_margin=s.bottom_margin=Cm(2.5)
    st=d.styles['Normal']; st.font.name='Times New Roman'; st.font.size=Pt(11)
    st.paragraph_format.space_after=Pt(0); st.paragraph_format.line_spacing=1.05
    cap=d.add_paragraph('Table 2. Illustrative structured claim annotation produced by the RoDNaC pipeline.')
    cap.alignment=WD_ALIGN_PARAGRAPH.CENTER; cap.paragraph_format.space_after=Pt(6); cap.paragraph_format.keep_with_next=True
    t=d.add_table(rows=0,cols=2); t.style='Table Grid'; t.autofit=False
    t.columns[0].width=Cm(4.5); t.columns[1].width=Cm(11.5)
    for i,row in enumerate([('Field','Recorded value'),*rows]):
        cells=t.add_row().cells
        for j,(cell,value) in enumerate(zip(cells,row)):
            cell.width=Cm([4.5,11.5][j]); cell.text=value
            for para in cell.paragraphs:
                para.paragraph_format.space_after=Pt(2); para.paragraph_format.space_before=Pt(2)
                for r in para.runs: r.bold=(i==0); r.font.name='Times New Roman'; r.font.size=Pt(11)
        trpr=t.rows[-1]._tr.get_or_add_trPr(); trpr.append(OxmlElement('w:cantSplit'))
        if i==0: trpr.append(OxmlElement('w:tblHeader'))
    note=d.add_paragraph('Note: The labels are model-generated and have not been independently validated for this example. Structural validity does not establish semantic or factual correctness.')
    note.paragraph_format.space_before=Pt(5)
    for r in note.runs: r.font.size=Pt(10)
    d.save(args.out/'annotation_example_rich.docx')
    print('Exported',args.task_id,args.claim_index,'to',args.out)

if __name__=='__main__': main()
