import json, tempfile, time, unittest, copy
from pathlib import Path
from unittest.mock import patch, Mock
from nara.core import *
from nara.resources import ROLES
from nara.backend import Backend, claim_context_plan, prompt_bound, validate_result
from nara.compact import request, decode, fragments, _claim_examples, _narr_examples, PartialResult, prefix_records
from nara.run import stage_run
from nara.report import balanced_attempt_export
from nara.robust import complete_items, quality
TAX={'entity_roles':ROLES,'narratives':['URW: Example: Example']}
CFG=readj(Path(__file__).resolve().parents[1]/'config.nara24.template.json')

class Robust24(unittest.TestCase):
    def test_fragment_and_segmentation_lossless(self):
        t=('Știre cu diacritice. A spus că "da". 😀\n'+'ț'*1000+'\n')*10+'ULTIMUL CARACTER!'
        self.assertEqual(''.join(f['text'] for f in fragments(t)),t)
        segs=claim_context_plan(t,CFG,TAX); self.assertEqual(covered(segs,len(t)),len(t)); self.assertEqual(segs[-1]['end'],len(t))
        for ch in segs:
            self.assertLessEqual(len(ch['text'].encode()),CFG['chunk_bytes']); self.assertEqual(t[ch['start']:ch['end']],ch['text'])
            for v in VARIANTS:self.assertLessEqual(prompt_bound('claim',v,{'text':ch['text']},TAX,CFG)+CFG['output_tokens']['claim'],CFG['context_safety_tokens'])
    def test_claim_examples_roundtrip_and_prompt_count(self):
        from nara.prompts import EXAMPLES
        for i,ex in enumerate(EXAMPLES['claim']):
            p=ex['input']; prompt,schema,ct=request('claim','few_shot',p,TAX,CFG); x=decode('claim',_claim_examples()[i]['output'],p,TAX,schema,ct,validate_result)
            for c in x['claims']: c.pop('_span_start');c.pop('_evidence_start')
            self.assertEqual(x,ex['output'])
        one,_,_=request('claim','one_shot',{'text':'Text real.'},TAX,CFG); few,_,_=request('claim','few_shot',{'text':'Text real.'},TAX,CFG)
        self.assertLess(len(one),len(few)); self.assertIn('Text real.',one)
    def test_duplicate_sentence_exact_selected_offset(self):
        p={'text':'Taxa a crescut. Taxa a crescut.'}; _,schema,ct=request('claim','one_shot',p,TAX,CFG); x=copy.deepcopy(_claim_examples()[0]['output']); x['claims'][0]['s']=x['claims'][0]['e']=['S2','S2']
        out=decode('claim',x,p,TAX,schema,ct,validate_result); c=out['claims'][0]; self.assertEqual(c['_evidence_start'],16);self.assertEqual(p['text'][c['_evidence_start']:],c['evidence_quote'])
    def test_partial_never_valid_and_bad_ids_rejected(self):
        p={'text':'Taxa a crescut.'}; _,schema,ct=request('claim','one_shot',p,TAX,CFG); x=copy.deepcopy(_claim_examples()[0]['output']); bad=copy.deepcopy(x['claims'][0]);bad['e']=['S999','S999'];x['claims'].append(bad)
        with self.assertRaises(PartialResult) as e: decode('claim',x,p,TAX,schema,ct,validate_result)
        self.assertEqual(len(e.exception.result['claims']),1)
    def test_prefix_salvage_only_complete_objects(self):
        x=_claim_examples()[0]['output']; raw='{"claims":['+json.dumps(x['claims'][0])+',{"s":'
        self.assertEqual(prefix_records('claim',raw),x);self.assertIsNone(prefix_records('claim','{"claims":[{"s":'))
    def test_narrative_alias_roundtrip(self):
        from nara.prompts import EXAMPLES
        for i,ex in enumerate(EXAMPLES['narrative']):
            p=ex['input'];_,schema,ct=request('narrative','few_shot',p,TAX,CFG); out=decode('narrative',_narr_examples()[i]['output'],p,TAX,schema,ct,validate_result)
            self.assertEqual(out,ex['output'])
    def test_backend_retry_budget_and_checkpoint(self):
        cfg=copy.deepcopy(CFG);cfg['require_model_gpu']=False; model=cfg['models'][0];p={'text':'Taxa a crescut.'};x=_claim_examples()[0]['output'];responses=[]
        for reason,raw in [('length','{"claims":['),('stop',json.dumps(x))]:
            r=Mock();r.json.return_value={'message':{'content':raw},'done_reason':reason,'prompt_eval_count':1000,'eval_count':100};responses.append(r)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'db';st=Store(path);b=Backend(cfg,TAX,{model:{'capabilities':['thinking']}},path)
            with patch('requests.post',side_effect=responses) as post,patch('time.sleep'):
                out,attempts,err=b.call(1,model,'claim','one_shot',p,'chunk_0',task_id='task')
                self.assertIsNone(err);self.assertEqual([a['status'] for a in attempts],['invalid','valid']);self.assertEqual(post.call_args_list[0].kwargs['json']['options']['num_predict'],3072);self.assertEqual(post.call_args_list[1].kwargs['json']['options']['num_predict'],6144); self.assertFalse(post.call_args_list[0].kwargs['json']['think'])
            with patch('requests.post',side_effect=AssertionError('unexpected inference')):
                replay,_,err=b.call(1,model,'claim','one_shot',p,'chunk_0',task_id='task'); self.assertEqual(replay,out);self.assertIsNone(err)
            st.db.close()
    def test_invalid_outputs_do_not_stop_other_models(self):
        class Fake:
            def task(self,row,port,deadline): return ('invalid',{'claims':[]},'model output invalid',[],.01) if row['model']=='a' else ('valid',{'claims':[],'context_coverage':1},None,[],.01)
        cfg={'models':['a','b','c','d'],'ports':[1,2],'parallel_requests_per_gpu':1,'max_consecutive_failures':2,'min_valid_rate':.85,'robust_production':True}
        with tempfile.TemporaryDirectory() as d:
            st=Store(Path(d)/'db');st.plan('claim',[{'id':str(i)} for i in range(6)],cfg['models'],3)
            with patch('requests.post'): rows=stage_run(st,Fake(),cfg,'claim',time.monotonic()+60,6)
            self.assertEqual(len(rows),48);self.assertEqual(len(complete_items(rows)),6);self.assertEqual(sum(r['status']=='valid' for r in rows),36);self.assertEqual(min(x['valid_rate'] for x in quality(rows,cfg)),0);st.db.close()
    def test_balanced_attempt_export_without_faking_validity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[];text='Articol original.'
            for j in range(25):
                for m in CFG['models']:
                    for v in VARIANTS:
                        i=f'A{j}';rows.append(dict(id=digest([i,m,v]),stage='claim',item=i,model=m,variant=v,status='invalid' if j==0 else 'valid',payload=canonical({'text':text}),result=canonical({'claims':[],'context_coverage':1})))
            self.assertTrue(balanced_attempt_export(rows,CFG,root));pub=readjl(root/'early_human/evaluatori_200_all_attempts.jsonl');self.assertEqual(len(pub),200);self.assertEqual(sum(s['output_status']=='invalid' for s in pub),8);self.assertTrue(all(s['focus_claim'] is None and 'model' not in s and s['original_article_text']==text for s in pub))
    def test_reference_free_orchestration_partial_completion(self):
        from nara.robust import execute_reference_free
        class Fake:
            def task(self,row,port,deadline):
                p=json.loads(row['payload']); text=p['text']; c={'normalised_claim_ro':'Taxa a crescut.','claim_span':text,'evidence_quote':text,'start_offset':0,'end_offset':len(text),'evidence_start':0,'evidence_end':len(text),'publisher_stance':'reports','checkability':True}
                result={'claims':[c],'context_coverage':1,'context_mode':'full_article','context_segments':[{'start':0,'end':len(text),'text_sha256':digest(text),'completed':True}]}
                return ('invalid',result,'simulated model output failure',[],.01) if row['model']=='a' else ('valid',result,None,[],.01)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=copy.deepcopy(CFG);cfg['models']=['a','b','c','d'];cfg['ports']=[1,2];cfg['target_articles']=30;cfg['paths']['output']=str(root);cfg['pilot_articles']=6;cfg['block_size']=6
            articles=[dict(id=str(i),text='Taxa a crescut.',domain='example.invalid',publication_date=None,source_year=2026,url=f'https://example.invalid/{i}') for i in range(30)]
            st=Store(root/'experiment.sqlite')
            with patch('requests.post'),patch('requests.get'),patch('nara.report.export'),patch('nara.data.Encoder'),patch('nara.data.prepare_narratives',return_value=[]),patch('nara.topics.topics',side_effect=RuntimeError('simulated topic failure')):
                execute_reference_free(st,Fake(),cfg,root,articles,time.monotonic()+23*3600)
            result=readj(root/'compute_status.json');self.assertEqual(result['status'],'compute_finished_partial');self.assertEqual(result['closed_claim_articles'],30);self.assertEqual(result['common_valid_claim_articles'],0);self.assertTrue(result['early_human_all_attempts_ready']);self.assertFalse(result['early_human_ready']);self.assertEqual(sum(r['status']=='valid' for r in st.rows('claim')),180);st.db.close()

if __name__=='__main__':unittest.main()
