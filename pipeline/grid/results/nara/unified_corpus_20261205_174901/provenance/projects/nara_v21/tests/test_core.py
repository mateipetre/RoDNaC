import unittest, tempfile, json, time
from pathlib import Path
from collections import Counter
from unittest.mock import patch
from nara.core import Store,split_text,covered,digest,VARIANTS
from nara.prompts import EXAMPLES,render,SCHEMAS
from nara.backend import validate_result,Backend
from nara.run import stage_run
from nara.resources import ROLES
TAX={'entity_roles':ROLES,'narratives':['URW: Example: Example'],'hierarchy':{}}
class Core(unittest.TestCase):
    def test_unicode_no_truncation(self):
        s=('Știre cu diacritice și emoji 😀. O propoziție mai lungă!\n'*200)+'FINAL!'
        c=split_text(s,1000,50);self.assertEqual(covered(c,len(s)),len(s));self.assertEqual(c[-1]['text'][-6:],'FINAL!');self.assertTrue(all(len(x['text'].encode())<=1000 and s[x['start']:x['end']]==x['text'] for x in c))
    def test_examples_all_schema(self):
        for stage,examples in EXAMPLES.items():
            self.assertEqual(len(examples),5)
            for e in examples: validate_result(stage,e['output'],e['input'],TAX)
    def test_reject_bad_quote(self):
        e=EXAMPLES['claim'][0]; x=json.loads(json.dumps(e['output']));x['claims'][0]['evidence_quote']='invented'
        with self.assertRaises(ValueError):validate_result('claim',x,e['input'],TAX)
    def test_reject_unknown_role(self):
        e=EXAMPLES['claim'][0]; x=json.loads(json.dumps(e['output']));t=e['input']['text'];x['claims'][0]['entity_framing']=[{'entity_mention':'orașul','main_role':'Innocent','fine_grained_roles':['Invented'],'evidence_quote':t}]
        with self.assertRaises(ValueError):validate_result('claim',x,e['input'],TAX)
    def test_reject_narrative_with_unrelated_ids(self):
        e=EXAMPLES['narrative'][0];x=json.loads(json.dumps(e['output']));x['narratives'][0]['supporting_claims'][0]['claim_id']='fake'
        with self.assertRaises(ValueError):validate_result('narrative',x,e['input'],TAX)
    def test_reject_narrative_without_three_publications(self):
        e=EXAMPLES['narrative'][0]; p=json.loads(json.dumps(e['input']));p['claims'][2]['publication_id']=p['claims'][0]['publication_id']
        with self.assertRaises(ValueError):validate_result('narrative',e['output'],p,TAX)
    def test_reject_verdict_no_evidence(self):
        with self.assertRaises(ValueError):validate_result('verify',{'veracity_label':'refuted','evidence_ids':[],'rationale_ro':'x'},{'evidence':[]},TAX)
    def test_resume_and_balance(self):
        with tempfile.TemporaryDirectory() as d:
            st=Store(Path(d)/'db');models=['m1','m2','m3','m4'];items=[{'id':str(i),'text':'text'} for i in range(5)]
            st.plan('claim',items,models,2);st.plan('claim',items,models,2);self.assertEqual(len(st.rows('claim')),40);self.assertEqual({x['planned'] for x in st.audit('claim')},{5});st.freeze('x',1)
            with self.assertRaises(RuntimeError):st.freeze('x',2)
            st.finish(st.rows()[0]['id'],'valid',{'claims':[]},None,.5);st.db.close();st=Store(Path(d)/'db');self.assertEqual(Counter(x['status'] for x in st.rows()),{'pending':39,'valid':1});st.db.close()
    def test_balanced_two_lane_scheduler(self):
        class Fake:
            def task(self,row,port,deadline):return 'valid',{'claims':[],'context_coverage':1},None,[],.001
        with tempfile.TemporaryDirectory() as d:
            st=Store(Path(d)/'db'); cfg={'models':['a','b','c','d'],'ports':[1,2],'parallel_requests_per_gpu':2,'max_consecutive_failures':3,'min_valid_rate':.85};st.plan('claim',[{'id':str(i)} for i in range(6)],cfg['models'],2)
            with patch('requests.post'):
                rows=stage_run(st,Fake(),cfg,'claim',time.monotonic()+60,6)
            self.assertEqual(len(rows),48);self.assertEqual({x['valid'] for x in st.audit('claim')},{6});st.db.close()
    def test_circuit_breaker(self):
        class Fake:
            def task(self,row,port,deadline):return 'failed',None,'simulated',[],.001
        with tempfile.TemporaryDirectory() as d:
            st=Store(Path(d)/'db');cfg={'models':['a','b','c','d'],'ports':[1,2],'parallel_requests_per_gpu':1,'max_consecutive_failures':2,'min_valid_rate':.85};st.plan('claim',[{'id':str(i)} for i in range(3)],cfg['models'],3)
            with patch('requests.post'),self.assertRaises(RuntimeError):stage_run(st,Fake(),cfg,'claim',time.monotonic()+60,1)
            self.assertTrue(any(x['status']=='failed' for x in st.rows()));st.db.close()
    def test_prompt_nested_examples(self):
        p={'text':'Știre'};one=render('claim','one_shot',p,TAX);few=render('claim','few_shot',p,TAX);self.assertLess(len(one),len(few));self.assertIn('Știre',one);self.assertIn('Știre',few)
if __name__=='__main__':unittest.main()
