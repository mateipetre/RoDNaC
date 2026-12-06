import json, tempfile, unittest
from pathlib import Path
from collections import Counter
from nara.core import *
from nara.backend import claim_context_plan,prompt_bound
from nara.resources import ROLES
from nara.prompts import EXAMPLES
from nara.report import early_human_export
TAX={'entity_roles':ROLES,'narratives':['URW: Example: Example']}
CFG=readj(Path(__file__).resolve().parents[1]/'config.json')
class ContextExport(unittest.TestCase):
    def test_short_article_sent_whole(self):
        t='Știrea integrală. Ultima propoziție.'; self.assertEqual(claim_context_plan(t,CFG,TAX),[{'start':0,'end':len(t),'text':t}])
    def test_long_article_all_chars_and_same_budget(self):
        t=('Știre cu diacritice și emoji. 😀\n'*1500)+'ULTIMUL CARACTER!'; c=claim_context_plan(t,CFG,TAX)
        self.assertGreater(len(c),1);self.assertEqual(covered(c,len(t)),len(t));self.assertTrue(c[-1]['text'].endswith('ULTIMUL CARACTER!'))
        for ch in c:
            self.assertEqual(t[ch['start']:ch['end']],ch['text'])
            for v in VARIANTS:self.assertLessEqual(prompt_bound('claim',v,{'text':ch['text']},TAX)+CFG['output_tokens']['claim'],CFG['context_safety_tokens'])
    def test_200_outputs_balanced_and_blinded(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); rows=[]; text=EXAMPLES['claim'][0]['input']['text']; pred=EXAMPLES['claim'][0]['output']['claims'];
            for j in range(25):
                for m in CFG['models']:
                    for v in VARIANTS:
                        i=f'A{j}'; rows.append({'id':digest([i,m,v]),'stage':'claim','item':i,'model':m,'variant':v,'status':'valid','payload':canonical({'id':i,'text':text}),'result':canonical({'claims':pred,'context_coverage':1,'context_mode':'full_article','context_segments':[{'start':0,'end':len(text),'text_sha256':digest(text),'completed':True,'input_tokens':500}]})})
            self.assertFalse(early_human_export(rows[:192],CFG,root));self.assertTrue(early_human_export(rows,CFG,root));
            pub=readjl(root/'early_human/evaluatori_200.jsonl'); priv=readjl(root/'early_human/researcher_key_200.jsonl');self.assertEqual(len(pub),200);self.assertEqual(len(priv),200);self.assertEqual(set(Counter((r['model'],r['variant']) for r in priv).values()),{25});self.assertEqual({r['blind_id'] for r in pub},{r['blind_id'] for r in priv});self.assertTrue(all('model' not in r and 'variant' not in r and r['original_article_text']==text and r['llm_context_segments'][0]['text']==text for r in pub));self.assertTrue(early_human_export(rows[::-1],CFG,root));self.assertEqual(pub,readjl(root/'early_human/evaluatori_200.jsonl'))
if __name__=='__main__':unittest.main()
