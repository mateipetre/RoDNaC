import json, tempfile, unittest, os, sqlite3, types, sys, time
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
import nara25 as n

class MultiGPU(unittest.TestCase):
    def test_overlap_all_keys(self):
        for field in ('id','url','text_hash'):
            k=n.Keys(); a={'id':'a','url':'u#x','text_hash':'h'}; k.add([a]); b={'id':'b','url':'v','text_hash':'g'}; b[field]=a[field]
            with self.assertRaises(ValueError): k.add([b])
    def test_url_fragments(self):
        k=n.Keys(); k.add([{'id':'a','url':'u#one','text_hash':'h'}]);
        with self.assertRaises(ValueError): k.add([{'id':'b','url':'u#two','text_hash':'g'}])
    def test_order_balanced_reproducible(self):
        pool=[{'id':str(i),'source_type':'general_interest' if i%2 else 'specialised_and_other'} for i in range(100)]
        cfg={'seed':42,'target_articles':30,'min_articles':30}; a=n.select_order(pool,cfg); self.assertEqual(a,n.select_order(pool,cfg)); self.assertEqual(len(a),30); self.assertEqual(sum(r['source_type']=='general_interest' for r in a),15); self.assertNotIn('sampling_stratum',pool[0]); self.assertTrue(all(x['factcheck_candidates']==[] for x in a))
    def test_ports_unique(self): self.assertEqual(len(set(n.choose_ports(8))),8)
    def test_atomic_registry_and_reservations(self):
        with tempfile.TemporaryDirectory() as d:
            ws=Path(d); base=ws/'base'; (base/'input').mkdir(parents=True); (base/'nara').mkdir(); (ws/'registry').mkdir(); (ws/'batches').mkdir(); (base/'.venv').mkdir(); (base/'input/articles.parquet').touch(); (base/'input/taxonomy.json').write_text('{}'); old={'id':'old','url':'oldurl','text_hash':'oldhash'}; n.jl(base/'input/prior_pool_exclusions.jsonl',[old]); cfg={'models':['a','b','c','d'],'seed':42,'target_articles':300,'min_articles':30,'paths':{}}; n.write(base/'config.nara24.template.json',cfg); n.write(ws/'workspace.json',{'prior':[{'job_id':'1','run':'old'}],'baseline_sha256':n.sha((base/'input/prior_pool_exclusions.jsonl').read_bytes()),'template_sha256':n.sha((base/'config.nara24.template.json').read_bytes()),'code_sha256':{},'expected_digests':{'a':'d'}})
            batch=ws/'batches/batch_x'; batch.mkdir(); n.write(batch/'plan.json',{'job_id':'2','target':30})
            def fake(c,f):
                old={x['id'] for x in n.lines(c['paths']['prior_pool_exclusions'])}; return [dict(id=str(i),url='u'+str(i),text_hash='h'+str(i),source_type='general_interest' if i%2 else 'specialised_and_other') for i in range(100) if str(i) not in old][:40]
            with n.lock(ws/'registry.lock'): a=n.make_worker(ws,batch,1,[1,2],0,fake)
            with n.lock(ws/'registry.lock'): b=n.make_worker(ws,batch,2,[3,4],0,fake)
            k,rec=n.reservations(ws); self.assertEqual(len(k),81); self.assertEqual(len(rec),2); self.assertFalse({x['id'] for x in n.lines(a/'run/pool.jsonl')}&{x['id'] for x in n.lines(b/'run/pool.jsonl')}); self.assertEqual(n.read(b/'run/config.json')['target_articles'],30)
            self.assertEqual(n.read(b/'run/config.json')['claim_stage_hours'],20)
            p=next((ws/'registry').glob('*.json')); x=n.read(p); x['keys'][0]['id']='tampered'; n.write(p,x)
            with self.assertRaises(ValueError): n.reservations(ws)
    def test_guard_does_not_change_existing(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.py'; p.write_text('x=1\n');
            with self.assertRaises(RuntimeError): n.replace_once(p,'missing','x=2')
            self.assertEqual(p.read_text(),'x=1\n')
    def test_auto_gpu_count(self):
        with patch('subprocess.check_output',return_value='NodeName=wn03 State=MIXED CfgTRES=cpu=224,gres/gpu=8 AllocTRES=cpu=64,gres/gpu=3'):
            self.assertEqual(n.available_gpus('wn03'),5)
        with patch('subprocess.check_output',return_value='State=IDLE+DRAIN CfgTRES=gres/gpu=8 AllocTRES=gres/gpu=0'):
            with self.assertRaises(RuntimeError): n.available_gpus('wn03')
    def test_isolated_steps_and_worker_failure(self):
        with tempfile.TemporaryDirectory() as d:
            ws=Path(d); batch=ws/'batches/batch_x'; batch.mkdir(parents=True); (ws/'models/manifests').mkdir(parents=True)
            n.write(batch/'plan.json',dict(gpus=8,workers=4,target=600,ollama_models=str(ws/'models'),job_id=None))
            commands=[]
            def fake_worker(ws,batch,i,ports,start):
                w=batch/f'worker_{i:02d}'; (w/'run').mkdir(parents=True); n.write(w/'run/compute_status.json',{'status':'incomplete' if i==2 else 'compute_finished_partial'}); return w
            class Process:
                def __init__(self,cmd,env,**kwargs): commands.append((cmd,env)); self.code=1 if env['NARA_WORKER_DIR'].endswith('02') else 0
                def wait(self): return self.code
            with patch.dict(os.environ,{'SLURM_JOB_ID':'123','SLURM_JOB_PARTITION':'dgxh100','NARA_JOB_START':str(int(time.time()))}),patch('nara25.check_workspace',return_value={}),patch('nara25.make_worker',side_effect=fake_worker),patch('shutil.which',return_value='/bin/ollama'),patch('subprocess.Popen',side_effect=Process):
                self.assertEqual(n.run_batch(Namespace(workspace=str(ws),batch=str(batch))),1)
            self.assertEqual(len(commands),4); self.assertTrue(all('--gres=gpu:2' in c and '--exact' in c for c,_ in commands)); self.assertEqual(len({e['NARA_WORKER_DIR'] for _,e in commands}),4); self.assertEqual(n.read(batch/'batch_summary.json')['finished_workers'],3)
    def test_collect_complete_and_partial(self):
        with tempfile.TemporaryDirectory() as d:
            ws=Path(d); (ws/'base').mkdir(); run=ws/'run'; run.mkdir(); models={m:'digest_'+m for m in 'abcd'}
            n.write(run/'compute_status.json',{'status':'compute_finished_partial'}); n.write(run/'model_metadata.json',{m:{'digest':v} for m,v in models.items()}); n.jl(run/'pool.jsonl',[{'id':'x'},{'id':'y'}]); n.jl(run/'article_order.jsonl',[{'id':'x'},{'id':'y'}]); p={'job_id':'1','run':str(run),'pool_sha256':n.sha((run/'pool.jsonl').read_bytes()),'order_sha256':n.sha((run/'article_order.jsonl').read_bytes())}; w={'prior':[p],'expected_digests':models}
            with sqlite3.connect(run/'experiment.sqlite') as db:
                db.execute('CREATE TABLE tasks(id TEXT,stage TEXT,item TEXT,model TEXT,variant TEXT,status TEXT)')
                for item in ['x','y']:
                    for m in models:
                        for v in n.VARIANTS:
                            db.execute('INSERT INTO tasks VALUES(?,?,?,?,?,?)',(item+m+v,'claim',item,m,v,'pending' if item=='y' and m=='a' else 'valid' if m!='a' else 'invalid'))
            fake=types.ModuleType('nara.data'); fake.claims_from=lambda rows:[{'id':'claim_x'}]
            with patch('nara25.check_workspace',return_value=w),patch('nara25.reservations',return_value=(None,[])),patch('subprocess.check_output',return_value=''),patch.dict(sys.modules,{'nara':types.ModuleType('nara'),'nara.data':fake}):
                n.collect(Namespace(workspace=str(ws),dest=str(ws/'merged')))
            self.assertEqual(len(n.lines(ws/'merged/closed_claim_tasks.jsonl')),8); self.assertEqual(len(n.lines(ws/'merged/all_terminal_claim_tasks.jsonl')),14); self.assertEqual(len(n.lines(ws/'merged/claims.jsonl')),1); self.assertEqual(n.read(ws/'merged/summary.json')['closed_articles'],1)
if __name__=='__main__': unittest.main()
