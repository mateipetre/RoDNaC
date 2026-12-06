"""Read-only monitor; tolerates pending job, incomplete DB, and concurrent writes."""
import argparse, json, sqlite3, datetime, subprocess
from pathlib import Path
from collections import Counter

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run'); a=ap.parse_args()
    path=Path(a.run or Path('.nara24_latest').read_text().strip())
    print(datetime.datetime.now().isoformat(timespec='seconds'), path)
    job=path/'job_id.txt'
    if job.exists():
        jid=job.read_text().strip()
        try:
            p=subprocess.run(['squeue','-j',jid,'-h','-o','%i %a %T %M %l %R'],capture_output=True,text=True,timeout=4)
            print('SLURM:',p.stdout.strip() or f'{jid}: not in queue; check sacct')
        except (OSError,subprocess.TimeoutExpired): print('SLURM status unavailable')
    status=path/'compute_status.json'
    if status.exists():
        try:
            state=json.loads(status.read_text()); print('STATUS:',state.get('status'))
            if state.get('issues'): print('QUALITY / STAGE WARNINGS:',len(state['issues']))
            if state.get('error'): print('ERROR:',state['error'])
        except (OSError,ValueError): pass
    # NARA24 reference-free production v2.3
    config=path/'config.json'
    if config.exists():
        try:
            c=json.loads(config.read_text())
            if c.get('external_factchecks') is False: print('EXTERNAL VERIFICATION: disabled / not assessed')
            if c.get('production_smoke') is False and not (path/'smoke_results.jsonl').exists(): print('PRODUCTION SMOKE: skipped by config')
        except (OSError,ValueError): pass
    sm=path/'smoke_results.jsonl'
    if sm.exists():
        try:
            rows=[json.loads(s) for s in sm.read_text().splitlines() if s.strip()]; print('SMOKE:',len(rows),'/32 completed; PASS:',sum(bool(r['semantic_canary_pass'] and r['gpu_resident']) for r in rows))
        except (OSError,ValueError): pass
    early=path/'early_human/evaluatori_200.jsonl'
    print('EARLY HUMAN (all valid nonempty):',sum(1 for _ in early.open()) if early.exists() else 'not ready','/200')
    all_attempts=path/'early_human/evaluatori_200_all_attempts.jsonl'
    print('EARLY HUMAN (all outcomes, separate):',sum(1 for _ in all_attempts.open()) if all_attempts.exists() else 'not ready','/200')
    dbpath=path/'experiment.sqlite'
    if dbpath.exists():
        try:
            with sqlite3.connect(f'file:{dbpath.resolve()}?mode=ro',uri=True,timeout=3) as db:
                rows=db.execute("SELECT stage,model,variant,count(*),sum(status='valid'),sum(status='invalid'),sum(status='failed'),sum(status='pending'),sum(status='pending' AND started_count>0),round(avg(CASE WHEN status='valid' THEN seconds END),1) FROM tasks GROUP BY 1,2,3 ORDER BY 1,2,3").fetchall()
                print(f'{"STAGE":10} {"MODEL":20} {"PROMPT":10} {"PLAN":>6} {"OK":>6} {"INV":>5} {"FAIL":>5} {"PEND":>6} {"ACTIVE*":>7} {"AVG s":>7}')
                for s,m,v,n,ok,inv,fail,pend,started,avg in rows: print(f'{s:10} {m:20} {v:10} {n:6} {ok:6} {inv:5} {fail:5} {pend:6} {started:7} {str(avg):>7}')
                print('* ACTIVE = pending tasks previously started, including interrupted calls.')
                print('All-eight valid items by stage:')
                for row in db.execute("SELECT stage,count(*) FROM (SELECT stage,item FROM tasks GROUP BY stage,item HAVING count(*)=8 AND sum(status='valid')=8) GROUP BY stage"): print(*row)
                print('Claim outputs with actual claims / valid outputs:')
                for m,v,n,nonempty,total in db.execute("SELECT model,variant,count(*),sum(CASE WHEN json_array_length(result,'$.claims')>0 THEN 1 ELSE 0 END),sum(json_array_length(result,'$.claims')) FROM tasks WHERE stage='claim' AND status='valid' GROUP BY 1,2 ORDER BY 1,2"): print(f'{m:20} {v:10} {nonempty}/{n} nonempty; {total} claims')
                print('Partial/invalid claim outputs with retained records:')
                for row in db.execute("SELECT model,variant,count(*),sum(json_array_length(result,'$.claims')) FROM tasks WHERE stage='claim' AND status!='valid' AND result IS NOT NULL AND json_array_length(result,'$.claims')>0 GROUP BY 1,2"): print(*row,sep=' | ')
                last=db.execute("SELECT datetime(max(created),'unixepoch','localtime') FROM attempts WHERE status='valid'").fetchone()[0]
                print('Last structurally valid inference:',last or 'none')
                print('Inference outcome totals:')
                for row in db.execute("SELECT t.model,t.variant,a.status,count(*) FROM attempts a JOIN tasks t ON t.id=a.task_id GROUP BY 1,2,3 ORDER BY 1,2,3"): print(*row,sep=' | ')
                print('Top inference errors:')
                for row in db.execute("SELECT substr(error,1,140),count(*) FROM attempts WHERE status!='valid' GROUP BY 1 ORDER BY 2 DESC LIMIT 5"): print(*row,sep=' | ')
                print('Recent inference attempts:')
                for row in db.execute("SELECT datetime(a.created,'unixepoch','localtime'),t.model,t.variant,t.stage,a.attempt,a.status,round(a.seconds,1),substr(coalesce(a.error,''),1,100) FROM attempts a JOIN tasks t ON t.id=a.task_id ORDER BY a.id DESC LIMIT 8"): print(*row,sep=' | ')
        except sqlite3.Error as e: print('DB not ready / busy:',e)
    else: print('Waiting for experiment.sqlite')
    log=path/'events.jsonl'; print('Recent events:')
    if log.exists():
        with log.open('rb') as f:
            f.seek(0,2); f.seek(max(0,f.tell()-32768)); lines=f.read().decode('utf-8',errors='replace').splitlines()
        for line in lines[-8:]:
            try:
                e=json.loads(line); print(e.get('utc'),e.get('event'), ' | '.join(f'{k}={e[k]}' for k in ('stage','model','variant','status','valid','semantic','gpu','done','planned','claims','error','eta_stage_seconds','eta_block_seconds') if k in e))
            except ValueError: continue
if __name__=='__main__': main()
