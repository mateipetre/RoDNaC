"""Read-only console status: safe to use while SLURM is running."""
import argparse,sqlite3,time,datetime
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/nara_v21');a=p.parse_args();path=Path(a.run)/'experiment.sqlite';db=sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True,timeout=15)
    print(datetime.datetime.now().isoformat(timespec='seconds'),path)
    rows=db.execute('''SELECT stage,model,variant,count(*),sum(status='valid'),sum(status='invalid'),sum(status='failed'),sum(status='pending'),sum(started_count>0),round(avg(CASE WHEN status='valid' THEN seconds END),1) FROM tasks GROUP BY 1,2,3 ORDER BY 1,2,3''').fetchall()
    print(f'{"STAGE":10} {"MODEL":22} {"PROMPT":10} {"PLAN":>6} {"OK":>6} {"INV":>6} {"FAIL":>6} {"PEND":>6} {"START":>6} {"AVG s":>7}')
    for s,m,v,n,ok,inv,fail,pend,start,avg in rows: print(f'{s:10} {m:22} {v:10} {n:6} {ok:6} {inv:6} {fail:6} {pend:6} {start:6} {str(avg):>7}')
    print('\nLast inference calls:')
    for row in db.execute('SELECT datetime(a.created,"unixepoch","localtime"),t.model,t.stage,t.item,a.call_id,a.attempt,a.status,round(a.seconds,1),substr(coalesce(a.error,""),1,120) FROM attempts a JOIN tasks t ON t.id=a.task_id ORDER BY a.id DESC LIMIT 10'): print(*row,sep=' | ')
    print('\nRecent errors by model:')
    for row in db.execute('SELECT t.model,a.status,substr(coalesce(a.error,""),1,140),count(*) FROM attempts a JOIN tasks t ON t.id=a.task_id WHERE a.status!="valid" GROUP BY 1,2,3 ORDER BY 4 DESC LIMIT 10'): print(*row,sep=' | ')
    print('\nETA is recorded in events.jsonl: model_progress / task_complete / coverage / heartbeat (not a guarantee).')
if __name__=='__main__':main()
