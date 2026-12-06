import json, hashlib, os, re, time, sqlite3, logging, unicodedata, math
from pathlib import Path
from collections import Counter
from jsonschema import validate as jsvalidate

VARIANTS = ('one_shot','few_shot')
TERMINAL = ('valid','invalid','failed')

def canonical(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',',':'))
def digest(x): return hashlib.sha256((x if isinstance(x,str) else canonical(x)).encode()).hexdigest()
def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def writej(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(t,p)
def readjl(p):
    with open(p,encoding='utf-8') as f: return [json.loads(s) for s in f if s.strip()]
def writejl(p,rows):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w',encoding='utf-8') as f:
        for r in rows: f.write(canonical(r)+'\n')
    os.replace(t,p)
def norm(s): return ' '.join(unicodedata.normalize('NFC',s).translate(str.maketrans('şţŞŢ','șțȘȚ')).split())
def event(kind,**kw): logging.info(canonical({'event':kind,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw}))
def split_text(text, max_bytes=3600, overlap=220):
    """All original characters covered; prefer paragraph/sentence/word boundaries; never strip."""
    if max_bytes<128 or overlap<0 or overlap>=max_bytes//4: raise ValueError('invalid chunk parameters')
    i=0; out=[]
    while i<len(text):
        lo=i+1; hi=min(len(text),i+max_bytes)
        while lo<hi:
            mid=(lo+hi+1)//2
            if len(text[i:mid].encode())<=max_bytes: lo=mid
            else: hi=mid-1
        j=lo
        if j<len(text):
            candidates=[m.end()+i for m in re.finditer(r'[.!?]\s+|\n+|\s+',text[i:j]) if m.end()>(j-i)*.75]
            if candidates: j=candidates[-1]
        out.append({'start':i,'end':j,'text':text[i:j]})
        if j==len(text): break
        i=max(i+1,j-overlap)
    assert covered(out,len(text))==len(text)
    return out

def covered(chunks,n):
    end=0; total=0
    for c in sorted(chunks,key=lambda z:z['start']):
        a,b=c['start'],c['end']; assert 0<=a<=b<=n
        total+=max(0,b-max(end,a)); end=max(end,b)
    return total

class Store:
    """Only coordinator writes; SQLite transaction per attempt and terminal result."""
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=60); self.db.row_factory=sqlite3.Row
        # DELETE journal is more portable on shared HPC filesystems than WAL.
        self.db.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, stage TEXT, item TEXT, model TEXT, variant TEXT, block INTEGER, status TEXT, payload TEXT, result TEXT, error TEXT, seconds REAL DEFAULT 0, started_count INTEGER DEFAULT 0, started_at REAL);
        CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, call_id TEXT, attempt INTEGER, status TEXT, error TEXT, seconds REAL, prompt_hash TEXT, input_tokens INTEGER, output_tokens INTEGER, raw TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT);''')
        self.db.commit()
        cols={r[1] for r in self.db.execute('PRAGMA table_info(tasks)')}
        if 'started_count' not in cols:
            self.db.execute('ALTER TABLE tasks ADD COLUMN started_count INTEGER DEFAULT 0'); self.db.execute('ALTER TABLE tasks ADD COLUMN started_at REAL'); self.db.commit()
    def freeze(self,k,v):
        old=self.db.execute('SELECT value FROM metadata WHERE key=?',(k,)).fetchone()
        if old and old[0]!=canonical(v): raise RuntimeError(f'Frozen input changed: {k}; use a new run directory')
        with self.db: self.db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)',(k,canonical(v)))
    def plan(self,stage,items,models,block_size):
        with self.db:
            for i,item in enumerate(items):
                for model in models:
                    for variant in VARIANTS:
                        tid=digest([stage,item['id'],model,variant])[:32]
                        row=(tid,stage,item['id'],model,variant,i//block_size,'pending',canonical(item))
                        self.db.execute('INSERT OR IGNORE INTO tasks(id,stage,item,model,variant,block,status,payload) VALUES(?,?,?,?,?,?,?,?)',row)
                        old=self.db.execute('SELECT payload,block FROM tasks WHERE id=?',(tid,)).fetchone()
                        if old[0]!=row[-1] or old[1]!=row[5]: raise RuntimeError('Task manifest changed')
    def rows(self,stage=None,block=None,model=None):
        cond=[]; vals=[]
        for k,v in [('stage',stage),('block',block),('model',model)]:
            if v is not None: cond.append(k+'=?'); vals.append(v)
        return [dict(r) for r in self.db.execute('SELECT * FROM tasks'+(' WHERE '+' AND '.join(cond) if cond else '')+' ORDER BY block,item,model,variant',vals)]
    def attempt(self,tid,a):
        with self.db: self.db.execute('INSERT INTO attempts(task_id,call_id,attempt,status,error,seconds,prompt_hash,input_tokens,output_tokens,raw,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(tid,a['call_id'],a['attempt'],a['status'],a.get('error'),a['seconds'],a.get('prompt_hash'),a.get('input_tokens'),a.get('output_tokens'),a.get('raw'),time.time()))
    def finish(self,tid,status,result,error,seconds):
        with self.db: self.db.execute('UPDATE tasks SET status=?,result=?,error=?,seconds=? WHERE id=?',(status,canonical(result) if result is not None else None,error,seconds,tid))
    def audit(self,stage):
        rows=self.rows(stage); by={}
        for r in rows:
            k=(r['model'],r['variant']); by.setdefault(k,Counter())[r['status']]+=1
            by[k]['started_count']+=int(r['started_count']>0 or r['status'] in TERMINAL)
        return [{'stage':stage,'model':k[0],'variant':k[1],'planned':sum(c[t] for t in (*TERMINAL,'pending')),'attempted':c['started_count'],'terminal':sum(c[t] for t in TERMINAL),'valid':c['valid'],'invalid':c['invalid'],'failed':c['failed'],'pending':c['pending'],'valid_rate':c['valid']/sum(c[t] for t in (*TERMINAL,'pending'))} for k,c in sorted(by.items())]
