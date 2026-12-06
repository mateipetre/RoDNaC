#!/usr/bin/env python3
"""Add early CUDA execution checks and optional node exclusion to NARA24."""
from pathlib import Path
import shutil, subprocess, time

batch=Path('slurm/run_nara24.sbatch')
launcher=Path('launch_nara24.sh')
b=batch.read_text(); l=launcher.read_text()
marker='# NARA24 CUDA guard v1'
if marker in b and marker in l:
    print('GPU guard already installed.'); raise SystemExit(0)
if marker in b or marker in l:
    raise SystemExit('Partial GPU guard installation detected; inspect both files.')
def insert(s, anchor, extra):
    if s.count(anchor)!=1: raise SystemExit('Unexpected script structure: '+anchor)
    return s.replace(anchor,extra+anchor,1)
b=insert(b,'for port in "${PORTS[@]}"; do\n', '''# NARA24 CUDA guard v1
# Test actual GPU allocations and computation before Ollama or corpus processing.
if ! timeout 90s python -u - "$RUN" <<'PYGPU' 2>&1 | tee "$RUN/gpu_preflight_${SLURM_JOB_ID}.log"
import json, os, socket, sys, time
from pathlib import Path
root=Path(sys.argv[1])
def event(name, **kw):
    row=dict(event=name, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), node=socket.gethostname(), **kw)
    line=json.dumps(row, ensure_ascii=False)
    print(line, flush=True)
    with (root/'events.jsonl').open('a', encoding='utf-8') as f: f.write(line+'\\n')
event('gpu_preflight_start', visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
try:
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=2:
        raise RuntimeError(f'Expected 2 CUDA devices; got {torch.cuda.device_count()}')
    for i in range(2):
        d=torch.device(f'cuda:{i}')
        x=torch.ones((128,128), device=d, dtype=torch.float32)
        y=x@x
        torch.cuda.synchronize(d)
        if y[0,0].item()!=128.0: raise RuntimeError(f'GPU {i} computation incorrect')
        print(f'GPU {i}: {torch.cuda.get_device_name(i)} — CUDA computation PASS', flush=True)
        del x,y
except Exception as e:
    event('gpu_preflight_failed', error=repr(e)); raise
event('gpu_preflight_passed', gpu_count=2)
PYGPU
then
    echo 'CUDA guard failed: inspect gpu_preflight log; no annotation started.' >&2
    exit 5
fi
''')
b=insert(b,'nvidia-smi\nset +e\n', '''# Check Ollama device discovery, not semantic model performance.
for i in 0 1; do
  LOG="$RUN/ollama_gpu${i}_${SLURM_JOB_ID}.log"
  if ! grep -Eq 'inference compute.*library=CUDA' "$LOG"; then
    echo "Ollama GPU $i: no CUDA discovery in $LOG; refusing CPU fallback" >&2
    exit 6
  fi
done
''')
l=insert(l,'if [[ "$mode" == smoke ]]; then\n', '''# NARA24 CUDA guard v1
EXCLUDE_ARGS=()
if [[ -n "${NARA_EXCLUDE_NODE:-}" ]]; then
    EXCLUDE_ARGS=(--exclude="$NARA_EXCLUDE_NODE")
fi
''')
if l.count('sbatch --parsable')!=2: raise SystemExit('Unexpected sbatch call count')
l=l.replace('sbatch --parsable','sbatch "${EXCLUDE_ARGS[@]}" --parsable')
for s in (b,l): subprocess.run(['bash','-n'],input=s,text=True,check=True)
backup=Path('backups')/('before_gpu_guard_'+time.strftime('%Y%m%d_%H%M%S'))
backup.mkdir(parents=True,exist_ok=False)
for p,s in ((batch,b),(launcher,l)):
    shutil.copy2(p,backup/p.name)
    p.write_text(s)
print('SUCCESS: CUDA guard and optional node exclusion installed.')
print('Backup:',backup)
