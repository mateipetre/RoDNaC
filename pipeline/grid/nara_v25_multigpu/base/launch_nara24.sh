#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
mode=${1:-production}
[[ "$mode" == production || "$mode" == smoke ]] || { echo 'Usage: bash launch_nara24.sh [production|smoke]'; exit 2; }
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/rodnac/models/ollama}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NARA24_MODE="$mode"
export NARA24_STAMP="$(date +%Y%m%d_%H%M%S_%N)"
python -m unittest discover -s tests -q
python - <<'PY'
import json, os
from pathlib import Path
from nara.data import load_tax,load_factchecks
from nara.core import writej
cfg=json.loads(Path('config.nara24.template.json').read_text())
mode=os.environ['NARA24_MODE']; stamp=os.environ['NARA24_STAMP']
root=Path(f'runs/nara24_{mode}_{stamp}'); root.mkdir(parents=True,exist_ok=False)
cfg['paths']['output']=str(root)
tax=load_tax(cfg['paths']['taxonomy'])
if mode=='smoke':
    empty=root/'synthetic_smoke_factchecks.jsonl'; empty.touch()
    cfg['paths']['factchecks']=str(empty); cfg['min_factchecks']=0; cfg['wall_hours']=2
else:
    # NARA24 reference-free production v2.3
    if cfg.get('external_factchecks',True):
        if cfg['min_factchecks']<50: raise SystemExit('Production needs >=50 curated factchecks')
        facts=load_factchecks(cfg['paths']['factchecks'],cfg)
    else:
        facts=[]
    if not Path(cfg['paths']['corpus']).is_file(): raise SystemExit('Missing corpus')
    from huggingface_hub import snapshot_download
    for m in {cfg['embedding_model'],'intfloat/multilingual-e5-base','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'}:
        snapshot_download(repo_id=m,local_files_only=True)
    if cfg.get('external_factchecks',True):
        print('Curated reference records structurally validated:',len(facts))
        print('Human review and reference accuracy must have been confirmed independently.')
    else:
        print('External factchecks disabled: claim and narrative annotation only; no automatic veracity metrics.')
from pathlib import Path
base=Path(os.environ['OLLAMA_MODELS'])/'manifests'
for m in cfg['models']:
    model,tag=m.rsplit(':',1)
    paths=list(base.rglob(tag)) if base.is_dir() else []
    if not any(str(p.parent).endswith('/'+model) and p.is_file() for p in paths):
        raise SystemExit(f'Missing Ollama manifest {m} under {base}')
writej(root/'compute_status.json',{'status':'preflight_local_passed','human_validation':'pending'})
writej(root/'config.json',cfg)
Path('.nara24_pending_path').write_text(str(root)+'\n')
print('Prepared:',root)
PY
RUN=$(cat .nara24_pending_path)
# NARA24 CUDA guard v1
EXCLUDE_ARGS=()
if [[ -n "${NARA_EXCLUDE_NODE:-}" ]]; then
    EXCLUDE_ARGS=(--exclude="$NARA_EXCLUDE_NODE")
fi
if [[ "$mode" == smoke ]]; then
    JOB=$(sbatch "${EXCLUDE_ARGS[@]}" --parsable --account=prof --time=02:00:00 --export=ALL,NARA_CONFIG="$RUN/config.json" slurm/run_nara24.sbatch --smoke-only)
else
    JOB=$(sbatch "${EXCLUDE_ARGS[@]}" --parsable --account=prof --time=24:00:00 --export=ALL,NARA_CONFIG="$RUN/config.json" slurm/run_nara24.sbatch)
fi
JOB=${JOB%%;*}
printf '%s\n' "$RUN" > .nara24_latest
printf '%s\n' "$JOB" > "$RUN/job_id.txt"
printf 'JOB=%s\nRUN=%s\nMonitor: watch -n 10 python -m nara.monitor24 --run %s\n' "$JOB" "$RUN" "$RUN"
