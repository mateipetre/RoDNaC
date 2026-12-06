#!/usr/bin/env bash
#SBATCH --job-name=nara24
#SBATCH --partition=dgxh100
#SBATCH --nodelist=dgxh100-precis-wn03
#SBATCH --account=prof
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --signal=B:USR1@600
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "${NARA_VENV:-.venv}/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/rodnac/models/ollama}"
export OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=4 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16
CONFIG="${NARA_CONFIG:-config.json}"
START=$(date +%s)
RUN=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["paths"]["output"])' "$CONFIG")
mkdir -p "$RUN"
# Lock prevents two jobs writing one manifest (filesystem must support flock).
exec 9>"$RUN/.run.lock"
flock -n 9 || { echo 'Run already locked'; exit 2; }
# Honor SLURM GPU mapping; do not assume globally numbered GPUs 0,1.
IFS=',' read -r -a GPU <<< "${CUDA_VISIBLE_DEVICES:?SLURM must set CUDA_VISIBLE_DEVICES}"
[[ ${#GPU[@]} -eq 2 ]] || { echo 'Expected two allocated GPUs'; exit 2; }
mapfile -t PORTS < <(python -c 'import json,sys;print(*json.load(open(sys.argv[1]))["ports"],sep="\n")' "$CONFIG")
export OLLAMA_CONTEXT_LENGTH=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["context_tokens"])' "$CONFIG")
export OLLAMA_NUM_PARALLEL=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["parallel_requests_per_gpu"])' "$CONFIG")
pids=()
cleanup(){ for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait || true; }
finish(){
  code=$?
  trap - EXIT
  cleanup
  if [[ $code -ne 0 ]]; then
    python -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1])/"compute_status.json"; old=json.loads(p.read_text()) if p.exists() else {}; old.update(status="incomplete" if old.get("status")!="context_warning_requires_review" else old["status"],exit_code=int(sys.argv[2]),human_validation="pending");p.write_text(json.dumps(old,indent=2))' "$RUN" "$code" || true
  fi
  exit "$code"
}
trap finish EXIT
trap 'echo "SLURM warning: deadline approaching; Python has reserved shutdown time"' USR1
# NARA24 CUDA guard v1
# Test actual GPU allocations and computation before Ollama or corpus processing.
if ! timeout 90s python -u - "$RUN" <<'PYGPU' 2>&1 | tee "$RUN/gpu_preflight_${SLURM_JOB_ID}.log"
import json, os, socket, sys, time
from pathlib import Path
root=Path(sys.argv[1])
def event(name, **kw):
    row=dict(event=name, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), node=socket.gethostname(), **kw)
    line=json.dumps(row, ensure_ascii=False)
    print(line, flush=True)
    with (root/'events.jsonl').open('a', encoding='utf-8') as f: f.write(line+'\n')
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
for port in "${PORTS[@]}"; do
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/api/version" >/dev/null 2>&1; then echo "Port $port already occupied; refusing to reuse another server"; exit 3; fi
done
for i in 0 1; do
  CUDA_VISIBLE_DEVICES="${GPU[$i]}" OLLAMA_HOST="127.0.0.1:${PORTS[$i]}" ollama serve >"$RUN/ollama_gpu${i}_${SLURM_JOB_ID}.log" 2>&1 &
  pids+=("$!")
done
for i in 0 1; do
  ready=0
  for _ in $(seq 1 60); do
    kill -0 "${pids[$i]}" || { echo 'Ollama server exited'; exit 3; }
    if curl -fsS --max-time 2 "http://127.0.0.1:${PORTS[$i]}/api/version" >/dev/null; then ready=1; break; fi
    sleep 2
  done
  [[ $ready -eq 1 ]] || { echo 'Ollama not ready'; exit 3; }
done
# Check Ollama device discovery, not semantic model performance.
for i in 0 1; do
  LOG="$RUN/ollama_gpu${i}_${SLURM_JOB_ID}.log"
  if ! grep -Eq 'inference compute.*library=CUDA' "$LOG"; then
    echo "Ollama GPU $i: no CUDA discovery in $LOG; refusing CPU fallback" >&2
    exit 6
  fi
done
nvidia-smi
set +e
HARD_SECONDS=$(python -c 'import json,sys,time; c=json.load(open(sys.argv[1])); print(max(1,int(c["wall_hours"]*3600+ (600 if c["wall_hours"]>2 else -120) - (time.time()-float(sys.argv[2])))))' "$CONFIG" "$START")
timeout --signal=TERM --kill-after=60s "${HARD_SECONDS}s" python -u -m nara.run --config "$CONFIG" --started-at "$START" "$@" 2>&1 | tee -a "$RUN/console_${SLURM_JOB_ID}.log"
code=${PIPESTATUS[0]}
set -e
# Backend truncation warnings must not be silently ignored. Keep the logs even on failure.
if grep -Ei 'truncating (input|prompt)|truncated (input|prompt)|context shift' "$RUN"/ollama_gpu*_${SLURM_JOB_ID}.log > "$RUN/context_backend_warnings_${SLURM_JOB_ID}.txt"; then
  echo 'Backend context warning detected: results require investigation before publication'
  python -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1])/"compute_status.json";p.write_text(json.dumps({"status":"context_warning_requires_review","human_validation":"pending"},indent=2))' "$RUN"
  exit 4
fi
if [[ "$code" -eq 0 ]]; then
  if [[ " ${*} " == *" --smoke-only "* ]]; then
    python -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);assert (p/"smoke_passed.json").exists();(p/"compute_status.json").write_text(json.dumps({"status":"smoke_passed","human_validation":"not_applicable"},indent=2))' "$RUN"
  else
    python -c 'import json,sys;from pathlib import Path;assert json.loads((Path(sys.argv[1])/"compute_status.json").read_text())["status"] in ("compute_finished","compute_finished_partial")' "$RUN"
  fi
fi
exit "$code"
