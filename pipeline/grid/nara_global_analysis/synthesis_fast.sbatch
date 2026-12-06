#!/usr/bin/env bash
#SBATCH --job-name=nara_global_narr
#SBATCH --partition=dgxh100
#SBATCH --account=prof
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=global-narr-%j.out
#SBATCH --error=global-narr-%j.err
set -euo pipefail
[[ $# -eq 4 ]] || { echo 'Usage: sbatch synthesis.sbatch CORPUS OUT BASE BASELINE'; exit 2; }
CORPUS=$1; OUT=$2; BASE=$3; BASELINE=$4
cd "$SLURM_SUBMIT_DIR"
source "$BASE/.venv/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/rodnac/models/ollama}"
export OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=2 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_CONTEXT_LENGTH=32768
exec 9>"$OUT/.global.lock"
flock -n 9 || { echo 'Analysis already active'; exit 2; }
IFS=',' read -r -a GPU <<< "${CUDA_VISIBLE_DEVICES:?SLURM must set CUDA_VISIBLE_DEVICES}"
[[ ${#GPU[@]} -eq 2 ]] || { echo 'Expected two GPUs'; exit 2; }
python - <<'PY'
import torch
assert torch.cuda.device_count()==2
for i in range(2):
 x=torch.ones((128,128),device=f'cuda:{i}'); assert (x@x)[0,0].item()==128
PY
PORTS=(11651 11652)
pids=()
cleanup(){ for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait || true; }
trap cleanup EXIT
for port in "${PORTS[@]}"; do
 if curl -fsS --max-time 2 "http://127.0.0.1:$port/api/version" >/dev/null 2>&1; then echo "Port $port occupied; refusing reuse"; exit 3; fi
done
for i in 0 1; do
 CUDA_VISIBLE_DEVICES="${GPU[$i]}" OLLAMA_HOST="127.0.0.1:${PORTS[$i]}" ollama serve > "$OUT/ollama_global_${SLURM_JOB_ID}_${i}.log" 2>&1 &
 pids+=("$!")
done
for i in 0 1; do
 ready=0
 for _ in $(seq 1 60); do
  kill -0 "${pids[$i]}" || exit 3
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORTS[$i]}/api/version" >/dev/null 2>&1; then ready=1; break; fi
  sleep 2
 done
 [[ $ready == 1 ]] || exit 3
 grep -Eq 'inference compute.*library=CUDA' "$OUT/ollama_global_${SLURM_JOB_ID}_${i}.log" || { echo 'No CUDA discovery'; exit 6; }
done
python -u global_analysis_fast.py synthesis --corpus "$CORPUS" --out "$OUT" --base "$BASE" --baseline "$BASELINE" --ports 11651,11652 --hours 0.75 2>&1 | tee "$OUT/synthesis-${SLURM_JOB_ID}.log"
# Backend warnings are audit blockers, not proof of actual truncation of every task.
if grep -Ei 'truncating|truncated|context shift' "$OUT"/ollama_global_"${SLURM_JOB_ID}"_*.log > "$OUT/context_backend_warnings_${SLURM_JOB_ID}.txt"; then
 echo 'Context warning: review narrative results before interpreting them.'
 touch "$OUT/CONTEXT_WARNING_REVIEW_REQUIRED"
 exit 4
fi
