#!/usr/bin/env bash
#SBATCH --job-name=nara-v21
#SBATCH --partition=dgxh100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --signal=B:USR1@600
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source "${NARA_VENV:-.venv}/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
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
trap cleanup EXIT
trap 'echo "SLURM warning: deadline approaching; Python has reserved shutdown time"' USR1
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
nvidia-smi
set +e
python -u -m nara.run --config "$CONFIG" --started-at "$START" "$@" 2>&1 | tee -a "$RUN/console_${SLURM_JOB_ID}.log"
code=${PIPESTATUS[0]}
set -e
# Backend truncation warnings must not be silently ignored. Keep the logs even on failure.
if grep -Ei 'truncating (input|prompt)|truncated (input|prompt)|context shift' "$RUN"/ollama_gpu*_${SLURM_JOB_ID}.log > "$RUN/context_backend_warnings_${SLURM_JOB_ID}.txt"; then
  echo 'Backend context warning detected: results require investigation before publication'
  python -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1])/"compute_status.json";p.write_text(json.dumps({"status":"context_warning_requires_review","human_validation":"pending"},indent=2))' "$RUN"
  exit 4
fi
exit "$code"
