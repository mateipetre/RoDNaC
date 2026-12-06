#!/bin/bash
#SBATCH --job-name=rodnac-annot4-pilot
#SBATCH --partition=dgxh100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=rodnac-annot4-pilot-%j.out
#SBATCH --error=rodnac-annot4-pilot-%j.err

set -Eeuo pipefail
cd "$HOME/rodnac"
export PATH="$HOME/.local/bin:$PATH"
source "$HOME/rodnac/.venv-grid/bin/activate"

# Shared persistent storage; never run Ollama servers on the login node.
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_KEEP_ALIVE=0
export OLLAMA_FLASH_ATTENTION=1
mkdir -p "$OLLAMA_MODELS"
LOG_DIR="$HOME/rodnac/results/nara/grid_annotation_v4_four_models/server_logs"
mkdir -p "$LOG_DIR"

printf '=== JOB %s | NODE %s ===\n' "$SLURM_JOB_ID" "$(hostname)"
printf 'Ollama: %s\n' "$(command -v ollama || echo MISSING)"
command -v ollama >/dev/null || { echo 'ERROR: ollama not found'; exit 127; }
command -v curl >/dev/null || { echo 'ERROR: curl not found'; exit 127; }
ollama --version || true
nvidia-smi -L
printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES:-unset}"
python -c 'import requests, duckdb, pandas, pyarrow; print("Python dependencies OK")'

# Each Ollama server sees one GPU. SLURM allocated two GPU devices to this job.
CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST=127.0.0.1:11434 ollama serve \
  > "$LOG_DIR/gpu0_${SLURM_JOB_ID}.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11435 ollama serve \
  > "$LOG_DIR/gpu1_${SLURM_JOB_ID}.log" 2>&1 &
PID1=$!
cleanup() {
  kill "$PID0" "$PID1" 2>/dev/null || true
  wait "$PID0" "$PID1" 2>/dev/null || true
}
trap cleanup EXIT

for port in 11434 11435; do
  echo "Waiting for Ollama on $port ..."
  ready=0
  for attempt in $(seq 1 90); do
    if curl -fsS --max-time 2 "http://127.0.0.1:${port}/api/tags" >/dev/null 2>&1; then
      ready=1; break
    fi
    if [[ "$port" == 11434 ]] && ! kill -0 "$PID0" 2>/dev/null; then break; fi
    if [[ "$port" == 11435 ]] && ! kill -0 "$PID1" 2>/dev/null; then break; fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR: Ollama port $port not ready"
    tail -n 70 "$LOG_DIR/gpu0_${SLURM_JOB_ID}.log" || true
    tail -n 70 "$LOG_DIR/gpu1_${SLURM_JOB_ID}.log" || true
    exit 2
  fi
  echo "OLLAMA READY on $port"
done

# First run can download tens of GB. Model downloads are kept in OLLAMA_MODELS.
# RODNAC_PULL_MODELS=0 skips downloads, but all four models must already exist.
MODELS=(qwen3:8b gemma4:e4b ministral-3:8b llama3.1:8b)
if [[ "${RODNAC_PULL_MODELS:-1}" == 1 ]]; then
  for model in "${MODELS[@]}"; do
    echo "=== Checking / pulling model: $model ==="
    # The first server downloads to the directory shared by both instances.
    if ! OLLAMA_HOST=127.0.0.1:11434 timeout 1500s ollama pull "$model"; then
      echo "ERROR: Cannot pull $model. Check model tag, Ollama version, network, and quota."
      exit 3
    fi
  done
else
  echo 'Model auto-pull disabled; checking already installed models.'
fi

python - <<'PY'
import requests
required=['qwen3:8b','gemma4:e4b','ministral-3:8b','llama3.1:8b']
for port in (11434,11435):
    data=requests.get(f'http://127.0.0.1:{port}/api/tags',timeout=20).json()
    names={m.get('name') for m in data.get('models',[])}
    missing=[m for m in required if m not in names]
    print(f'Ollama {port}: {len(names)} models; missing={missing}',flush=True)
    if missing:
        raise SystemExit(f'Missing models on port {port}: {missing}')
PY

# Pilot: 12 curated claims if available; otherwise explicitly declared weak index fallback.
# Pass additional Python arguments after the .sbatch filename if needed.
echo '=== Launching four-family annotation pilot ==='
python -u "$HOME/rodnac/rodnac_annotate_gpu.py" \
  --profile pilot \
  --n 12 \
  --validation-n 12 \
  --max-hours 1.0 \
  --timeout 150 \
  --allow-index-fallback \
  "$@"

echo '=== Pilot script finished (inspect coverage.csv to confirm complete outputs) ==='

