#!/bin/bash
#SBATCH --job-name=rodnac-final12h
#SBATCH --partition=dgxh100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=rodnac-final12h-%j.out
#SBATCH --error=rodnac-final12h-%j.err

set -Eeuo pipefail
cd "$HOME/rodnac"
source .venv-grid/bin/activate
export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KEEP_ALIVE=10m
export OLLAMA_HOST=127.0.0.1:11434

OUTPUT="$HOME/rodnac/results/nara/final_12h_no_keywords_v1"
LOG_DIR="$OUTPUT/server_logs"
mkdir -p "$LOG_DIR"

printf '=== SLURM JOB %s NODE %s ===\n' "$SLURM_JOB_ID" "$(hostname)"
echo "Model storage: $OLLAMA_MODELS"
nvidia-smi -L
command -v ollama
python -c 'import requests, pandas, duckdb, pyarrow; print("Dependencies available")'

CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST=127.0.0.1:11434 ollama serve \
  > "$LOG_DIR/gpu0_${SLURM_JOB_ID}.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11435 ollama serve \
  > "$LOG_DIR/gpu1_${SLURM_JOB_ID}.log" 2>&1 &
PID1=$!
cleanup() { kill "$PID0" "$PID1" 2>/dev/null || true; wait "$PID0" "$PID1" 2>/dev/null || true; }
trap cleanup EXIT

for port in 11434 11435; do
  ready=0
  for i in $(seq 1 90); do
    if curl -fsS --max-time 3 "http://127.0.0.1:${port}/api/tags" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR: Ollama not ready on port $port"
    tail -n 60 "$LOG_DIR/gpu0_${SLURM_JOB_ID}.log" || true
    tail -n 60 "$LOG_DIR/gpu1_${SLURM_JOB_ID}.log" || true
    exit 2
  fi
  echo "Ollama ready: $port"
done

# All models already exist; never call ollama pull.
python - <<'PY'
import requests
models={'qwen3:8b','gemma4:e4b','ministral-3:8b','llama3.1:8b'}
for port in (11434,11435):
    resp=requests.get(f'http://127.0.0.1:{port}/api/tags',timeout=20)
    resp.raise_for_status()
    got={item['name'] for item in resp.json().get('models',[])}
    missing=models-got
    if missing:raise RuntimeError(f'Missing Ollama models on {port}: {missing}')
    print(f'Ollama {port}: all 4 models ready',flush=True)
PY

# One shared set of up to 12,000 publication-distinct claim candidates; metadata-based diversity selection.
python -u "$HOME/rodnac/rodnac_annotate_12h_NO_KEYWORDS.py" \
  --root "$HOME/rodnac" \
  --output "$OUTPUT" \
  --index-fallback \
  --n 12000 \
  --min-selected 12000 \
  --sample-pool 150000 \
  --batch 32 \
  --max-hours 10.9 \
  --timeout 210 \
  --max-output 1200 \
  --num-ctx 4096 \
  --checkpoint-minutes 20 \
  "$@"

echo '=== JOB FINISHED; COVERAGE ==='
cat "$OUTPUT/coverage.csv"
