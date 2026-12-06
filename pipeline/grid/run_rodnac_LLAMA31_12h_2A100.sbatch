#!/bin/bash
#SBATCH --job-name=rodnac-llama2h100
#SBATCH --partition=dgxh100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=rodnac-llama2h100-%j.out
#SBATCH --error=rodnac-llama2h100-%j.err

set -Eeuo pipefail
cd "$HOME/rodnac"
source .venv-grid/bin/activate
export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KEEP_ALIVE=10m

OUTPUT="$HOME/rodnac/results/nara/final_12h_single_llama31_2a100_other_claims_v1"
FIRST_SELECTION="$HOME/rodnac/results/nara/final_12h_no_keywords_v1/selected_claims.parquet"
LOG_DIR="$OUTPUT/server_logs"
mkdir -p "$LOG_DIR"

[[ -f "$FIRST_SELECTION" ]] || { echo "ERROR: Missing original frozen selection: $FIRST_SELECTION";exit 2; }
[[ -f "$HOME/rodnac/rodnac_annotate_12h_LLAMA31_2A100.py" ]] || { echo 'ERROR: Python script missing';exit 2; }

echo "=== RoDNaC LLAMA 3.1 8B | 2xA100 ==="
echo "JOB=$SLURM_JOB_ID NODE=$(hostname)"
echo "SLURM CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "OUTPUT=$OUTPUT"
echo "EXCLUDED_SELECTION=$FIRST_SELECTION"
nvidia-smi -L
command -v ollama
python -c 'import requests,pandas,duckdb,pyarrow;print("Python dependencies OK")'

# One server per allocated GPU, inside this compute node only.
CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST=127.0.0.1:11434 ollama serve \
  > "$LOG_DIR/ollama_gpu0_${SLURM_JOB_ID}.log" 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11435 ollama serve \
  > "$LOG_DIR/ollama_gpu1_${SLURM_JOB_ID}.log" 2>&1 &
PID1=$!
cleanup() {
  kill "$PID0" "$PID1" 2>/dev/null || true
  wait "$PID0" "$PID1" 2>/dev/null || true
}
trap cleanup EXIT
for port in 11434 11435; do
  ready=0
  for i in $(seq 1 90); do
    if curl -fsS --max-time 3 "http://127.0.0.1:${port}/api/tags" >/dev/null 2>&1; then
      echo "OLLAMA READY: $port";ready=1;break
    fi
    if [[ "$port" == 11434 ]] && ! kill -0 "$PID0" 2>/dev/null; then break;fi
    if [[ "$port" == 11435 ]] && ! kill -0 "$PID1" 2>/dev/null; then break;fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]];then
    echo "ERROR: Ollama on $port unavailable"
    tail -n 80 "$LOG_DIR/ollama_gpu0_${SLURM_JOB_ID}.log" || true
    tail -n 80 "$LOG_DIR/ollama_gpu1_${SLURM_JOB_ID}.log" || true
    exit 2
  fi
done

python - <<'PYVERIFY'
import requests
for port in (11434,11435):
    r=requests.get(f'http://127.0.0.1:{port}/api/tags',timeout=20);r.raise_for_status()
    tags={m['name']:m.get('digest') for m in r.json()['models']}
    if 'llama3.1:8b' not in tags: raise SystemExit(f'ERROR: llama3.1:8b not installed on port {port}')
    print(f'LLAMA READY {port}: {tags["llama3.1:8b"]}',flush=True)
PYVERIFY

python -u "$HOME/rodnac/rodnac_annotate_12h_LLAMA31_2A100.py" \
  --root "$HOME/rodnac" \
  --output "$OUTPUT" \
  --exclude-selection "$FIRST_SELECTION" \
  --index-fallback \
  --model llama3.1:8b \
  --servers http://127.0.0.1:11434,http://127.0.0.1:11435 \
  --seed 137 \
  --n 12000 \
  --min-selected 12000 \
  --sample-pool 150000 \
  --batch 32 \
  --max-hours 10.8 \
  --timeout 210 \
  --max-output 1200 \
  --num-ctx 4096 \
  --checkpoint-minutes 20 \
  "$@"

echo '=== JOB COMPLETE ==='
cat "$OUTPUT/coverage.csv"
