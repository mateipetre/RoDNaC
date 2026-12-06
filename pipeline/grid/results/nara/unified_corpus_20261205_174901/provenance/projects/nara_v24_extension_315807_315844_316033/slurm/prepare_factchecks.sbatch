#!/bin/bash
#SBATCH --job-name=nara-factchecks
#SBATCH --partition=dgxh100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=factchecks-%j.out
#SBATCH --error=factchecks-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate

export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/.ollama/models}"
export OLLAMA_HOST=127.0.0.1:11454
export OLLAMA_NUM_PARALLEL=1

ollama serve > factchecks-ollama.log 2>&1 &
SERVER_PID=$!

trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 60); do
    if curl -fsS --max-time 2 \
        http://127.0.0.1:11454/api/version; then
        break
    fi
    sleep 2
done

python -u prepare_factchecks_ro.py \
    --model qwen3:8b \
    --host http://127.0.0.1:11454 \
    --limit 120 \
    --seed 42

