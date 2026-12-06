#!/bin/bash
#SBATCH --job-name=rodnac-models
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=rodnac-models-%j.out
#SBATCH --error=rodnac-models-%j.err

set -euo pipefail

cd "$HOME/rodnac"

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
export OLLAMA_HOST="127.0.0.1:11434"

mkdir -p "$OLLAMA_MODELS"

ollama serve > "ollama_prepare_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!

trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

READY=0

for i in $(seq 1 60); do
    if curl -fsS --max-time 2 \
        "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 2
done

if [ "$READY" -ne 1 ]; then
    echo "ERROR: Ollama server did not start"
    cat "ollama_prepare_${SLURM_JOB_ID}.log"
    exit 2
fi

for model in \
    qwen3:8b \
    gemma4:e4b \
    ministral-3:8b \
    llama3.1:8b
do
    echo "=== Downloading $model ==="

    ollama pull "$model"

    echo "=== Completed $model ==="
done

echo "=== Installed models ==="
ollama list

echo "MODEL PREPARATION COMPLETED"
EOF
