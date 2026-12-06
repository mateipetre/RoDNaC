#!/bin/bash
#SBATCH --job-name=rodnac-models-remaining
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=remaining-models-%j.out
#SBATCH --error=remaining-models-%j.err

set -euo pipefail

cd "$HOME/rodnac"

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
export OLLAMA_HOST="127.0.0.1:11434"

mkdir -p "$OLLAMA_MODELS"

echo "=== NODE ==="
hostname

echo "=== MODEL STORAGE ==="
echo "$OLLAMA_MODELS"

echo "=== STARTING OLLAMA ==="

ollama serve > "ollama_remaining_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!

trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

READY=0

for i in $(seq 1 60); do
    if curl -fsS --max-time 2 \
        http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
        READY=1
        echo "OLLAMA READY"
        break
    fi

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Ollama server exited"
        cat "ollama_remaining_${SLURM_JOB_ID}.log"
        exit 2
    fi

    sleep 2
done

if [ "$READY" -ne 1 ]; then
    echo "ERROR: Ollama server not ready"
    exit 2
fi

FAILED=0

for model in ministral-3:8b llama3.1:8b; do
    echo "=== Downloading $model ==="

    SUCCESS=0

    for attempt in 1 2 3; do
        echo "Attempt $attempt/3"

        if ollama pull "$model"; then
            echo "SUCCESS: $model"
            SUCCESS=1
            break
        fi

        echo "WARNING: Download failed for $model"
        sleep 20
    done

    if [ "$SUCCESS" -eq 0 ]; then
        echo "FAILED: $model"
        FAILED=1
    fi
done

echo "=== INSTALLED MODELS ==="
ollama list

echo "=== MODEL STORAGE SIZE ==="
du -sh "$OLLAMA_MODELS"

if [ "$FAILED" -ne 0 ]; then
    echo "MODEL PREPARATION INCOMPLETE"
    exit 1
fi

echo "ALL REMAINING MODELS READY"
