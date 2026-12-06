#!/bin/bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"

mkdir -p "$OLLAMA_MODELS"

echo "=== NODE ==="
hostname

echo "=== GPU ==="
nvidia-smi -L
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

echo "=== OLLAMA ==="
command -v ollama
ollama --version

echo "=== STARTING SERVER ==="
ollama serve > "ollama_test_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!

trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

READY=0

for i in $(seq 1 45); do
    if curl -fsS --max-time 2 \
        http://127.0.0.1:11434/api/tags > /dev/null 2>&1; then
        echo "OLLAMA READY"
        READY=1
        break
    fi

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Ollama server exited unexpectedly"
        break
    fi

    sleep 2
done

if [ "$READY" -ne 1 ]; then
    echo "=== OLLAMA ERROR LOG ==="
    cat "ollama_test_${SLURM_JOB_ID}.log"
    exit 2
fi

echo "TEST SUCCESSFUL"
