#!/bin/bash
#SBATCH --job-name=rodnac-extended
#SBATCH --partition=dgxh100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=rodnac-extended-%j.out
#SBATCH --error=rodnac-extended-%j.err

set -euo pipefail

cd "$HOME/rodnac"
source .venv-grid/bin/activate

export PATH="$HOME/.local/bin:$PATH"
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KEEP_ALIVE=10m

OUTPUT="$HOME/rodnac/results/nara/grid_annotation_v4_extended"
LOGS="$OUTPUT/server_logs"

mkdir -p "$LOGS"

echo "=== RoDNaC Extended Annotation ==="
echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Models directory: $OLLAMA_MODELS"
echo "Output: $OUTPUT"

nvidia-smi -L
command -v ollama

# Start one Ollama server per GPU.
CUDA_VISIBLE_DEVICES=0 \
OLLAMA_HOST=127.0.0.1:11434 \
ollama serve > "$LOGS/gpu0_${SLURM_JOB_ID}.log" 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 \
OLLAMA_HOST=127.0.0.1:11435 \
ollama serve > "$LOGS/gpu1_${SLURM_JOB_ID}.log" 2>&1 &
PID1=$!

cleanup() {
    kill "$PID0" "$PID1" 2>/dev/null || true
    wait "$PID0" "$PID1" 2>/dev/null || true
}
trap cleanup EXIT

# Wait for both API servers.
for port in 11434 11435; do
    ready=0

    for i in $(seq 1 90); do
        if curl -fsS --max-time 3 \
          "http://127.0.0.1:${port}/api/tags" \
          >/dev/null 2>&1; then
            ready=1
            echo "OLLAMA READY: $port"
            break
        fi
        sleep 2
    done

    if [[ "$ready" -ne 1 ]]; then
        echo "ERROR: Ollama unavailable on port $port"
        exit 2
    fi
done

# Verify existing models on both servers.
python - <<'PY'
import requests

models = {
    "qwen3:8b",
    "gemma4:e4b",
    "ministral-3:8b",
    "llama3.1:8b"
}

for port in (11434, 11435):
    response = requests.get(
        f"http://127.0.0.1:{port}/api/tags",
        timeout=15
    )
    response.raise_for_status()

    installed = {
        item["name"]
        for item in response.json()["models"]
    }

    missing = models - installed

    if missing:
        raise SystemExit(
            f"Missing models on port {port}: {sorted(missing)}"
        )

    print(f"Port {port}: all four models available")
PY

# Require an explicit research input selection.
if [[ $# -lt 1 ]]; then
    echo "ERROR: Provide the selected input Parquet/CSV path."
    echo "Example: sbatch $0 /path/to/selected_claims.parquet"
    exit 2
fi

INPUT="$1"

if [[ ! -f "$INPUT" ]]; then
    echo "ERROR: Input does not exist: $INPUT"
    exit 2
fi

echo "=== Starting extended annotation ==="
echo "Input: $INPUT"

python -u rodnac_annotate_gpu.py \
    --input "$INPUT" \
    --output "$OUTPUT" \
    --profile extended \
    --n 500 \
    --validation-n 150 \
    --max-hours 9 \
    --timeout 300 \
    --max-output 1500 \
    --num-ctx 4096

echo "=== ANNOTATION PROCESS FINISHED ==="
cat "$OUTPUT/coverage.csv"

