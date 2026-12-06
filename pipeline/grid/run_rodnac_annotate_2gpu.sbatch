#!/usr/bin/env bash
#SBATCH --job-name=rodnac-annot4
#SBATCH --partition=dgxh100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=rodnac-annot4-%j.out
#SBATCH --error=rodnac-annot4-%j.err
# Your actual SLURM partition/GRES/memory must match your cluster's configuration.
set -euo pipefail
# Ollama installed in the user's home directory
export PATH="$HOME/.local/bin:$PATH"

# Persistent model storage
export OLLAMA_MODELS="$HOME/rodnac/models/ollama"
mkdir -p "$OLLAMA_MODELS"

echo "=== Ollama installation ==="
command -v ollama
ollama --version

echo "=== GPU allocation ==="
hostname
nvidia-smi -L
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "$HOME/rodnac"
source .venv-grid/bin/activate
mkdir -p results/nara/grid_annotation_v4_four_models/server_logs
export OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/.ollama/models}"
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_KEEP_ALIVE=0
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_HOST=127.0.0.1:11434
CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST=127.0.0.1:11434 ollama serve > results/nara/grid_annotation_v4_four_models/server_logs/gpu0.log 2>&1 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 OLLAMA_HOST=127.0.0.1:11435 ollama serve > results/nara/grid_annotation_v4_four_models/server_logs/gpu1.log 2>&1 &
PID1=$!
cleanup() { kill "$PID0" "$PID1" 2>/dev/null || true; wait "$PID0" "$PID1" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
for port in 11434 11435; do
 ready=0
 for i in $(seq 1 90); do
   if curl -fsS "http://127.0.0.1:${port}/api/tags" >/dev/null 2>&1; then ready=1; break; fi
   sleep 2
 done
 if [[ "$ready" -ne 1 ]]; then echo "Ollama server on port $port not ready"; exit 2; fi
done
nvidia-smi
ollama --version
# Forward arguments, e.g.: sbatch run_rodnac_annotate_2gpu.sbatch --profile pilot --max-hours 2
python -u rodnac_annotate_gpu.py "$@"
