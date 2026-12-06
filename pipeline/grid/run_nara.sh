#!/bin/bash
#SBATCH --job-name=nara
#SBATCH --partition=ucsx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00

set -e
cd "$HOME/rodnac"
source .venv-grid/bin/activate
mkdir -p results

jupyter nbconvert \
  --to notebook \
  --execute notebooks/RoDNaC_NARA_Unified_GraphGuard_2026_Qwen_Gemma_Llama_EN.ipynb \
  --ExecutePreprocessor.timeout=-1 \
  --output nara_executed.ipynb \
  --output-dir results/
