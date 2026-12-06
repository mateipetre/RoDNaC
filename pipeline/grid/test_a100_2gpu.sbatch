#!/bin/bash
#SBATCH --job-name=test-a100
#SBATCH --partition=dgxa100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:05:00
#SBATCH --output=test-a100-%j.out
#SBATCH --error=test-a100-%j.err

set -euo pipefail

echo "=== TEST START ==="
hostname
date
echo "=== GPU ==="
nvidia-smi -L
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "=== TEST SUCCESS ==="
