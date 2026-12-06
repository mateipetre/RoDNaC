#!/usr/bin/env bash
#SBATCH --job-name=nara_global_prep
#SBATCH --partition=dgxh100
#SBATCH --account=prof
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=global-prep-%j.out
#SBATCH --error=global-prep-%j.err
set -euo pipefail
[[ $# -eq 5 ]] || { echo 'Usage: sbatch prepare.sbatch CORPUS OUT BASE BASELINE CANDIDATES'; exit 2; }
CORPUS=$1; OUT=$2; BASE=$3; BASELINE=$4; CANDIDATES=$5
cd "$SLURM_SUBMIT_DIR"
source "$BASE/.venv/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=8 PYTHONUNBUFFERED=1
mkdir -p "$OUT"
exec 9>"$OUT/.global.lock"
flock -n 9 || { echo 'Analysis already active'; exit 2; }
python -u global_analysis_fast.py prepare --corpus "$CORPUS" --out "$OUT" --base "$BASE" --baseline "$BASELINE" --candidates "$CANDIDATES" 2>&1 | tee "$OUT/prepare-${SLURM_JOB_ID}.log"
