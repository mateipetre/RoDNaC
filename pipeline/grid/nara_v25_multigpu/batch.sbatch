#!/usr/bin/env bash
#SBATCH --job-name=nara25
#SBATCH --partition=dgxh100
#SBATCH --account=prof
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=1-00:00:00
set -Eeuo pipefail
umask 077
WS=${1:?workspace}; BATCH=${2:?batch}
export NARA_JOB_START=$(date +%s)
cd "$WS"
source "$WS/base/.venv/bin/activate"
exec python -u "$WS/nara25.py" run-batch --workspace "$WS" --batch "$BATCH"
