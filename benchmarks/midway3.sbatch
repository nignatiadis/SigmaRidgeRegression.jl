#!/bin/bash
#SBATCH --job-name=sigmaridge
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=16000
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake
#SBATCH --array=0-299%8
#SBATCH --output=logs/sigmaridge_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the benchmarks directory}"
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1

exec .venv/bin/python pilot.py "${SLURM_ARRAY_TASK_ID:?Expected a job array}" "$@"
