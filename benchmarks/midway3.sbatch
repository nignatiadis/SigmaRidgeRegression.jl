#!/bin/bash -l
#SBATCH --job-name=sigmaridge
#SBATCH --time=36:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --account=pi-ignat
#SBATCH --partition=caslake
#SBATCH --array=0-799
#SBATCH --output=logs/sigmaridge_%A_%a.out

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the benchmarks directory}"
module load R/4.5.1 python/3.11.9
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1

exec .venv/bin/python -u pilot.py "${SLURM_ARRAY_TASK_ID:?Expected a job array}" "$@"
