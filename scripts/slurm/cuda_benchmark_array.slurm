#!/bin/bash
#SBATCH --job-name=iterlinalg-cuda-bench
#SBATCH --array=0-15
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/cuda-bench-%A_%a.out
set -euo pipefail
mkdir -p logs results
module purge
module load nvhpc
formats=(csr csc coo dense)
structures=(poisson banded random_spd random_sparse)
f=${formats[$((SLURM_ARRAY_TASK_ID%4))]}
s=${structures[$((SLURM_ARRAY_TASK_ID/4))]}
make cuda
build/cuda/SolveILABasic_cuda --structured "$s" --format "$f" --method cg \
  --backend cuda --n 4096 --benchmark --repetitions 5 --quiet \
  > "results/${s}_${f}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"
