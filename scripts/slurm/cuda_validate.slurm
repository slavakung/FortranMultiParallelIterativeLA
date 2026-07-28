#!/bin/bash
#SBATCH --job-name=iterlinalg-cuda-validate
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=logs/cuda-validate-%j.out
set -euo pipefail
mkdir -p logs
module purge
module load nvhpc
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
scripts/cuda/validate_cuda_toolchain.sh
scripts/cuda/run_cuda_smoke.sh build/cuda/SolveILABasic_cuda
