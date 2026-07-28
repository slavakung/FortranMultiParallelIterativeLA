#!/bin/bash
#SBATCH --job-name=iterlinalg-hybrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
module purge
module load ${NVHPC_MODULE:-nvhpc}

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

make clean
make cuda-openmp
make test-cuda-openmp

srun build/cuda_openmp/SolveILABasic_cuda \
  --structured banded --format csr --method sor --backend hybrid \
  --cuda --openmp --relaxation multicolor --n 8192 --maxiter 5000 --quiet
