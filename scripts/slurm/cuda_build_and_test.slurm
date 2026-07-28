#!/bin/bash
#SBATCH --job-name=iterlinalg-cuda-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

module purge
module load ${NVHPC_MODULE:-nvhpc}

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

make clean
make cuda
make test-cuda

build/cuda/SolveILABasic_cuda \
  --structured poisson --format csr --method cg --backend cuda \
  --cuda --no-openmp --n 4096 --maxiter 5000 --quiet

build/cuda/SolveILABasic_cuda \
  --structured poisson --format csr --method sor --backend cuda \
  --relaxation multicolor --cuda --no-openmp --n 4096 \
  --omega 1.0 --maxiter 5000 --quiet
