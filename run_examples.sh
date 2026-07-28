#!/usr/bin/env bash
set -euo pipefail

make test-serial
make test-openmp

make serial
build/serial/SolveILABasic --structured poisson --format csr --method cg \
  --backend serial --n 64 --maxiter 500 --quiet

make openmp
OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} build/openmp/SolveILABasic \
  --structured random_spd --format csc --method sor --backend openmp \
  --relaxation multicolor --n 128 --maxiter 1000 --quiet

build/openmp/SolveILABasic --backend-info
build/openmp/SolveILABasic --decomposition-info --n 1000 --num-blocks 4

# NVIDIA HPC SDK systems:
# make cuda
# make test-cuda
# sbatch scripts/slurm/cuda_build_and_test.slurm
