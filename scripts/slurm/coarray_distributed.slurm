#!/bin/bash
#SBATCH --job-name=iterlinalg-coarray-halo
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --output=logs/coarray-halo-%j.out

set -euo pipefail
mkdir -p logs
module purge
module load gcc openmpi

make clean
make coarray COARRAY_FLAGS='-fcoarray=lib -DUSE_COARRAY' FC=caf

export IMAGES=${SLURM_NTASKS}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

# Prefer the coarray launcher supplied by OpenCoarrays. The helper falls back to
# mpiexec and finally to a single-image run when the site has a different setup.
scripts/testing/run_coarray_distributed.sh \
  build/coarray/test_distributed_matrix
