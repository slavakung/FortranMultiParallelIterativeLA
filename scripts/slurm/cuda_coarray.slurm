#!/bin/bash
#SBATCH --job-name=iterlinalg-cuda-coarray
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
module purge
module load ${NVHPC_MODULE:-nvhpc}

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

# Multi-image coarray support is installation-specific. Override these from
# sbatch when the site uses different NVIDIA HPC SDK or MPI/coarray flags.
make clean
make cuda-coarray NV_COARRAY_FLAGS="${NV_COARRAY_FLAGS:--Mcoarray=lib -DUSE_COARRAY}"

runner=${COARRAY_RUNNER:-srun}
if [[ "$runner" == srun ]]; then
  srun build/cuda_coarray/SolveILABasic_cuda \
    --structured poisson --format csr --method jacobi --backend cuda \
    --cuda --openmp --coarray --relaxation coarray --n 4096 --maxiter 5000 --quiet
else
  "$runner" -np "${SLURM_NTASKS}" build/cuda_coarray/SolveILABasic_cuda \
    --structured poisson --format csr --method jacobi --backend cuda \
    --cuda --openmp --coarray --relaxation coarray --n 4096 --maxiter 5000 --quiet
fi
