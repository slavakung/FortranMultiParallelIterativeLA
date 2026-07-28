#!/bin/bash
#SBATCH --job-name=iterlinalg-cuda-matrix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --array=0-63
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
module purge
module load ${NVHPC_MODULE:-nvhpc}

structures=(identity diag poisson banded random_spd block_diag nonsymmetric random_sparse)
formats=(csr csc coo dense)
methods=(cg sor)

index=${SLURM_ARRAY_TASK_ID}
method_index=$(( index % 2 ))
index=$(( index / 2 ))
format_index=$(( index % 4 ))
structure_index=$(( index / 4 ))

structure=${structures[$structure_index]}
format=${formats[$format_index]}
method=${methods[$method_index]}

# CG is invalid for nonsymmetric structures; use Jacobi for those array entries.
if [[ "$method" == cg && ( "$structure" == nonsymmetric || "$structure" == random_sparse ) ]]; then
  method=jacobi
fi

[[ -x build/cuda/SolveILABasic_cuda ]] || make cuda

args=(--structured "$structure" --format "$format" --method "$method"
      --backend cuda --cuda --no-openmp --n 1024 --maxiter 5000 --quiet)
if [[ "$method" != cg ]]; then
  args+=(--relaxation multicolor --omega 1.0)
fi

srun build/cuda/SolveILABasic_cuda "${args[@]}"
