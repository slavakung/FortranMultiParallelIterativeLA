#!/usr/bin/env bash
set -euo pipefail
exe=${1:-build/cuda/SolveILABasic_cuda}
for fmt in csr csc coo dense; do
  "$exe" --structured poisson --format "$fmt" --method cg --backend cuda --n 512 --quiet
  "$exe" --structured poisson --format "$fmt" --method sor --relaxation multicolor --backend cuda --n 512 --quiet
  "$exe" --structured poisson --format "$fmt" --method sor --relaxation level --backend cuda --n 512 --quiet
done
