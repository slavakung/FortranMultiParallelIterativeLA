#!/usr/bin/env bash
set -euo pipefail

exe=${1:-build/coarray/SolveILABasic}
images=${IMAGES:-4}
runner=${COARRAY_RUNNER:-cafrun}

if command -v "$runner" >/dev/null 2>&1; then
  "$runner" -np "$images" "$exe" \
    --structured poisson --format csr --method jacobi \
    --backend serial --relaxation coarray --coarray --no-cuda \
    --n 128 --maxiter 4000 --quiet
else
  echo "Coarray runner '$runner' not found; running the single-image build."
  "$exe" --structured poisson --format csr --method jacobi \
    --backend serial --relaxation coarray --coarray --no-cuda \
    --n 128 --maxiter 4000 --quiet
fi
