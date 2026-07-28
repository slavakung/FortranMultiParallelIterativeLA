#!/usr/bin/env bash
set -euo pipefail
NVFC=${NVFC:-nvfortran}
command -v "$NVFC" >/dev/null || { echo "ERROR: nvfortran not found"; exit 2; }
"$NVFC" --version
command -v nvidia-smi >/dev/null && nvidia-smi || true
cat > /tmp/iterlinalg_cuda_validate.cuf <<'SRC'
program validate_cuda
  use cudafor
  integer :: n,istat
  n=0; istat=cudaGetDeviceCount(n)
  if(istat/=cudaSuccess .or. n<1) error stop 'No CUDA device'
  print '(a,i0)', 'CUDA devices: ',n
end program
SRC
"$NVFC" -cuda /tmp/iterlinalg_cuda_validate.cuf -o /tmp/iterlinalg_cuda_validate
/tmp/iterlinalg_cuda_validate
make clean
make cuda NVFC="$NVFC"
echo "CUDA compiler and full project build validated."
