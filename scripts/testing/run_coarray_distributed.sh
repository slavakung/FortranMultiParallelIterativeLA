#!/usr/bin/env bash
set -euo pipefail
images=${IMAGES:-4}
exe=${1:-build/coarray/test_distributed_matrix}
if command -v cafrun >/dev/null 2>&1; then
  cafrun -n "$images" "$exe"
elif command -v mpiexec >/dev/null 2>&1; then
  mpiexec -n "$images" "$exe"
else
  echo "No cafrun/mpiexec available; running single-image coarray test" >&2
  "$exe"
fi
