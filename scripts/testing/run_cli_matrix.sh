#!/usr/bin/env bash
set -euo pipefail

exe=${1:-build/openmp/SolveILABasic}
backend=${2:-openmp}
log_dir=${LOG_DIR:-build/test-logs}
mkdir -p "$log_dir"
log="$log_dir/cli_matrix_${backend}.log"
: > "$log"

structures=(identity diag poisson banded random_spd nonsymmetric block_diag random_sparse)
formats=(csr csc coo dense)
relaxations=(auto multicolor level)

run_case() {
  printf 'RUN %q ' "$exe" | tee -a "$log"
  printf '%q ' "$@" | tee -a "$log"
  printf '\n' | tee -a "$log"
  "$exe" "$@" --quiet | tee -a "$log"
}

# CG is only valid for SPD structures.
for structure in identity diag poisson banded random_spd block_diag; do
  for format in "${formats[@]}"; do
    run_case --structured "$structure" --format "$format" --method cg \
      --backend "$backend" --n 64 --maxiter 4000
  done
done

# Stationary methods, formats, and relaxation schedules.
for structure in poisson banded nonsymmetric; do
  for format in "${formats[@]}"; do
    for relaxation in "${relaxations[@]}"; do
      run_case --structured "$structure" --format "$format" --method jacobi \
        --backend "$backend" --relaxation "$relaxation" --n 32 --maxiter 4000
      run_case --structured "$structure" --format "$format" --method sor \
        --backend "$backend" --relaxation "$relaxation" --omega 1.0 \
        --n 32 --maxiter 4000
    done
  done
done

# Block methods exercise prepared factors and overlap-free block schedules.
for format in "${formats[@]}"; do
  for method in block_jacobi block_gs block_sor block_ssor; do
    run_case --structured block_diag --format "$format" --method "$method" \
      --backend "$backend" --block-size 8 --omega 1.0 --n 64 --maxiter 500
  done
done

echo "CLI matrix sweep passed; log: $log"
