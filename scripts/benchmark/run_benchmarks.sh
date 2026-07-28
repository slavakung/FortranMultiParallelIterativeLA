#!/usr/bin/env bash
set -euo pipefail
exe=${1:-build/openmp/SolveILABasic}
backend=${2:-openmp}
mkdir -p results
for structure in poisson banded random_spd random_sparse; do
  for format in csr csc coo dense; do
    for method in cg jacobi sor; do
      relaxation=auto
      [[ $method == sor ]] && relaxation=multicolor
      "$exe" --structured "$structure" --format "$format" --method "$method" \
        --backend "$backend" --relaxation "$relaxation" --n 1024 \
        --benchmark --repetitions 3 --quiet \
        > "results/${backend}_${structure}_${format}_${method}.txt"
    done
  done
done
