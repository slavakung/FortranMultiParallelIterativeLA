# Testing protocol

## 1. Host correctness gate

Run after every source change:

```bash
make clean
make debug
make test-serial
make test-openmp
make test-coarray
```

The debug build enables bounds, allocation, and runtime checks. Serial and
OpenMP tests must produce the same residual tolerances.

## 2. Matrix cross-product

The supported test dimensions are:

```text
Structures x formats x backends x methods x relaxation variants
```

Structures:

```text
identity, diag, near_singular_diag, poisson, banded, random_spd,
nonsymmetric, block_diag, random_sparse
```

Formats:

```text
csr, csc, coo, dense
```

Backends:

```text
serial, openmp, cuda, hybrid
```

Parallel feature flags can be combined independently:

```text
OpenMP on/off
CUDA on/off
coarray on/off
```

Use `scripts/testing/run_cli_matrix.sh` for the broad host/CUDA CLI sweep.

## 3. CUDA gate

On a GPU node:

```bash
make clean
make cuda
make test-cuda
make cuda-openmp
make test-cuda-openmp
```

Then run the Slurm matrix array. Test CSR first, followed by CSC, COO, and dense.
Compare CUDA residuals with the serial baseline rather than comparing iteration
counts, since multicolor ordering changes the iteration sequence.

## 4. Coarray gate

The Makefile's `coarray` target is a single-image portability test. For a
multi-image runtime, compile with the site's coarray flags and run:

```bash
IMAGES=4 COARRAY_RUNNER=cafrun scripts/testing/run_coarray.sh path/to/SolveILABasic
```

The distributed CSR matvec uses owned rows and compact neighbor-specific halo exchange. The stationary coarray solver path remains limited to Jacobi until a distributed solver vector/context is connected to the public solver API.

## 5. Numerical acceptance

- Matrix-format equivalence: relative error <= `5e-12`.
- CG on SPD cases: relative residual <= `2e-7`.
- Point and block stationary methods: relative residual <= `2e-6` or tighter.
- Non-finite residuals are always failures.
- Negative `p^T A p` or `r^T z` is a CG/PCG breakdown, not convergence.

## 6. Performance protocol

After correctness passes:

1. Warm up one solve.
2. Time at least five repeats.
3. Report setup and solve time separately.
4. Reuse matrix uploads and `RelaxationContext` objects.
5. Record matrix structure, format, dimensions, nonzeros, backend, thread count,
   GPU model, image count, schedule variant, and convergence tolerance.
6. Compare equal residual accuracy, not equal iteration counts.

## Foundation validation

### JSON input

The supported JSON schema is a COO object:

```json
{"nrows":3,"ncols":3,"rows":[1,2,3],"cols":[1,2,3],"values":[2.0,3.0,4.0]}
```

Run `make test-serial` to validate parsing.

### Distributed coarray matrix

`distributed_matrix.f90` stores only owned CSR rows on each image, identifies
ghost columns and their owning images, builds compact `send_images/send_ptr/`
`send_indices` and `recv_images/recv_ptr/recv_indices` plans, and exchanges only
requested boundary values through a packed coarray inbox. The test also checks
plan coverage and expected nearest-neighbor counts for the Poisson matrix. Single-image validation is part of
`make test-coarray`. Multi-image validation can be run with:

```bash
IMAGES=4 scripts/testing/run_coarray_distributed.sh build/coarray/test_distributed_matrix
```

### CUDA toolchain validation

On a target NVIDIA system:

```bash
make validate-cuda
make cuda-smoke
```

or submit:

```bash
sbatch scripts/slurm/cuda_validate.slurm
```

### Timed benchmarks

The CLI separates matrix construction, backend upload, solver/context setup,
iteration, and validation. Example:

```bash
build/openmp/SolveILABasic --structured poisson --format csr --method sor \
  --backend openmp --relaxation multicolor --n 4096 \
  --benchmark --repetitions 5 --quiet
```

A matrix/format/method sweep is available at
`scripts/benchmark/run_benchmarks.sh`.


### Compact halo acceptance checks

For multi-image runs, verify:

- `recv_indices` covers every ghost exactly once;
- `send_ptr(size(send_images)+1)-1 == size(send_indices)`;
- `recv_ptr(size(recv_images)+1)-1 == size(recv_indices)`;
- the sum of all image send counts equals the sum of all image receive counts;
- no full global vector is transferred during `distributed_halo_exchange`;
- repeated matvec calls produce identical results and do not rebuild plans.

Run at 2, 4, and 8 images when available:

```bash
for nimg in 2 4 8; do
  IMAGES=$nimg scripts/testing/run_coarray_distributed.sh \
    build/coarray/test_distributed_matrix
done
```
