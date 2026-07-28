# iterlinalg_multiparallel

A work-in-progress Modern Fortran laboratory for iterative linear algebra across
serial CPU, OpenMP, CUDA Fortran, and coarray execution models.

The repository is intended as a transparent, executable foundation for studying
how one mathematical solver interface can be implemented over several matrix
formats and parallel backends while retaining persistent memory, explicit setup
costs, and reproducible correctness tests.

> **Project status:** research software under active development. The current
> focus is correctness, backend architecture, testing, and performance
> instrumentation. The solver and preconditioner catalogue is intentionally not
> yet complete.

## Current capabilities

### Matrix representations

- CSR, CSC, COO, and dense matrices.
- Structured generators: identity, diagonal, near-singular diagonal, Poisson,
  banded, deterministic random SPD, nonsymmetric, block diagonal, and random
  sparse matrices.
- JSON COO input.
- Native CUDA storage plus cached CSR relaxation storage for CSC and COO.
- Owned-row distributed CSR with ghost columns and compact coarray halo plans.

### Algorithms

- Conjugate gradient and a preconditioned-CG interface.
- Point Jacobi, Gauss-Seidel, SOR, and SSOR.
- Block Jacobi, block Gauss-Seidel, block SOR, and block SSOR.
- Lexicographic, multicolor, level-scheduled, chaotic, block, and prototype
  coarray relaxation modes.
- Reusable `RelaxationContext` objects that retain schedules, block factors,
  CUDA schedule copies, and work vectors.

### Parallel execution

- Serial host execution.
- OpenMP shared-memory kernels.
- CUDA Fortran kernels with persistent device vectors and matrices.
- Coarray Fortran owned-row distributed matvec with compact neighbor exchange.
- Hybrid builds containing both OpenMP and CUDA backends. This does not yet
  imply simultaneous CPU/GPU domain decomposition.

## Quick start

### Serial and OpenMP

```bash
make test-serial
make test-openmp
```

Build only the executables:

```bash
make serial
make openmp
```

Example:

```bash
./build/openmp/SolveILABasic \
  --structured poisson \
  --format csr \
  --method cg \
  --backend openmp \
  --n 100000 \
  --benchmark \
  --repetitions 5
```

### CUDA Fortran

Requires the NVIDIA HPC SDK and a supported NVIDIA GPU:

```bash
make validate-cuda
make test-cuda
make test-cuda-openmp
```

Example:

```bash
./build/cuda/SolveILABasic_cuda \
  --structured poisson \
  --format csc \
  --method sor \
  --backend cuda \
  --relaxation multicolor \
  --n 1000000 \
  --benchmark \
  --repetitions 5
```

### Coarrays

Single-image compiler/runtime validation:

```bash
make test-coarray \
  FC=gfortran \
  OPENMP_FLAGS='' \
  COARRAY_FLAGS='-fcoarray=single -DUSE_COARRAY'
```

Multi-image execution requires a coarray runtime such as OpenCoarrays:

```bash
make build/coarray/test_distributed_matrix \
  FC=caf \
  OPENMP_FLAGS='' \
  COARRAY_FLAGS='-fcoarray=lib -DUSE_COARRAY'

cafrun -np 4 ./build/coarray/test_distributed_matrix
```

## Selecting experiments

The command-line program allows independent selection of:

```text
structure:   identity, diag, near_singular_diag, poisson, banded,
             random_spd, nonsymmetric, block_diag, random_sparse
format:      csr, csc, coo, dense
method:      cg, jacobi, gs, sor, ssor,
             block_jacobi, block_gs, block_sor, block_ssor
backend:     auto, serial, openmp, cuda, hybrid
relaxation:  auto, lexicographic, multicolor, level, chaotic, coarray
```

Use:

```bash
./build/openmp/SolveILABasic --help
```

for the complete CLI.

## Testing

The regression suite covers:

- agreement among CSR, CSC, COO, and dense matvecs;
- solver correctness across representative methods and relaxation modes;
- JSON input;
- compact-halo distributed matrix behavior;
- CUDA matrix-format and solver paths when built on a GPU system.

Useful targets:

```bash
make test
make matrix-sweep
make validate-cuda
make cuda-smoke
```

See [TESTING.md](TESTING.md) for the test matrix and acceptance criteria.

## Performance measurements

The CLI separates:

- matrix construction;
- backend preparation and device upload;
- relaxation-context setup;
- iteration time;
- validation time.

This distinction is essential when comparing persistent GPU execution with
host execution or when amortizing matrix/schedule setup over repeated solves.
Generic benchmark and scheduler templates are under `scripts/benchmark` and
`scripts/slurm`.

## Repository map

```text
src/
  backend_vector_abstraction.f90  host/device coherence abstraction
  backend_vector_cuda.cuf         CUDA vector storage
  par_vector_ops.f90              serial/OpenMP Level-1 operations
  cuda_vector_ops.cuf             CUDA Level-1 operations and reductions
  cuda_sparse_ops.cuf             CUDA sparse/dense matvec storage and kernels
  matrix_types.f90                polymorphic matrix hierarchy and JSON input
  distributed_matrix.f90          owned rows, ghosts, and compact halo plans
  matrix_relaxation_ops.f90       host/OpenMP relaxation and block factors
  matrix_relaxation_ops.cuf       CUDA relaxation kernels
  relaxation_context.f90          reusable setup and workspace state
  iterlinalgbasic.f90             public iterative solver procedures
  performance_timing.f90          setup/iteration timing separation
```

A detailed source and language walkthrough is available in
[docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md).

## Known limitations

- The full preconditioner catalogue and most Krylov methods are not yet present.
- Distributed CG and other distributed Krylov methods have not yet been wired to
  the distributed matvec abstraction.
- Ordered CUDA GS/SOR is a correctness reference; coloring, levels, and blocks
  are the intended performance paths.
- CUDA block factorization currently uses one CUDA thread per algebraic block;
  cooperative shared-memory factorization is future work.
- The multi-image coarray path needs validation on more compiler/runtime pairs.
- This is not yet a production replacement for mature sparse linear algebra
  libraries.

## Contributing

Bug reports, compiler-portability reports, numerical test cases, and focused
pull requests are welcome. Please include compiler versions, build flags,
matrix format, backend, and a minimal reproducer.

## License

MIT. See [LICENSE](LICENSE).
