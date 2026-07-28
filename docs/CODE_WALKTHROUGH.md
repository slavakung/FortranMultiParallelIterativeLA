# IterLinAlg algorithm and modern Fortran walkthrough

This document explains the current code as an educational source tour. It distinguishes mathematical algorithms, data ownership, dispatch, and language/runtime syntax.

# 1. Architectural map

The dependency direction is deliberately layered:

```text
backend_vector_cuda.cuf
        ↓
backend_vector_abstraction.f90
        ↓
par_vector_ops.f90      cuda_vector_ops.cuf
        ↓                    ↓
        iterlinalg_backend.f90
                    ↓
cuda_sparse_ops.cuf   matrix_types.f90
                    ↓
structured_matrices.f90
matrix_relaxation_ops.f90
matrix_relaxation_ops.cuf
                    ↓
relaxation_context.f90
                    ↓
iterlinalgbasic.f90
```

`distributed_matrix.f90` is currently a parallel side branch: it provides a distributed CSR matvec abstraction but does not yet extend `MatBase` and therefore is not yet consumed by CG.

The main design principle is **separation of persistent state from repeated algebra**:

- vectors can own host and device storage;
- matrices can own host storage and persistent CUDA mirrors;
- schedules and block factors live in a reusable relaxation context;
- solvers perform iterations without rebuilding those objects.

# 2. Modern Fortran concepts used throughout

## 2.1 Modules and explicit visibility

```fortran
module iterlinalgbasic
    implicit none
    private
    public :: conjugate_gradient
contains
```

A module provides namespace, explicit interfaces, and encapsulation. `private` makes all names private by default; selected APIs are exported with `public`.

`implicit none` prevents undeclared variables. The build also uses compiler flags that reject implicit external procedures.

## 2.2 Derived types and type-bound procedures

```fortran
type :: BackendVector
    integer :: n = 0
contains
    procedure :: allocate_vector
    procedure :: release
end type
```

This is Fortran’s object-oriented data type. Calls have object syntax:

```fortran
call x%allocate_vector(n, backend)
call x%release()
```

The first dummy argument of the bound implementation is conventionally named `this` and declared `class(BackendVector)` when polymorphism is desired.

## 2.3 Abstract types and inheritance

`MatBase` is abstract. Concrete formats extend it:

```fortran
type, abstract :: MatBase
contains
    procedure(matvec_interface), deferred :: matvec
end type

type, extends(MatBase) :: MatCSR
```

A dummy argument

```fortran
class(MatBase), intent(in) :: mat
```

accepts any extending matrix type. Runtime dispatch invokes the correct type-bound method.

## 2.4 `select type`

```fortran
select type (mat)
type is (MatCSR)
    ...
type is (MatCSC)
    ...
class default
    error stop ...
end select
```

This performs runtime type refinement. Inside a branch, `mat` has the concrete type and exposes format-specific fields such as `%gpu`.

## 2.5 Allocatable polymorphic assignment

```fortran
class(MatBase), allocatable :: A
A = make_structured_matrix(...)
```

The left-hand allocatable polymorphic variable acquires the dynamic type returned by the factory. This avoids manual pointer ownership.

## 2.6 Optional arguments

```fortran
type(IterLinAlgParams), intent(in), optional :: params
if (present(params)) p = params
```

The public API can supply defaults without overloaded wrappers.

## 2.7 Procedure arguments and abstract interfaces

PCG accepts a preconditioner callback. An abstract interface specifies its exact signature:

```fortran
abstract interface
    subroutine Preconditioner_interface(mat, r, z, params)
        ...
    end subroutine
end interface
```

The solver then declares:

```fortran
procedure(Preconditioner_interface) :: preconditioner
```

This gives compile-time type checking for callbacks.

## 2.8 Finalizers

Types such as CUDA storage and relaxation contexts define `final` procedures. A finalizer is called when an object goes out of scope or is deallocated, reducing leaked device or schedule storage. Explicit `release` remains useful because GPU and coarray deallocation may need deterministic timing.

## 2.9 Preprocessing

```fortran
#ifdef USE_CUDA
...
#endif
```

The source is preprocessed with `-cpp`. This allows one host source tree to compile without CUDA modules and lets the compiler remove unavailable branches completely.

# 3. `iterlinalgbasic.f90`: solver algorithms

# 3.1 Helper routines

## `initialize_solver_vectors`

Purpose:

1. validate matrix and vector dimensions;
2. select a backend using the problem size and parameters;
3. allocate `BackendVector` objects for right-hand side, solution, residual, and matrix product;
4. copy host input arrays into backend-aware vectors;
5. compute the initial residual.

Mathematically:

```text
r₀ = b − A x₀.
```

The use of backend vectors means this same code can leave vectors on the GPU after initialization.

## `initialize_output_vector`

This wraps common initialization and computes:

```text
‖b‖₂
initial ‖r‖₂
termination tolerance = atol + rtol ‖b‖₂
```

Using both absolute and relative tolerance handles near-zero and large right-hand sides.

## `refresh_residual`

```fortran
call mat%matvec(x, Ap, p)
call vec_sub(rhs, Ap, r, p)
norm_r = vec_norm2(r,p)
```

This recomputes the true residual rather than updating it only by recurrence. Stationary methods do this each sweep. It is more expensive but robust and makes stopping criteria transparent.

## `return_solution`

Ensures host storage is current, then copies the result into the user’s ordinary array. This is the explicit device-to-host boundary at the public API.

## `validate_residual`

Uses `ieee_is_finite` from `ieee_arithmetic` to reject NaN/Inf residuals when requested. It also checks:

```text
‖r‖ > div_tol max(‖b‖,1)
```

and signals divergence to the loop.

# 3.2 Conjugate Gradient

CG solves an SPD system:

```text
A x = b,
A = Aᵀ,
xᵀ A x > 0 for x ≠ 0.
```

The implementation follows:

```text
r₀ = b − A x₀
p₀ = r₀

for k = 0,1,...
    qₖ = A pₖ
    αₖ = (rₖᵀ rₖ)/(pₖᵀ qₖ)
    xₖ₊₁ = xₖ + αₖ pₖ
    rₖ₊₁ = rₖ − αₖ qₖ
    βₖ = (rₖ₊₁ᵀ rₖ₊₁)/(rₖᵀ rₖ)
    pₖ₊₁ = rₖ₊₁ + βₖ pₖ
end
```

Backend operations map directly:

- `vec_dot`: inner products;
- `mat%matvec`: `q = A p`;
- `vec_axpy`: `y ← y + αx`;
- `vec_xpay`: `p ← r + βp`.

The denominator check is one-sided:

```fortran
if (denom <= p%small) ...
```

not `abs(denom)`. A negative `pᵀAp` is negative curvature and violates SPD assumptions; it must not be accepted.

The code tracks `iterations` separately from the DO variable so normal loop exhaustion cannot report `max_iter+1`.

## Numerical behavior

CG is synchronization-heavy on a GPU because each dot product is a global reduction and the current CUDA wrappers synchronize after kernels. The implementation is correct-first, not pipelined CG.

# 3.3 Preconditioned CG

PCG applies a preconditioner approximating `A⁻¹`:

```text
zₖ = M⁻¹ rₖ
```

and uses:

```text
ρₖ = rₖᵀ zₖ
p₀ = z₀
αₖ = ρₖ/(pₖᵀ A pₖ)
βₖ = ρₖ₊₁/ρₖ
pₖ₊₁ = zₖ₊₁ + βₖ pₖ.
```

For textbook PCG, both `A` and the effective preconditioner must be SPD. The code checks:

```text
pᵀAp > small
rᵀz > small.
```

The callback design is important: the solver owns Krylov recurrence, while a future Jacobi/block/IC preconditioner only implements `z = M⁻¹r`.

# 3.4 Point Jacobi

Jacobi splits:

```text
A = D + (L + U)
```

and updates all components from the old iterate:

```text
xᵢ⁺ = xᵢ + ω (bᵢ − aᵢᵀx)/aᵢᵢ.
```

For `ω=1`, this is standard Jacobi. Since all right-hand-side evaluations use the old vector, rows are embarrassingly parallel.

The solver itself does not know whether the sweep is host or CUDA. It calls:

```fortran
call ctx%apply_jacobi(...)
```

The context owns persistent workspace used for the new iterate.

# 3.5 Point Gauss–Seidel

Lexicographic GS updates in place:

```text
xᵢ⁺ = [bᵢ − Σⱼ<i aᵢⱼxⱼ⁺ − Σⱼ>i aᵢⱼxⱼ]/aᵢᵢ.
```

This has a loop-carried dependency and is inherently sequential in a fixed ordering. Parallel versions therefore change the ordering:

- multicolor: rows of one color are independent;
- level scheduled: rows in one dependency level are independent;
- chaotic: asynchronous nondeterministic updates.

# 3.6 SOR and SSOR

SOR relaxes the GS candidate:

```text
xᵢ⁺ = (1−ω)xᵢ + ω xᵢ,GS.
```

`0 < ω < 1` under-relaxes; `1 < ω < 2` may accelerate suitable systems.

SSOR performs a forward SOR sweep followed by a backward sweep. In the context layer this is expressed as two applications with `relax_forward` and `relax_backward`.

Chaotic SSOR is rejected because an asynchronous unordered pass has no meaningful symmetric reverse ordering.

# 3.7 Block methods

A block schedule partitions or overlaps row/unknown sets `B₁,...,B_m`.

For each block, the code forms a local residual:

```text
r_B = b_B − (A x)_B
```

and solves the cached diagonal-block system:

```text
A_BB δ_B = r_B.
```

Prepared block schedules factor each `A_BB` once using dense LU with partial pivoting.

## Additive block Jacobi

All block corrections are computed from the same old iterate and accumulated:

```text
x⁺ = x + ω Σ_B R_Bᵀ W_B A_BB⁻¹ R_B r.
```

For overlapping blocks, the row weight is reciprocal multiplicity. This is a simple partition of unity that prevents full correction from being added multiple times.

## Multiplicative block GS/SOR

Blocks are applied sequentially and immediately modify `x`. Later blocks see earlier block updates. Overlap weights are not applied to multiplicative updates because the method’s semantics are sequential correction, not additive assembly.

# 3.8 Reusable context syntax

Each stationary solver accepts:

```fortran
type(RelaxationContext), intent(inout), optional, target :: context
```

and creates either a pointer to the supplied context or to a local target:

```fortran
if (present(context)) then
    ctx => context
else
    ctx => local_context
end if
```

`target` permits pointer association. This pattern avoids duplicating the iteration loop while allowing external schedule reuse.

# 4. `backend_vector_abstraction.f90`

`BackendVector` is a coherence-managed vector:

```text
host_values
CUDA device_values
host_valid
device_valid
preferred_backend
```

The validity flags represent which copy is authoritative.

Typical transitions:

- host input: `host_valid=true`, `device_valid=false`;
- upload: both valid;
- CUDA kernel writes: device valid, host invalid;
- download: both valid;
- host modification: host valid, device invalid.

This resembles a very small explicit unified-memory coherence protocol, but transfers occur only when requested.

Important syntax:

```fortran
real(wp), allocatable :: host_values(:)
```

is ordinary host allocatable memory. Under `USE_CUDA`, the object includes `CudaVectorStorage` from the CUDA module.

# 5. `backend_vector_cuda.cuf`

This file wraps device allocation and copies.

## CUDA Fortran `device` attribute

```fortran
real(wp), device, allocatable :: values(:)
```

The array is allocated in GPU device memory. Assignment between host and device arrays triggers CUDA data transfer under CUDA Fortran semantics.

## Runtime API

```fortran
status = cudaGetLastError()
status = cudaDeviceSynchronize()
```

`cudaSuccess` is checked and errors are converted to Fortran `error stop` messages.

## Finalization

The type finalizer calls release, making device storage RAII-like. Explicit release remains preferable before changing toolchains/devices or measuring teardown.

# 6. `par_vector_ops.f90`

This is the host Level-1 linear algebra implementation.

OpenMP directives are comments to a normal Fortran compiler:

```fortran
!$omp parallel do default(shared) private(i) schedule(static)
```

When compiled with `-fopenmp` or `-mp`, they create a parallel region and divide loop iterations.

Reductions use:

```fortran
!$omp parallel do reduction(+:value)
```

or maximum reductions for infinity norm.

`default(shared)` makes surrounding variables shared unless listed private. Loop indices and temporary scalars must be private to avoid races.

# 7. `cuda_vector_ops.cuf`

This implements Level-1 operations as CUDA kernels.

## 7.1 Kernel declaration

```fortran
attributes(global) subroutine axpy_kernel(...)
```

`global` means a host-callable GPU kernel.

Inside:

```fortran
i = (blockidx%x-1)*blockdim%x + threadidx%x
if (i <= n) ...
```

CUDA indices are one-based in CUDA Fortran’s exposed built-ins. The formula maps a block/thread pair to a vector index.

## 7.2 Launch syntax

```fortran
call axpy_kernel<<<blocks,threads>>>(...)
```

The triple-chevron launch is CUDA Fortran syntax. `blocks = ceiling(n/threads)`.

## 7.3 Dot product

The dot kernel uses block-level/shared reduction ideas and atomic accumulation into a device scalar. The wrapper limits block count, launches the reduction, synchronizes, and transfers the scalar result to the host.

This is functional but not as optimized as cuBLAS or a multi-stage deterministic reduction.

## 7.4 `cuda_vec_swap`

The persistent Jacobi path needs to exchange vector storage without copying `n` values. The swap routine exchanges device-storage ownership/metadata, so “new” becomes “current” in constant host work.

# 8. `cuda_sparse_ops.cuf`

This module provides persistent CUDA matrix representations and matvec.

## 8.1 CUDA matrix types

`CudaCSR` owns:

```text
rowptr, colind, values
nrows, ncols, nnz
uploaded flag
```

CSC and COO have analogous arrays. Dense matrices use a device 2-D array.

## 8.2 CSR matvec

One GPU thread handles one row:

```text
yᵢ = Σ_{k=rowptr(i)}^{rowptr(i+1)-1} values(k) x(colind(k)).
```

This is the natural CSR mapping. Rows with very unequal lengths can cause load imbalance, but it is a clear baseline.

## 8.3 Transpose matvec

When multiple source entries contribute to one output location, kernels use atomics or format-natural traversal to prevent write races.

## 8.4 COO matvec

One thread handles one nonzero and atomically adds:

```text
y[row(k)] += value(k) x[col(k)].
```

This is simple and parallel but can have severe atomic contention.

## 8.5 Dense layout

Fortran arrays are column-major. The CUDA dense kernels index according to Fortran storage rather than C row-major assumptions.

# 9. `matrix_types.f90`

This is the host matrix abstraction.

## 9.1 Deferred interfaces

`MatBase` declares operations that every format implements:

- matvec;
- transpose matvec;
- element lookup;
- possibly conversion/query helpers.

Because interfaces are explicit and deferred, calling code can use polymorphism without knowing storage.

## 9.2 CSR/CSC/COO/dense host loops

- CSR matvec parallelizes rows without atomics.
- CSC matvec parallelizes columns but updates shared output rows, so atomic updates are needed.
- COO matvec similarly needs atomic output accumulation.
- Dense matvec parallelizes output rows.

These choices show why CSR is preferred for row relaxation.

## 9.3 CUDA mirrors and cached CSR

Under `USE_CUDA`, CSC and COO matrix objects own both:

- a native GPU representation for native matvec;
- `gpu_relax`, a CSR mirror used by relaxation.

`prepare_matrix_backend` uploads once. Setup timing therefore includes conversion/upload, while iteration timing measures the cached path.

## 9.4 JSON parser

The JSON support is intentionally a narrow parser for the documented COO schema rather than a general JSON standard implementation. It reads the complete text, locates named fields, parses numeric arrays, validates dimensions/ranges, then calls the normal COO factory.

For production interchange with arbitrary JSON formatting/metadata, a dedicated JSON library would be preferable.

## 9.5 Dense direct solve

`quicksolve` and local block solves implement small dense Gaussian elimination/LU logic. This is suitable for prepared relaxation blocks, not a replacement for LAPACK on large dense systems.

# 10. `matrix_relaxation_ops.f90`

This file contains host schedule construction and sweeps.

## 10.1 Color schedules

A proper coloring guarantees no two rows in a color depend directly on each other under the chosen graph model. Storage is compressed:

```text
ptr(color):ptr(color+1)-1
```

indexes a flat row list. This is CSR-like schedule storage.

Within one color, OpenMP uses a static parallel loop. Colors themselves execute sequentially because later colors may depend on earlier updates.

## 10.2 Level schedules

Levels represent a dependency DAG induced by triangular ordering. Rows in the same level have no unresolved dependencies and can run together.

Forward and backward schedules are distinct. SSOR therefore stores both.

## 10.3 Dense factors

`DenseFactor` stores LU factors and pivot permutations. Preparation extracts each diagonal block once and factors it. Sweep-time code only forms residuals and performs triangular solves.

## 10.4 Chaotic host relaxation

OpenMP chaotic relaxation performs in-place row updates with dynamic scheduling. Neighbor reads and row writes use OpenMP atomics.

Important distinction:

- an atomic scalar access prevents a torn read/write;
- it does not create a deterministic global ordering;
- the algorithm intentionally permits threads to observe different iteration ages.

## 10.5 Coarray partitioned Jacobi

This older routine partitions row corrections among images but retains the full matrix/vector model. A collective such as `co_sum` combines contributions. It is a correctness prototype, not the new owned-row distributed structure.

# 11. `matrix_relaxation_ops.cuf`

This is the largest CUDA module. It mirrors host schedules and implements CUDA sweep kernels.

## 11.1 Schedule types

Each CUDA schedule stores:

```text
host_ptr    launch-loop metadata read by CPU
device_ptr  pointer array used by kernels
rows        device row ordering
```

The host pointer copy prevents a device-to-host transfer before every color/level launch.

Block schedules also store device overlap weights.

## 11.2 Persistent workspace

Jacobi wrappers accept a `BackendVector work`. The kernel writes the next iterate into `work`; `cuda_vec_swap` then swaps ownership with `x`. There is no sweep-time `cudaMalloc`/`cudaFree`.

Block Jacobi uses the same persistent workspace as the correction vector and zeroes it before accumulation.

## 11.3 Device helper functions

```fortran
attributes(device) real(wp) function csr_diag(...)
```

A `device` function can be called only from GPU code. Helpers encapsulate diagonal lookup, row dot products, and matrix entry lookup.

## 11.4 Ordered reference GS/SOR

The lexicographic CUDA kernel is launched with one block and one thread. It preserves exact in-place order but leaves almost all GPU hardware idle. It exists to compare correctness, not performance.

## 11.5 Scheduled SOR

For each color or level, the CPU launches a kernel over that row segment. Threads update independent rows in place. A kernel boundary supplies global device ordering between colors/levels.

This creates many launches when there are many colors/levels. A future optimization could use cooperative groups or persistent kernels, but the present approach is simple and correct.

## 11.6 Chaotic CUDA relaxation

One thread updates one row in place without a global order. Writes are intentionally non-atomic after the portability change. Aligned 64-bit device writes are practically scalar stores, but the algorithm is explicitly nondeterministic and must be tested statistically.

## 11.7 Small block solve

Each algebraic block is currently mapped to one CUDA thread:

```fortran
kernel<<<schedule%nblocks,1>>>
```

The thread copies a small dense block into local arrays, performs elimination, and emits a correction. This avoids the invalid earlier design where hundreds of threads each allocated a 64×64 local matrix.

Local arrays may still spill to device local memory. A future high-performance version should use one CUDA thread block per algebraic block, shared memory, and cooperative factorization.

## 11.8 Atomic block accumulation

Overlapping additive blocks may update the same correction entry. CUDA uses `atomicAdd` with the precomputed partition-of-unity weight.

## 11.9 Legacy CSC/COO kernels

The `.cuf` file still contains direct CSC/COO row-search relaxation kernels. In normal high-level dispatch, `relaxation_context` routes CSC/COO matrices through cached CSR (`gpu_relax`). The legacy kernels remain useful for direct tests but are redundant in the optimized path.

# 12. `relaxation_context.f90`

This is the policy and persistent-state layer.

## Setup

`setup` resolves `relaxation_auto`:

- serial → lexicographic;
- parallel backend → multicolor.

It builds only the selected schedules and uploads CUDA copies if required.

`setup_blocks` prepares host LU factors, overlap weights, flattened CUDA block schedules, and workspace.

## Apply methods

The context dispatches on two axes:

1. backend: serial/OpenMP versus CUDA/hybrid;
2. dynamic matrix format: CSR/CSC/COO/dense.

This keeps `iterlinalgbasic` free of format-specific kernels.

## Design value

The same context can become:

- a stationary solver sweep;
- a Krylov preconditioner;
- a multigrid smoother.

That is why setup and application are separate.

# 13. `distributed_matrix.f90`

`DistributedCSR` owns only local rows and the vector values needed by those rows.

## 13.1 Coarray declaration

```fortran
real(wp), allocatable, save :: halo_inbox(:)[:]
```

The final `[:]` is a deferred codimension. After collective allocation:

```fortran
allocate(halo_inbox(n)[*])
```

there is one local array on each image, and each image can address another with:

```fortran
halo_inbox(section)[destination_image]
```

## 13.2 Images

```fortran
this_image()
num_images()
```

return the current image index and total image count. Images are independent program instances in the coarray execution model.

## 13.3 Row ownership

Rows are block partitioned with remainder balancing. Each image stores:

```text
row_first, row_last
local CSR rowptr/global_col/values
```

Columns are mapped to an extended local vector:

```text
[owned values | ghost values].
```

`local_col(k)` indexes that extended vector.

## 13.4 Ghost discovery

During setup, each local row is inspected for nonzero columns outside the owned row range. Unique external columns become `ghost_global`; `ghost_owner` identifies the image that owns each value.

Current setup calls `get_value(i,j)` over global columns, so setup is not asymptotically optimal for large sparse matrices. A production distributed constructor should partition directly from CSR nonzeros.

## 13.5 Receive plan

Ghosts are grouped by source image:

```text
recv_images
recv_ptr
recv_indices
```

`recv_indices` tells where each compact inbox value is scattered into `ghost_values`.

## 13.6 Send plan

Each source deterministically reconstructs what every destination requests and stores:

```text
send_images
send_ptr
send_indices
send_remote_offsets
```

`send_indices` are positions in the local owned vector. `send_remote_offsets` tell where the contiguous payload belongs in the destination inbox.

## 13.7 Halo exchange

```fortran
sync all
remote coarray writes
sync all
scatter inbox to ghosts
```

The first barrier ensures the previous inbox has been consumed. The second ensures all remote writes have completed before reads.

The payload is compact, but synchronization is global. A later optimization can use `sync images(neighbor_set)` and events/teams.

## 13.8 Collective gather

```fortran
call co_sum(x_global, result_image=root)
```

Each image places owned values into the global-sized array and the collective sum produces the root vector. This is for testing/output, not iteration.

# 14. `coarray_decomposition.f90`

This older utility computes image-local ranges and block decompositions. It is useful for CLI diagnostics and replicated prototypes. It should eventually be merged or retired once all distributed algorithms use `DistributedCSR` ownership metadata.

# 15. `performance_timing.f90`

`system_clock` supplies integer ticks and a rate. The timer stores the start tick and converts elapsed ticks to seconds.

`BenchmarkReport` separates:

- matrix creation/parsing;
- backend upload/cache setup;
- solver schedule/factor setup;
- repeated iteration time;
- validation.

The current CLI averages repeated full solves within one process. This suppresses process startup noise but still includes per-solve vector allocation and solver initialization inside the iteration category.

# 16. `structured_matrices.f90`

Factories create deterministic matrices in requested formats. The exact solution is manufactured, then `b = Ax_true` is formed. This allows both residual and solution-error checks.

The structured families exercise different properties:

- diagonal: trivial independent rows;
- Poisson: SPD stencil;
- banded: wider stencil;
- random SPD: symmetric positive definite test;
- nonsymmetric/random sparse: stationary-method behavior;
- block diagonal: block relaxation.

# 17. `params.f90`

Parameters are grouped in one derived type rather than global variables.

Backend mode distinguishes preference/force behavior. Feature booleans indicate compiled/runtime permission. Size thresholds choose serial, OpenMP, or CUDA under automatic dispatch.

Relaxation enums use integer named constants because Fortran enums are less portable across compiler versions and C interoperability conventions.

# 18. `app/main.f90`

The CLI demonstrates allocatable polymorphism, contained procedures, command-line parsing, and benchmark staging.

Contained procedures have host association: they can access `A`, `params`, and other variables from the main program without passing every one explicitly.

The benchmark sequence is:

```text
construct matrix
prepare backend
construct RHS
prepare relaxation context
repeat solve
validate on host
print report
release backend
```

For external matrix files, `create_from_file` converts the input into the requested output format.

# 19. OpenMP-specific rules to remember

1. A parallel loop is safe only if iterations do not write the same location, unless atomics/reductions are used.
2. CSR row matvec is naturally race-free; CSC/COO output accumulation is not.
3. `schedule(static)` minimizes overhead for uniform work.
4. `schedule(dynamic,1)` is used for chaotic irregular updates but costs more scheduling overhead.
5. Set placement explicitly during benchmarks:

```bash
OMP_PLACES=cores
OMP_PROC_BIND=close
```

6. Never compare OpenMP timings without recording physical cores, SMT, binding, and thread count.

# 20. CUDA Fortran-specific rules to remember

1. `.cuf` is an NVIDIA compiler source convention.
2. `use cudafor` exposes CUDA runtime symbols and built-ins.
3. `device` data cannot be dereferenced by ordinary host code.
4. `attributes(global)` marks kernels; `attributes(device)` marks GPU helpers.
5. Kernel launches are asynchronous in principle, but the current wrappers synchronize for errors/correctness.
6. Device module files are compiler-specific; build order matters.
7. Host/device assignment may imply a transfer; persistent validity flags help avoid accidental copies.
8. CUDA atomics are required when multiple threads update one location, but unnecessary for race-free row kernels.
9. GPU performance requires enough parallel work; a correct one-thread kernel is not a performant GPU algorithm.

# 21. Coarray-specific rules to remember

1. All images execute the same program asynchronously unless synchronized.
2. Allocating/deallocating a coarray is collective.
3. Remote references use square brackets.
4. `sync all` is a global barrier and memory-ordering point.
5. Collectives such as `co_sum` combine values across images.
6. Coarray runtime/compiler choices vary: GNU commonly uses OpenCoarrays (`caf`, `cafrun`); NVIDIA uses its own coarray options/runtime.
7. Remote writes require a protocol preventing overwrite before consumption.
8. Compact communication volume and scalable synchronization are separate concerns: this code solves the former, not yet the latter.

# 22. Current design strengths

- explicit matrix polymorphism;
- persistent host/device vector ownership;
- persistent CUDA matrices and relaxation schedules;
- backend-neutral solver algebra;
- setup/iteration timing separation;
- prepared block factors and overlap weighting;
- explicit SPD breakdown checks;
- compact coarray halo payloads;
- deterministic manufactured-solution testing.

# 23. Current technical debt and deliberate reference paths

- direct CSC/COO CUDA relaxation kernels duplicate cached-CSR functionality;
- ordered CUDA GS/SOR is reference-only;
- distributed setup scans via `get_value` and starts from a replicated global matrix;
- distributed matvec allocates `xext` on each call;
- coarray halo uses `sync all` rather than neighbor synchronization;
- `DistributedCSR` is not a `MatBase` subtype and is not integrated into CG;
- CUDA reductions and synchronization are correctness-first;
- no vendor BLAS/cuSPARSE integration yet;
- JSON parsing is schema-specific;
- hybrid is not yet simultaneous CPU/GPU work sharing.

These are appropriate targets after the current scalability tests establish baseline behavior.
