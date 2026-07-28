# Portability and build notes

## Toolchains

The repository is designed to be tested with separate, internally consistent
toolchains:

- GNU Fortran for serial, OpenMP, and GNU/OpenCoarrays builds.
- NVIDIA HPC SDK for CUDA Fortran and CUDA+OpenMP builds.

Do not mix object files or Fortran module files produced by different compilers.
Always run `make clean` when changing compiler families or feature flags.

## CUDA architecture portability

The source avoids hard-coding a particular GPU compute capability. The compiler
version must nevertheless support the target architecture. Older NVIDIA HPC SDK
releases can validate older GPUs, while newer GPUs should be compiled with a
recent SDK and CUDA toolkit supported by that SDK.

## Correct atomic syntax

CUDA Fortran atomic operations are functions returning the previous value. Use:

```fortran
old_value = atomicAdd(target,value)
```

rather than calling `atomicAdd` as a subroutine.

## Fortran logical evaluation

Fortran does not guarantee short-circuit evaluation of `.and.` or `.or.`.
Bounds, allocation, pointer-association, and zero-denominator guards must use
nested `if` statements rather than relying on the left operand to prevent
unsafe evaluation of the right operand.
