module iterlinalg_params
    use, intrinsic :: iso_fortran_env, only: real64
    implicit none
    private

    integer, parameter, public :: wp = real64

    public :: IterLinAlgParams, default_params

    public :: cuda_storage_none
    public :: cuda_storage_host_wrapper
    public :: cuda_storage_persistent
    public :: cuda_storage_streamed
    public :: cuda_storage_auto

    public :: backend_auto
    public :: backend_force_serial
    public :: backend_force_openmp
    public :: backend_force_cuda
    public :: backend_force_hybrid

    public :: relaxation_auto
    public :: relaxation_lexicographic
    public :: relaxation_multicolor
    public :: relaxation_level
    public :: relaxation_chaotic
    public :: relaxation_coarray
    public :: relaxation_block

    integer, parameter :: relaxation_auto          = 0
    integer, parameter :: relaxation_lexicographic = 1
    integer, parameter :: relaxation_multicolor    = 2
    integer, parameter :: relaxation_level         = 3
    integer, parameter :: relaxation_chaotic       = 4
    integer, parameter :: relaxation_coarray       = 5
    integer, parameter :: relaxation_block         = 6

    integer, parameter :: backend_auto         = 0
    integer, parameter :: backend_force_serial = 1
    integer, parameter :: backend_force_openmp = 2
    integer, parameter :: backend_force_cuda   = 3
    integer, parameter :: backend_force_hybrid = 4

    integer, parameter :: cuda_storage_none         = 0
    integer, parameter :: cuda_storage_host_wrapper = 1
    integer, parameter :: cuda_storage_persistent   = 2
    integer, parameter :: cuda_storage_streamed     = 3
    integer, parameter :: cuda_storage_auto         = 4

    type :: IterLinAlgParams
        ! Convergence tolerances.
        real(wp) :: rtol    = 1.0e-8_wp
        real(wp) :: atol    = 1.0e-10_wp
        real(wp) :: div_tol = 1.0e8_wp

        ! Iteration control.
        integer :: max_iter = 1000
        integer :: restart  = 30

        ! Numerical safeguards.
        real(wp) :: drop_tol = 1.0e-12_wp
        real(wp) :: small    = 1.0e-20_wp
        real(wp) :: big      = 1.0e20_wp

        ! Output and debugging.
        integer :: verbose     = 1
        logical :: print_stats = .true.
        logical :: check_nans  = .true.

        ! Runtime backend permissions.
        logical :: use_openmp  = .true.
        logical :: use_cuda    = .true.
        logical :: use_coarray = .true.

        ! Automatic vector dispatch:
        !
        ! n <= serial_vector_max:
        !     serial
        !
        ! serial_vector_max < n < cuda_vector_min:
        !     OpenMP when available, otherwise serial
        !
        ! n >= cuda_vector_min:
        !     CUDA when available, otherwise OpenMP/serial
        !
        ! openmp_vector_max and cuda_vector_max are retained for source and
        ! command-line compatibility with the earlier implementation. New code
        ! should primarily use serial_vector_max and cuda_vector_min.
        integer :: serial_vector_max = 1000
        integer :: openmp_vector_max = 100000
        integer :: cuda_vector_min   = 100000
        integer :: cuda_vector_max   = huge(0)

        ! Backend selection mode. Forced modes fail clearly if unavailable.
        integer :: backend_mode = backend_auto

        ! CUDA device choice.
        integer :: cuda_device = 0

        ! CUDA storage policy. Persistent is the normal iterative-solver mode.
        integer :: cuda_storage_mode = cuda_storage_auto
        logical :: cuda_allow_persistent_matrix = .true.
        logical :: cuda_allow_streaming = .true.

        ! GPU memory controls.
        real(wp) :: cuda_max_memory_fraction = 0.85_wp
        integer(kind=8) :: cuda_reserved_bytes = 268435456_8
        integer(kind=8) :: cuda_max_alloc_bytes = 0_8

        ! Streamed CUDA controls.
        integer :: cuda_stream_block_rows = 0
        integer :: cuda_stream_block_nnz  = 0

        ! Relaxation selection.
        !
        ! auto:
        !   serial -> lexicographic
        !   OpenMP/CUDA -> multicolor
        !
        ! coarray currently means replicated-matrix, row-partitioned Jacobi.
        integer :: relaxation_variant = relaxation_auto

        ! Coarray/block decomposition.
        integer :: block_size = 0
        integer :: num_blocks = 0

        ! Solver/preconditioner selections.
        character(len=32) :: method         = 'cg'
        character(len=32) :: preconditioner = 'none'
    end type IterLinAlgParams

contains

    type(IterLinAlgParams) function default_params() result(p)
        p = IterLinAlgParams()
    end function default_params

end module iterlinalg_params
