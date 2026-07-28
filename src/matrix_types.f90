module matrix_types
    use, intrinsic :: iso_fortran_env, only: real64
    use backend_vector_abstraction, only: BackendVector, &
        backend_serial, backend_openmp, backend_cuda, backend_hybrid
    use iterlinalg_backend, only: choose_vector_backend
    use iterlinalg_params, only: IterLinAlgParams, &
        cuda_storage_none, cuda_storage_host_wrapper, cuda_storage_persistent, &
        cuda_storage_streamed, cuda_storage_auto

#ifdef USE_CUDA
    use cuda_sparse_ops, only: CudaCSR, CudaCSC, CudaCOO, CudaDense, &
        cuda_csr_matvec, cuda_csr_t_matvec, &
        cuda_csc_matvec, cuda_csc_t_matvec, &
        cuda_coo_matvec, cuda_coo_t_matvec, &
        cuda_dense_matvec, cuda_dense_t_matvec, &
        cuda_upload_csr, cuda_upload_csc, cuda_upload_coo, cuda_upload_dense, &
        cuda_free_csr, cuda_free_csc, cuda_free_coo, cuda_free_dense
#endif

    implicit none
    private

    integer, parameter, public :: wp = real64

    public :: MatBase, MatCSR, MatCSC, MatCOO, DenseMat
    public :: create_matrix, create_matrix_rect
    public :: create_from_coo, create_from_coo_square, create_from_file
    public :: int_vector, real_vector
    public :: extract_block, quicksort_int
    public :: get_matrix_format
    public :: upload_matrix_to_gpu, free_matrix_gpu
    public :: prepare_matrix_backend, release_matrix_backend
    public :: quicksolve, local_direct_solve

    type, abstract :: MatBase
        integer :: nd = 0
        integer :: nrows = 0
        integer :: ncols = 0
        integer :: nnz = 0

        integer :: preferred_cuda_storage = cuda_storage_auto
        integer :: active_cuda_storage    = cuda_storage_none
        logical :: gpu_uploaded           = .false.
    contains
        procedure(MatVec_interface), deferred, pass :: matvec
        procedure(MatVec_interface), deferred, pass :: transpose_matvec
        procedure(get_value_interface), deferred, pass :: get_value
    end type MatBase

    abstract interface
        subroutine MatVec_interface(this, x, y, params)
            import :: MatBase, BackendVector, IterLinAlgParams
            class(MatBase), intent(in) :: this
            type(BackendVector), intent(inout) :: x
            type(BackendVector), intent(inout) :: y
            type(IterLinAlgParams), intent(in), optional :: params
        end subroutine MatVec_interface

        real(real64) function get_value_interface(this, i, j)
            import :: MatBase, real64
            class(MatBase), intent(in) :: this
            integer, intent(in) :: i, j
        end function get_value_interface
    end interface

    type, extends(MatBase) :: MatCSR
        integer, allocatable :: rowptr(:)
        integer, allocatable :: colind(:)
        real(wp), allocatable :: values(:)
#ifdef USE_CUDA
        type(CudaCSR) :: gpu
#endif
    contains
        procedure, pass :: matvec => matvec_csr
        procedure, pass :: transpose_matvec => transpose_matvec_csr
        procedure, pass :: get_value => get_value_csr
    end type MatCSR

    type, extends(MatBase) :: MatCSC
        integer, allocatable :: colptr(:)
        integer, allocatable :: rowind(:)
        real(wp), allocatable :: values(:)
#ifdef USE_CUDA
        type(CudaCSC) :: gpu
        type(CudaCSR) :: gpu_relax
        logical :: gpu_relax_uploaded = .false.
#endif
    contains
        procedure, pass :: matvec => matvec_csc
        procedure, pass :: transpose_matvec => transpose_matvec_csc
        procedure, pass :: get_value => get_value_csc
    end type MatCSC

    type, extends(MatBase) :: MatCOO
        integer, allocatable :: rowind(:)
        integer, allocatable :: colind(:)
        real(wp), allocatable :: values(:)
#ifdef USE_CUDA
        type(CudaCOO) :: gpu
        type(CudaCSR) :: gpu_relax
        logical :: gpu_relax_uploaded = .false.
#endif
    contains
        procedure, pass :: matvec => matvec_coo
        procedure, pass :: transpose_matvec => transpose_matvec_coo
        procedure, pass :: get_value => get_value_coo
    end type MatCOO

    type, extends(MatBase) :: DenseMat
        real(wp), allocatable :: values(:,:)
#ifdef USE_CUDA
        type(CudaDense) :: gpu
#endif
    contains
        procedure, pass :: matvec => matvec_dense
        procedure, pass :: transpose_matvec => transpose_matvec_dense
        procedure, pass :: get_value => get_value_dense
    end type DenseMat

    type, public :: int_vector
        integer, allocatable :: data(:)
    end type int_vector

    type, public :: real_vector
        real(wp), allocatable :: data(:)
    end type real_vector

    interface quicksolve
        module procedure quicksolve_matbase
        module procedure quicksolve_dense_array
    end interface

contains

    integer function selected_work_backend(work_items, x, params) result(backend)
        integer, intent(in) :: work_items
        type(BackendVector), intent(in) :: x
        type(IterLinAlgParams), intent(in), optional :: params

        backend = choose_vector_backend(max(0, work_items), params, &
                                        x%preferred_backend)
    end function selected_work_backend


    logical function should_parallel_work(work_items, params) result(do_parallel)
        integer, intent(in) :: work_items
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend

        backend = choose_vector_backend(max(0, work_items), params)
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid
    end function should_parallel_work


    subroutine require_input_size(x, required_size, where)
        type(BackendVector), intent(in) :: x
        integer, intent(in) :: required_size
        character(*), intent(in) :: where

        if (.not. x%is_allocated()) then
            error stop trim(where)//': input vector is not allocated'
        end if

        if (x%n /= required_size) then
            error stop trim(where)//': input vector size mismatch'
        end if
    end subroutine require_input_size


    subroutine prepare_host_output(y, n, preferred_backend)
        type(BackendVector), intent(inout) :: y
        integer, intent(in) :: n, preferred_backend

        if (.not. y%is_allocated() .or. y%n /= n) then
            call y%allocate_vector(n, preferred_backend)
        else
            call y%set_preferred_backend(preferred_backend)
        end if

        y%host_valid = .false.
        y%device_valid = .false.
    end subroutine prepare_host_output


    subroutine require_cuda_matrix(uploaded, where)
        logical, intent(in) :: uploaded
        character(*), intent(in) :: where

        if (.not. uploaded) then
            error stop trim(where)// &
                ': CUDA selected but matrix has not been uploaded'
        end if
    end subroutine require_cuda_matrix


    subroutine matvec_csr(this, x, y, params)
        class(MatCSR), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: i, j, backend
        logical :: do_parallel

        call require_input_size(x, this%ncols, 'matvec_csr')
        backend = selected_work_backend(this%nnz, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'matvec_csr')
            call cuda_csr_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%nrows, backend)
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,j) if(do_parallel) schedule(static)
#endif
        do i = 1, this%nrows
            y%host_values(i) = 0.0_wp
            do j = this%rowptr(i), this%rowptr(i+1)-1
                y%host_values(i) = y%host_values(i) + &
                    this%values(j)*x%host_values(this%colind(j))
            end do
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine matvec_csr


    subroutine matvec_csc(this, x, y, params)
        class(MatCSC), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: i, j, backend
        real(wp) :: contribution
        logical :: do_parallel

        call require_input_size(x, this%ncols, 'matvec_csc')
        backend = selected_work_backend(this%nnz, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'matvec_csc')
            call cuda_csc_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%nrows, backend)
        y%host_values = 0.0_wp
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,j,contribution) if(do_parallel) schedule(static)
#endif
        do i = 1, this%ncols
            do j = this%colptr(i), this%colptr(i+1)-1
                contribution = this%values(j)*x%host_values(i)
#ifdef _OPENMP
!$omp atomic update
#endif
                y%host_values(this%rowind(j)) = &
                    y%host_values(this%rowind(j)) + contribution
            end do
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine matvec_csc


    subroutine matvec_coo(this, x, y, params)
        class(MatCOO), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: k, backend
        real(wp) :: contribution
        logical :: do_parallel

        call require_input_size(x, this%ncols, 'matvec_coo')
        backend = selected_work_backend(this%nnz, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'matvec_coo')
            call cuda_coo_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%nrows, backend)
        y%host_values = 0.0_wp
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(k,contribution) if(do_parallel) schedule(static)
#endif
        do k = 1, this%nnz
            contribution = this%values(k)*x%host_values(this%colind(k))
#ifdef _OPENMP
!$omp atomic update
#endif
            y%host_values(this%rowind(k)) = &
                y%host_values(this%rowind(k)) + contribution
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine matvec_coo


    subroutine matvec_dense(this, x, y, params)
        class(DenseMat), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: i, j, backend
        logical :: do_parallel

        call require_input_size(x, this%ncols, 'matvec_dense')
        backend = selected_work_backend(this%nrows*this%ncols, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'matvec_dense')
            call cuda_dense_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%nrows, backend)
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,j) if(do_parallel) schedule(static)
#endif
        do i = 1, this%nrows
            y%host_values(i) = 0.0_wp
            do j = 1, this%ncols
                y%host_values(i) = y%host_values(i) + &
                    this%values(i,j)*x%host_values(j)
            end do
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine matvec_dense


    subroutine transpose_matvec_csr(this, x, y, params)
        class(MatCSR), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: i, j, backend
        real(wp) :: contribution
        logical :: do_parallel

        call require_input_size(x, this%nrows, 'transpose_matvec_csr')
        backend = selected_work_backend(this%nnz, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'transpose_matvec_csr')
            call cuda_csr_t_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%ncols, backend)
        y%host_values = 0.0_wp
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,j,contribution) if(do_parallel) schedule(static)
#endif
        do i = 1, this%nrows
            do j = this%rowptr(i), this%rowptr(i+1)-1
                contribution = this%values(j)*x%host_values(i)
#ifdef _OPENMP
!$omp atomic update
#endif
                y%host_values(this%colind(j)) = &
                    y%host_values(this%colind(j)) + contribution
            end do
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine transpose_matvec_csr


    subroutine transpose_matvec_csc(this, x, y, params)
        class(MatCSC), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: i, j, backend
        logical :: do_parallel

        call require_input_size(x, this%nrows, 'transpose_matvec_csc')
        backend = selected_work_backend(this%nnz, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'transpose_matvec_csc')
            call cuda_csc_t_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%ncols, backend)
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,j) if(do_parallel) schedule(static)
#endif
        do i = 1, this%ncols
            y%host_values(i) = 0.0_wp
            do j = this%colptr(i), this%colptr(i+1)-1
                y%host_values(i) = y%host_values(i) + &
                    this%values(j)*x%host_values(this%rowind(j))
            end do
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine transpose_matvec_csc


    subroutine transpose_matvec_coo(this, x, y, params)
        class(MatCOO), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: k, backend
        real(wp) :: contribution
        logical :: do_parallel

        call require_input_size(x, this%nrows, 'transpose_matvec_coo')
        backend = selected_work_backend(this%nnz, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'transpose_matvec_coo')
            call cuda_coo_t_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%ncols, backend)
        y%host_values = 0.0_wp
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(k,contribution) if(do_parallel) schedule(static)
#endif
        do k = 1, this%nnz
            contribution = this%values(k)*x%host_values(this%rowind(k))
#ifdef _OPENMP
!$omp atomic update
#endif
            y%host_values(this%colind(k)) = &
                y%host_values(this%colind(k)) + contribution
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine transpose_matvec_coo


    subroutine transpose_matvec_dense(this, x, y, params)
        class(DenseMat), intent(in) :: this
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: i, j, backend
        logical :: do_parallel

        call require_input_size(x, this%nrows, 'transpose_matvec_dense')
        backend = selected_work_backend(this%nrows*this%ncols, x, params)

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call require_cuda_matrix(this%gpu_uploaded, 'transpose_matvec_dense')
            call cuda_dense_t_matvec(this%gpu, x, y)
            return
        end if
#endif

        call x%ensure_host()
        call prepare_host_output(y, this%ncols, backend)
        do_parallel = backend == backend_openmp .or. backend == backend_hybrid

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,j) if(do_parallel) schedule(static)
#endif
        do j = 1, this%ncols
            y%host_values(j) = 0.0_wp
            do i = 1, this%nrows
                y%host_values(j) = y%host_values(j) + &
                    this%values(i,j)*x%host_values(i)
            end do
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call y%mark_host_modified()
    end subroutine transpose_matvec_dense

    real(wp) function get_value_csr(this, i, j) result(val)
        class(MatCSR), intent(in) :: this
        integer, intent(in) :: i, j
        integer :: k

        if (i < 1 .or. i > this%nrows .or. j < 1 .or. j > this%ncols) then
            val = 0.0_wp
            return
        end if

        val = 0.0_wp
        do k = this%rowptr(i), this%rowptr(i+1)-1
            if (this%colind(k) == j) then
                val = this%values(k)
                return
            end if
        end do
    end function get_value_csr


    real(wp) function get_value_csc(this, i, j) result(val)
        class(MatCSC), intent(in) :: this
        integer, intent(in) :: i, j
        integer :: k

        if (i < 1 .or. i > this%nrows .or. j < 1 .or. j > this%ncols) then
            val = 0.0_wp
            return
        end if

        val = 0.0_wp
        do k = this%colptr(j), this%colptr(j+1)-1
            if (this%rowind(k) == i) then
                val = this%values(k)
                return
            end if
        end do
    end function get_value_csc


    real(wp) function get_value_coo(this, i, j) result(val)
        class(MatCOO), intent(in) :: this
        integer, intent(in) :: i, j
        integer :: k

        if (i < 1 .or. i > this%nrows .or. j < 1 .or. j > this%ncols) then
            val = 0.0_wp
            return
        end if

        val = 0.0_wp
        do k = 1, this%nnz
            if (this%rowind(k) == i .and. this%colind(k) == j) then
                val = val + this%values(k)
            end if
        end do
    end function get_value_coo


    real(wp) function get_value_dense(this, i, j) result(val)
        class(DenseMat), intent(in) :: this
        integer, intent(in) :: i, j

        if (i < 1 .or. i > this%nrows .or. j < 1 .or. j > this%ncols) then
            val = 0.0_wp
            return
        end if

        val = this%values(i, j)
    end function get_value_dense


    ! =============================================
    ! Creation routines
    ! =============================================
    function create_matrix(format, nd, nnz_capacity) result(mat)
        character(*), intent(in) :: format
        integer, intent(in) :: nd
        integer, intent(in), optional :: nnz_capacity
        class(MatBase), allocatable :: mat

        mat = create_matrix_rect(format, nd, nd, nnz_capacity)
    end function create_matrix


    function create_matrix_rect(format, nrows, ncols, nnz_capacity) result(mat)
        character(*), intent(in) :: format
        integer, intent(in) :: nrows, ncols
        integer, intent(in), optional :: nnz_capacity
        class(MatBase), allocatable :: mat
        integer :: cap

        if (nrows < 0 .or. ncols < 0) error stop "create_matrix_rect: negative dimensions"

        cap = 0
        if (present(nnz_capacity)) cap = nnz_capacity
        if (cap < 0) error stop "create_matrix_rect: negative nnz capacity"

        select case (trim(adjustl(format)))
        case ("csr", "CSR")
            block
                type(MatCSR), allocatable :: t
                allocate(t)
                t%nrows = nrows
                t%ncols = ncols
                t%nd = nrows
                t%nnz = 0
                allocate(t%rowptr(nrows+1), source=1)
                if (cap > 0) allocate(t%colind(cap), t%values(cap))
                call move_alloc(t, mat)
            end block

        case ("csc", "CSC")
            block
                type(MatCSC), allocatable :: t
                allocate(t)
                t%nrows = nrows
                t%ncols = ncols
                t%nd = nrows
                t%nnz = 0
                allocate(t%colptr(ncols+1), source=1)
                if (cap > 0) allocate(t%rowind(cap), t%values(cap))
                call move_alloc(t, mat)
            end block

        case ("coo", "COO")
            block
                type(MatCOO), allocatable :: t
                allocate(t)
                t%nrows = nrows
                t%ncols = ncols
                t%nd = nrows
                t%nnz = 0
                if (cap > 0) allocate(t%rowind(cap), t%colind(cap), t%values(cap))
                call move_alloc(t, mat)
            end block

        case ("dense", "DENSE")
            block
                type(DenseMat), allocatable :: t
                allocate(t)
                t%nrows = nrows
                t%ncols = ncols
                t%nd = nrows
                t%nnz = nrows * ncols
                allocate(t%values(nrows, ncols), source=0.0_wp)
                call move_alloc(t, mat)
            end block

        case default
            print *, "create_matrix_rect: unknown format ", trim(format)
            error stop
        end select
    end function create_matrix_rect


    function create_from_coo(nrows, ncols, rows, cols, vals, format) result(mat)
        integer, intent(in) :: nrows, ncols
        integer, intent(in) :: rows(:), cols(:)
        real(wp), intent(in) :: vals(:)
        character(*), intent(in) :: format
        class(MatBase), allocatable :: mat
        integer :: nnz

        nnz = size(vals)

        if (nrows < 0 .or. ncols < 0) error stop "create_from_coo: negative dimensions"
        if (size(rows) /= nnz .or. size(cols) /= nnz) &
            error stop "create_from_coo: inconsistent array sizes"
        if (nnz > 0) then
            if (minval(rows) < 1 .or. maxval(rows) > nrows) error stop "create_from_coo: row index out of range"
            if (minval(cols) < 1 .or. maxval(cols) > ncols) error stop "create_from_coo: col index out of range"
        end if

        select case (trim(adjustl(format)))
        case ("csr", "CSR")
            block
                type(MatCSR), allocatable :: t
                allocate(t)
                call coo_to_csr(nrows, ncols, rows, cols, vals, t)
                call move_alloc(t, mat)
            end block

        case ("csc", "CSC")
            block
                type(MatCSC), allocatable :: t
                allocate(t)
                call coo_to_csc(nrows, ncols, rows, cols, vals, t)
                call move_alloc(t, mat)
            end block

        case ("coo", "COO")
            block
                type(MatCOO), allocatable :: t
                allocate(t)
                t%nrows = nrows
                t%ncols = ncols
                t%nd = nrows
                t%nnz = nnz
                allocate(t%rowind(nnz), t%colind(nnz), t%values(nnz))
                t%rowind = rows
                t%colind = cols
                t%values = vals
                call move_alloc(t, mat)
            end block

        case ("dense", "DENSE")
            block
                type(DenseMat), allocatable :: t
                allocate(t)
                call coo_to_dense(nrows, ncols, rows, cols, vals, t)
                call move_alloc(t, mat)
            end block

        case default
            print *, "create_from_coo: unknown format ", trim(format)
            error stop
        end select
    end function create_from_coo


    function create_from_coo_square(nd, rows, cols, vals, format) result(mat)
        integer, intent(in) :: nd
        integer, intent(in) :: rows(:), cols(:)
        real(wp), intent(in) :: vals(:)
        character(*), intent(in) :: format
        class(MatBase), allocatable :: mat

        mat = create_from_coo(nd, nd, rows, cols, vals, format)
    end function create_from_coo_square


        subroutine argsort_coo(a, b, perm)
        integer, intent(in)    :: a(:), b(:)
        integer, intent(inout) :: perm(:)
        integer :: n, i, j, tmp

        n = size(perm)

        do i = 2, n
            tmp = perm(i)
            j = i - 1

            do while (j >= 1)
                if (a(perm(j)) < a(tmp) .or. &
                   (a(perm(j)) == a(tmp) .and. b(perm(j)) <= b(tmp))) exit
                perm(j+1) = perm(j)
                j = j - 1
            end do

            perm(j+1) = tmp
        end do
    end subroutine argsort_coo


     function create_from_file(filename, out_format, in_format) result(mat)
        character(*), intent(in) :: filename
        character(*), intent(in), optional :: out_format, in_format
        class(MatBase), allocatable :: mat

        character(len=32) :: fmt_in, fmt_out
        integer, allocatable :: rows(:), cols(:)
        real(wp), allocatable :: vals(:)
        integer :: nrows, ncols

        fmt_out = "csr"
        if (present(out_format)) fmt_out = trim(adjustl(out_format))

        fmt_in = ""
        if (present(in_format)) fmt_in = trim(adjustl(in_format))

        if (fmt_in == "") call auto_detect_format(filename, fmt_in)

        select case (trim(fmt_in))
        case ("mtx", "MTX", "matrixmarket", "MatrixMarket")
            call read_matrix_market(filename, nrows, ncols, rows, cols, vals)
        case ("coo", "COO", "txt", "TXT", "dat", "DAT", "coo_text")
            call read_coo_text(filename, nrows, ncols, rows, cols, vals)
        case ("csv", "CSV")
            call read_csv(filename, nrows, ncols, rows, cols, vals)
        case ("json", "JSON")
            call read_json(filename, nrows, ncols, rows, cols, vals)
        case default
            print *, "create_from_file: unsupported input format ", trim(fmt_in)
            error stop
        end select

        mat = create_from_coo(nrows, ncols, rows, cols, vals, fmt_out)
    end function create_from_file


    subroutine auto_detect_format(filename, fmt)
        character(*), intent(in)  :: filename
        character(*), intent(out) :: fmt

        character(len=:), allocatable :: f

        f = lowercase_string(trim(filename))

        if (ends_with(f, ".mtx")) then
            fmt = "mtx"
        else if (ends_with(f, ".csv")) then
            fmt = "csv"
        else if (ends_with(f, ".json")) then
            fmt = "json"
        else
            fmt = "coo_text"
        end if
    end subroutine auto_detect_format


    logical function ends_with(s, suffix) result(ok)
        character(*), intent(in) :: s, suffix
        integer :: ls, lf

        ls = len_trim(s)
        lf = len_trim(suffix)

        if (lf > ls) then
            ok = .false.
        else
            ok = s(ls-lf+1:ls) == suffix(1:lf)
        end if
    end function ends_with


    function lowercase_string(s) result(out)
        character(*), intent(in) :: s
        character(len=len_trim(s)) :: out

        integer :: i, ia

        do i = 1, len_trim(s)
            ia = iachar(s(i:i))
            if (ia >= iachar("A") .and. ia <= iachar("Z")) then
                out(i:i) = achar(ia + 32)
            else
                out(i:i) = s(i:i)
            end if
        end do
    end function lowercase_string


    subroutine coo_to_csr(nrows, ncols, rows, cols, vals, csr)
        integer, intent(in) :: nrows, ncols
        integer, intent(in) :: rows(:), cols(:)
        real(wp), intent(in) :: vals(:)
        type(MatCSR), intent(out) :: csr

        integer, allocatable :: perm(:)
        integer, allocatable :: tmp_col(:)
        real(wp), allocatable :: tmp_val(:)
        integer :: i, k, nnz, cur_row

        nnz = size(vals)

        csr%nrows = nrows
        csr%ncols = ncols
        csr%nd = nrows

        allocate(perm(nnz))
        perm = [(i, i = 1, nnz)]

        call argsort_coo(rows, cols, perm)

        allocate(csr%rowptr(nrows+1), source=0)
        allocate(tmp_col(nnz), tmp_val(nnz))

        k = 0
        csr%rowptr(1) = 1

        do i = 1, nnz
            cur_row = rows(perm(i))

            if (k == 0) then
                k = 1
                tmp_col(k) = cols(perm(i))
                tmp_val(k) = vals(perm(i))
            else if (i == 1) then
                k = k + 1
                tmp_col(k) = cols(perm(i))
                tmp_val(k) = vals(perm(i))
            else if (cur_row /= rows(perm(i-1))) then
                k = k + 1
                tmp_col(k) = cols(perm(i))
                tmp_val(k) = vals(perm(i))
            else if (tmp_col(k) /= cols(perm(i))) then
                k = k + 1
                tmp_col(k) = cols(perm(i))
                tmp_val(k) = vals(perm(i))
            else
                tmp_val(k) = tmp_val(k) + vals(perm(i))
            end if

            if (i == nnz) then
                csr%rowptr(cur_row + 1) = k + 1
            else if (rows(perm(i+1)) > cur_row) then
                csr%rowptr(cur_row + 1) = k + 1
            end if
        end do

        do i = 2, nrows + 1
            if (csr%rowptr(i) == 0) csr%rowptr(i) = csr%rowptr(i-1)
        end do

        csr%nnz = k
        allocate(csr%colind(k), csr%values(k))
        if (k > 0) then
            csr%colind = tmp_col(1:k)
            csr%values = tmp_val(1:k)
        end if
    end subroutine coo_to_csr


    subroutine coo_to_csc(nrows, ncols, rows, cols, vals, csc)
        integer, intent(in) :: nrows, ncols
        integer, intent(in) :: rows(:), cols(:)
        real(wp), intent(in) :: vals(:)
        type(MatCSC), intent(out) :: csc

        integer, allocatable :: perm(:)
        integer, allocatable :: tmp_row(:)
        real(wp), allocatable :: tmp_val(:)
        integer :: i, k, nnz, cur_col

        nnz = size(vals)

        csc%nrows = nrows
        csc%ncols = ncols
        csc%nd = nrows

        allocate(perm(nnz))
        perm = [(i, i = 1, nnz)]

        call argsort_coo(cols, rows, perm)

        allocate(csc%colptr(ncols+1), source=0)
        allocate(tmp_row(nnz), tmp_val(nnz))

        k = 0
        csc%colptr(1) = 1

        do i = 1, nnz
            cur_col = cols(perm(i))

            if (k == 0) then
                k = 1
                tmp_row(k) = rows(perm(i))
                tmp_val(k) = vals(perm(i))
            else if (i == 1) then
                k = k + 1
                tmp_row(k) = rows(perm(i))
                tmp_val(k) = vals(perm(i))
            else if (cur_col /= cols(perm(i-1))) then
                k = k + 1
                tmp_row(k) = rows(perm(i))
                tmp_val(k) = vals(perm(i))
            else if (tmp_row(k) /= rows(perm(i))) then
                k = k + 1
                tmp_row(k) = rows(perm(i))
                tmp_val(k) = vals(perm(i))
            else
                tmp_val(k) = tmp_val(k) + vals(perm(i))
            end if

            if (i == nnz) then
                csc%colptr(cur_col + 1) = k + 1
            else if (cols(perm(i+1)) > cur_col) then
                csc%colptr(cur_col + 1) = k + 1
            end if
        end do

        do i = 2, ncols + 1
            if (csc%colptr(i) == 0) csc%colptr(i) = csc%colptr(i-1)
        end do

        csc%nnz = k
        allocate(csc%rowind(k), csc%values(k))
        if (k > 0) then
            csc%rowind = tmp_row(1:k)
            csc%values = tmp_val(1:k)
        end if
    end subroutine coo_to_csc


    subroutine coo_to_dense(nrows, ncols, rows, cols, vals, dense)
        integer, intent(in) :: nrows, ncols
        integer, intent(in) :: rows(:), cols(:)
        real(wp), intent(in) :: vals(:)
        type(DenseMat), intent(out) :: dense

        integer :: k
        logical :: do_parallel

        dense%nrows = nrows
        dense%ncols = ncols
        dense%nd = nrows
        dense%nnz = nrows * ncols

        allocate(dense%values(nrows, ncols), source=0.0_wp)

        do_parallel = should_parallel_work(size(vals))

#ifdef _OPENMP
!$omp parallel do default(shared) private(k) if(do_parallel) schedule(static)
#endif
        do k = 1, size(vals)
#ifdef _OPENMP
!$omp atomic update
#endif
            dense%values(rows(k), cols(k)) = dense%values(rows(k), cols(k)) + vals(k)
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
    end subroutine coo_to_dense   


    subroutine read_matrix_market(filename, nrows, ncols, rows, cols, vals)
        character(*), intent(in) :: filename
        integer, intent(out) :: nrows, ncols
        integer, allocatable, intent(out) :: rows(:), cols(:)
        real(wp), allocatable, intent(out) :: vals(:)

        integer :: unit, i, nnz
        character(len=512) :: line

        open(newunit=unit, file=filename, status="old", action="read")

        do
            read(unit, "(A)") line
            if (len_trim(line) == 0) cycle
            if (line(1:1) /= "%") exit
        end do

        read(line, *) nrows, ncols, nnz

        allocate(rows(nnz), cols(nnz), vals(nnz))

        do i = 1, nnz
            read(unit, *) rows(i), cols(i), vals(i)
        end do

        close(unit)
    end subroutine read_matrix_market


    subroutine read_coo_text(filename, nrows, ncols, rows, cols, vals)
        character(*), intent(in) :: filename
        integer, intent(out) :: nrows, ncols
        integer, allocatable, intent(out) :: rows(:), cols(:)
        real(wp), allocatable, intent(out) :: vals(:)

        integer :: unit, i, nnz, max_row, max_col

        open(newunit=unit, file=filename, status="old", action="read")

        read(unit, *) nrows, ncols, nnz

        allocate(rows(nnz), cols(nnz), vals(nnz))

        max_row = 0
        max_col = 0

        do i = 1, nnz
            read(unit, *) rows(i), cols(i), vals(i)
            max_row = max(max_row, rows(i))
            max_col = max(max_col, cols(i))
        end do

        close(unit)

        if (nrows < max_row) nrows = max_row
        if (ncols < max_col) ncols = max_col
    end subroutine read_coo_text


    subroutine read_csv(filename, nrows, ncols, rows, cols, vals)
        character(*), intent(in) :: filename
        integer, intent(out) :: nrows, ncols
        integer, allocatable, intent(out) :: rows(:), cols(:)
        real(wp), allocatable, intent(out) :: vals(:)

        integer :: unit, i, nnz

        open(newunit=unit, file=filename, status="old", action="read")

        read(unit, *) nrows, ncols, nnz

        allocate(rows(nnz), cols(nnz), vals(nnz))

        do i = 1, nnz
            read(unit, *) rows(i), cols(i), vals(i)
        end do

        close(unit)
    end subroutine read_csv


    subroutine read_json(filename, nrows, ncols, rows, cols, vals)
        character(*), intent(in) :: filename
        integer, intent(out) :: nrows, ncols
        integer, allocatable, intent(out) :: rows(:), cols(:)
        real(wp), allocatable, intent(out) :: vals(:)

        character(len=:), allocatable :: text
        character(len=4096) :: line
        integer :: unit, ios

        text = ''
        open(newunit=unit,file=filename,status='old',action='read',iostat=ios)
        if (ios /= 0) error stop 'read_json: cannot open file'
        do
            read(unit,'(A)',iostat=ios) line
            if (ios /= 0) exit
            text = text // trim(line)
        end do
        close(unit)

        call json_get_integer(text,'nrows',nrows)
        call json_get_integer(text,'ncols',ncols)
        call json_get_integer_array(text,'rows',rows)
        call json_get_integer_array(text,'cols',cols)
        call json_get_real_array(text,'values',vals)
        if (size(rows) /= size(cols) .or. size(rows) /= size(vals)) &
            error stop 'read_json: rows, cols, and values lengths differ'
    end subroutine read_json

    subroutine json_get_integer(text,key,value)
        character(*), intent(in) :: text,key
        integer, intent(out) :: value
        integer :: p,c,e,ios
        character(len=:), allocatable :: token
        p=index(text,'"'//trim(key)//'"')
        if(p==0) error stop 'JSON missing integer key: '//trim(key)
        c=index(text(p:),':')+p-1
        e=c+1
        do while(e<=len(text) .and. index(' +-0123456789',text(e:e))>0); e=e+1; end do
        token=adjustl(text(c+1:e-1)); read(token,*,iostat=ios)value
        if(ios/=0) error stop 'Invalid JSON integer: '//trim(key)
    end subroutine json_get_integer

    subroutine json_array_bounds(text,key,a,b)
        character(*),intent(in)::text,key
        integer,intent(out)::a,b
        integer::p
        p=index(text,'"'//trim(key)//'"')
        if(p==0) error stop 'JSON missing array key: '//trim(key)
        a=index(text(p:),'[')+p-1
        if(a<p) error stop 'Invalid JSON array: '//trim(key)
        b=index(text(a:),']')+a-1
        if(b<a) error stop 'Invalid JSON array terminator: '//trim(key)
    end subroutine json_array_bounds

    subroutine json_get_integer_array(text,key,array)
        character(*),intent(in)::text,key
        integer,allocatable,intent(out)::array(:)
        integer::a,b,n,i,start,comma,ios
        character(len=:),allocatable::body,token
        call json_array_bounds(text,key,a,b); body=trim(text(a+1:b-1))
        if(len_trim(body)==0) then; allocate(array(0)); return; end if
        n=1; do i=1,len_trim(body); if(body(i:i)==',') n=n+1; end do
        allocate(array(n)); start=1
        do i=1,n
            comma=index(body(start:),',')
            if(comma==0) then; token=body(start:); else; token=body(start:start+comma-2); end if
            read(token,*,iostat=ios) array(i); if(ios/=0) error stop 'Invalid JSON integer array'
            if(comma>0) start=start+comma
        end do
    end subroutine json_get_integer_array

    subroutine json_get_real_array(text,key,array)
        character(*),intent(in)::text,key
        real(wp),allocatable,intent(out)::array(:)
        integer::a,b,n,i,start,comma,ios
        character(len=:),allocatable::body,token
        call json_array_bounds(text,key,a,b); body=trim(text(a+1:b-1))
        if(len_trim(body)==0) then; allocate(array(0)); return; end if
        n=1; do i=1,len_trim(body); if(body(i:i)==',') n=n+1; end do
        allocate(array(n)); start=1
        do i=1,n
            comma=index(body(start:),',')
            if(comma==0) then; token=body(start:); else; token=body(start:start+comma-2); end if
            read(token,*,iostat=ios) array(i); if(ios/=0) error stop 'Invalid JSON real array'
            if(comma>0) start=start+comma
        end do
    end subroutine json_get_real_array


    function get_matrix_format(mat) result(fmt)
        class(MatBase), intent(in) :: mat
        character(len=8) :: fmt

        select type (mat)
        type is (MatCSR)
            fmt = "csr"
        type is (MatCSC)
            fmt = "csc"
        type is (MatCOO)
            fmt = "coo"
        type is (DenseMat)
            fmt = "dense"
        class default
            fmt = "unknown"
        end select
    end function get_matrix_format

    ! =============================================
    ! CPU GPU Memory Swap
    ! =============================================


    subroutine prepare_matrix_backend(mat, params)
        class(MatBase), intent(inout) :: mat
        type(IterLinAlgParams), intent(in), optional :: params

        type(IterLinAlgParams) :: p
        integer :: backend

        p = IterLinAlgParams()
        if (present(params)) p = params

        backend = choose_vector_backend(max(mat%nnz,mat%nrows), p)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            if (.not. mat%gpu_uploaded) call upload_matrix_to_gpu(mat,p)
#else
            error stop 'prepare_matrix_backend: CUDA selected but not compiled'
#endif
        case default
            ! Serial/OpenMP use the existing host representation.
        end select
    end subroutine prepare_matrix_backend


    subroutine release_matrix_backend(mat)
        class(MatBase), intent(inout) :: mat
        call free_matrix_gpu(mat)
    end subroutine release_matrix_backend


    subroutine upload_matrix_to_gpu(mat, params)
        class(MatBase), intent(inout) :: mat
        type(IterLinAlgParams), intent(in), optional :: params

#ifndef USE_CUDA
        mat%gpu_uploaded = .false.
        mat%active_cuda_storage = cuda_storage_none
#else
        select type (mat)
        type is (MatCSR)
            if (mat%gpu_uploaded) call cuda_free_csr(mat%gpu)
            call cuda_upload_csr(mat%nrows, mat%ncols, mat%rowptr, mat%colind, mat%values, mat%gpu)
        type is (MatCSC)
            block
                integer, allocatable :: rows(:), cols(:)
                real(wp), allocatable :: vals(:)
                integer :: col, k, q
                if (mat%gpu_uploaded) call cuda_free_csc(mat%gpu)
                if (mat%gpu_relax_uploaded) call cuda_free_csr(mat%gpu_relax)
                call cuda_upload_csc(mat%nrows, mat%ncols, mat%colptr, mat%rowind, mat%values, mat%gpu)
                allocate(rows(mat%nnz), cols(mat%nnz), vals(mat%nnz))
                q = 0
                do col = 1, mat%ncols
                    do k = mat%colptr(col), mat%colptr(col+1)-1
                        q = q + 1
                        rows(q) = mat%rowind(k)
                        cols(q) = col
                        vals(q) = mat%values(k)
                    end do
                end do
                block
                    type(MatCSR) :: cache
                    call coo_to_csr(mat%nrows,mat%ncols,rows,cols,vals,cache)
                    call cuda_upload_csr(cache%nrows,cache%ncols,cache%rowptr,cache%colind,cache%values,mat%gpu_relax)
                end block
                mat%gpu_relax_uploaded = .true.
            end block
        type is (MatCOO)
            block
                type(MatCSR) :: cache
                if (mat%gpu_uploaded) call cuda_free_coo(mat%gpu)
                if (mat%gpu_relax_uploaded) call cuda_free_csr(mat%gpu_relax)
                call cuda_upload_coo(mat%nrows, mat%ncols, mat%rowind, mat%colind, mat%values, mat%gpu)
                call coo_to_csr(mat%nrows,mat%ncols,mat%rowind,mat%colind,mat%values,cache)
                call cuda_upload_csr(cache%nrows,cache%ncols,cache%rowptr,cache%colind,cache%values,mat%gpu_relax)
                mat%gpu_relax_uploaded = .true.
            end block
        type is (DenseMat)
            if (mat%gpu_uploaded) call cuda_free_dense(mat%gpu)
            call cuda_upload_dense(mat%values, mat%gpu)
        class default
            error stop "upload_matrix_to_gpu: unsupported matrix type"
        end select

        mat%gpu_uploaded = .true.
        mat%active_cuda_storage = cuda_storage_persistent
#endif
    end subroutine upload_matrix_to_gpu


    subroutine free_matrix_gpu(mat)
        class(MatBase), intent(inout) :: mat

#ifndef USE_CUDA
        mat%gpu_uploaded = .false.
        mat%active_cuda_storage = cuda_storage_none
#else
        if (.not. mat%gpu_uploaded) return

        select type (mat)
        type is (MatCSR)
            call cuda_free_csr(mat%gpu)
        type is (MatCSC)
            call cuda_free_csc(mat%gpu)
            if (mat%gpu_relax_uploaded) call cuda_free_csr(mat%gpu_relax)
            mat%gpu_relax_uploaded = .false.
        type is (MatCOO)
            call cuda_free_coo(mat%gpu)
            if (mat%gpu_relax_uploaded) call cuda_free_csr(mat%gpu_relax)
            mat%gpu_relax_uploaded = .false.
        type is (DenseMat)
            call cuda_free_dense(mat%gpu)
        class default
            error stop "free_matrix_gpu: unsupported matrix type"
        end select

        mat%gpu_uploaded = .false.
        mat%active_cuda_storage = cuda_storage_none
#endif
    end subroutine free_matrix_gpu

    ! =============================================
    ! Efficient Block Extraction
    ! =============================================
    function extract_block(mat, row_start, row_end, col_start, col_end) result(block)
        class(MatBase), intent(in) :: mat
        integer, intent(in) :: row_start, row_end, col_start, col_end
        class(MatBase), allocatable :: block

        integer :: nrows, ncols

        nrows = row_end - row_start + 1
        ncols = col_end - col_start + 1

        if (nrows <= 0 .or. ncols <= 0) &
            error stop "extract_block: invalid index range"

        if (row_start < 1 .or. row_end > mat%nrows .or. &
            col_start < 1 .or. col_end > mat%ncols) &
            error stop "extract_block: index range out of bounds"

        block = create_matrix_rect(get_matrix_format(mat), nrows, ncols)

        select type (mat)
        type is (MatCSR)
            call extract_block_csr(mat, row_start, row_end, col_start, col_end, block)
        type is (MatCSC)
            call extract_block_csc(mat, row_start, row_end, col_start, col_end, block)
        type is (MatCOO)
            call extract_block_coo(mat, row_start, row_end, col_start, col_end, block)
        type is (DenseMat)
            call extract_block_dense(mat, row_start, row_end, col_start, col_end, block)
        class default
            error stop "extract_block: unsupported matrix type"
        end select
    end function extract_block


    subroutine extract_block_csr(mat, rs, re, cs, ce, block)
        type(MatCSR), intent(in) :: mat
        integer, intent(in) :: rs, re, cs, ce
        class(MatBase), intent(inout) :: block

        integer :: i, k, nnz_count
        integer, allocatable :: rowptr(:), colind(:)
        real(wp), allocatable :: values(:)

        nnz_count = 0
        allocate(rowptr(re-rs+2), source=0)
        rowptr(1) = 1

        do i = rs, re
            do k = mat%rowptr(i), mat%rowptr(i+1)-1
                if (mat%colind(k) >= cs .and. mat%colind(k) <= ce) &
                    nnz_count = nnz_count + 1
            end do
            rowptr(i-rs+2) = nnz_count + 1
        end do

        allocate(colind(nnz_count), values(nnz_count))
        nnz_count = 0

        do i = rs, re
            do k = mat%rowptr(i), mat%rowptr(i+1)-1
                if (mat%colind(k) >= cs .and. mat%colind(k) <= ce) then
                    nnz_count = nnz_count + 1
                    colind(nnz_count) = mat%colind(k) - cs + 1
                    values(nnz_count) = mat%values(k)
                end if
            end do
        end do

        select type (block)
        type is (MatCSR)
            block%nrows = re - rs + 1
            block%ncols = ce - cs + 1
            block%nd = block%nrows
            block%nnz = nnz_count

            if (allocated(block%rowptr)) deallocate(block%rowptr)
            if (allocated(block%colind)) deallocate(block%colind)
            if (allocated(block%values)) deallocate(block%values)

            call move_alloc(rowptr, block%rowptr)
            call move_alloc(colind, block%colind)
            call move_alloc(values, block%values)
        class default
            error stop "extract_block_csr: destination block is not CSR"
        end select
    end subroutine extract_block_csr


    subroutine extract_block_csc(mat, rs, re, cs, ce, block)
        type(MatCSC), intent(in) :: mat
        integer, intent(in) :: rs, re, cs, ce
        class(MatBase), intent(inout) :: block

        integer :: i, k, nnz_count
        integer, allocatable :: colptr(:), rowind(:)
        real(wp), allocatable :: values(:)

        nnz_count = 0
        allocate(colptr(ce-cs+2), source=0)
        colptr(1) = 1

        do i = cs, ce
            do k = mat%colptr(i), mat%colptr(i+1)-1
                if (mat%rowind(k) >= rs .and. mat%rowind(k) <= re) &
                    nnz_count = nnz_count + 1
            end do
            colptr(i-cs+2) = nnz_count + 1
        end do

        allocate(rowind(nnz_count), values(nnz_count))
        nnz_count = 0

        do i = cs, ce
            do k = mat%colptr(i), mat%colptr(i+1)-1
                if (mat%rowind(k) >= rs .and. mat%rowind(k) <= re) then
                    nnz_count = nnz_count + 1
                    rowind(nnz_count) = mat%rowind(k) - rs + 1
                    values(nnz_count) = mat%values(k)
                end if
            end do
        end do

        select type (block)
        type is (MatCSC)
            block%nrows = re - rs + 1
            block%ncols = ce - cs + 1
            block%nd = block%nrows
            block%nnz = nnz_count

            if (allocated(block%colptr)) deallocate(block%colptr)
            if (allocated(block%rowind)) deallocate(block%rowind)
            if (allocated(block%values)) deallocate(block%values)

            call move_alloc(colptr, block%colptr)
            call move_alloc(rowind, block%rowind)
            call move_alloc(values, block%values)
        class default
            error stop "extract_block_csc: destination block is not CSC"
        end select
    end subroutine extract_block_csc


    subroutine extract_block_coo(mat, rs, re, cs, ce, block)
        type(MatCOO), intent(in) :: mat
        integer, intent(in) :: rs, re, cs, ce
        class(MatBase), intent(inout) :: block

        integer :: k, nnz_new
        integer, allocatable :: rows(:), cols(:)
        real(wp), allocatable :: vals(:)

        nnz_new = count(mat%rowind >= rs .and. mat%rowind <= re .and. &
                        mat%colind >= cs .and. mat%colind <= ce)

        allocate(rows(nnz_new), cols(nnz_new), vals(nnz_new))

        nnz_new = 0
        do k = 1, mat%nnz
            if (mat%rowind(k) >= rs .and. mat%rowind(k) <= re .and. &
                mat%colind(k) >= cs .and. mat%colind(k) <= ce) then
                nnz_new = nnz_new + 1
                rows(nnz_new) = mat%rowind(k) - rs + 1
                cols(nnz_new) = mat%colind(k) - cs + 1
                vals(nnz_new) = mat%values(k)
            end if
        end do

        select type (block)
        type is (MatCOO)
            block%nrows = re - rs + 1
            block%ncols = ce - cs + 1
            block%nd = block%nrows
            block%nnz = nnz_new

            if (allocated(block%rowind)) deallocate(block%rowind)
            if (allocated(block%colind)) deallocate(block%colind)
            if (allocated(block%values)) deallocate(block%values)

            call move_alloc(rows, block%rowind)
            call move_alloc(cols, block%colind)
            call move_alloc(vals, block%values)
        class default
            error stop "extract_block_coo: destination block is not COO"
        end select
    end subroutine extract_block_coo


    subroutine extract_block_dense(mat, rs, re, cs, ce, block)
        type(DenseMat), intent(in) :: mat
        integer, intent(in) :: rs, re, cs, ce
        class(MatBase), intent(inout) :: block

        select type (block)
        type is (DenseMat)
            block%nrows = re - rs + 1
            block%ncols = ce - cs + 1
            block%nd = block%nrows
            block%nnz = block%nrows * block%ncols

            if (allocated(block%values)) deallocate(block%values)
            allocate(block%values(block%nrows, block%ncols))

            block%values = mat%values(rs:re, cs:ce)
        class default
            error stop "extract_block_dense: destination block is not dense"
        end select
    end subroutine extract_block_dense

        recursive subroutine quicksort_int(arr)
        integer, intent(inout) :: arr(:)
        integer :: pivot, left, right, temp

        if (size(arr) <= 1) return

        pivot = arr((size(arr)+1)/2)
        left = 1
        right = size(arr)

        do
            do while (arr(left) < pivot)
                left = left + 1
            end do

            do while (arr(right) > pivot)
                right = right - 1
            end do

            if (left >= right) exit

            temp = arr(left)
            arr(left) = arr(right)
            arr(right) = temp

            left = left + 1
            right = right - 1
        end do

        if (right > 1) call quicksort_int(arr(1:right))
        if (left < size(arr)) call quicksort_int(arr(left:))
    end subroutine quicksort_int

    subroutine quicksolve_matbase(A, b, x, params)
        class(MatBase), intent(in) :: A
        real(wp), intent(in) :: b(:)
        real(wp), intent(out) :: x(:)
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: n, i, j
        real(wp), allocatable :: Ad(:,:)

        n = size(b)

        if (size(x) /= n) error stop "quicksolve: size mismatch"
        if (A%nrows /= n .or. A%ncols /= n) error stop "quicksolve: matrix must be square"

        allocate(Ad(n,n))

        do i = 1, n
            do j = 1, n
                Ad(i,j) = A%get_value(i,j)
            end do
        end do

        call local_direct_solve(Ad, b, x, params)
    end subroutine quicksolve_matbase


    subroutine quicksolve_dense_array(Ad, b, x, params)
        real(wp), intent(in) :: Ad(:,:)
        real(wp), intent(in) :: b(:)
        real(wp), intent(out) :: x(:)
        type(IterLinAlgParams), intent(in), optional :: params

        call local_direct_solve(Ad, b, x, params)
    end subroutine quicksolve_dense_array


    subroutine local_direct_solve(Ain, b, x, params)
        real(wp), intent(in) :: Ain(:,:)
        real(wp), intent(in) :: b(:)
        real(wp), intent(out) :: x(:)
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: n, i, j, k, pivot
        real(wp), allocatable :: A(:,:), rhs(:)
        real(wp) :: temp, max_val, factor
        logical :: do_parallel

        n = size(b)

        if (size(Ain,1) /= n .or. size(Ain,2) /= n) &
            error stop "local_direct_solve: matrix must be square and match rhs"
        if (size(x) /= n) error stop "local_direct_solve: output size mismatch"

        allocate(A(n,n), rhs(n))
        A = Ain
        rhs = b

        do_parallel = should_parallel_work(n*n, params)

        do k = 1, n-1
            pivot = k
            max_val = abs(A(k,k))

            do i = k+1, n
                if (abs(A(i,k)) > max_val) then
                    max_val = abs(A(i,k))
                    pivot = i
                end if
            end do

            if (pivot /= k) then
                temp = rhs(k)
                rhs(k) = rhs(pivot)
                rhs(pivot) = temp

                do j = 1, n
                    temp = A(k,j)
                    A(k,j) = A(pivot,j)
                    A(pivot,j) = temp
                end do
            end if

            if (abs(A(k,k)) < 1.0e-14_wp) &
                error stop "local_direct_solve: singular block"

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,j,factor) if(do_parallel) schedule(static)
#endif
            do i = k+1, n
                factor = A(i,k) / A(k,k)
                rhs(i) = rhs(i) - factor * rhs(k)

                do j = k, n
                    A(i,j) = A(i,j) - factor * A(k,j)
                end do
            end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        end do

        do i = n, 1, -1
            if (abs(A(i,i)) < 1.0e-14_wp) &
                error stop "local_direct_solve: singular block"

            x(i) = rhs(i)

            do j = i+1, n
                x(i) = x(i) - A(i,j) * x(j)
            end do

            x(i) = x(i) / A(i,i)
        end do
    end subroutine local_direct_solve
end module matrix_types