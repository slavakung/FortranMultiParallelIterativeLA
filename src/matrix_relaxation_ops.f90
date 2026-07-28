module matrix_relaxation_ops
    !! Matrix-structure-aware relaxation kernels.
    !!
    !! This module deliberately contains no CUDA kernels.  CUDA relaxation belongs
    !! in a separate .cuf module because the efficient implementation depends on
    !! device-side sparse row access and device-resident schedules.
    !!
    !! Host execution supports:
    !!   * Jacobi and weighted Jacobi
    !!   * forward/backward/symmetric GS
    !!   * forward/backward/symmetric SOR (SSOR sweep)
    !!   * greedy multicolor GS/SOR
    !!   * block Jacobi and block GS/SOR
    !!   * level-scheduled triangular sweeps
    !!   * chaotic/asynchronous relaxation
    !!   * coarray-partitioned synchronous Jacobi
    !!
    !! Schedules are preprocessing objects and should be built once, then reused.

    use, intrinsic :: iso_fortran_env, only: real64
    use matrix_types, only: MatBase, MatCSR, MatCSC, MatCOO, DenseMat, &
                            int_vector, quicksolve, wp
    use backend_vector_abstraction, only: BackendVector, backend_serial, &
                                          backend_openmp, backend_cuda, &
                                          backend_hybrid
    use iterlinalg_params, only: IterLinAlgParams, default_params
    use iterlinalg_backend, only: choose_vector_backend
    implicit none
    private

    integer, parameter, public :: relax_forward   = 1
    integer, parameter, public :: relax_backward  = 2
    integer, parameter, public :: relax_symmetric = 3

    integer, parameter, public :: block_additive       = 1
    integer, parameter, public :: block_multiplicative = 2

    type, public :: ColorSchedule
        integer :: n = 0
        integer :: ncolors = 0
        integer, allocatable :: color(:)
        integer, allocatable :: ptr(:)
        integer, allocatable :: rows(:)
    contains
        procedure :: clear => clear_color_schedule
        procedure :: valid => valid_color_schedule
    end type ColorSchedule

    type, public :: LevelSchedule
        integer :: n = 0
        integer :: nlevels = 0
        integer :: direction = relax_forward
        integer, allocatable :: level(:)
        integer, allocatable :: ptr(:)
        integer, allocatable :: rows(:)
    contains
        procedure :: clear => clear_level_schedule
        procedure :: valid => valid_level_schedule
    end type LevelSchedule

    type, public :: DenseFactor
        integer :: n = 0
        logical :: factored = .false.
        real(wp), allocatable :: lu(:,:)
        integer, allocatable :: piv(:)
    contains
        procedure :: clear => clear_dense_factor
    end type DenseFactor

    type, public :: BlockSchedule
        integer :: n = 0
        integer :: nblocks = 0
        logical :: prepared = .false.
        type(int_vector), allocatable :: blocks(:)
        type(DenseFactor), allocatable :: factors(:)
        real(wp), allocatable :: weights(:)
    contains
        procedure :: clear => clear_block_schedule
        procedure :: valid => valid_block_schedule
    end type BlockSchedule

    public :: build_multicolor_schedule
    public :: build_level_schedule
    public :: build_contiguous_blocks
    public :: build_block_schedule
    public :: prepare_block_schedule

    public :: jacobi_sweep
    public :: weighted_jacobi_sweep
    public :: gauss_seidel_sweep
    public :: sor_sweep
    public :: ssor_sweep
    public :: multicolor_gauss_seidel_sweep
    public :: multicolor_sor_sweep
    public :: level_scheduled_gauss_seidel_sweep
    public :: level_scheduled_sor_sweep
    public :: block_jacobi_sweep
    public :: block_gauss_seidel_sweep
    public :: block_sor_sweep
    public :: chaotic_relaxation_sweep
    public :: coarray_partitioned_jacobi_sweep

contains

    !===================================================================
    ! Schedule lifecycle
    !===================================================================

    subroutine clear_color_schedule(this)
        class(ColorSchedule), intent(inout) :: this
        if (allocated(this%color)) deallocate(this%color)
        if (allocated(this%ptr))   deallocate(this%ptr)
        if (allocated(this%rows))  deallocate(this%rows)
        this%n = 0
        this%ncolors = 0
    end subroutine clear_color_schedule

    logical function valid_color_schedule(this) result(ok)
        class(ColorSchedule), intent(in) :: this
        ok = this%n >= 0 .and. this%ncolors >= 0
        ok = ok .and. allocated(this%color)
        ok = ok .and. allocated(this%ptr)
        ok = ok .and. allocated(this%rows)
        if (.not. ok) return
        ok = size(this%color) == this%n
        ok = ok .and. size(this%rows) == this%n
        ok = ok .and. size(this%ptr) == this%ncolors + 1
        if (ok .and. this%ncolors > 0) then
            ok = this%ptr(1) == 1 .and. this%ptr(this%ncolors+1) == this%n + 1
        end if
    end function valid_color_schedule

    subroutine clear_level_schedule(this)
        class(LevelSchedule), intent(inout) :: this
        if (allocated(this%level)) deallocate(this%level)
        if (allocated(this%ptr))   deallocate(this%ptr)
        if (allocated(this%rows))  deallocate(this%rows)
        this%n = 0
        this%nlevels = 0
        this%direction = relax_forward
    end subroutine clear_level_schedule

    logical function valid_level_schedule(this) result(ok)
        class(LevelSchedule), intent(in) :: this
        ok = this%n >= 0 .and. this%nlevels >= 0
        ok = ok .and. allocated(this%level)
        ok = ok .and. allocated(this%ptr)
        ok = ok .and. allocated(this%rows)
        if (.not. ok) return
        ok = size(this%level) == this%n
        ok = ok .and. size(this%rows) == this%n
        ok = ok .and. size(this%ptr) == this%nlevels + 1
        ok = ok .and. (this%direction == relax_forward .or. &
                       this%direction == relax_backward)
    end function valid_level_schedule

    subroutine clear_dense_factor(this)
        class(DenseFactor), intent(inout) :: this
        if (allocated(this%lu)) deallocate(this%lu)
        if (allocated(this%piv)) deallocate(this%piv)
        this%n = 0
        this%factored = .false.
    end subroutine clear_dense_factor

    subroutine clear_block_schedule(this)
        class(BlockSchedule), intent(inout) :: this
        integer :: b
        if (allocated(this%blocks)) then
            do b = 1, size(this%blocks)
                if (allocated(this%blocks(b)%data)) deallocate(this%blocks(b)%data)
            end do
            deallocate(this%blocks)
        end if
        if (allocated(this%factors)) then
            do b = 1, size(this%factors)
                call this%factors(b)%clear()
            end do
            deallocate(this%factors)
        end if
        if (allocated(this%weights)) deallocate(this%weights)
        this%n = 0
        this%nblocks = 0
        this%prepared = .false.
    end subroutine clear_block_schedule

    logical function valid_block_schedule(this) result(ok)
        class(BlockSchedule), intent(in) :: this
        integer :: b
        logical, allocatable :: seen(:)

        ok = this%n >= 0 .and. this%nblocks >= 0
        ok = ok .and. allocated(this%blocks)
        if (.not. ok) return
        ok = size(this%blocks) == this%nblocks
        if (.not. ok) return

        allocate(seen(this%n), source=.false.)
        do b = 1, this%nblocks
            if (.not. allocated(this%blocks(b)%data)) then
                ok = .false.
                return
            end if
            if (any(this%blocks(b)%data < 1) .or. &
                any(this%blocks(b)%data > this%n)) then
                ok = .false.
                return
            end if
            seen(this%blocks(b)%data) = .true.
        end do
        ok = all(seen)
        if (.not. ok) return
        if (this%prepared) then
            ok = allocated(this%factors) .and. allocated(this%weights)
            if (.not. ok) return
            ok = size(this%factors) == this%nblocks .and. size(this%weights) == this%n
            if (.not. ok) return
            do b = 1, this%nblocks
                ok = ok .and. this%factors(b)%factored
            end do
        end if
    end function valid_block_schedule

    !===================================================================
    ! Common validation and host access
    !===================================================================

    subroutine require_square_matrix(mat, where)
        class(MatBase), intent(in) :: mat
        character(*), intent(in) :: where
        if (mat%nrows /= mat%ncols) then
            error stop trim(where)//': relaxation requires a square matrix'
        end if
    end subroutine require_square_matrix

    subroutine require_vector_size(v, n, where)
        type(BackendVector), intent(in) :: v
        integer, intent(in) :: n
        character(*), intent(in) :: where
        if (.not. v%is_allocated()) then
            error stop trim(where)//': vector is not allocated'
        end if
        if (v%n /= n) then
            error stop trim(where)//': vector size mismatch'
        end if
    end subroutine require_vector_size

    subroutine prepare_vectors(mat, rhs, x, where)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        character(*), intent(in) :: where
        call require_square_matrix(mat, where)
        call require_vector_size(rhs, mat%nrows, where)
        call require_vector_size(x,   mat%ncols, where)
        call rhs%ensure_host()
        call x%ensure_host()
    end subroutine prepare_vectors

    logical function host_parallel_enabled(work_items, params) result(enabled)
        integer, intent(in) :: work_items
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend

        backend = choose_vector_backend(max(0, work_items), params)
        enabled = backend == backend_openmp .or. backend == backend_hybrid
    end function host_parallel_enabled

    subroutine check_omega(omega, where)
        real(wp), intent(in) :: omega
        character(*), intent(in) :: where
        if (omega <= 0.0_wp .or. omega >= 2.0_wp) then
            error stop trim(where)//': omega must satisfy 0 < omega < 2'
        end if
    end subroutine check_omega

    real(wp) function diagonal_value(mat, i) result(diag)
        class(MatBase), intent(in) :: mat
        integer, intent(in) :: i
        integer :: k

        select type (mat)
        type is (MatCSR)
            diag = 0.0_wp
            do k = mat%rowptr(i), mat%rowptr(i+1)-1
                if (mat%colind(k) == i) then
                    diag = mat%values(k)
                    return
                end if
            end do
        type is (MatCSC)
            diag = 0.0_wp
            do k = mat%colptr(i), mat%colptr(i+1)-1
                if (mat%rowind(k) == i) then
                    diag = mat%values(k)
                    return
                end if
            end do
        type is (MatCOO)
            diag = 0.0_wp
            do k = 1, mat%nnz
                if (mat%rowind(k) == i .and. mat%colind(k) == i) then
                    diag = diag + mat%values(k)
                end if
            end do
        type is (DenseMat)
            diag = mat%values(i,i)
        class default
            diag = mat%get_value(i,i)
        end select
    end function diagonal_value

    real(wp) function row_offdiag_dot(mat, i, x) result(sumv)
        class(MatBase), intent(in) :: mat
        integer, intent(in) :: i
        real(wp), intent(in) :: x(:)
        integer :: j, k

        sumv = 0.0_wp
        select type (mat)
        type is (MatCSR)
            do k = mat%rowptr(i), mat%rowptr(i+1)-1
                j = mat%colind(k)
                if (j /= i) sumv = sumv + mat%values(k)*x(j)
            end do
        type is (MatCSC)
            do j = 1, mat%ncols
                do k = mat%colptr(j), mat%colptr(j+1)-1
                    if (mat%rowind(k) == i .and. j /= i) then
                        sumv = sumv + mat%values(k)*x(j)
                    end if
                end do
            end do
        type is (MatCOO)
            do k = 1, mat%nnz
                if (mat%rowind(k) == i .and. mat%colind(k) /= i) then
                    sumv = sumv + mat%values(k)*x(mat%colind(k))
                end if
            end do
        type is (DenseMat)
            do j = 1, mat%ncols
                if (j /= i) sumv = sumv + mat%values(i,j)*x(j)
            end do
        class default
            do j = 1, mat%ncols
                if (j /= i) sumv = sumv + mat%get_value(i,j)*x(j)
            end do
        end select
    end function row_offdiag_dot

    real(wp) function row_dot(mat, i, x) result(sumv)
        class(MatBase), intent(in) :: mat
        integer, intent(in) :: i
        real(wp), intent(in) :: x(:)
        integer :: j, k

        sumv = 0.0_wp
        select type (mat)
        type is (MatCSR)
            do k = mat%rowptr(i), mat%rowptr(i+1)-1
                sumv = sumv + mat%values(k)*x(mat%colind(k))
            end do
        type is (MatCSC)
            do j = 1, mat%ncols
                do k = mat%colptr(j), mat%colptr(j+1)-1
                    if (mat%rowind(k) == i) sumv = sumv + mat%values(k)*x(j)
                end do
            end do
        type is (MatCOO)
            do k = 1, mat%nnz
                if (mat%rowind(k) == i) then
                    sumv = sumv + mat%values(k)*x(mat%colind(k))
                end if
            end do
        type is (DenseMat)
            sumv = dot_product(mat%values(i,:), x)
        class default
            do j = 1, mat%ncols
                sumv = sumv + mat%get_value(i,j)*x(j)
            end do
        end select
    end function row_dot

    logical function structurally_adjacent(mat, i, j) result(adjacent)
        class(MatBase), intent(in) :: mat
        integer, intent(in) :: i, j
        integer :: k

        adjacent = .false.
        if (i == j) return

        select type (mat)
        type is (MatCSR)
            do k = mat%rowptr(i), mat%rowptr(i+1)-1
                if (mat%colind(k) == j .and. mat%values(k) /= 0.0_wp) then
                    adjacent = .true.; return
                end if
            end do
            do k = mat%rowptr(j), mat%rowptr(j+1)-1
                if (mat%colind(k) == i .and. mat%values(k) /= 0.0_wp) then
                    adjacent = .true.; return
                end if
            end do
        type is (MatCSC)
            do k = mat%colptr(j), mat%colptr(j+1)-1
                if (mat%rowind(k) == i .and. mat%values(k) /= 0.0_wp) then
                    adjacent = .true.; return
                end if
            end do
            do k = mat%colptr(i), mat%colptr(i+1)-1
                if (mat%rowind(k) == j .and. mat%values(k) /= 0.0_wp) then
                    adjacent = .true.; return
                end if
            end do
        type is (MatCOO)
            do k = 1, mat%nnz
                if (((mat%rowind(k) == i .and. mat%colind(k) == j) .or. &
                     (mat%rowind(k) == j .and. mat%colind(k) == i)) .and. &
                     mat%values(k) /= 0.0_wp) then
                    adjacent = .true.; return
                end if
            end do
        type is (DenseMat)
            adjacent = mat%values(i,j) /= 0.0_wp .or. mat%values(j,i) /= 0.0_wp
        class default
            adjacent = mat%get_value(i,j) /= 0.0_wp .or. &
                       mat%get_value(j,i) /= 0.0_wp
        end select
    end function structurally_adjacent

    !===================================================================
    ! Schedule construction
    !===================================================================

    subroutine build_multicolor_schedule(mat, schedule)
        class(MatBase), intent(in) :: mat
        type(ColorSchedule), intent(out) :: schedule

        logical, allocatable :: forbidden(:)
        integer, allocatable :: counts(:), next(:)
        integer :: i, j, c, max_color

        call require_square_matrix(mat, 'build_multicolor_schedule')
        call schedule%clear()
        schedule%n = mat%nrows

        allocate(schedule%color(schedule%n), source=0)
        allocate(forbidden(max(1,schedule%n)), source=.false.)

        max_color = 0
        do i = 1, schedule%n
            forbidden = .false.
            do j = 1, i-1
                if (structurally_adjacent(mat, i, j)) then
                    c = schedule%color(j)
                    if (c > 0) forbidden(c) = .true.
                end if
            end do
            c = 1
            do while (c <= max_color .and. forbidden(c))
                c = c + 1
            end do
            if (c > max_color) max_color = c
            schedule%color(i) = c
        end do

        schedule%ncolors = max_color
        allocate(counts(max_color), source=0)
        do i = 1, schedule%n
            counts(schedule%color(i)) = counts(schedule%color(i)) + 1
        end do

        allocate(schedule%ptr(max_color+1))
        schedule%ptr(1) = 1
        do c = 1, max_color
            schedule%ptr(c+1) = schedule%ptr(c) + counts(c)
        end do

        allocate(schedule%rows(schedule%n))
        allocate(next(max_color))
        next = schedule%ptr(1:max_color)
        do i = 1, schedule%n
            c = schedule%color(i)
            schedule%rows(next(c)) = i
            next(c) = next(c) + 1
        end do
    end subroutine build_multicolor_schedule

    subroutine build_level_schedule(mat, direction, schedule)
        class(MatBase), intent(in) :: mat
        integer, intent(in) :: direction
        type(LevelSchedule), intent(out) :: schedule

        integer, allocatable :: counts(:), next(:)
        integer :: i, j, lev, max_level

        call require_square_matrix(mat, 'build_level_schedule')
        if (direction /= relax_forward .and. direction /= relax_backward) then
            error stop 'build_level_schedule: direction must be forward or backward'
        end if

        call schedule%clear()
        schedule%n = mat%nrows
        schedule%direction = direction
        allocate(schedule%level(schedule%n), source=1)

        if (direction == relax_forward) then
            do i = 1, schedule%n
                lev = 1
                do j = 1, i-1
                    if (mat%get_value(i,j) /= 0.0_wp) then
                        lev = max(lev, schedule%level(j)+1)
                    end if
                end do
                schedule%level(i) = lev
            end do
        else
            do i = schedule%n, 1, -1
                lev = 1
                do j = i+1, schedule%n
                    if (mat%get_value(i,j) /= 0.0_wp) then
                        lev = max(lev, schedule%level(j)+1)
                    end if
                end do
                schedule%level(i) = lev
            end do
        end if

        max_level = maxval(schedule%level)
        schedule%nlevels = max_level
        allocate(counts(max_level), source=0)
        do i = 1, schedule%n
            counts(schedule%level(i)) = counts(schedule%level(i)) + 1
        end do

        allocate(schedule%ptr(max_level+1))
        schedule%ptr(1) = 1
        do lev = 1, max_level
            schedule%ptr(lev+1) = schedule%ptr(lev) + counts(lev)
        end do

        allocate(schedule%rows(schedule%n))
        allocate(next(max_level))
        next = schedule%ptr(1:max_level)
        do i = 1, schedule%n
            lev = schedule%level(i)
            schedule%rows(next(lev)) = i
            next(lev) = next(lev) + 1
        end do
    end subroutine build_level_schedule

    subroutine build_contiguous_blocks(n, block_size, schedule)
        integer, intent(in) :: n, block_size
        type(BlockSchedule), intent(out) :: schedule
        integer :: b, first, last, i

        if (n < 0) error stop 'build_contiguous_blocks: negative size'
        if (block_size <= 0) error stop 'build_contiguous_blocks: block_size must be positive'

        call schedule%clear()
        schedule%n = n
        schedule%nblocks = (n + block_size - 1)/block_size
        allocate(schedule%blocks(schedule%nblocks))

        do b = 1, schedule%nblocks
            first = (b-1)*block_size + 1
            last = min(n, b*block_size)
            allocate(schedule%blocks(b)%data(last-first+1))
            do i = first, last
                schedule%blocks(b)%data(i-first+1) = i
            end do
        end do
    end subroutine build_contiguous_blocks

    subroutine build_block_schedule(n, blocks, schedule)
        integer, intent(in) :: n
        type(int_vector), intent(in) :: blocks(:)
        type(BlockSchedule), intent(out) :: schedule
        integer :: b

        call schedule%clear()
        schedule%n = n
        schedule%nblocks = size(blocks)
        allocate(schedule%blocks(schedule%nblocks))
        do b = 1, schedule%nblocks
            if (.not. allocated(blocks(b)%data)) then
                error stop 'build_block_schedule: unallocated block'
            end if
            allocate(schedule%blocks(b)%data, source=blocks(b)%data)
        end do
        if (.not. schedule%valid()) then
            error stop 'build_block_schedule: blocks must cover all rows and use valid indices'
        end if
    end subroutine build_block_schedule


    subroutine prepare_block_schedule(mat, blocks, schedule, pivot_tolerance)
        class(MatBase), intent(in) :: mat
        type(int_vector), intent(in) :: blocks(:)
        type(BlockSchedule), intent(out) :: schedule
        real(wp), intent(in), optional :: pivot_tolerance

        real(wp), allocatable :: local_a(:,:)
        integer, allocatable :: multiplicity(:)
        real(wp) :: tol
        integer :: b, i, j, row

        call require_square_matrix(mat, 'prepare_block_schedule')
        call build_block_schedule(mat%nrows, blocks, schedule)

        tol = 1.0e-14_wp
        if (present(pivot_tolerance)) tol = pivot_tolerance

        allocate(schedule%factors(schedule%nblocks))
        allocate(schedule%weights(schedule%n), source=0.0_wp)
        allocate(multiplicity(schedule%n), source=0)

        do b = 1, schedule%nblocks
            do i = 1, size(schedule%blocks(b)%data)
                row = schedule%blocks(b)%data(i)
                multiplicity(row) = multiplicity(row) + 1
            end do
        end do

        do i = 1, schedule%n
            if (multiplicity(i) > 0) then
                schedule%weights(i) = 1.0_wp/real(multiplicity(i),wp)
            end if
        end do

        do b = 1, schedule%nblocks
            allocate(local_a(size(schedule%blocks(b)%data), &
                             size(schedule%blocks(b)%data)))
            do i = 1, size(schedule%blocks(b)%data)
                do j = 1, size(schedule%blocks(b)%data)
                    local_a(i,j) = mat%get_value(schedule%blocks(b)%data(i), &
                                                 schedule%blocks(b)%data(j))
                end do
            end do
            call factor_dense_block(local_a, schedule%factors(b), tol)
            deallocate(local_a)
        end do

        schedule%prepared = .true.
        if (.not. schedule%valid()) then
            error stop 'prepare_block_schedule: failed to prepare block schedule'
        end if
    end subroutine prepare_block_schedule


    subroutine factor_dense_block(a, factor, pivot_tolerance)
        real(wp), intent(in) :: a(:,:)
        type(DenseFactor), intent(inout) :: factor
        real(wp), intent(in) :: pivot_tolerance

        integer :: n, i, j, k, pivot
        real(wp) :: max_value
        real(wp), allocatable :: tmp_row(:)

        n = size(a,1)
        if (size(a,2) /= n) error stop 'factor_dense_block: matrix must be square'

        call factor%clear()
        factor%n = n
        allocate(factor%lu(n,n), source=a)
        allocate(factor%piv(n))
        factor%piv = [(i,i=1,n)]
        allocate(tmp_row(n))

        do k = 1, n-1
            pivot = k
            max_value = abs(factor%lu(k,k))
            do i = k+1, n
                if (abs(factor%lu(i,k)) > max_value) then
                    pivot = i
                    max_value = abs(factor%lu(i,k))
                end if
            end do

            if (max_value <= pivot_tolerance) then
                error stop 'factor_dense_block: singular or near-singular block'
            end if

            if (pivot /= k) then
                tmp_row = factor%lu(k,:)
                factor%lu(k,:) = factor%lu(pivot,:)
                factor%lu(pivot,:) = tmp_row
                j = factor%piv(k)
                factor%piv(k) = factor%piv(pivot)
                factor%piv(pivot) = j
            end if

            do i = k+1, n
                factor%lu(i,k) = factor%lu(i,k)/factor%lu(k,k)
                factor%lu(i,k+1:n) = factor%lu(i,k+1:n) - &
                    factor%lu(i,k)*factor%lu(k,k+1:n)
            end do
        end do

        if (n > 0 .and. abs(factor%lu(n,n)) <= pivot_tolerance) then
            error stop 'factor_dense_block: singular or near-singular block'
        end if
        factor%factored = .true.
    end subroutine factor_dense_block


    subroutine solve_dense_factor(factor, rhs, x)
        type(DenseFactor), intent(in) :: factor
        real(wp), intent(in) :: rhs(:)
        real(wp), intent(out) :: x(:)

        real(wp), allocatable :: work(:)
        integer :: i, n

        if (.not. factor%factored) error stop 'solve_dense_factor: factor is not prepared'
        n = factor%n
        if (size(rhs) /= n .or. size(x) /= n) then
            error stop 'solve_dense_factor: vector size mismatch'
        end if

        allocate(work(n))
        do i = 1, n
            work(i) = rhs(factor%piv(i))
        end do

        do i = 2, n
            work(i) = work(i) - dot_product(factor%lu(i,1:i-1), work(1:i-1))
        end do
        do i = n, 1, -1
            if (i < n) work(i) = work(i) - dot_product(factor%lu(i,i+1:n), x(i+1:n))
            x(i) = work(i)/factor%lu(i,i)
        end do
    end subroutine solve_dense_factor

    !===================================================================
    ! Point relaxation
    !===================================================================

    subroutine jacobi_sweep(mat, rhs, x, params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        real(wp), allocatable :: old_x(:), new_x(:)
        real(wp) :: diag, tol
        integer :: i, n
        logical :: do_parallel

        call prepare_vectors(mat, rhs, x, 'jacobi_sweep')
        n = mat%nrows
        tol = 1.0e-14_wp
        if (present(diagonal_tolerance)) tol = diagonal_tolerance
        do_parallel = host_parallel_enabled(mat%nnz, params)

        allocate(old_x(n), new_x(n))
        old_x = x%host_values

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,diag) if(do_parallel) schedule(static)
#endif
        do i = 1, n
            diag = diagonal_value(mat, i)
            if (abs(diag) <= tol) then
                new_x(i) = old_x(i)
            else
                new_x(i) = (rhs%host_values(i) - row_offdiag_dot(mat, i, old_x))/diag
            end if
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif

        x%host_values = new_x
        call x%mark_host_modified()
    end subroutine jacobi_sweep

    subroutine weighted_jacobi_sweep(mat, rhs, x, omega, params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        real(wp), allocatable :: old_x(:), new_x(:)
        real(wp) :: diag, gs_value, tol
        integer :: i, n
        logical :: do_parallel

        call prepare_vectors(mat, rhs, x, 'weighted_jacobi_sweep')
        call check_omega(omega, 'weighted_jacobi_sweep')
        n = mat%nrows
        tol = 1.0e-14_wp
        if (present(diagonal_tolerance)) tol = diagonal_tolerance
        do_parallel = host_parallel_enabled(mat%nnz, params)

        allocate(old_x(n), new_x(n))
        old_x = x%host_values

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,diag,gs_value) if(do_parallel) schedule(static)
#endif
        do i = 1, n
            diag = diagonal_value(mat, i)
            if (abs(diag) <= tol) then
                new_x(i) = old_x(i)
            else
                gs_value = (rhs%host_values(i) - row_offdiag_dot(mat, i, old_x))/diag
                new_x(i) = old_x(i) + omega*(gs_value - old_x(i))
            end if
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif

        x%host_values = new_x
        call x%mark_host_modified()
    end subroutine weighted_jacobi_sweep

    subroutine gauss_seidel_sweep(mat, rhs, x, direction, params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        integer :: dir

        dir = relax_forward
        if (present(direction)) dir = direction

        select case (dir)
        case (relax_forward)
            call serial_ordered_sweep(mat, rhs, x, 1.0_wp, relax_forward, diagonal_tolerance)
        case (relax_backward)
            call serial_ordered_sweep(mat, rhs, x, 1.0_wp, relax_backward, diagonal_tolerance)
        case (relax_symmetric)
            call serial_ordered_sweep(mat, rhs, x, 1.0_wp, relax_forward, diagonal_tolerance)
            call serial_ordered_sweep(mat, rhs, x, 1.0_wp, relax_backward, diagonal_tolerance)
        case default
            error stop 'gauss_seidel_sweep: invalid direction'
        end select
    end subroutine gauss_seidel_sweep

    subroutine sor_sweep(mat, rhs, x, omega, direction, params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in) :: omega
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        integer :: dir

        call check_omega(omega, 'sor_sweep')
        dir = relax_forward
        if (present(direction)) dir = direction

        select case (dir)
        case (relax_forward)
            call serial_ordered_sweep(mat, rhs, x, omega, relax_forward, diagonal_tolerance)
        case (relax_backward)
            call serial_ordered_sweep(mat, rhs, x, omega, relax_backward, diagonal_tolerance)
        case (relax_symmetric)
            call serial_ordered_sweep(mat, rhs, x, omega, relax_forward, diagonal_tolerance)
            call serial_ordered_sweep(mat, rhs, x, omega, relax_backward, diagonal_tolerance)
        case default
            error stop 'sor_sweep: invalid direction'
        end select
    end subroutine sor_sweep

    subroutine ssor_sweep(mat, rhs, x, omega, params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        call check_omega(omega, 'ssor_sweep')
        call serial_ordered_sweep(mat, rhs, x, omega, relax_forward, diagonal_tolerance)
        call serial_ordered_sweep(mat, rhs, x, omega, relax_backward, diagonal_tolerance)
    end subroutine ssor_sweep

    subroutine serial_ordered_sweep(mat, rhs, x, omega, direction, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in) :: omega
        integer, intent(in) :: direction
        real(wp), intent(in), optional :: diagonal_tolerance

        real(wp) :: diag, candidate, tol
        integer :: i, first, last, stride

        call prepare_vectors(mat, rhs, x, 'serial_ordered_sweep')
        tol = 1.0e-14_wp
        if (present(diagonal_tolerance)) tol = diagonal_tolerance

        if (direction == relax_forward) then
            first = 1; last = mat%nrows; stride = 1
        else if (direction == relax_backward) then
            first = mat%nrows; last = 1; stride = -1
        else
            error stop 'serial_ordered_sweep: invalid direction'
        end if

        do i = first, last, stride
            diag = diagonal_value(mat, i)
            if (abs(diag) > tol) then
                candidate = (rhs%host_values(i) - &
                             row_offdiag_dot(mat, i, x%host_values))/diag
                x%host_values(i) = x%host_values(i) + &
                                   omega*(candidate - x%host_values(i))
            end if
        end do
        call x%mark_host_modified()
    end subroutine serial_ordered_sweep

    !===================================================================
    ! Multicolor relaxation
    !===================================================================

    subroutine multicolor_gauss_seidel_sweep(mat, rhs, x, schedule, direction, &
                                              params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(ColorSchedule), intent(in) :: schedule
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        call multicolor_sor_core(mat, rhs, x, schedule, 1.0_wp, direction, &
                                 params, diagonal_tolerance)
    end subroutine multicolor_gauss_seidel_sweep

    subroutine multicolor_sor_sweep(mat, rhs, x, schedule, omega, direction, &
                                    params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(ColorSchedule), intent(in) :: schedule
        real(wp), intent(in) :: omega
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        call check_omega(omega, 'multicolor_sor_sweep')
        call multicolor_sor_core(mat, rhs, x, schedule, omega, direction, &
                                 params, diagonal_tolerance)
    end subroutine multicolor_sor_sweep

    subroutine multicolor_sor_core(mat, rhs, x, schedule, omega, direction, &
                                   params, diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(ColorSchedule), intent(in) :: schedule
        real(wp), intent(in) :: omega
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        integer :: c, pos, row, cfirst, clast, cstride, dir
        real(wp) :: diag, candidate, tol
        logical :: do_parallel

        call prepare_vectors(mat, rhs, x, 'multicolor_sor_core')
        if (.not. schedule%valid() .or. schedule%n /= mat%nrows) then
            error stop 'multicolor_sor_core: invalid color schedule'
        end if

        tol = 1.0e-14_wp
        if (present(diagonal_tolerance)) tol = diagonal_tolerance
        dir = relax_forward
        if (present(direction)) dir = direction
        do_parallel = host_parallel_enabled(mat%nnz, params)

        select case (dir)
        case (relax_forward)
            cfirst = 1; clast = schedule%ncolors; cstride = 1
        case (relax_backward)
            cfirst = schedule%ncolors; clast = 1; cstride = -1
        case default
            error stop 'multicolor_sor_core: direction must be forward or backward'
        end select

        do c = cfirst, clast, cstride
#ifdef _OPENMP
!$omp parallel do default(shared) private(pos,row,diag,candidate) &
!$omp if(do_parallel) schedule(static)
#endif
            do pos = schedule%ptr(c), schedule%ptr(c+1)-1
                row = schedule%rows(pos)
                diag = diagonal_value(mat, row)
                if (abs(diag) > tol) then
                    candidate = (rhs%host_values(row) - &
                        row_offdiag_dot(mat, row, x%host_values))/diag
                    x%host_values(row) = x%host_values(row) + &
                        omega*(candidate - x%host_values(row))
                end if
            end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        end do
        call x%mark_host_modified()
    end subroutine multicolor_sor_core

    !===================================================================
    ! Level-scheduled triangular sweeps
    !===================================================================

    subroutine level_scheduled_gauss_seidel_sweep(mat, rhs, x, schedule, params, &
                                                   diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(LevelSchedule), intent(in) :: schedule
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        call level_scheduled_sor_core(mat, rhs, x, schedule, 1.0_wp, params, &
                                      diagonal_tolerance)
    end subroutine level_scheduled_gauss_seidel_sweep

    subroutine level_scheduled_sor_sweep(mat, rhs, x, schedule, omega, params, &
                                         diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(LevelSchedule), intent(in) :: schedule
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        call check_omega(omega, 'level_scheduled_sor_sweep')
        call level_scheduled_sor_core(mat, rhs, x, schedule, omega, params, &
                                      diagonal_tolerance)
    end subroutine level_scheduled_sor_sweep

    subroutine level_scheduled_sor_core(mat, rhs, x, schedule, omega, params, &
                                        diagonal_tolerance)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(LevelSchedule), intent(in) :: schedule
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        integer :: lev, pos, row
        real(wp) :: diag, candidate, tol
        logical :: do_parallel

        call prepare_vectors(mat, rhs, x, 'level_scheduled_sor_core')
        if (.not. schedule%valid() .or. schedule%n /= mat%nrows) then
            error stop 'level_scheduled_sor_core: invalid level schedule'
        end if

        tol = 1.0e-14_wp
        if (present(diagonal_tolerance)) tol = diagonal_tolerance
        do_parallel = host_parallel_enabled(mat%nnz, params)

        do lev = 1, schedule%nlevels
#ifdef _OPENMP
!$omp parallel do default(shared) private(pos,row,diag,candidate) &
!$omp if(do_parallel) schedule(static)
#endif
            do pos = schedule%ptr(lev), schedule%ptr(lev+1)-1
                row = schedule%rows(pos)
                diag = diagonal_value(mat, row)
                if (abs(diag) > tol) then
                    candidate = (rhs%host_values(row) - &
                        row_offdiag_dot(mat, row, x%host_values))/diag
                    x%host_values(row) = x%host_values(row) + &
                        omega*(candidate - x%host_values(row))
                end if
            end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        end do
        call x%mark_host_modified()
    end subroutine level_scheduled_sor_core

    !===================================================================
    ! Block relaxation
    !===================================================================

    subroutine block_jacobi_sweep(mat, rhs, x, schedule, omega, params)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(BlockSchedule), intent(in) :: schedule
        real(wp), intent(in), optional :: omega
        type(IterLinAlgParams), intent(in), optional :: params

        real(wp), allocatable :: old_x(:), delta(:), block_delta(:)
        real(wp) :: w
        integer :: b, q, row, ni

        call prepare_vectors(mat, rhs, x, 'block_jacobi_sweep')
        if (.not. schedule%valid() .or. .not. schedule%prepared .or. &
            schedule%n /= mat%nrows) then
            error stop 'block_jacobi_sweep: invalid block schedule'
        end if

        w = 1.0_wp
        if (present(omega)) w = omega
        call check_omega(w, 'block_jacobi_sweep')

        allocate(old_x(mat%nrows), delta(mat%nrows), source=0.0_wp)
        old_x = x%host_values

        do b = 1, schedule%nblocks
            ni = size(schedule%blocks(b)%data)
            allocate(block_delta(ni))
            call solve_block_correction_prepared(mat, rhs%host_values, old_x, &
                schedule%blocks(b)%data, schedule%factors(b), block_delta)
            do q = 1, ni
                row = schedule%blocks(b)%data(q)
                delta(row) = delta(row) + schedule%weights(row)*w*block_delta(q)
            end do
            deallocate(block_delta)
        end do

        x%host_values = old_x + delta
        call x%mark_host_modified()
    end subroutine block_jacobi_sweep

    subroutine block_gauss_seidel_sweep(mat, rhs, x, schedule, direction, params)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(BlockSchedule), intent(in) :: schedule
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params

        call block_sor_core(mat, rhs, x, schedule, 1.0_wp, direction, params)
    end subroutine block_gauss_seidel_sweep

    subroutine block_sor_sweep(mat, rhs, x, schedule, omega, direction, params)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(BlockSchedule), intent(in) :: schedule
        real(wp), intent(in) :: omega
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params

        call check_omega(omega, 'block_sor_sweep')
        call block_sor_core(mat, rhs, x, schedule, omega, direction, params)
    end subroutine block_sor_sweep

    subroutine block_sor_core(mat, rhs, x, schedule, omega, direction, params)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        type(BlockSchedule), intent(in) :: schedule
        real(wp), intent(in) :: omega
        integer, intent(in), optional :: direction
        type(IterLinAlgParams), intent(in), optional :: params

        real(wp), allocatable :: block_delta(:)
        integer :: b, q, row, ni, first, last, stride, dir

        call prepare_vectors(mat, rhs, x, 'block_sor_core')
        if (.not. schedule%valid() .or. .not. schedule%prepared .or. &
            schedule%n /= mat%nrows) then
            error stop 'block_sor_core: invalid block schedule'
        end if

        dir = relax_forward
        if (present(direction)) dir = direction
        if (dir == relax_forward) then
            first = 1; last = schedule%nblocks; stride = 1
        else if (dir == relax_backward) then
            first = schedule%nblocks; last = 1; stride = -1
        else
            error stop 'block_sor_core: direction must be forward or backward'
        end if

        do b = first, last, stride
            ni = size(schedule%blocks(b)%data)
            allocate(block_delta(ni))
            call solve_block_correction_prepared(mat, rhs%host_values, x%host_values, &
                schedule%blocks(b)%data, schedule%factors(b), block_delta)
            do q = 1, ni
                row = schedule%blocks(b)%data(q)
                x%host_values(row) = x%host_values(row) + omega*block_delta(q)
            end do
            deallocate(block_delta)
        end do
        call x%mark_host_modified()
    end subroutine block_sor_core

    subroutine solve_block_correction_prepared(mat, rhs, x, rows, factor, correction)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs(:), x(:)
        integer, intent(in) :: rows(:)
        type(DenseFactor), intent(in) :: factor
        real(wp), intent(out) :: correction(:)

        real(wp), allocatable :: local_residual(:)
        integer :: q, row

        if (size(correction) /= size(rows)) then
            error stop 'solve_block_correction_prepared: correction size mismatch'
        end if

        allocate(local_residual(size(rows)))
        do q = 1, size(rows)
            row = rows(q)
            local_residual(q) = rhs(row) - row_dot(mat, row, x)
        end do

        call solve_dense_factor(factor, local_residual, correction)
    end subroutine solve_block_correction_prepared

    !===================================================================
    ! Chaotic / asynchronous relaxation
    !===================================================================

    subroutine chaotic_relaxation_sweep(mat, rhs, x, omega, params, &
                                         diagonal_tolerance)
        !! Shared-memory asynchronous relaxation.
        !!
        !! Reads and writes of x intentionally race algorithmically: each row uses
        !! whatever neighbor values are visible at that moment.  OpenMP ATOMIC
        !! protects scalar accesses from undefined low-level data races while
        !! retaining nondeterministic ordering.  This is not mathematically
        !! equivalent to GS and should only be enabled for matrices/classes for
        !! which asynchronous convergence is justified.
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in), optional :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        real(wp) :: w, tol, diag, candidate, old_value
        integer :: i
        logical :: do_parallel

        call prepare_vectors(mat, rhs, x, 'chaotic_relaxation_sweep')
        w = 1.0_wp
        if (present(omega)) w = omega
        call check_omega(w, 'chaotic_relaxation_sweep')
        tol = 1.0e-14_wp
        if (present(diagonal_tolerance)) tol = diagonal_tolerance
        do_parallel = host_parallel_enabled(mat%nnz, params)

#ifdef _OPENMP
!$omp parallel do default(shared) private(i,diag,candidate,old_value) &
!$omp if(do_parallel) schedule(dynamic,1)
#endif
        do i = 1, mat%nrows
            diag = diagonal_value(mat, i)
            if (abs(diag) > tol) then
#ifdef _OPENMP
!$omp atomic read
#endif
                old_value = x%host_values(i)
                candidate = (rhs%host_values(i) - &
                             row_offdiag_dot_atomic(mat, i, x%host_values))/diag
#ifdef _OPENMP
!$omp atomic write
#endif
                x%host_values(i) = old_value + w*(candidate-old_value)
            end if
        end do
#ifdef _OPENMP
!$omp end parallel do
#endif
        call x%mark_host_modified()
    end subroutine chaotic_relaxation_sweep

    real(wp) function row_offdiag_dot_atomic(mat, i, x) result(sumv)
        class(MatBase), intent(in) :: mat
        integer, intent(in) :: i
        real(wp), intent(in) :: x(:)
        integer :: j, k
        real(wp) :: xj

        sumv = 0.0_wp
        select type (mat)
        type is (MatCSR)
            do k = mat%rowptr(i), mat%rowptr(i+1)-1
                j = mat%colind(k)
                if (j /= i) then
#ifdef _OPENMP
!$omp atomic read
#endif
                    xj = x(j)
                    sumv = sumv + mat%values(k)*xj
                end if
            end do
        type is (DenseMat)
            do j = 1, mat%ncols
                if (j /= i) then
#ifdef _OPENMP
!$omp atomic read
#endif
                    xj = x(j)
                    sumv = sumv + mat%values(i,j)*xj
                end if
            end do
        class default
            ! CSC/COO and unknown formats use the generic value accessor.
            do j = 1, mat%ncols
                if (j /= i) then
#ifdef _OPENMP
!$omp atomic read
#endif
                    xj = x(j)
                    sumv = sumv + mat%get_value(i,j)*xj
                end if
            end do
        end select
    end function row_offdiag_dot_atomic

    !===================================================================
    ! Coarray-partitioned synchronous Jacobi
    !===================================================================

    subroutine coarray_partitioned_jacobi_sweep(mat, rhs, x, omega, params, &
                                                diagonal_tolerance)
        !! Each image owns a contiguous row interval, computes independent Jacobi
        !! corrections, and then combines those disjoint corrections with CO_SUM.
        !!
        !! This is useful as the first correct coarray sweep, but it assumes the
        !! matrix and current iterate are replicated on every image.  A scalable
        !! distributed implementation should replace replication with local sparse
        !! rows plus halo/ghost values.
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in), optional :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        real(wp), intent(in), optional :: diagonal_tolerance

        type(IterLinAlgParams) :: p
        real(wp), allocatable :: old_x(:)
#ifdef USE_COARRAY
        real(wp), allocatable :: correction(:)[:]
#else
        real(wp), allocatable :: correction(:)
#endif
        real(wp) :: w, tol, diag, candidate
        integer :: i, first, last, me, np, base, rem

        call prepare_vectors(mat, rhs, x, 'coarray_partitioned_jacobi_sweep')
        p = default_params()
        if (present(params)) p = params
        w = 1.0_wp
        if (present(omega)) w = omega
        call check_omega(w, 'coarray_partitioned_jacobi_sweep')
        tol = 1.0e-14_wp
        if (present(diagonal_tolerance)) tol = diagonal_tolerance

#ifdef USE_COARRAY
        if (.not. p%use_coarray) then
            call weighted_jacobi_sweep(mat, rhs, x, w, p, tol)
            return
        end if
        me = this_image()
        np = num_images()
        allocate(correction(mat%nrows)[*], source=0.0_wp)
#else
        me = 1
        np = 1
        allocate(correction(mat%nrows), source=0.0_wp)
#endif
        allocate(old_x(mat%nrows))
        old_x = x%host_values

        base = mat%nrows/np
        rem = mod(mat%nrows,np)
        first = (me-1)*base + min(me-1,rem) + 1
        last = first + base - 1
        if (me <= rem) last = last + 1

        do i = first, last
            diag = diagonal_value(mat, i)
            if (abs(diag) > tol) then
                candidate = (rhs%host_values(i) - &
                             row_offdiag_dot(mat, i, old_x))/diag
                correction(i) = w*(candidate-old_x(i))
            end if
        end do

#ifdef USE_COARRAY
        call co_sum(correction)
#endif
        x%host_values = old_x + correction
        call x%mark_host_modified()
    end subroutine coarray_partitioned_jacobi_sweep

end module matrix_relaxation_ops