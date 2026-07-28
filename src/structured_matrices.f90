module structured_matrices
    use matrix_types, only: wp, MatBase, create_from_coo
    use backend_vector_abstraction, only: BackendVector, backend_serial
    use iterlinalg_params, only: IterLinAlgParams, default_params
    use iterlinalg_backend, only: choose_vector_backend
    implicit none
    private

    public :: make_structured_matrix, fill_exact_solution
    public :: fill_rhs_from_exact, apply_matrix_host

contains

    function make_structured_matrix(kind, n, format) result(mat)
        character(*), intent(in) :: kind
        integer, intent(in) :: n
        character(*), intent(in), optional :: format
        class(MatBase), allocatable :: mat

        character(len=32) :: fmt, knd
        integer, allocatable :: rows(:), cols(:)
        real(wp), allocatable :: vals(:)
        integer :: nnz, i, b, p, blk, j

        if (n <= 0) error stop "make_structured_matrix: n must be positive"

        fmt = "csr"
        if (present(format)) fmt = trim(adjustl(format))

        knd = lowercase(trim(adjustl(kind)))

        select case (knd)

        case ("diag", "diagonal")
            nnz = n
            allocate(rows(nnz), cols(nnz), vals(nnz))
            do i = 1, n
                rows(i) = i
                cols(i) = i
                vals(i) = 2.0_wp + real(mod(i,7), wp) / 10.0_wp
            end do

        case ("near_singular_diag")
            nnz = n
            allocate(rows(nnz), cols(nnz), vals(nnz))
            do i = 1, n
                rows(i) = i
                cols(i) = i
                vals(i) = 1.0_wp
            end do
            vals(n) = 1.0e-10_wp

        case ("identity")
            nnz = n
            allocate(rows(nnz), cols(nnz), vals(nnz))
            do i = 1, n
                rows(i) = i
                cols(i) = i
                vals(i) = 1.0_wp
            end do

        case ("tridiag", "poisson", "spd")
            nnz = max(1, 3*n - 2)
            allocate(rows(nnz), cols(nnz), vals(nnz))
            p = 0
            do i = 1, n
                if (i > 1) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i - 1
                    vals(p) = -1.0_wp
                end if

                p = p + 1
                rows(p) = i
                cols(p) = i
                vals(p) = 2.5_wp

                if (i < n) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i + 1
                    vals(p) = -1.0_wp
                end if
            end do

        case ("nonsym_tridiag", "nonsymmetric")
            nnz = max(1, 3*n - 2)
            allocate(rows(nnz), cols(nnz), vals(nnz))
            p = 0
            do i = 1, n
                if (i > 1) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i - 1
                    vals(p) = -0.5_wp
                end if

                p = p + 1
                rows(p) = i
                cols(p) = i
                vals(p) = 2.25_wp

                if (i < n) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i + 1
                    vals(p) = -1.25_wp
                end if
            end do

        case ("banded")
            nnz = min(n*n, max(1, 5*n - 6))
            allocate(rows(nnz), cols(nnz), vals(nnz))
            p = 0
            do i = 1, n
                if (i > 2) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i - 2
                    vals(p) = -0.25_wp
                end if
                if (i > 1) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i - 1
                    vals(p) = -1.0_wp
                end if

                p = p + 1
                rows(p) = i
                cols(p) = i
                vals(p) = 3.5_wp

                if (i < n) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i + 1
                    vals(p) = -1.0_wp
                end if
                if (i < n-1) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i + 2
                    vals(p) = -0.25_wp
                end if
            end do

        case ("block_diag", "block")
            blk = 8
            nnz = 0
            do b = 1, n, blk
                nnz = nnz + min(blk, n-b+1)**2
            end do

            allocate(rows(nnz), cols(nnz), vals(nnz))
            p = 0

            do b = 1, n, blk
                do i = b, min(n, b+blk-1)
                    do j = b, min(n, b+blk-1)
                        p = p + 1
                        rows(p) = i
                        cols(p) = j
                        if (i == j) then
                            vals(p) = 4.0_wp
                        else
                            vals(p) = 0.05_wp / real(abs(i-j)+1, wp)
                        end if
                    end do
                end do
            end do

        case ("random_spd")
            ! Deterministic symmetric, strictly diagonally dominant
            ! tridiagonal matrix.  The previous implementation generated the
            ! lower and upper entries independently and was therefore not
            ! generally symmetric despite its name.
            nnz = max(1, 3*n - 2)
            allocate(rows(nnz), cols(nnz), vals(nnz))
            p = 0

            do i = 1, n
                if (i > 1) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i - 1
                    vals(p) = -0.25_wp - 0.20_wp*abs(sin(real(i-1,wp)*0.73_wp))
                end if

                p = p + 1
                rows(p) = i
                cols(p) = i
                vals(p) = 2.25_wp

                if (i < n) then
                    p = p + 1
                    rows(p) = i
                    cols(p) = i + 1
                    vals(p) = -0.25_wp - 0.20_wp*abs(sin(real(i,wp)*0.73_wp))
                end if
            end do

        case ("random_sparse")
            ! Deterministic nonsymmetric sparse matrix with a strong diagonal.
            ! Duplicate off-diagonal entries are allowed and are consolidated
            ! by create_from_coo.
            nnz = max(n, min(n*n, 5*n))
            allocate(rows(nnz), cols(nnz), vals(nnz))

            do p = 1, nnz
                rows(p) = 1 + mod(37*p + 11, n)
                cols(p) = 1 + mod(53*p + 7, n)
                vals(p) = 0.5_wp*sin(real(17*p,wp)*0.137_wp)
            end do

            do i = 1, n
                rows(i) = i
                cols(i) = i
                vals(i) = 4.0_wp
            end do

        case default
            error stop "make_structured_matrix: unknown kind"
        end select

        mat = create_from_coo(n, n, rows, cols, vals, fmt)
    end function make_structured_matrix


    subroutine fill_exact_solution(x)
        real(wp), intent(out) :: x(:)
        integer :: i

        do i = 1, size(x)
            x(i) = sin(real(i,wp) * 0.01_wp) + &
                   0.5_wp * cos(real(i,wp) * 0.03_wp)
        end do
    end subroutine fill_exact_solution


    subroutine apply_matrix_host(A, x, y, params)
        class(MatBase), intent(in) :: A
        real(wp), intent(in) :: x(:)
        real(wp), intent(out) :: y(:)
        type(IterLinAlgParams), intent(in), optional :: params

        type(IterLinAlgParams) :: p
        type(BackendVector) :: xvec, yvec
        integer :: backend

        if (size(x) /= A%ncols .or. size(y) /= A%nrows) then
            error stop 'apply_matrix_host: vector size mismatch'
        end if

        p = default_params()
        if (present(params)) p = params

        backend = choose_vector_backend(max(A%nnz,A%nrows),p)
        call xvec%set_host(x, backend)
        call yvec%allocate_vector(A%nrows, backend)
        call A%matvec(xvec, yvec, p)
        call yvec%get_host(y)
    end subroutine apply_matrix_host


    subroutine fill_rhs_from_exact(A, x_exact, b, params)
        class(MatBase), intent(in) :: A
        real(wp), intent(in) :: x_exact(:)
        real(wp), intent(out) :: b(:)
        type(IterLinAlgParams), intent(in), optional :: params

        call apply_matrix_host(A, x_exact, b, params)
    end subroutine fill_rhs_from_exact


    pure function lowercase(s) result(out)
        character(*), intent(in) :: s
        character(len=len(s)) :: out
        integer :: i, ia

        do i = 1, len(s)
            ia = iachar(s(i:i))
            if (ia >= iachar("A") .and. ia <= iachar("Z")) then
                out(i:i) = achar(ia + 32)
            else
                out(i:i) = s(i:i)
            end if
        end do
    end function lowercase

end module structured_matrices