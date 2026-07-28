module par_vector_ops
    use backend_vector_abstraction, only: BackendVector, wp, backend_openmp
    implicit none
    private

    public :: par_vec_dot
    public :: par_vec_norm2
    public :: par_vec_norminf
    public :: par_vec_copy
    public :: par_vec_set
    public :: par_vec_axpy
    public :: par_vec_scale
    public :: par_vec_sub
    public :: par_vec_add
    public :: par_vec_xpay
    public :: par_vec_div
    public :: par_vec_mul
    public :: par_vec_swap
    public :: par_vec_linear_combination

contains

    subroutine require_same_size(x, y, where)
        type(BackendVector), intent(in) :: x, y
        character(*), intent(in) :: where

        if (.not. x%is_allocated() .or. .not. y%is_allocated()) then
            error stop trim(where)//': vector is not allocated'
        end if
        if (x%n /= y%n) error stop trim(where)//': size mismatch'
    end subroutine require_same_size


    subroutine require_three_same_size(x, y, z, where)
        type(BackendVector), intent(in) :: x, y, z
        character(*), intent(in) :: where

        call require_same_size(x, y, where)
        if (.not. z%is_allocated()) error stop trim(where)//': output is not allocated'
        if (x%n /= z%n) error stop trim(where)//': size mismatch'
    end subroutine require_three_same_size


    subroutine prepare_output(y, n)
        type(BackendVector), intent(inout) :: y
        integer, intent(in) :: n

        if (.not. y%is_allocated() .or. y%n /= n) then
            call y%allocate_vector(n, backend_openmp)
        else
            call y%set_preferred_backend(backend_openmp)
        end if
    end subroutine prepare_output


    real(wp) function par_vec_dot(x, y) result(res)
        type(BackendVector), intent(inout) :: x, y
        integer :: i

        call require_same_size(x, y, 'par_vec_dot')
        call x%ensure_host()
        call y%ensure_host()

        res = 0.0_wp
!$omp parallel do default(shared) private(i) reduction(+:res) schedule(static)
        do i = 1, x%n
            res = res + x%host_values(i) * y%host_values(i)
        end do
!$omp end parallel do
    end function par_vec_dot


    real(wp) function par_vec_norm2(x) result(res)
        type(BackendVector), intent(inout) :: x
        real(wp) :: sumsq
        integer :: i

        if (.not. x%is_allocated()) error stop 'par_vec_norm2: vector is not allocated'
        call x%ensure_host()

        sumsq = 0.0_wp
!$omp parallel do default(shared) private(i) reduction(+:sumsq) schedule(static)
        do i = 1, x%n
            sumsq = sumsq + x%host_values(i) * x%host_values(i)
        end do
!$omp end parallel do
        res = sqrt(max(0.0_wp, sumsq))
    end function par_vec_norm2


    real(wp) function par_vec_norminf(x) result(res)
        type(BackendVector), intent(inout) :: x
        integer :: i

        if (.not. x%is_allocated()) error stop 'par_vec_norminf: vector is not allocated'
        call x%ensure_host()

        res = 0.0_wp
!$omp parallel do default(shared) private(i) reduction(max:res) schedule(static)
        do i = 1, x%n
            res = max(res, abs(x%host_values(i)))
        end do
!$omp end parallel do
    end function par_vec_norminf


    subroutine par_vec_copy(src, dst)
        type(BackendVector), intent(inout) :: src
        type(BackendVector), intent(inout) :: dst
        integer :: i

        if (.not. src%is_allocated()) error stop 'par_vec_copy: source is not allocated'
        call src%ensure_host()
        call prepare_output(dst, src%n)

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, src%n
            dst%host_values(i) = src%host_values(i)
        end do
!$omp end parallel do
        call dst%mark_host_modified()
    end subroutine par_vec_copy


    subroutine par_vec_set(dst, value)
        type(BackendVector), intent(inout) :: dst
        real(wp), intent(in) :: value
        integer :: i

        if (.not. dst%is_allocated()) error stop 'par_vec_set: vector is not allocated'

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, dst%n
            dst%host_values(i) = value
        end do
!$omp end parallel do
        call dst%mark_host_modified()
    end subroutine par_vec_set


    subroutine par_vec_axpy(alpha, x, y)
        real(wp), intent(in) :: alpha
        type(BackendVector), intent(inout) :: x, y
        integer :: i

        call require_same_size(x, y, 'par_vec_axpy')
        call x%ensure_host()
        call y%ensure_host()

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            y%host_values(i) = y%host_values(i) + alpha * x%host_values(i)
        end do
!$omp end parallel do
        call y%mark_host_modified()
    end subroutine par_vec_axpy


    subroutine par_vec_scale(alpha, x)
        real(wp), intent(in) :: alpha
        type(BackendVector), intent(inout) :: x
        integer :: i

        if (.not. x%is_allocated()) error stop 'par_vec_scale: vector is not allocated'
        call x%ensure_host()

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            x%host_values(i) = alpha * x%host_values(i)
        end do
!$omp end parallel do
        call x%mark_host_modified()
    end subroutine par_vec_scale


    subroutine par_vec_sub(x, y, z)
        type(BackendVector), intent(inout) :: x, y, z
        integer :: i

        call require_same_size(x, y, 'par_vec_sub')
        call x%ensure_host()
        call y%ensure_host()
        call prepare_output(z, x%n)

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            z%host_values(i) = x%host_values(i) - y%host_values(i)
        end do
!$omp end parallel do
        call z%mark_host_modified()
    end subroutine par_vec_sub


    subroutine par_vec_add(x, y, z)
        type(BackendVector), intent(inout) :: x, y, z
        integer :: i

        call require_same_size(x, y, 'par_vec_add')
        call x%ensure_host()
        call y%ensure_host()
        call prepare_output(z, x%n)

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            z%host_values(i) = x%host_values(i) + y%host_values(i)
        end do
!$omp end parallel do
        call z%mark_host_modified()
    end subroutine par_vec_add


    subroutine par_vec_xpay(x, beta, y)
        type(BackendVector), intent(inout) :: x, y
        real(wp), intent(in) :: beta
        integer :: i

        call require_same_size(x, y, 'par_vec_xpay')
        call x%ensure_host()
        call y%ensure_host()

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            y%host_values(i) = x%host_values(i) + beta * y%host_values(i)
        end do
!$omp end parallel do
        call y%mark_host_modified()
    end subroutine par_vec_xpay


    subroutine par_vec_div(x, d, y)
        type(BackendVector), intent(inout) :: x, d, y
        integer :: i

        call require_same_size(x, d, 'par_vec_div')
        call x%ensure_host()
        call d%ensure_host()
        call prepare_output(y, x%n)

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            y%host_values(i) = x%host_values(i) / d%host_values(i)
        end do
!$omp end parallel do
        call y%mark_host_modified()
    end subroutine par_vec_div


    subroutine par_vec_mul(x, y, z)
        type(BackendVector), intent(inout) :: x, y, z
        integer :: i

        call require_same_size(x, y, 'par_vec_mul')
        call x%ensure_host()
        call y%ensure_host()
        call prepare_output(z, x%n)

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            z%host_values(i) = x%host_values(i) * y%host_values(i)
        end do
!$omp end parallel do
        call z%mark_host_modified()
    end subroutine par_vec_mul


    subroutine par_vec_swap(x, y)
        type(BackendVector), intent(inout) :: x, y
        real(wp) :: tmp
        integer :: i

        call require_same_size(x, y, 'par_vec_swap')
        call x%ensure_host()
        call y%ensure_host()

!$omp parallel do default(shared) private(i,tmp) schedule(static)
        do i = 1, x%n
            tmp = x%host_values(i)
            x%host_values(i) = y%host_values(i)
            y%host_values(i) = tmp
        end do
!$omp end parallel do
        call x%mark_host_modified()
        call y%mark_host_modified()
    end subroutine par_vec_swap


    subroutine par_vec_linear_combination(alpha, x, beta, y, z)
        real(wp), intent(in) :: alpha, beta
        type(BackendVector), intent(inout) :: x, y, z
        integer :: i

        call require_same_size(x, y, 'par_vec_linear_combination')
        call x%ensure_host()
        call y%ensure_host()
        call prepare_output(z, x%n)

!$omp parallel do default(shared) private(i) schedule(static)
        do i = 1, x%n
            z%host_values(i) = alpha * x%host_values(i) + beta * y%host_values(i)
        end do
!$omp end parallel do
        call z%mark_host_modified()
    end subroutine par_vec_linear_combination

end module par_vector_ops
