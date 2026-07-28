module iterlinalg_backend
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    use backend_vector_abstraction, only: BackendVector, wp, &
        backend_serial, backend_openmp, backend_cuda, backend_hybrid
    use iterlinalg_params, only: IterLinAlgParams, default_params, &
        backend_auto, backend_force_serial, backend_force_openmp, &
        backend_force_cuda, backend_force_hybrid, &
        cuda_storage_none, cuda_storage_host_wrapper, &
        cuda_storage_persistent, cuda_storage_streamed, cuda_storage_auto

#ifdef _OPENMP
    use omp_lib, only: omp_get_max_threads
    use par_vector_ops, only: par_vec_dot, par_vec_norm2, par_vec_norminf, &
        par_vec_copy, par_vec_set, par_vec_axpy, par_vec_scale, &
        par_vec_sub, par_vec_add, par_vec_xpay, par_vec_div, par_vec_mul, &
        par_vec_swap, par_vec_linear_combination
#endif

#ifdef USE_CUDA
    use cuda_vector_ops, only: cuda_available, cuda_device_count, &
        cuda_vec_dot, cuda_vec_norm2, cuda_vec_norminf, &
        cuda_vec_copy, cuda_vec_set, cuda_vec_axpy, cuda_vec_scale, &
        cuda_vec_sub, cuda_vec_add, cuda_vec_xpay, cuda_vec_div, &
        cuda_vec_mul, cuda_vec_swap, cuda_vec_linear_combination
#endif

    implicit none
    private

    public :: BackendVector
    public :: BackendInfo
    public :: backend_serial, backend_openmp, backend_cuda, backend_hybrid

    public :: detect_backend
    public :: choose_vector_backend
    public :: backend_name
    public :: cuda_storage_name
    public :: print_backend_info

    public :: vec_dot, vec_norm2, vec_norminf
    public :: vec_copy, vec_set, vec_axpy, vec_scale
    public :: vec_sub, vec_add, vec_xpay, vec_div, vec_mul, vec_swap
    public :: vec_linear_combination

    type :: BackendInfo
        logical :: have_openmp = .false.
        logical :: have_cuda   = .false.
        logical :: have_coarray = .false.
        integer :: omp_threads  = 1
        integer :: cuda_devices = 0
        integer :: images       = 1
    end type BackendInfo

contains

    function detect_backend() result(info)
        type(BackendInfo) :: info

#ifdef _OPENMP
        info%have_openmp = .true.
        info%omp_threads = omp_get_max_threads()
#endif

#ifdef USE_CUDA
        info%have_cuda = cuda_available()
        info%cuda_devices = cuda_device_count()
#endif

#ifdef USE_COARRAY
        info%have_coarray = .true.
        info%images = num_images()
#endif
    end function detect_backend


    character(len=16) function backend_name(backend) result(name)
        integer, intent(in) :: backend

        select case (backend)
        case (backend_serial)
            name = 'serial'
        case (backend_openmp)
            name = 'openmp'
        case (backend_cuda)
            name = 'cuda'
        case (backend_hybrid)
            name = 'hybrid'
        case default
            name = 'unknown'
        end select
    end function backend_name


    character(len=24) function cuda_storage_name(mode) result(name)
        integer, intent(in) :: mode

        select case (mode)
        case (cuda_storage_none)
            name = 'none'
        case (cuda_storage_host_wrapper)
            name = 'host_wrapper'
        case (cuda_storage_persistent)
            name = 'persistent'
        case (cuda_storage_streamed)
            name = 'streamed'
        case (cuda_storage_auto)
            name = 'auto'
        case default
            name = 'unknown'
        end select
    end function cuda_storage_name


    subroutine print_backend_info(params)
        type(IterLinAlgParams), intent(in), optional :: params

        type(IterLinAlgParams) :: p
        type(BackendInfo) :: info

        p = default_params()
        if (present(params)) p = params
        info = detect_backend()

        print '(a,l1)', 'OpenMP available : ', info%have_openmp
        print '(a,i0)', 'OpenMP threads   : ', info%omp_threads
        print '(a,l1)', 'CUDA available   : ', info%have_cuda
        print '(a,i0)', 'CUDA devices     : ', info%cuda_devices
        print '(a,a)',  'CUDA storage     : ', trim(cuda_storage_name(p%cuda_storage_mode))
        print '(a,l1)', 'Coarray available: ', info%have_coarray
        print '(a,i0)', 'Images           : ', info%images
        print '(a,i0)', 'Serial maximum   : ', p%serial_vector_max
        print '(a,i0)', 'CUDA minimum     : ', p%cuda_vector_min
    end subroutine print_backend_info


    integer function choose_vector_backend(n, params, preferred_backend) result(backend)
        integer, intent(in) :: n
        type(IterLinAlgParams), intent(in), optional :: params
        integer, intent(in), optional :: preferred_backend

        type(IterLinAlgParams) :: p
        type(BackendInfo) :: info
        logical :: can_openmp, can_cuda
        integer :: preferred

        p = default_params()
        if (present(params)) p = params
        info = detect_backend()

        can_openmp = p%use_openmp .and. info%have_openmp
        can_cuda   = p%use_cuda .and. info%have_cuda .and. &
                     p%cuda_storage_mode /= cuda_storage_none

        select case (p%backend_mode)
        case (backend_force_serial)
            backend = backend_serial
            return

        case (backend_force_openmp)
            if (.not. can_openmp) then
                error stop 'choose_vector_backend: OpenMP was forced but is unavailable'
            end if
            backend = backend_openmp
            return

        case (backend_force_cuda)
            if (.not. can_cuda) then
                error stop 'choose_vector_backend: CUDA was forced but is unavailable'
            end if
            backend = backend_cuda
            return

        case (backend_force_hybrid)
            if (.not. can_cuda .or. .not. can_openmp) then
                error stop 'choose_vector_backend: hybrid was forced but CUDA/OpenMP are unavailable'
            end if
            backend = backend_hybrid
            return

        case (backend_auto)
            continue

        case default
            error stop 'choose_vector_backend: invalid backend_mode'
        end select

        preferred = backend_serial
        if (present(preferred_backend)) preferred = preferred_backend

        ! Preserve residency when the caller has deliberately selected CUDA.
        if ((preferred == backend_cuda .or. preferred == backend_hybrid) .and. can_cuda) then
            backend = backend_cuda
            return
        end if

        if (preferred == backend_openmp .and. can_openmp) then
            backend = backend_openmp
            return
        end if

        if (n <= p%serial_vector_max) then
            backend = backend_serial
        else if (n >= p%cuda_vector_min .and. n <= p%cuda_vector_max .and. can_cuda) then
            backend = backend_cuda
        else if (can_openmp) then
            backend = backend_openmp
        else if (can_cuda) then
            backend = backend_cuda
        else
            backend = backend_serial
        end if
    end function choose_vector_backend


    integer function operation_backend(x, params) result(backend)
        type(BackendVector), intent(in) :: x
        type(IterLinAlgParams), intent(in), optional :: params

        backend = choose_vector_backend(x%n, params, x%preferred_backend)
    end function operation_backend


    subroutine require_allocated(x, where)
        type(BackendVector), intent(in) :: x
        character(*), intent(in) :: where

        if (.not. x%is_allocated()) then
            error stop trim(where)//': vector is not allocated'
        end if
    end subroutine require_allocated


    subroutine require_same_size(x, y, where)
        type(BackendVector), intent(in) :: x, y
        character(*), intent(in) :: where

        call require_allocated(x, where)
        call require_allocated(y, where)
        if (x%n /= y%n) error stop trim(where)//': vector size mismatch'
    end subroutine require_same_size


    subroutine prepare_serial_output(y, n)
        type(BackendVector), intent(inout) :: y
        integer, intent(in) :: n

        if (.not. y%is_allocated() .or. y%n /= n) then
            call y%allocate_vector(n, backend_serial)
        else
            call y%set_preferred_backend(backend_serial)
        end if
        y%host_valid = .false.
        y%device_valid = .false.
    end subroutine prepare_serial_output


    real(wp) function vec_dot(x, y, params) result(res)
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend, i

        call require_same_size(x, y, 'vec_dot')
        backend = operation_backend(x, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            res = cuda_vec_dot(x, y)
#else
            error stop 'vec_dot: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            res = par_vec_dot(x, y)
#else
            error stop 'vec_dot: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            call y%ensure_host()
            res = 0.0_wp
            do i = 1, x%n
                res = res + x%host_values(i) * y%host_values(i)
            end do
        end select
    end function vec_dot


    real(wp) function vec_norm2(x, params) result(res)
        type(BackendVector), intent(inout) :: x
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend, i
        real(wp) :: sumsq

        call require_allocated(x, 'vec_norm2')
        backend = operation_backend(x, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            res = cuda_vec_norm2(x)
#else
            error stop 'vec_norm2: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            res = par_vec_norm2(x)
#else
            error stop 'vec_norm2: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            sumsq = 0.0_wp
            do i = 1, x%n
                sumsq = sumsq + x%host_values(i) * x%host_values(i)
            end do
            res = sqrt(max(0.0_wp, sumsq))
        end select
    end function vec_norm2


    real(wp) function vec_norminf(x, params) result(res)
        type(BackendVector), intent(inout) :: x
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend, i

        call require_allocated(x, 'vec_norminf')
        backend = operation_backend(x, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            res = cuda_vec_norminf(x)
#else
            error stop 'vec_norminf: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            res = par_vec_norminf(x)
#else
            error stop 'vec_norminf: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            res = 0.0_wp
            do i = 1, x%n
                res = max(res, abs(x%host_values(i)))
            end do
        end select
    end function vec_norminf


    subroutine vec_copy(src, dst, params)
        type(BackendVector), intent(inout) :: src, dst
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend, i

        call require_allocated(src, 'vec_copy')
        backend = operation_backend(src, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            call cuda_vec_copy(src, dst)
#else
            error stop 'vec_copy: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            call par_vec_copy(src, dst)
#else
            error stop 'vec_copy: OpenMP backend was selected but not compiled'
#endif
        case default
            call src%ensure_host()
            call prepare_serial_output(dst, src%n)
            do i = 1, src%n
                dst%host_values(i) = src%host_values(i)
            end do
            call dst%mark_host_modified()
        end select
    end subroutine vec_copy


    subroutine vec_set(dst, value, params)
        type(BackendVector), intent(inout) :: dst
        real(wp), intent(in) :: value
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend, i

        call require_allocated(dst, 'vec_set')
        backend = operation_backend(dst, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            call cuda_vec_set(dst, value)
#else
            error stop 'vec_set: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            call par_vec_set(dst, value)
#else
            error stop 'vec_set: OpenMP backend was selected but not compiled'
#endif
        case default
            call dst%ensure_host()
            do i = 1, dst%n
                dst%host_values(i) = value
            end do
            call dst%mark_host_modified()
        end select
    end subroutine vec_set


    subroutine vec_axpy(alpha, x, y, params)
        real(wp), intent(in) :: alpha
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend, i

        call require_same_size(x, y, 'vec_axpy')
        backend = operation_backend(y, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            call cuda_vec_axpy(alpha, x, y)
#else
            error stop 'vec_axpy: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            call par_vec_axpy(alpha, x, y)
#else
            error stop 'vec_axpy: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            call y%ensure_host()
            do i = 1, x%n
                y%host_values(i) = y%host_values(i) + alpha*x%host_values(i)
            end do
            call y%mark_host_modified()
        end select
    end subroutine vec_axpy


    subroutine vec_scale(alpha, x, params)
        real(wp), intent(in) :: alpha
        type(BackendVector), intent(inout) :: x
        type(IterLinAlgParams), intent(in), optional :: params
        integer :: backend, i

        call require_allocated(x, 'vec_scale')
        backend = operation_backend(x, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            call cuda_vec_scale(alpha, x)
#else
            error stop 'vec_scale: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            call par_vec_scale(alpha, x)
#else
            error stop 'vec_scale: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            do i = 1, x%n
                x%host_values(i) = alpha*x%host_values(i)
            end do
            call x%mark_host_modified()
        end select
    end subroutine vec_scale


    subroutine vec_sub(x, y, z, params)
        type(BackendVector), intent(inout) :: x, y, z
        type(IterLinAlgParams), intent(in), optional :: params
        call binary_dispatch(x, y, z, 1, params)
    end subroutine vec_sub


    subroutine vec_add(x, y, z, params)
        type(BackendVector), intent(inout) :: x, y, z
        type(IterLinAlgParams), intent(in), optional :: params
        call binary_dispatch(x, y, z, 2, params)
    end subroutine vec_add


    subroutine vec_mul(x, y, z, params)
        type(BackendVector), intent(inout) :: x, y, z
        type(IterLinAlgParams), intent(in), optional :: params
        call binary_dispatch(x, y, z, 3, params)
    end subroutine vec_mul


    subroutine vec_div(x, y, z, params)
        type(BackendVector), intent(inout) :: x, y, z
        type(IterLinAlgParams), intent(in), optional :: params
        call binary_dispatch(x, y, z, 4, params)
    end subroutine vec_div


    subroutine binary_dispatch(x, y, z, operation, params)
        type(BackendVector), intent(inout) :: x, y, z
        integer, intent(in) :: operation
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: backend, i

        call require_same_size(x, y, 'binary_dispatch')
        backend = operation_backend(x, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            select case (operation)
            case (1); call cuda_vec_sub(x, y, z)
            case (2); call cuda_vec_add(x, y, z)
            case (3); call cuda_vec_mul(x, y, z)
            case (4); call cuda_vec_div(x, y, z)
            case default; error stop 'binary_dispatch: invalid operation'
            end select
#else
            error stop 'binary_dispatch: CUDA backend was selected but not compiled'
#endif

        case (backend_openmp)
#ifdef _OPENMP
            select case (operation)
            case (1); call par_vec_sub(x, y, z)
            case (2); call par_vec_add(x, y, z)
            case (3); call par_vec_mul(x, y, z)
            case (4); call par_vec_div(x, y, z)
            case default; error stop 'binary_dispatch: invalid operation'
            end select
#else
            error stop 'binary_dispatch: OpenMP backend was selected but not compiled'
#endif

        case default
            call x%ensure_host()
            call y%ensure_host()
            call prepare_serial_output(z, x%n)

            select case (operation)
            case (1)
                do i = 1, x%n
                    z%host_values(i) = x%host_values(i) - y%host_values(i)
                end do
            case (2)
                do i = 1, x%n
                    z%host_values(i) = x%host_values(i) + y%host_values(i)
                end do
            case (3)
                do i = 1, x%n
                    z%host_values(i) = x%host_values(i) * y%host_values(i)
                end do
            case (4)
                do i = 1, x%n
                    z%host_values(i) = x%host_values(i) / y%host_values(i)
                end do
            case default
                error stop 'binary_dispatch: invalid operation'
            end select
            call z%mark_host_modified()
        end select
    end subroutine binary_dispatch


    subroutine vec_xpay(x, beta, y, params)
        type(BackendVector), intent(inout) :: x, y
        real(wp), intent(in) :: beta
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: backend, i

        call require_same_size(x, y, 'vec_xpay')
        backend = operation_backend(y, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            call cuda_vec_xpay(x, beta, y)
#else
            error stop 'vec_xpay: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            call par_vec_xpay(x, beta, y)
#else
            error stop 'vec_xpay: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            call y%ensure_host()
            do i = 1, x%n
                y%host_values(i) = x%host_values(i) + beta*y%host_values(i)
            end do
            call y%mark_host_modified()
        end select
    end subroutine vec_xpay


    subroutine vec_swap(x, y, params)
        type(BackendVector), intent(inout) :: x, y
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: backend, i
        real(wp) :: tmp

        call require_same_size(x, y, 'vec_swap')
        backend = operation_backend(x, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            call cuda_vec_swap(x, y)
#else
            error stop 'vec_swap: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            call par_vec_swap(x, y)
#else
            error stop 'vec_swap: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            call y%ensure_host()
            do i = 1, x%n
                tmp = x%host_values(i)
                x%host_values(i) = y%host_values(i)
                y%host_values(i) = tmp
            end do
            call x%mark_host_modified()
            call y%mark_host_modified()
        end select
    end subroutine vec_swap


    subroutine vec_linear_combination(alpha, x, beta, y, z, params)
        real(wp), intent(in) :: alpha, beta
        type(BackendVector), intent(inout) :: x, y, z
        type(IterLinAlgParams), intent(in), optional :: params

        integer :: backend, i

        call require_same_size(x, y, 'vec_linear_combination')
        backend = operation_backend(x, params)

        select case (backend)
        case (backend_cuda, backend_hybrid)
#ifdef USE_CUDA
            call cuda_vec_linear_combination(alpha, x, beta, y, z)
#else
            error stop 'vec_linear_combination: CUDA backend was selected but not compiled'
#endif
        case (backend_openmp)
#ifdef _OPENMP
            call par_vec_linear_combination(alpha, x, beta, y, z)
#else
            error stop 'vec_linear_combination: OpenMP backend was selected but not compiled'
#endif
        case default
            call x%ensure_host()
            call y%ensure_host()
            call prepare_serial_output(z, x%n)
            do i = 1, x%n
                z%host_values(i) = alpha*x%host_values(i) + beta*y%host_values(i)
            end do
            call z%mark_host_modified()
        end select
    end subroutine vec_linear_combination

end module iterlinalg_backend
