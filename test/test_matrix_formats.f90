program test_matrix_formats
    use matrix_types, only: wp, MatBase, prepare_matrix_backend, &
                            release_matrix_backend, get_matrix_format
    use structured_matrices, only: make_structured_matrix, fill_exact_solution, &
                                   apply_matrix_host
    use iterlinalg_params, only: IterLinAlgParams, default_params, &
        backend_force_serial, backend_force_openmp, backend_force_cuda, &
        backend_force_hybrid
    implicit none

    character(len=*), parameter :: structures(9) = [character(len=24) :: &
        'identity','diag','near_singular_diag','poisson','banded', &
        'random_spd','nonsymmetric','block_diag','random_sparse']
    character(len=*), parameter :: formats(4) = [character(len=8) :: &
        'csr','csc','coo','dense']

    type(IterLinAlgParams) :: p, pref
    class(MatBase), allocatable :: A, Aref
    real(wp), allocatable :: x(:), y(:), yref(:)
    character(len=32) :: backend_arg
    integer :: ik, ifmt, n, me
    real(wp) :: err, worst

#ifdef USE_COARRAY
    me = this_image()
#else
    me = 1
#endif

    backend_arg = 'serial'
    if (command_argument_count() >= 1) call get_command_argument(1,backend_arg)

    p = default_params()
    pref = default_params()
    pref%backend_mode = backend_force_serial
    pref%use_cuda = .false.
    pref%use_openmp = .false.
    call configure_backend(trim(backend_arg),p)

    n = 48
    allocate(x(n),y(n),yref(n))
    call fill_exact_solution(x)
    worst = 0.0_wp

    do ik = 1, size(structures)
        Aref = make_structured_matrix(trim(structures(ik)),n,'csr')
        call apply_matrix_host(Aref,x,yref,pref)

        do ifmt = 1, size(formats)
            A = make_structured_matrix(trim(structures(ik)),n,trim(formats(ifmt)))
            call prepare_matrix_backend(A,p)
            call apply_matrix_host(A,x,y,p)
            err = norm2(y-yref)/max(norm2(yref),epsilon(1.0_wp))
            worst = max(worst,err)
            if (err > 5.0e-12_wp) then
                write(*,'(a,1x,a,1x,a,1x,a,es12.4)') &
                    'FAIL matrix-format',trim(structures(ik)),trim(formats(ifmt)), &
                    trim(backend_arg),err
                error stop 1
            end if
            call release_matrix_backend(A)
        end do
    end do

    if (me == 1) then
        write(*,'(a,1x,a,1x,a,es12.4)') 'PASS matrix formats backend=', &
            trim(backend_arg),'worst relative error=',worst
    end if

contains

    subroutine configure_backend(name,params)
        character(*),intent(in)::name
        type(IterLinAlgParams),intent(inout)::params
        select case(trim(name))
        case('serial')
            params%backend_mode=backend_force_serial
            params%use_openmp=.false.;params%use_cuda=.false.
        case('openmp')
            params%backend_mode=backend_force_openmp
            params%use_openmp=.true.;params%use_cuda=.false.
        case('cuda')
            params%backend_mode=backend_force_cuda
            params%use_cuda=.true.
        case('hybrid')
            params%backend_mode=backend_force_hybrid
            params%use_openmp=.true.;params%use_cuda=.true.
        case default
            error stop 'test_matrix_formats: backend must be serial|openmp|cuda|hybrid'
        end select
    end subroutine configure_backend

    real(wp) function norm2(v)
        real(wp),intent(in)::v(:)
        norm2=sqrt(sum(v*v))
    end function norm2
end program test_matrix_formats
