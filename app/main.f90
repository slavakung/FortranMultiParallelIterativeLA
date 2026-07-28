program SolveILABasic
    use matrix_types, only: wp, MatBase, create_from_file, prepare_matrix_backend, &
                            release_matrix_backend, get_matrix_format
    use iterlinalg_params, only: IterLinAlgParams, default_params, &
        backend_auto, backend_force_serial, backend_force_openmp, &
        backend_force_cuda, backend_force_hybrid, &
        relaxation_auto, relaxation_lexicographic, relaxation_multicolor, &
        relaxation_level, relaxation_chaotic, relaxation_coarray
    use iterlinalg_backend, only: print_backend_info, choose_vector_backend, backend_name
    use iterlinalgbasic, only: conjugate_gradient, ptwise_jacobi, &
        ptwise_gauss_seidel, ptwise_sor, ptwise_ssor, &
        jacobi, gauss_seidel, sor, ssor, RelaxationContext
    use structured_matrices, only: make_structured_matrix, fill_exact_solution, &
                                   fill_rhs_from_exact, apply_matrix_host
    use coarray_decomposition, only: print_decomposition_info, local_row_range, &
                                     block_partition
    use performance_timing, only: Timer, BenchmarkReport
    implicit none

    type(IterLinAlgParams) :: params
    type(RelaxationContext) :: context
    class(MatBase), allocatable :: A
    real(wp), allocatable :: x(:), b(:), x0(:), xtrue(:), Ax(:), r(:)
    character(len=256) :: matrix_file, informat, outformat, method, structured, arg
    character(len=32) :: backend_option, relaxation_option
    integer :: n, stat, rs, re, backend, me, repetitions, rep
    real(wp) :: omega, relres, relerr
    logical :: backend_only, decomp_only, run_test_matrix, benchmark_mode
    type(Timer) :: clock_timer
    type(BenchmarkReport) :: report

    ! The aliases below avoid exposing implementation details in declarations.
    ! They are replaced by the real type through the contained interface block.

    params = default_params()
    matrix_file = ''
    informat = ''
    outformat = 'csr'
    method = 'cg'
    structured = 'poisson'
    backend_option = 'auto'
    relaxation_option = 'auto'
    n = 50
    omega = 1.0_wp
    backend_only = .false.
    decomp_only = .false.
    run_test_matrix = .false.
    benchmark_mode = .false.
    repetitions = 1

#ifdef USE_COARRAY
    me = this_image()
#else
    me = 1
#endif

    call parse_args()

    if (backend_only) then
        if (me == 1) call print_backend_info(params)
        stop
    end if

    if (decomp_only) then
        call print_decomposition_info(params)
        call local_row_range(n, params, rs, re)
        print '(a,i0,a,i0,a,i0)', 'Image ', me, ' local row range: ', rs, ':', re
        stop
    end if

    call clock_timer%start()
    if (len_trim(matrix_file) > 0) then
        if (len_trim(informat) > 0) then
            A = create_from_file(trim(matrix_file), trim(outformat), trim(informat))
        else
            A = create_from_file(trim(matrix_file), trim(outformat))
        end if
        n = A%nrows
    else
        run_test_matrix = .true.
        A = make_structured_matrix(trim(structured), n, trim(outformat))
    end if

    report%matrix_setup_seconds = clock_timer%elapsed()
    allocate(x(n), b(n), x0(n), xtrue(n), Ax(n), r(n))
    call fill_exact_solution(xtrue)
    call clock_timer%start()
    call prepare_matrix_backend(A, params)
    report%backend_setup_seconds = clock_timer%elapsed()
    call fill_rhs_from_exact(A, xtrue, b, params)
    x0 = 0.0_wp

    call clock_timer%start()
    call prepare_selected_context()
    report%solver_setup_seconds = clock_timer%elapsed()

    report%repetitions = repetitions
    call clock_timer%start()
    do rep = 1, repetitions
        x = 0.0_wp
        call run_selected_method()
    end do
    report%iteration_seconds = clock_timer%elapsed()/real(repetitions,wp)

    call clock_timer%start()
    call apply_matrix_host(A, x, Ax, params)
    r = b - Ax
    relres = sqrt(sum(r*r))/max(sqrt(sum(b*b)),epsilon(1.0_wp))
    relerr = sqrt(sum((x-xtrue)*(x-xtrue)))/max(sqrt(sum(xtrue*xtrue)),epsilon(1.0_wp))
    report%validation_seconds = clock_timer%elapsed()
    backend = choose_vector_backend(max(n,A%nnz),params)

    if (me == 1) then
        print '(a,i0)',       'n                  = ', n
        print '(a,a)',        'matrix structure   = ', trim(merge(structured,matrix_file,run_test_matrix))
        print '(a,a)',        'matrix format      = ', trim(get_matrix_format(A))
        print '(a,a)',        'method             = ', trim(method)
        print '(a,a)',        'selected backend   = ', trim(backend_name(backend))
        print '(a,a)',        'relaxation         = ', trim(relaxation_option)
        print '(a,l1)',       'OpenMP enabled     = ', params%use_openmp
        print '(a,l1)',       'CUDA enabled       = ', params%use_cuda
        print '(a,l1)',       'Coarray enabled    = ', params%use_coarray
        print '(a,es12.4)',   'relative residual  = ', relres
        print '(a,es12.4)',   'relative error     = ', relerr
        if (benchmark_mode) call report%print()
    end if

    call release_matrix_backend(A)

contains

    subroutine prepare_selected_context()
        use matrix_types, only: int_vector
        type(int_vector), allocatable :: decomp(:)
        select case(lowercase(trim(method)))
        case('jacobi','point_jacobi','ptwise_jacobi','gs','gauss_seidel','point_gs', &
             'sor','point_sor','ssor','point_ssor')
            call context%setup(A,params)
        case('block_jacobi','block_gs','block_gauss_seidel','block_sor','block_ssor')
            call block_partition(n,params,decomp)
            call context%setup_blocks(A,decomp,params)
        case default
            ! CG has no reusable stationary setup.
        end select
    end subroutine prepare_selected_context

    subroutine run_selected_method()
        use matrix_types, only: int_vector
        type(int_vector), allocatable :: decomp(:)

        select case (lowercase(trim(method)))
        case ('cg')
            call conjugate_gradient(A,b,x0,x,params,printing=(params%verbose>0))
        case ('jacobi','point_jacobi','ptwise_jacobi')
            call ptwise_jacobi(A,b,x0,x,params,printing=(params%verbose>0),context=context)
        case ('gs','gauss_seidel','point_gs')
            call ptwise_gauss_seidel(A,b,x0,x,params,printing=(params%verbose>0),context=context)
        case ('sor','point_sor')
            call ptwise_sor(A,b,x0,x,omega,params,printing=(params%verbose>0),context=context)
        case ('ssor','point_ssor')
            call ptwise_ssor(A,b,x0,x,omega,params,printing=(params%verbose>0),context=context)
        case ('block_jacobi')
            call block_partition(n,params,decomp)
            call jacobi(A,decomp,b,x0,x,params,printing=(params%verbose>0),context=context)
        case ('block_gs','block_gauss_seidel')
            call block_partition(n,params,decomp)
            call gauss_seidel(A,decomp,b,x0,x,params,printing=(params%verbose>0),context=context)
        case ('block_sor')
            call block_partition(n,params,decomp)
            call sor(A,decomp,b,x0,x,omega,params,printing=(params%verbose>0),context=context)
        case ('block_ssor')
            call block_partition(n,params,decomp)
            call ssor(A,decomp,b,x0,x,omega,params,printing=(params%verbose>0),context=context)
        case default
            error stop 'CLI: unknown method'
        end select
    end subroutine run_selected_method


    subroutine parse_args()
        integer :: argc, k

        argc = command_argument_count()
        k = 1
        do while (k <= argc)
            call get_command_argument(k,arg)
            select case (trim(arg))
            case ('--help','-h')
                call usage(); stop
            case ('--backend-info')
                backend_only = .true.
            case ('--decomposition-info')
                decomp_only = .true.
            case ('--matrix')
                call next_string(k,matrix_file)
            case ('--informat')
                call next_string(k,informat)
            case ('--format')
                call next_string(k,outformat)
            case ('--method')
                call next_string(k,method); params%method=trim(method)
            case ('--structured')
                call next_string(k,structured); run_test_matrix=.true.
            case ('--backend')
                call next_string(k,backend_option); call set_backend(backend_option)
            case ('--relaxation')
                call next_string(k,relaxation_option); call set_relaxation(relaxation_option)
            case ('--n')
                call next_integer(k,n,'--n')
            case ('--maxiter')
                call next_integer(k,params%max_iter,'--maxiter')
            case ('--atol')
                call next_real(k,params%atol,'--atol')
            case ('--rtol')
                call next_real(k,params%rtol,'--rtol')
            case ('--omega')
                call next_real(k,omega,'--omega')
            case ('--serial-threshold')
                call next_integer(k,params%serial_vector_max,'--serial-threshold')
            case ('--cuda-min')
                call next_integer(k,params%cuda_vector_min,'--cuda-min')
            case ('--num-blocks')
                call next_integer(k,params%num_blocks,'--num-blocks')
            case ('--block-size')
                call next_integer(k,params%block_size,'--block-size')
            case ('--openmp')
                params%use_openmp=.true.
            case ('--cuda')
                params%use_cuda=.true.
            case ('--coarray')
                params%use_coarray=.true.
            case ('--no-openmp')
                params%use_openmp=.false.
            case ('--no-cuda')
                params%use_cuda=.false.
            case ('--no-coarray')
                params%use_coarray=.false.
            case ('--benchmark')
                benchmark_mode=.true.
            case ('--repetitions')
                call next_integer(k,repetitions,'--repetitions')
                if(repetitions<1) error stop '--repetitions must be positive'
            case ('--quiet')
                params%verbose=0
            case default
                print *, 'Unknown argument: ',trim(arg)
                call usage(); error stop 'bad CLI argument'
            end select
            k=k+1
        end do
    end subroutine parse_args


    subroutine set_backend(value)
        character(*),intent(in)::value
        select case(lowercase(trim(value)))
        case('auto');   params%backend_mode=backend_auto
        case('serial'); params%backend_mode=backend_force_serial
        case('openmp'); params%backend_mode=backend_force_openmp
        case('cuda');   params%backend_mode=backend_force_cuda
        case('hybrid'); params%backend_mode=backend_force_hybrid
        case default; error stop '--backend must be auto|serial|openmp|cuda|hybrid'
        end select
    end subroutine set_backend


    subroutine set_relaxation(value)
        character(*),intent(in)::value
        select case(lowercase(trim(value)))
        case('auto');          params%relaxation_variant=relaxation_auto
        case('lexicographic'); params%relaxation_variant=relaxation_lexicographic
        case('multicolor');    params%relaxation_variant=relaxation_multicolor
        case('level');         params%relaxation_variant=relaxation_level
        case('chaotic');       params%relaxation_variant=relaxation_chaotic
        case('coarray');       params%relaxation_variant=relaxation_coarray
        case default; error stop '--relaxation must be auto|lexicographic|multicolor|level|chaotic|coarray'
        end select
    end subroutine set_relaxation


    subroutine next_string(k,value)
        integer,intent(inout)::k
        character(*),intent(out)::value
        k=k+1
        if(k>command_argument_count())error stop 'missing option value'
        call get_command_argument(k,value)
    end subroutine next_string

    subroutine next_integer(k,value,name)
        integer,intent(inout)::k
        integer,intent(out)::value
        character(*),intent(in)::name
        k=k+1
        if(k>command_argument_count())error stop 'missing option value'
        call get_command_argument(k,arg)
        read(arg,*,iostat=stat)value
        if(stat/=0)error stop trim(name)//' requires an integer'
    end subroutine next_integer

    subroutine next_real(k,value,name)
        integer,intent(inout)::k
        real(wp),intent(out)::value
        character(*),intent(in)::name
        k=k+1
        if(k>command_argument_count())error stop 'missing option value'
        call get_command_argument(k,arg)
        read(arg,*,iostat=stat)value
        if(stat/=0)error stop trim(name)//' requires a real value'
    end subroutine next_real


    subroutine usage()
        print '(a)', 'SolveILABasic options:'
        print '(a)', '  --structured identity|diag|poisson|banded|block_diag|random_spd|nonsymmetric|random_sparse'
        print '(a)', '  --matrix FILE [--informat mtx|coo|csv] --format csr|csc|coo|dense'
        print '(a)', '  --method cg|jacobi|gs|sor|ssor|block_jacobi|block_gs|block_sor|block_ssor'
        print '(a)', '  --backend auto|serial|openmp|cuda|hybrid'
        print '(a)', '  --relaxation auto|lexicographic|multicolor|level|chaotic|coarray'
        print '(a)', '  --openmp|--no-openmp --cuda|--no-cuda --coarray|--no-coarray'
        print '(a)', '  --n N --maxiter N --atol X --rtol X --omega X'
        print '(a)', '  --num-blocks N | --block-size N'
        print '(a)', '  --benchmark [--repetitions N]'
        print '(a)', '  --backend-info | --decomposition-info | --quiet'
    end subroutine usage


    pure function lowercase(s) result(out)
        character(*),intent(in)::s
        character(len=len(s))::out
        integer::i,ia
        do i=1,len(s)
            ia=iachar(s(i:i))
            if(ia>=iachar('A') .and. ia<=iachar('Z'))then
                out(i:i)=achar(ia+32)
            else
                out(i:i)=s(i:i)
            end if
        end do
    end function lowercase

end program SolveILABasic
