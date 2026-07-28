program test_solver_methods
    use matrix_types, only: wp, MatBase, int_vector, prepare_matrix_backend, &
                            release_matrix_backend
    use structured_matrices, only: make_structured_matrix, fill_exact_solution, &
                                   fill_rhs_from_exact, apply_matrix_host
    use iterlinalg_params, only: IterLinAlgParams, default_params, &
        backend_force_serial, backend_force_openmp, backend_force_cuda, &
        backend_force_hybrid, relaxation_auto, relaxation_lexicographic, &
        relaxation_multicolor, relaxation_level, relaxation_chaotic, &
        relaxation_coarray
    use iterlinalgbasic, only: conjugate_gradient, ptwise_jacobi, &
        ptwise_gauss_seidel, ptwise_sor, ptwise_ssor, &
        jacobi, gauss_seidel, sor, ssor, RelaxationContext
    use coarray_decomposition, only: block_partition
    implicit none

    character(len=*),parameter :: formats(4)=[character(len=8)::'csr','csc','coo','dense']
    character(len=*),parameter :: spd_structures(6)=[character(len=24):: &
        'identity','diag','poisson','banded','random_spd','block_diag']

    type(IterLinAlgParams) :: p
    type(RelaxationContext) :: ctx
    class(MatBase),allocatable :: A
    type(int_vector),allocatable :: decomp(:)
    real(wp),allocatable :: x(:),x0(:),xtrue(:),b(:),Ax(:)
    character(len=32)::backend_arg
    integer::ifmt,ik,n,me

#ifdef USE_COARRAY
    me=this_image()
#else
    me=1
#endif

    backend_arg='serial'
    if(command_argument_count()>=1)call get_command_argument(1,backend_arg)

    p=default_params()
    p%max_iter=4000
    p%atol=1.0e-10_wp
    p%rtol=1.0e-9_wp
    p%verbose=0
    p%block_size=8
    call configure_backend(trim(backend_arg),p)

    n=32
    allocate(x(n),x0(n),xtrue(n),b(n),Ax(n))
    call fill_exact_solution(xtrue)
    x0=0.0_wp

    ! CG across every matrix format and SPD structure.
    do ifmt=1,size(formats)
        do ik=1,size(spd_structures)
            A=make_structured_matrix(trim(spd_structures(ik)),n,trim(formats(ifmt)))
            call prepare_matrix_backend(A,p)
            call fill_rhs_from_exact(A,xtrue,b,p)
            call conjugate_gradient(A,b,x0,x,p,printing=.false.)
            call assert_residual(A,b,x,p,2.0e-7_wp,'CG '//trim(spd_structures(ik))//' '//trim(formats(ifmt)))
            call release_matrix_backend(A)
        end do
    end do

    ! Point relaxation variants across all formats.
    do ifmt=1,size(formats)
        A=make_structured_matrix('poisson',n,trim(formats(ifmt)))
        call prepare_matrix_backend(A,p)
        call fill_rhs_from_exact(A,xtrue,b,p)

        p%relaxation_variant=relaxation_auto
        call ctx%release()
        call ptwise_jacobi(A,b,x0,x,p,.false.,ctx)
        call assert_residual(A,b,x,p,2.0e-6_wp,'Jacobi '//trim(formats(ifmt)))

        p%relaxation_variant=relaxation_lexicographic
        call ctx%release()
        call ptwise_gauss_seidel(A,b,x0,x,p,.false.,ctx)
        call assert_residual(A,b,x,p,2.0e-7_wp,'lexicographic GS '//trim(formats(ifmt)))

        p%relaxation_variant=relaxation_multicolor
        call ctx%release()
        call ptwise_sor(A,b,x0,x,1.0_wp,p,.false.,ctx)
        call assert_residual(A,b,x,p,2.0e-7_wp,'multicolor SOR '//trim(formats(ifmt)))

        p%relaxation_variant=relaxation_level
        call ctx%release()
        call ptwise_ssor(A,b,x0,x,1.0_wp,p,.false.,ctx)
        call assert_residual(A,b,x,p,2.0e-7_wp,'level SSOR '//trim(formats(ifmt)))

        call release_matrix_backend(A)
    end do

    ! Chaotic mode on a diagonal matrix is deterministic in its mathematical result.
    A=make_structured_matrix('diag',n,'csr')
    call prepare_matrix_backend(A,p)
    call fill_rhs_from_exact(A,xtrue,b,p)
    p%relaxation_variant=relaxation_chaotic
    call ctx%release()
    call ptwise_jacobi(A,b,x0,x,p,.false.,ctx)
    call assert_residual(A,b,x,p,1.0e-10_wp,'chaotic diagonal')
    call release_matrix_backend(A)

    ! Prepared block methods.
    A=make_structured_matrix('block_diag',n,'csr')
    call prepare_matrix_backend(A,p)
    call fill_rhs_from_exact(A,xtrue,b,p)
    call block_partition(n,p,decomp)

    call ctx%release();call jacobi(A,decomp,b,x0,x,p,.false.,ctx)
    call assert_residual(A,b,x,p,2.0e-7_wp,'block Jacobi')
    call ctx%release();call gauss_seidel(A,decomp,b,x0,x,p,.false.,ctx)
    call assert_residual(A,b,x,p,2.0e-7_wp,'block GS')
    call ctx%release();call sor(A,decomp,b,x0,x,1.0_wp,p,.false.,ctx)
    call assert_residual(A,b,x,p,2.0e-7_wp,'block SOR')
    call ctx%release();call ssor(A,decomp,b,x0,x,1.0_wp,p,.false.,ctx)
    call assert_residual(A,b,x,p,2.0e-7_wp,'block SSOR')
    call release_matrix_backend(A)

#ifdef USE_COARRAY
    ! Replicated-matrix coarray Jacobi correctness milestone.
    A=make_structured_matrix('poisson',n,'csr')
    call fill_rhs_from_exact(A,xtrue,b,p)
    p%relaxation_variant=relaxation_coarray
    p%use_coarray=.true.
    call ctx%release()
    call ptwise_jacobi(A,b,x0,x,p,.false.,ctx)
    call assert_residual(A,b,x,p,2.0e-6_wp,'coarray Jacobi')
#endif

    if(me==1)write(*,'(a,1x,a)')'PASS solver methods backend=',trim(backend_arg)

contains

    subroutine assert_residual(mat,rhs,sol,params,tolerance,label)
        class(MatBase),intent(in)::mat
        real(wp),intent(in)::rhs(:),sol(:)
        type(IterLinAlgParams),intent(in)::params
        real(wp),intent(in)::tolerance
        character(*),intent(in)::label
        real(wp)::rr
        call apply_matrix_host(mat,sol,Ax,params)
        Ax=rhs-Ax
        rr=sqrt(sum(Ax*Ax))/max(sqrt(sum(rhs*rhs)),epsilon(1.0_wp))
        if(.not.(rr<=tolerance))then
            write(*,'(a,1x,a,1x,es12.4)')'FAIL',trim(label),rr
            error stop 2
        end if
    end subroutine assert_residual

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
            error stop 'test_solver_methods: backend must be serial|openmp|cuda|hybrid'
        end select
    end subroutine configure_backend
end program test_solver_methods
