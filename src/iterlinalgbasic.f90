module iterlinalgbasic
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    use matrix_types, only: MatBase, MatCSR, MatCSC, MatCOO, DenseMat, wp, int_vector, &
                            quicksort_int, prepare_matrix_backend, release_matrix_backend
    use iterlinalg_params, only: IterLinAlgParams, default_params
    use backend_vector_abstraction, only: BackendVector, backend_serial, &
                                          backend_openmp, backend_cuda, &
                                          backend_hybrid
    use iterlinalg_backend, only: choose_vector_backend, vec_dot, vec_norm2, &
                                  vec_axpy, vec_copy, vec_sub, vec_xpay

    use matrix_relaxation_ops, only: relax_forward, relax_backward
    use relaxation_context, only: RelaxationContext

    implicit none
    private

    public :: conjugate_gradient, pc_conjugate_gradient
    public :: jacobi, ptwise_jacobi
    public :: gauss_seidel, ptwise_gauss_seidel
    public :: sor, ptwise_sor
    public :: ssor, ptwise_ssor
    public :: prepare_matrix_backend, release_matrix_backend
    public :: RelaxationContext

    abstract interface
        subroutine Preconditioner_interface(mat, r, z, params)
            import :: MatBase, BackendVector, IterLinAlgParams
            class(MatBase), intent(in) :: mat
            type(BackendVector), intent(inout) :: r
            type(BackendVector), intent(inout) :: z
            type(IterLinAlgParams), intent(in) :: params
        end subroutine Preconditioner_interface
    end interface

contains

    !===================================================================
    ! Common setup and convergence helpers
    !===================================================================

    subroutine initialize_solver_vectors(mat, rhs_host, xinit_host, rhs, x, Ap, r, p)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs_host(:), xinit_host(:)
        type(BackendVector), intent(inout) :: rhs, x, Ap, r
        type(IterLinAlgParams), intent(in) :: p

        integer :: n, backend

        n = mat%nrows
        if (mat%nrows /= mat%ncols) then
            error stop 'initialize_solver_vectors: square matrix required'
        end if
        if (size(rhs_host) /= n .or. size(xinit_host) /= n) then
            error stop 'initialize_solver_vectors: vector size mismatch'
        end if

        backend = choose_vector_backend(max(mat%nnz,n), p)

        call rhs%set_host(rhs_host, backend)
        call x%set_host(xinit_host, backend)
        call Ap%allocate_vector(n, backend)
        call r%allocate_vector(n, backend)

        call mat%matvec(x, Ap, p)
        call vec_sub(rhs, Ap, r, p)
    end subroutine initialize_solver_vectors


    subroutine initialize_output_vector(mat, rhs_host, xinit_host, rhs, x, Ap, r, &
                                        p, norm_b, tol, norm_r)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs_host(:), xinit_host(:)
        type(BackendVector), intent(inout) :: rhs, x, Ap, r
        type(IterLinAlgParams), intent(in) :: p
        real(wp), intent(out) :: norm_b, tol, norm_r

        call initialize_solver_vectors(mat, rhs_host, xinit_host, rhs, x, Ap, r, p)
        norm_b = vec_norm2(rhs, p)
        tol = max(p%atol, p%rtol*norm_b)
        norm_r = vec_norm2(r, p)
    end subroutine initialize_output_vector


    subroutine refresh_residual(mat, rhs, x, Ap, r, p, norm_r)
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x, Ap, r
        type(IterLinAlgParams), intent(in) :: p
        real(wp), intent(out) :: norm_r

        call mat%matvec(x, Ap, p)
        call vec_sub(rhs, Ap, r, p)
        norm_r = vec_norm2(r, p)
    end subroutine refresh_residual


    subroutine return_solution(x, sol)
        type(BackendVector), intent(inout) :: x
        real(wp), intent(out) :: sol(:)
        call x%get_host(sol)
    end subroutine return_solution


    logical function should_print(verbose, k) result(print_now)
        logical, intent(in) :: verbose
        integer, intent(in) :: k
        print_now = verbose .and. (k == 1 .or. modulo(k,10) == 0)
    end function should_print


    subroutine validate_residual(norm_r, norm_b, p, where, diverged)
        real(wp), intent(in) :: norm_r, norm_b
        type(IterLinAlgParams), intent(in) :: p
        character(*), intent(in) :: where
        logical, intent(out) :: diverged

        if (p%check_nans .and. .not. ieee_is_finite(norm_r)) then
            error stop trim(where)//': non-finite residual norm'
        end if

        diverged = norm_r > p%div_tol*max(norm_b,1.0_wp)
    end subroutine validate_residual


    !===================================================================
    ! Conjugate Gradient
    !===================================================================

    subroutine conjugate_gradient(mat, rhs, xinit, sol, params, printing)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, r, pvec, Ap
        real(wp) :: alpha, beta, rsold, rsnew, denom
        real(wp) :: norm_b, norm_r, tol
        integer :: k, n, backend, iterations
        logical :: verbose, diverged

        n = mat%nrows
        if (size(rhs) /= n .or. size(xinit) /= n .or. size(sol) /= n) then
            error stop 'conjugate_gradient: inconsistent vector sizes'
        end if

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.
        backend = choose_vector_backend(max(mat%nnz,n), p)

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)
        call pvec%allocate_vector(n, backend)

        if (verbose) print *, 'CG started | initial residual =', norm_r
        if (norm_r <= tol) then
            call return_solution(xvec, sol)
            return
        end if

        call vec_copy(r, pvec, p)
        rsold = vec_dot(r, r, p)

        do k = 1, p%max_iter
            iterations = k
            call mat%matvec(pvec, Ap, p)
            denom = vec_dot(pvec, Ap, p)

            if (denom <= p%small) then
                if (verbose) print *, 'CG breakdown/non-positive curvature at iteration', k
                exit
            end if

            alpha = rsold/denom
            call vec_axpy( alpha, pvec, xvec, p)
            call vec_axpy(-alpha, Ap,   r,    p)

            norm_r = vec_norm2(r, p)
            call validate_residual(norm_r,norm_b,p,'CG',diverged)
            if (diverged) exit
            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
            if (norm_r <= tol) exit

            rsnew = vec_dot(r, r, p)
            if (rsnew <= p%small) exit

            beta = rsnew/rsold
            call vec_xpay(r, beta, pvec, p)
            rsold = rsnew
        end do

        if (verbose) then
            if (norm_r <= tol) then
                print *, 'CG converged in', iterations, 'iterations'
            else
                if (diverged) then
                    print *, 'CG diverged. Final residual =', norm_r
                else
                    print *, 'CG stopped. Final residual =', norm_r
                end if
            end if
        end if
        call return_solution(xvec, sol)
    end subroutine conjugate_gradient


    !===================================================================
    ! Preconditioned Conjugate Gradient
    !===================================================================

    subroutine pc_conjugate_gradient(mat, rhs, xinit, sol, params, &
                                     preconditioner, printing)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        type(IterLinAlgParams), intent(in), optional :: params
        procedure(Preconditioner_interface), optional :: preconditioner
        logical, intent(in), optional :: printing

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, r, z, pvec, Ap
        real(wp) :: alpha, beta, rz_old, rz_new, denom
        real(wp) :: norm_b, norm_r, tol
        integer :: k, n, backend, iterations
        logical :: verbose, diverged

        n = mat%nrows
        if (size(rhs) /= n .or. size(xinit) /= n .or. size(sol) /= n) then
            error stop 'pc_conjugate_gradient: inconsistent vector sizes'
        end if

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.
        backend = choose_vector_backend(max(mat%nnz,n), p)

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)
        call z%allocate_vector(n, backend)
        call pvec%allocate_vector(n, backend)

        if (verbose) print *, 'PCG started | initial residual =', norm_r
        if (norm_r <= tol) then
            call return_solution(xvec, sol)
            return
        end if

        if (present(preconditioner)) then
            call preconditioner(mat, r, z, p)
        else
            call vec_copy(r, z, p)
        end if

        call vec_copy(z, pvec, p)
        rz_old = vec_dot(r, z, p)
        if (rz_old <= p%small) then
            if (verbose) print *, 'PCG breakdown: r^T z is not positive'
            call return_solution(xvec,sol)
            return
        end if

        do k = 1, p%max_iter
            iterations = k
            call mat%matvec(pvec, Ap, p)
            denom = vec_dot(pvec, Ap, p)

            if (denom <= p%small) then
                if (verbose) print *, 'PCG breakdown/non-positive curvature at iteration', k
                exit
            end if

            alpha = rz_old/denom
            call vec_axpy( alpha, pvec, xvec, p)
            call vec_axpy(-alpha, Ap,   r,    p)

            norm_r = vec_norm2(r, p)
            call validate_residual(norm_r,norm_b,p,'PCG',diverged)
            if (diverged) exit
            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
            if (norm_r <= tol) exit

            if (present(preconditioner)) then
                call preconditioner(mat, r, z, p)
            else
                call vec_copy(r, z, p)
            end if

            rz_new = vec_dot(r, z, p)
            if (rz_new <= p%small) then
                if (verbose) print *, 'PCG breakdown: new r^T z is not positive'
                exit
            end if

            beta = rz_new/rz_old
            call vec_xpay(z, beta, pvec, p)
            rz_old = rz_new
        end do

        if (verbose) then
            if (norm_r <= tol) then
                print *, 'PCG converged in', iterations, 'iterations'
            else
                if (diverged) then
                    print *, 'PCG diverged. Final residual =', norm_r
                else
                    print *, 'PCG stopped. Final residual =', norm_r
                end if
            end if
        end if
        call return_solution(xvec, sol)
    end subroutine pc_conjugate_gradient


    !===================================================================
    ! Block Jacobi
    !===================================================================

    subroutine jacobi(mat,decomp,rhs,xinit,sol,params,printing, context)
        class(MatBase), intent(in) :: mat
        type(int_vector), intent(inout) :: decomp(:)
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.true.)) then
            call ctx%setup_blocks(mat,decomp,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Block Jacobi started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_block_jacobi(mat,bvec,xvec,1.0_wp,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Block Jacobi',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Block Jacobi',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine jacobi



    !===================================================================
    ! Point Jacobi / weighted Jacobi with omega = 1
    !===================================================================

    subroutine ptwise_jacobi(mat,rhs,xinit,sol,params,printing, context)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.false.)) then
            call ctx%setup(mat,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Point Jacobi started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_jacobi(mat,bvec,xvec,1.0_wp,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Point Jacobi',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Point Jacobi',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine ptwise_jacobi



    !===================================================================
    ! Block Gauss-Seidel
    !===================================================================

    subroutine gauss_seidel(mat,decomp,rhs,xinit,sol,params,printing, context)
        class(MatBase), intent(in) :: mat
        type(int_vector), intent(inout) :: decomp(:)
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.true.)) then
            call ctx%setup_blocks(mat,decomp,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Block Gauss-Seidel started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_block_gauss_seidel(mat,bvec,xvec,relax_forward,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Block Gauss-Seidel',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Block Gauss-Seidel',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine gauss_seidel



    !===================================================================
    ! Pointwise GS
    !
    ! Serial backend: lexicographic GS.
    ! OpenMP/CUDA: multicolor GS, because lexicographic GS has a dependency
    ! chain and is not a useful parallel kernel.
    !===================================================================

    subroutine ptwise_gauss_seidel(mat,rhs,xinit,sol,params,printing, context)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.false.)) then
            call ctx%setup(mat,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Point Gauss-Seidel started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_gauss_seidel(mat,bvec,xvec,relax_forward,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Point Gauss-Seidel',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Point Gauss-Seidel',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine ptwise_gauss_seidel



    !===================================================================
    ! Block SOR
    !===================================================================

    subroutine sor(mat,decomp,rhs,xinit,sol,omega,params,printing, context)
        class(MatBase), intent(in) :: mat
        type(int_vector), intent(inout) :: decomp(:)
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.true.)) then
            call ctx%setup_blocks(mat,decomp,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Block SOR started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_block_sor(mat,bvec,xvec,omega,relax_forward,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Block SOR',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Block SOR',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine sor



    !===================================================================
    ! Pointwise SOR
    !===================================================================

    subroutine ptwise_sor(mat,rhs,xinit,sol,omega,params,printing, context)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.false.)) then
            call ctx%setup(mat,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Point SOR started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_sor(mat,bvec,xvec,omega,relax_forward,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Point SOR',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Point SOR',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine ptwise_sor



    !===================================================================
    ! Block SSOR
    !===================================================================

    subroutine ssor(mat,decomp,rhs,xinit,sol,omega,params,printing, context)
        class(MatBase), intent(in) :: mat
        type(int_vector), intent(inout) :: decomp(:)
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.true.)) then
            call ctx%setup_blocks(mat,decomp,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Block SSOR started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_block_sor(mat,bvec,xvec,omega,relax_forward,p)
            call ctx%apply_block_sor(mat,bvec,xvec,omega,relax_backward,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Block SSOR',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Block SSOR',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine ssor



    !===================================================================
    ! Pointwise SSOR
    !===================================================================

    subroutine ptwise_ssor(mat,rhs,xinit,sol,omega,params,printing, context)
        class(MatBase), intent(in) :: mat
        real(wp), intent(in) :: rhs(:), xinit(:)
        real(wp), intent(out) :: sol(:)
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in), optional :: params
        logical, intent(in), optional :: printing
        type(RelaxationContext), intent(inout), optional, target :: context

        type(IterLinAlgParams) :: p
        type(BackendVector) :: bvec, xvec, Ap, r
        type(RelaxationContext), target :: local_context
        type(RelaxationContext), pointer :: ctx
        real(wp) :: norm_b, norm_r, tol
        integer :: k, iterations
        logical :: verbose, diverged

        p = default_params()
        if (present(params)) p = params
        verbose = .false.
        if (present(printing)) verbose = printing
        iterations = 0
        diverged = .false.

        if (present(context)) then
            ctx => context
        else
            ctx => local_context
        end if

        if (.not. ctx%compatible(mat,p,blocks=.false.)) then
            call ctx%setup(mat,p)
        end if

        call initialize_output_vector(mat, rhs, xinit, bvec, xvec, Ap, r, p, &
                                      norm_b, tol, norm_r)

        if (verbose) print *, 'Point SSOR started'

        do k = 1, p%max_iter
            iterations = k
            if (norm_r <= tol) exit

            call ctx%apply_ssor(mat,bvec,xvec,omega,p)

            call refresh_residual(mat, bvec, xvec, Ap, r, p, norm_r)
            call validate_residual(norm_r,norm_b,p,'Point SSOR',diverged)
            if (diverged) exit

            if (should_print(verbose,k)) then
                print '(A,I6,A,ES12.4)', '  iter=', k, '  resid=', norm_r
            end if
        end do

        call finish_stationary('Point SSOR',verbose,iterations,norm_r,tol)
        call return_solution(xvec,sol)
    end subroutine ptwise_ssor



    subroutine finish_stationary(name, verbose, k, norm_r, tol)
        character(*), intent(in) :: name
        logical, intent(in) :: verbose
        integer, intent(in) :: k
        real(wp), intent(in) :: norm_r, tol

        if (.not. verbose) return
        if (norm_r <= tol) then
            print *, trim(name)//' converged in', k, 'iterations'
        else
            print *, trim(name)//' did NOT converge. Final residual =', norm_r
        end if
    end subroutine finish_stationary

end module iterlinalgbasic