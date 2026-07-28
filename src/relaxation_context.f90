module relaxation_context
    use matrix_types, only: MatBase, MatCSR, MatCSC, MatCOO, DenseMat, &
                            int_vector, wp
    use backend_vector_abstraction, only: BackendVector, backend_serial, &
                                          backend_openmp, backend_cuda, &
                                          backend_hybrid
    use iterlinalg_params, only: IterLinAlgParams, &
        relaxation_auto, relaxation_lexicographic, relaxation_multicolor, &
        relaxation_level, relaxation_chaotic, relaxation_coarray, &
        relaxation_block
    use iterlinalg_backend, only: choose_vector_backend

    use matrix_relaxation_ops, only: ColorSchedule, LevelSchedule, BlockSchedule, &
        relax_forward, relax_backward, &
        build_multicolor_schedule, build_level_schedule, prepare_block_schedule, &
        weighted_jacobi_sweep, gauss_seidel_sweep, sor_sweep, ssor_sweep, &
        multicolor_gauss_seidel_sweep, multicolor_sor_sweep, &
        level_scheduled_gauss_seidel_sweep, level_scheduled_sor_sweep, &
        chaotic_relaxation_sweep, coarray_partitioned_jacobi_sweep, &
        block_jacobi_sweep, block_gauss_seidel_sweep, block_sor_sweep

#ifdef USE_CUDA
    use matrix_relaxation_ops_cuda, only: CudaColorSchedule, CudaLevelSchedule, &
        CudaBlockSchedule, cuda_upload_color_schedule, cuda_upload_level_schedule, &
        cuda_upload_block_schedule, &
        cuda_weighted_jacobi_sweep, cuda_dense_weighted_jacobi_sweep, &
        cuda_csc_weighted_jacobi_sweep, cuda_coo_weighted_jacobi_sweep, &
        cuda_gauss_seidel_sweep, cuda_sor_sweep, cuda_ssor_sweep, &
        cuda_csc_gauss_seidel_sweep, cuda_csc_sor_sweep, cuda_csc_ssor_sweep, &
        cuda_coo_gauss_seidel_sweep, cuda_coo_sor_sweep, cuda_coo_ssor_sweep, &
        cuda_dense_gauss_seidel_sweep, cuda_dense_sor_sweep, cuda_dense_ssor_sweep, &
        cuda_multicolor_gauss_seidel_sweep, cuda_multicolor_sor_sweep, &
        cuda_csc_multicolor_gauss_seidel_sweep, cuda_csc_multicolor_sor_sweep, &
        cuda_coo_multicolor_gauss_seidel_sweep, cuda_coo_multicolor_sor_sweep, &
        cuda_dense_multicolor_gauss_seidel_sweep, cuda_dense_multicolor_sor_sweep, &
        cuda_level_scheduled_gauss_seidel_sweep, cuda_level_scheduled_sor_sweep, &
        cuda_csc_level_scheduled_gauss_seidel_sweep, &
        cuda_csc_level_scheduled_sor_sweep, &
        cuda_coo_level_scheduled_gauss_seidel_sweep, &
        cuda_coo_level_scheduled_sor_sweep, &
        cuda_dense_level_scheduled_gauss_seidel_sweep, &
        cuda_dense_level_scheduled_sor_sweep, &
        cuda_chaotic_relaxation_sweep, cuda_csc_chaotic_relaxation_sweep, &
        cuda_coo_chaotic_relaxation_sweep, cuda_dense_chaotic_relaxation_sweep, &
        cuda_block_jacobi_sweep, cuda_block_gauss_seidel_sweep, &
        cuda_block_sor_sweep, cuda_csc_block_jacobi_sweep, &
        cuda_csc_block_gauss_seidel_sweep, cuda_csc_block_sor_sweep, &
        cuda_coo_block_jacobi_sweep, cuda_coo_block_gauss_seidel_sweep, &
        cuda_coo_block_sor_sweep, cuda_dense_block_jacobi_sweep, &
        cuda_dense_block_gauss_seidel_sweep, cuda_dense_block_sor_sweep
#endif

    implicit none
    private

    public :: RelaxationContext

    type, public :: RelaxationContext
        logical :: prepared = .false.
        logical :: block_prepared = .false.
        integer :: backend = backend_serial
        integer :: variant = relaxation_auto
        integer :: n = 0

        type(ColorSchedule) :: colors
        type(LevelSchedule) :: forward_levels
        type(LevelSchedule) :: backward_levels
        type(BlockSchedule) :: blocks
        type(BackendVector) :: workspace

#ifdef USE_CUDA
        type(CudaColorSchedule) :: cuda_colors
        type(CudaLevelSchedule) :: cuda_forward_levels
        type(CudaLevelSchedule) :: cuda_backward_levels
        type(CudaBlockSchedule) :: cuda_blocks
#endif
    contains
        procedure :: setup => relaxation_context_setup
        procedure :: setup_blocks => relaxation_context_setup_blocks
        procedure :: release => relaxation_context_release
        procedure :: compatible => relaxation_context_compatible

        procedure :: apply_jacobi => context_apply_jacobi
        procedure :: apply_gauss_seidel => context_apply_gauss_seidel
        procedure :: apply_sor => context_apply_sor
        procedure :: apply_ssor => context_apply_ssor

        procedure :: apply_block_jacobi => context_apply_block_jacobi
        procedure :: apply_block_gauss_seidel => context_apply_block_gauss_seidel
        procedure :: apply_block_sor => context_apply_block_sor

        final :: relaxation_context_finalize
    end type RelaxationContext

contains

    subroutine relaxation_context_setup(this, mat, params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(IterLinAlgParams), intent(in) :: params

        integer :: resolved

        call this%release()

        this%n = mat%nrows
        this%backend = choose_vector_backend(max(mat%nnz,mat%nrows), params)
        resolved = params%relaxation_variant

        if (resolved == relaxation_auto) then
            if (this%backend == backend_serial) then
                resolved = relaxation_lexicographic
            else
                resolved = relaxation_multicolor
            end if
        end if

        select case (resolved)
        case (relaxation_lexicographic)
            continue

        case (relaxation_multicolor)
            call build_multicolor_schedule(mat, this%colors)
#ifdef USE_CUDA
            if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
                call cuda_upload_color_schedule(this%colors, this%cuda_colors)
            end if
#endif

        case (relaxation_level)
            call build_level_schedule(mat, relax_forward, this%forward_levels)
            call build_level_schedule(mat, relax_backward, this%backward_levels)
#ifdef USE_CUDA
            if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
                call cuda_upload_level_schedule(this%forward_levels, &
                                                this%cuda_forward_levels)
                call cuda_upload_level_schedule(this%backward_levels, &
                                                this%cuda_backward_levels)
            end if
#endif

        case (relaxation_chaotic)
            continue

        case (relaxation_coarray)
            if (.not. params%use_coarray) then
                error stop 'RelaxationContext: coarray relaxation requested but disabled'
            end if

        case (relaxation_block)
            error stop 'RelaxationContext: use setup_blocks for block relaxation'

        case default
            error stop 'RelaxationContext: invalid relaxation_variant'
        end select

        this%variant = resolved
        call this%workspace%allocate_vector(mat%nrows,this%backend)
        this%prepared = .true.
    end subroutine relaxation_context_setup


    subroutine relaxation_context_setup_blocks(this, mat, decomposition, params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(int_vector), intent(in) :: decomposition(:)
        type(IterLinAlgParams), intent(in) :: params

        call this%release()

        this%n = mat%nrows
        this%backend = choose_vector_backend(max(mat%nnz,mat%nrows), params)
        this%variant = relaxation_block

        call prepare_block_schedule(mat,decomposition,this%blocks,params%small)

#ifdef USE_CUDA
        if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
            call cuda_upload_block_schedule(this%blocks,this%cuda_blocks)
        end if
#endif

        call this%workspace%allocate_vector(mat%nrows,this%backend)
        this%prepared = .true.
        this%block_prepared = .true.
    end subroutine relaxation_context_setup_blocks


    logical function relaxation_context_compatible(this, mat, params, blocks) result(ok)
        class(RelaxationContext), intent(in) :: this
        class(MatBase), intent(in) :: mat
        type(IterLinAlgParams), intent(in) :: params
        logical, intent(in), optional :: blocks

        integer :: wanted_backend, wanted_variant
        logical :: want_blocks

        want_blocks = .false.
        if (present(blocks)) want_blocks = blocks
        wanted_backend = choose_vector_backend(max(mat%nnz,mat%nrows),params)
        wanted_variant = params%relaxation_variant
        if (wanted_variant == relaxation_auto) then
            if (wanted_backend == backend_serial) then
                wanted_variant = relaxation_lexicographic
            else
                wanted_variant = relaxation_multicolor
            end if
        end if
        if (want_blocks) wanted_variant = relaxation_block

        ok = this%prepared .and. this%n == mat%nrows .and. &
             this%backend == wanted_backend .and. this%variant == wanted_variant
        if (want_blocks) ok = ok .and. this%block_prepared
        if (.not. want_blocks) ok = ok .and. .not. this%block_prepared
    end function relaxation_context_compatible


    subroutine relaxation_context_release(this)
        class(RelaxationContext), intent(inout) :: this

        call this%colors%clear()
        call this%forward_levels%clear()
        call this%backward_levels%clear()
        call this%blocks%clear()
        call this%workspace%release()

#ifdef USE_CUDA
        call this%cuda_colors%release()
        call this%cuda_forward_levels%release()
        call this%cuda_backward_levels%release()
        call this%cuda_blocks%release()
#endif

        this%prepared = .false.
        this%block_prepared = .false.
        this%backend = backend_serial
        this%variant = relaxation_auto
        this%n = 0
    end subroutine relaxation_context_release


    subroutine relaxation_context_finalize(this)
        type(RelaxationContext), intent(inout) :: this
        call this%release()
    end subroutine relaxation_context_finalize


    subroutine require_ready(this, mat, where)
        class(RelaxationContext), intent(in) :: this
        class(MatBase), intent(in) :: mat
        character(*), intent(in) :: where

        if (.not. this%prepared) error stop trim(where)//': context is not prepared'
        if (this%n /= mat%nrows) error stop trim(where)//': context size mismatch'
    end subroutine require_ready


    subroutine context_apply_jacobi(this, mat, rhs, x, omega, params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in) :: params

        call require_ready(this,mat,'context_apply_jacobi')

        select case (this%variant)
        case (relaxation_chaotic)
            call apply_chaotic(this,mat,rhs,x,omega,params)

        case (relaxation_coarray)
            call coarray_partitioned_jacobi_sweep(mat,rhs,x,omega,params,params%small)

        case default
            if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
#ifdef USE_CUDA
                select type (mat)
                type is (MatCSR)
                    call cuda_weighted_jacobi_sweep(mat%gpu,rhs,x,this%workspace, &
                                                    omega,params%small)
                type is (MatCSC)
                    call cuda_weighted_jacobi_sweep(mat%gpu_relax,rhs,x,this%workspace, &
                                                        omega,params%small)
                type is (MatCOO)
                    call cuda_weighted_jacobi_sweep(mat%gpu_relax,rhs,x,this%workspace, &
                                                        omega,params%small)
                type is (DenseMat)
                    call cuda_dense_weighted_jacobi_sweep(mat%gpu,rhs,x,this%workspace, &
                                                          omega,params%small)
                class default
                    error stop 'context_apply_jacobi: unsupported CUDA matrix type'
                end select
#else
                error stop 'context_apply_jacobi: CUDA selected but not compiled'
#endif
            else
                call weighted_jacobi_sweep(mat,rhs,x,omega,params,params%small)
            end if
        end select
    end subroutine context_apply_jacobi


    subroutine context_apply_gauss_seidel(this, mat, rhs, x, direction, params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        integer, intent(in) :: direction
        type(IterLinAlgParams), intent(in) :: params

        call require_ready(this,mat,'context_apply_gauss_seidel')

        select case (this%variant)
        case (relaxation_lexicographic)
            call apply_ordered(this,mat,rhs,x,1.0_wp,direction,params)

        case (relaxation_multicolor)
            call apply_multicolor(this,mat,rhs,x,1.0_wp,direction,params)

        case (relaxation_level)
            call apply_level(this,mat,rhs,x,1.0_wp,direction,params)

        case (relaxation_chaotic)
            call apply_chaotic(this,mat,rhs,x,1.0_wp,params)

        case (relaxation_coarray)
            error stop 'Gauss-Seidel coarray mode requires distributed halo support'

        case default
            error stop 'context_apply_gauss_seidel: invalid relaxation variant'
        end select
    end subroutine context_apply_gauss_seidel


    subroutine context_apply_sor(this, mat, rhs, x, omega, direction, params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in) :: omega
        integer, intent(in) :: direction
        type(IterLinAlgParams), intent(in) :: params

        call require_ready(this,mat,'context_apply_sor')

        select case (this%variant)
        case (relaxation_lexicographic)
            call apply_ordered(this,mat,rhs,x,omega,direction,params)

        case (relaxation_multicolor)
            call apply_multicolor(this,mat,rhs,x,omega,direction,params)

        case (relaxation_level)
            call apply_level(this,mat,rhs,x,omega,direction,params)

        case (relaxation_chaotic)
            call apply_chaotic(this,mat,rhs,x,omega,params)

        case (relaxation_coarray)
            error stop 'SOR coarray mode requires distributed halo support'

        case default
            error stop 'context_apply_sor: invalid relaxation variant'
        end select
    end subroutine context_apply_sor


    subroutine context_apply_ssor(this, mat, rhs, x, omega, params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs, x
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in) :: params

        call require_ready(this,mat,'context_apply_ssor')

        select case (this%variant)
        case (relaxation_lexicographic, relaxation_multicolor, relaxation_level)
            call this%apply_sor(mat,rhs,x,omega,relax_forward,params)
            call this%apply_sor(mat,rhs,x,omega,relax_backward,params)

        case (relaxation_chaotic)
            error stop 'SSOR has no symmetric chaotic ordering'

        case (relaxation_coarray)
            error stop 'SSOR coarray mode requires distributed halo support'

        case default
            error stop 'context_apply_ssor: invalid relaxation variant'
        end select
    end subroutine context_apply_ssor


    subroutine apply_ordered(this,mat,rhs,x,omega,direction,params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs,x
        real(wp), intent(in) :: omega
        integer, intent(in) :: direction
        type(IterLinAlgParams), intent(in) :: params

        if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
#ifdef USE_CUDA
            select type (mat)
            type is (MatCSR)
                call cuda_sor_sweep(mat%gpu,rhs,x,omega,direction,params%small)
            type is (MatCSC)
                call cuda_sor_sweep(mat%gpu_relax,rhs,x,omega,direction,params%small)
            type is (MatCOO)
                call cuda_sor_sweep(mat%gpu_relax,rhs,x,omega,direction,params%small)
            type is (DenseMat)
                call cuda_dense_sor_sweep(mat%gpu,rhs,x,omega,direction,params%small)
            class default
                error stop 'apply_ordered: unsupported CUDA matrix type'
            end select
#else
            error stop 'apply_ordered: CUDA selected but not compiled'
#endif
        else
            call sor_sweep(mat,rhs,x,omega,direction,params,params%small)
        end if
    end subroutine apply_ordered


    subroutine apply_multicolor(this,mat,rhs,x,omega,direction,params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs,x
        real(wp), intent(in) :: omega
        integer, intent(in) :: direction
        type(IterLinAlgParams), intent(in) :: params

        if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
#ifdef USE_CUDA
            select type (mat)
            type is (MatCSR)
                call cuda_multicolor_sor_sweep(mat%gpu,rhs,x,this%cuda_colors, &
                                               omega,direction,params%small)
            type is (MatCSC)
                call cuda_multicolor_sor_sweep(mat%gpu_relax,rhs,x,this%cuda_colors, &
                                                   omega,direction,params%small)
            type is (MatCOO)
                call cuda_multicolor_sor_sweep(mat%gpu_relax,rhs,x,this%cuda_colors, &
                                                   omega,direction,params%small)
            type is (DenseMat)
                call cuda_dense_multicolor_sor_sweep(mat%gpu,rhs,x,this%cuda_colors, &
                                                     omega,direction,params%small)
            class default
                error stop 'apply_multicolor: unsupported CUDA matrix type'
            end select
#else
            error stop 'apply_multicolor: CUDA selected but not compiled'
#endif
        else
            call multicolor_sor_sweep(mat,rhs,x,this%colors,omega,direction, &
                                      params,params%small)
        end if
    end subroutine apply_multicolor


    subroutine apply_level(this,mat,rhs,x,omega,direction,params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs,x
        real(wp), intent(in) :: omega
        integer, intent(in) :: direction
        type(IterLinAlgParams), intent(in) :: params

        if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
#ifdef USE_CUDA
            if (direction == relax_forward) then
                select type (mat)
                type is (MatCSR)
                    call cuda_level_scheduled_sor_sweep(mat%gpu,rhs,x, &
                        this%cuda_forward_levels,omega,params%small)
                type is (MatCSC)
                    call cuda_level_scheduled_sor_sweep(mat%gpu_relax,rhs,x, &
                        this%cuda_forward_levels,omega,params%small)
                type is (MatCOO)
                    call cuda_level_scheduled_sor_sweep(mat%gpu_relax,rhs,x, &
                        this%cuda_forward_levels,omega,params%small)
                type is (DenseMat)
                    call cuda_dense_level_scheduled_sor_sweep(mat%gpu,rhs,x, &
                        this%cuda_forward_levels,omega,params%small)
                class default
                    error stop 'apply_level: unsupported CUDA matrix type'
                end select
            else
                select type (mat)
                type is (MatCSR)
                    call cuda_level_scheduled_sor_sweep(mat%gpu,rhs,x, &
                        this%cuda_backward_levels,omega,params%small)
                type is (MatCSC)
                    call cuda_level_scheduled_sor_sweep(mat%gpu_relax,rhs,x, &
                        this%cuda_backward_levels,omega,params%small)
                type is (MatCOO)
                    call cuda_level_scheduled_sor_sweep(mat%gpu_relax,rhs,x, &
                        this%cuda_backward_levels,omega,params%small)
                type is (DenseMat)
                    call cuda_dense_level_scheduled_sor_sweep(mat%gpu,rhs,x, &
                        this%cuda_backward_levels,omega,params%small)
                class default
                    error stop 'apply_level: unsupported CUDA matrix type'
                end select
            end if
#else
            error stop 'apply_level: CUDA selected but not compiled'
#endif
        else
            if (direction == relax_forward) then
                call level_scheduled_sor_sweep(mat,rhs,x,this%forward_levels, &
                                               omega,params,params%small)
            else
                call level_scheduled_sor_sweep(mat,rhs,x,this%backward_levels, &
                                               omega,params,params%small)
            end if
        end if
    end subroutine apply_level


    subroutine apply_chaotic(this,mat,rhs,x,omega,params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs,x
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in) :: params

        if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
#ifdef USE_CUDA
            select type (mat)
            type is (MatCSR)
                call cuda_chaotic_relaxation_sweep(mat%gpu,rhs,x,omega,params%small)
            type is (MatCSC)
                call cuda_chaotic_relaxation_sweep(mat%gpu_relax,rhs,x,omega,params%small)
            type is (MatCOO)
                call cuda_chaotic_relaxation_sweep(mat%gpu_relax,rhs,x,omega,params%small)
            type is (DenseMat)
                call cuda_dense_chaotic_relaxation_sweep(mat%gpu,rhs,x,omega,params%small)
            class default
                error stop 'apply_chaotic: unsupported CUDA matrix type'
            end select
#else
            error stop 'apply_chaotic: CUDA selected but not compiled'
#endif
        else
            call chaotic_relaxation_sweep(mat,rhs,x,omega,params,params%small)
        end if
    end subroutine apply_chaotic


    subroutine context_apply_block_jacobi(this,mat,rhs,x,omega,params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs,x
        real(wp), intent(in) :: omega
        type(IterLinAlgParams), intent(in) :: params

        call require_ready(this,mat,'context_apply_block_jacobi')
        if (.not. this%block_prepared) error stop 'block context is not prepared'

        if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
#ifdef USE_CUDA
            select type (mat)
            type is (MatCSR)
                call cuda_block_jacobi_sweep(mat%gpu,rhs,x,this%cuda_blocks, &
                                             this%workspace,omega)
            type is (MatCSC)
                call cuda_block_jacobi_sweep(mat%gpu_relax,rhs,x,this%cuda_blocks, &
                                                 this%workspace,omega)
            type is (MatCOO)
                call cuda_block_jacobi_sweep(mat%gpu_relax,rhs,x,this%cuda_blocks, &
                                                 this%workspace,omega)
            type is (DenseMat)
                call cuda_dense_block_jacobi_sweep(mat%gpu,rhs,x,this%cuda_blocks, &
                                                   this%workspace,omega)
            class default
                error stop 'context_apply_block_jacobi: unsupported CUDA type'
            end select
#else
            error stop 'context_apply_block_jacobi: CUDA selected but not compiled'
#endif
        else
            call block_jacobi_sweep(mat,rhs,x,this%blocks,omega,params)
        end if
    end subroutine context_apply_block_jacobi


    subroutine context_apply_block_gauss_seidel(this,mat,rhs,x,direction,params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs,x
        integer, intent(in) :: direction
        type(IterLinAlgParams), intent(in) :: params

        call this%apply_block_sor(mat,rhs,x,1.0_wp,direction,params)
    end subroutine context_apply_block_gauss_seidel


    subroutine context_apply_block_sor(this,mat,rhs,x,omega,direction,params)
        class(RelaxationContext), intent(inout) :: this
        class(MatBase), intent(in) :: mat
        type(BackendVector), intent(inout) :: rhs,x
        real(wp), intent(in) :: omega
        integer, intent(in) :: direction
        type(IterLinAlgParams), intent(in) :: params

        call require_ready(this,mat,'context_apply_block_sor')
        if (.not. this%block_prepared) error stop 'block context is not prepared'

        if (this%backend == backend_cuda .or. this%backend == backend_hybrid) then
#ifdef USE_CUDA
            select type (mat)
            type is (MatCSR)
                call cuda_block_sor_sweep(mat%gpu,rhs,x,this%cuda_blocks,omega,direction)
            type is (MatCSC)
                call cuda_block_sor_sweep(mat%gpu_relax,rhs,x,this%cuda_blocks, &
                                              omega,direction)
            type is (MatCOO)
                call cuda_block_sor_sweep(mat%gpu_relax,rhs,x,this%cuda_blocks, &
                                              omega,direction)
            type is (DenseMat)
                call cuda_dense_block_sor_sweep(mat%gpu,rhs,x,this%cuda_blocks, &
                                                omega,direction)
            class default
                error stop 'context_apply_block_sor: unsupported CUDA type'
            end select
#else
            error stop 'context_apply_block_sor: CUDA selected but not compiled'
#endif
        else
            call block_sor_sweep(mat,rhs,x,this%blocks,omega,direction,params)
        end if
    end subroutine context_apply_block_sor

end module relaxation_context
