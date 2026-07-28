module backend_vector_abstraction
    use, intrinsic :: iso_fortran_env, only: real64
#ifdef USE_CUDA
    use backend_vector_cuda, only: CudaVectorStorage, cuda_storage_copy_device
#endif
    implicit none
    private

    integer, parameter, public :: wp = real64

    ! Backend identifiers are defined here to avoid a dependency cycle:
    ! BackendVector -> iterlinalg_backend -> BackendVector.
    ! iterlinalg_backend should import and re-export these constants.
    integer, parameter, public :: backend_serial = 1
    integer, parameter, public :: backend_openmp = 2
    integer, parameter, public :: backend_cuda   = 3
    integer, parameter, public :: backend_hybrid = 4

    type, public :: BackendVector
        ! Public storage is intentional: only low-level backend modules should
        ! access it directly. Solver code should use backend operations.
        integer :: n = 0
        integer :: preferred_backend = backend_serial
        logical :: host_valid = .false.
        logical :: device_valid = .false.
        real(wp), allocatable :: host_values(:)
#ifdef USE_CUDA
        type(CudaVectorStorage) :: device_values
#endif
    contains
        procedure :: allocate_vector => backend_vector_allocate
        procedure :: release         => backend_vector_release
        procedure :: resize          => backend_vector_resize

        procedure :: upload          => backend_vector_upload
        procedure :: download        => backend_vector_download
        procedure :: ensure_host     => backend_vector_ensure_host
        procedure :: ensure_device   => backend_vector_ensure_device

        procedure :: set_host        => backend_vector_set_host
        procedure :: get_host        => backend_vector_get_host
        procedure :: copy_from       => backend_vector_copy_from

        procedure :: mark_host_modified   => backend_vector_mark_host_modified
        procedure :: mark_device_modified => backend_vector_mark_device_modified
        procedure :: mark_synchronized    => backend_vector_mark_synchronized

        procedure :: set_preferred_backend => backend_vector_set_preferred_backend
        procedure :: is_allocated          => backend_vector_is_allocated

        final :: backend_vector_finalize
    end type BackendVector

contains

    subroutine validate_backend(backend, where)
        integer, intent(in) :: backend
        character(*), intent(in) :: where

        select case (backend)
        case (backend_serial, backend_openmp, backend_cuda, backend_hybrid)
            continue
        case default
            write(*,'(a,1x,a,1x,i0)') trim(where), 'invalid backend:', backend
            error stop 'backend_vector_abstraction: invalid backend identifier'
        end select
    end subroutine validate_backend


    subroutine backend_vector_allocate(this, n, preferred_backend, initialize_zero)
        class(BackendVector), intent(inout) :: this
        integer, intent(in) :: n
        integer, intent(in), optional :: preferred_backend
        logical, intent(in), optional :: initialize_zero

        integer :: backend
        logical :: zero_initialize

        if (n < 0) error stop 'BackendVector%allocate_vector: negative size'

        backend = this%preferred_backend
        if (present(preferred_backend)) backend = preferred_backend
        call validate_backend(backend, 'BackendVector%allocate_vector')

#ifndef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            error stop 'BackendVector%allocate_vector: CUDA requested in non-CUDA build'
        end if
#endif

        zero_initialize = .false.
        if (present(initialize_zero)) zero_initialize = initialize_zero

        call this%release()

        this%n = n
        this%preferred_backend = backend
        allocate(this%host_values(n))

        if (zero_initialize) then
            this%host_values = 0.0_wp
            this%host_valid = .true.
        else
            this%host_valid = .false.
        end if
        this%device_valid = .false.

#ifdef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            call this%device_values%allocate_device(n)
            if (zero_initialize) then
                call this%device_values%set_zero()
                this%device_valid = .true.
            end if
        end if
#endif
    end subroutine backend_vector_allocate


    subroutine backend_vector_release(this)
        class(BackendVector), intent(inout) :: this

        if (allocated(this%host_values)) deallocate(this%host_values)
#ifdef USE_CUDA
        call this%device_values%release()
#endif
        this%n = 0
        this%preferred_backend = backend_serial
        this%host_valid = .false.
        this%device_valid = .false.
    end subroutine backend_vector_release


    subroutine backend_vector_resize(this, n, preserve, initialize_zero)
        class(BackendVector), intent(inout) :: this
        integer, intent(in) :: n
        logical, intent(in), optional :: preserve
        logical, intent(in), optional :: initialize_zero

        real(wp), allocatable :: saved(:)
        integer :: nkeep, backend
        logical :: keep_values, zero_initialize

        if (n < 0) error stop 'BackendVector%resize: negative size'
        if (n == this%n) return

        keep_values = .false.
        if (present(preserve)) keep_values = preserve
        zero_initialize = .false.
        if (present(initialize_zero)) zero_initialize = initialize_zero
        backend = this%preferred_backend

        if (keep_values .and. this%n > 0) then
            call this%ensure_host()
            nkeep = min(this%n, n)
            allocate(saved(nkeep))
            if (nkeep > 0) saved = this%host_values(1:nkeep)
        else
            nkeep = 0
        end if

        call this%allocate_vector(n, backend, zero_initialize)

        if (nkeep > 0) then
            this%host_values(1:nkeep) = saved
            this%host_valid = .true.
            this%device_valid = .false.
        end if
    end subroutine backend_vector_resize


    subroutine backend_vector_upload(this)
        class(BackendVector), intent(inout) :: this

        if (.not. allocated(this%host_values)) then
            error stop 'BackendVector%upload: vector is not allocated'
        end if
        if (.not. this%host_valid) then
            error stop 'BackendVector%upload: host data is not current'
        end if

#ifdef USE_CUDA
        call this%device_values%upload(this%host_values)
        this%device_valid = .true.
#else
        error stop 'BackendVector%upload: CUDA support is not compiled'
#endif
    end subroutine backend_vector_upload


    subroutine backend_vector_download(this)
        class(BackendVector), intent(inout) :: this

        if (.not. allocated(this%host_values)) then
            error stop 'BackendVector%download: vector is not allocated'
        end if
        if (.not. this%device_valid) then
            error stop 'BackendVector%download: device data is not current'
        end if

#ifdef USE_CUDA
        call this%device_values%download(this%host_values)
        this%host_valid = .true.
#else
        error stop 'BackendVector%download: CUDA support is not compiled'
#endif
    end subroutine backend_vector_download


    subroutine backend_vector_ensure_host(this)
        class(BackendVector), intent(inout) :: this

        if (.not. allocated(this%host_values)) then
            error stop 'BackendVector%ensure_host: vector is not allocated'
        end if
        if (this%host_valid) return
        if (.not. this%device_valid) then
            error stop 'BackendVector%ensure_host: no valid copy exists'
        end if

        call this%download()
    end subroutine backend_vector_ensure_host


    subroutine backend_vector_ensure_device(this)
        class(BackendVector), intent(inout) :: this

        if (this%device_valid) return
        if (.not. this%host_valid) then
            error stop 'BackendVector%ensure_device: no valid copy exists'
        end if

        call this%upload()
    end subroutine backend_vector_ensure_device


    subroutine backend_vector_set_host(this, values, preferred_backend)
        class(BackendVector), intent(inout) :: this
        real(wp), intent(in) :: values(:)
        integer, intent(in), optional :: preferred_backend

        integer :: backend

        backend = this%preferred_backend
        if (present(preferred_backend)) backend = preferred_backend

        if (.not. allocated(this%host_values) .or. this%n /= size(values)) then
            call this%allocate_vector(size(values), backend)
        else if (present(preferred_backend)) then
            call this%set_preferred_backend(preferred_backend)
        end if

        this%host_values = values
        call this%mark_host_modified()
    end subroutine backend_vector_set_host


    subroutine backend_vector_get_host(this, values)
        class(BackendVector), intent(inout) :: this
        real(wp), intent(out) :: values(:)

        if (size(values) /= this%n) error stop 'BackendVector%get_host: size mismatch'
        call this%ensure_host()
        values = this%host_values
    end subroutine backend_vector_get_host


    subroutine backend_vector_copy_from(this, source)
        class(BackendVector), intent(inout) :: this
        class(BackendVector), intent(inout) :: source

        if (.not. source%is_allocated()) then
            call this%release()
            return
        end if

        if (.not. this%is_allocated() .or. this%n /= source%n) then
            call this%allocate_vector(source%n, source%preferred_backend)
        else
            this%preferred_backend = source%preferred_backend
        end if

#ifdef USE_CUDA
        if (source%device_valid) then
            call cuda_storage_copy_device(source%device_values, this%device_values)
            this%device_valid = .true.
            this%host_valid = .false.
            return
        end if
#endif

        call source%ensure_host()
        this%host_values = source%host_values
        this%host_valid = .true.
        this%device_valid = .false.
    end subroutine backend_vector_copy_from


    subroutine backend_vector_mark_host_modified(this)
        class(BackendVector), intent(inout) :: this

        if (.not. allocated(this%host_values)) then
            error stop 'BackendVector%mark_host_modified: vector is not allocated'
        end if
        this%host_valid = .true.
        this%device_valid = .false.
    end subroutine backend_vector_mark_host_modified


    subroutine backend_vector_mark_device_modified(this)
        class(BackendVector), intent(inout) :: this

#ifdef USE_CUDA
        if (.not. this%device_values%is_allocated()) then
            error stop 'BackendVector%mark_device_modified: device storage is not allocated'
        end if
        this%device_valid = .true.
        this%host_valid = .false.
#else
        error stop 'BackendVector%mark_device_modified: CUDA support is not compiled'
#endif
    end subroutine backend_vector_mark_device_modified


    subroutine backend_vector_mark_synchronized(this)
        class(BackendVector), intent(inout) :: this

        if (.not. this%host_valid .and. .not. this%device_valid) then
            error stop 'BackendVector%mark_synchronized: no valid copy exists'
        end if
#ifdef USE_CUDA
        if (.not. this%host_valid .and. this%device_valid) call this%download()
        if (.not. this%device_valid .and. this%host_valid) call this%upload()
#else
        this%host_valid = .true.
        this%device_valid = .false.
#endif
    end subroutine backend_vector_mark_synchronized


    subroutine backend_vector_set_preferred_backend(this, backend)
        class(BackendVector), intent(inout) :: this
        integer, intent(in) :: backend

        call validate_backend(backend, 'BackendVector%set_preferred_backend')
#ifndef USE_CUDA
        if (backend == backend_cuda .or. backend == backend_hybrid) then
            error stop 'BackendVector%set_preferred_backend: CUDA unavailable'
        end if
#endif
        this%preferred_backend = backend
    end subroutine backend_vector_set_preferred_backend


    logical function backend_vector_is_allocated(this) result(ok)
        class(BackendVector), intent(in) :: this
        ok = allocated(this%host_values)
    end function backend_vector_is_allocated


    subroutine backend_vector_finalize(this)
        type(BackendVector), intent(inout) :: this

        if (allocated(this%host_values)) deallocate(this%host_values)
#ifdef USE_CUDA
        call this%device_values%release()
#endif
        this%n = 0
        this%host_valid = .false.
        this%device_valid = .false.
    end subroutine backend_vector_finalize

end module backend_vector_abstraction
