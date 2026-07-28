program distributed_benchmark
    use, intrinsic :: iso_fortran_env, only: real64, int64
    use matrix_types, only: MatBase, wp
    use structured_matrices, only: make_structured_matrix
    use distributed_matrix, only: DistributedCSR, distributed_setup, &
        distributed_matvec, distributed_gather_vector, distributed_release
    implicit none

    class(MatBase), allocatable :: a
    type(DistributedCSR) :: d
    real(wp), allocatable :: x(:), y(:), global_y(:)
    integer :: n, repetitions, warmup, k
    integer(int64) :: c0, c1, rate
    real(real64) :: setup_seconds, iteration_seconds, gather_seconds
    real(real64) :: local_elapsed, max_elapsed
    character(len=64) :: arg

    n = 100000
    repetitions = 20
    warmup = 3

    if (command_argument_count() >= 1) then
        call get_command_argument(1,arg)
        read(arg,*) n
    end if
    if (command_argument_count() >= 2) then
        call get_command_argument(2,arg)
        read(arg,*) repetitions
    end if
    if (command_argument_count() >= 3) then
        call get_command_argument(3,arg)
        read(arg,*) warmup
    end if

    if (n < 2) error stop 'distributed_benchmark: n must be at least 2'
    if (repetitions < 1) error stop 'distributed_benchmark: repetitions must be positive'
    if (warmup < 0) error stop 'distributed_benchmark: warmup must be nonnegative'

    call system_clock(count_rate=rate)
    if (rate <= 0_int64) error stop 'distributed_benchmark: invalid system clock rate'

    a = make_structured_matrix('poisson',n,'csr')

    call system_clock(c0)
    call distributed_setup(a,d)
    call system_clock(c1)
    setup_seconds = real(c1-c0,real64)/real(rate,real64)
#ifdef USE_COARRAY
    call co_max(setup_seconds)
#endif

    allocate(x(d%local_nrows),y(d%local_nrows),global_y(n))
    x = 1.0_wp

    do k=1,warmup
        call distributed_matvec(d,x,y)
    end do

#ifdef USE_COARRAY
    sync all
#endif
    call system_clock(c0)
    do k=1,repetitions
        call distributed_matvec(d,x,y)
    end do
#ifdef USE_COARRAY
    sync all
#endif
    call system_clock(c1)
    local_elapsed = real(c1-c0,real64)/real(rate,real64)/real(repetitions,real64)
    max_elapsed = local_elapsed
#ifdef USE_COARRAY
    call co_max(max_elapsed)
#endif
    iteration_seconds = max_elapsed

    call system_clock(c0)
    call distributed_gather_vector(d,y,global_y)
    call system_clock(c1)
    gather_seconds = real(c1-c0,real64)/real(rate,real64)
#ifdef USE_COARRAY
    call co_max(gather_seconds)
#endif

#ifdef USE_COARRAY
    if (this_image()==1) then
#endif
        if (abs(global_y(1)-1.5_wp)>1.0e-10_wp .or. &
            abs(global_y(n)-1.5_wp)>1.0e-10_wp) then
            error stop 'distributed_benchmark: boundary validation failed'
        end if
        if (n>2 .and. maxval(abs(global_y(2:n-1)-0.5_wp))>1.0e-10_wp) then
            error stop 'distributed_benchmark: interior validation failed'
        end if

        write(*,'(A,I0)') 'distributed.global_n=',n
#ifdef USE_COARRAY
        write(*,'(A,I0)') 'distributed.images=',num_images()
#else
        write(*,'(A,I0)') 'distributed.images=',1
#endif
        write(*,'(A,I0)') 'distributed.repetitions=',repetitions
        write(*,'(A,ES24.16)') 'timing.distributed_setup_seconds=',setup_seconds
        write(*,'(A,ES24.16)') 'timing.halo_matvec_seconds=',iteration_seconds
        write(*,'(A,ES24.16)') 'timing.gather_seconds=',gather_seconds
        write(*,'(A,ES24.16)') 'rate.global_rows_per_second=', &
            real(n,real64)/max(iteration_seconds,tiny(1.0_real64))
#ifdef USE_COARRAY
    end if
#endif

    call distributed_release(d)
end program distributed_benchmark
