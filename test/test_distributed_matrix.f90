program test_distributed_matrix
    use matrix_types, only: MatBase, wp
    use structured_matrices, only: make_structured_matrix
    use distributed_matrix, only: DistributedCSR, distributed_setup, &
        distributed_matvec, distributed_gather_vector, distributed_release
    implicit none

    class(MatBase),allocatable::a
    type(DistributedCSR)::d
    real(wp),allocatable::x(:),y(:),global_y(:)
    integer::n

    n=12
    a=make_structured_matrix('poisson',n,'csr')
    call distributed_setup(a,d)

    if(.not.d%prepared) error stop 'distributed setup did not prepare matrix'
    if(size(d%recv_indices)/=size(d%ghost_global)) then
        error stop 'receive plan does not cover every ghost exactly once'
    end if
    if(d%recv_count/=size(d%ghost_global)) then
        error stop 'receive count mismatch'
    end if
    if(size(d%send_ptr)/=size(d%send_images)+1) then
        error stop 'send pointer size mismatch'
    end if
    if(size(d%recv_ptr)/=size(d%recv_images)+1) then
        error stop 'receive pointer size mismatch'
    end if
    if(size(d%send_remote_offsets)/=size(d%send_images)) then
        error stop 'remote offset size mismatch'
    end if

#ifdef USE_COARRAY
    if(num_images()>1) then
        if(d%image_index>1 .and. d%image_index<num_images()) then
            if(size(d%recv_images)/=2) error stop 'interior image should receive from two neighbors'
            if(size(d%send_images)/=2) error stop 'interior image should send to two neighbors'
        else
            if(size(d%recv_images)/=1) error stop 'boundary image should receive from one neighbor'
            if(size(d%send_images)/=1) error stop 'boundary image should send to one neighbor'
        end if
    end if
#endif

    allocate(x(d%local_nrows),y(d%local_nrows),global_y(n))
    x=1.0_wp
    call distributed_matvec(d,x,y)
    call distributed_gather_vector(d,y,global_y)

#ifdef USE_COARRAY
    if(this_image()==1) then
#endif
        if(abs(global_y(1)-1.5_wp)>1e-12_wp) error stop 'distributed boundary failed'
        if(maxval(abs(global_y(2:n-1)-0.5_wp))>1e-12_wp) error stop 'distributed interior failed'
        if(abs(global_y(n)-1.5_wp)>1e-12_wp) error stop 'distributed final boundary failed'
        print *,'Distributed compact-halo test passed'
#ifdef USE_COARRAY
    end if
#endif

    call distributed_release(d)
end program test_distributed_matrix
