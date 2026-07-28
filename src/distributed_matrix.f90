module distributed_matrix
    use matrix_types, only: MatBase, wp
    use iterlinalg_params, only: IterLinAlgParams
    implicit none
    private

    public :: DistributedCSR
    public :: distributed_setup, distributed_release
    public :: distributed_halo_exchange, distributed_matvec
    public :: distributed_gather_vector

#ifdef USE_COARRAY
    real(wp), allocatable, save :: halo_inbox(:)[:]
#else
    real(wp), allocatable, save :: halo_inbox(:)
#endif

    type, public :: DistributedCSR
        integer :: global_nrows = 0
        integer :: global_ncols = 0
        integer :: row_first = 1
        integer :: row_last = 0
        integer :: local_nrows = 0
        integer :: local_nnz = 0
        integer :: image_index = 1
        integer :: image_count = 1

        integer, allocatable :: rowptr(:)
        integer, allocatable :: global_col(:)
        integer, allocatable :: local_col(:)
        real(wp), allocatable :: values(:)

        integer, allocatable :: ghost_global(:)
        integer, allocatable :: ghost_owner(:)
        real(wp), allocatable :: ghost_values(:)

        integer, allocatable :: owned_counts(:)
        integer, allocatable :: owned_offsets(:)

        ! Compact neighbor communication plans.
        !
        ! send_ptr indexes send_indices by destination neighbor. send_indices
        ! are local owned-vector positions. send_remote_offsets gives the first
        ! slot in the destination image's compact halo inbox.
        integer, allocatable :: send_images(:)
        integer, allocatable :: send_ptr(:)
        integer, allocatable :: send_indices(:)
        integer, allocatable :: send_remote_offsets(:)

        ! recv_ptr indexes recv_indices by source neighbor. recv_indices are
        ! ghost-vector positions. The compact inbox is ordered exactly as
        ! recv_indices, grouped by recv_images in ascending image order.
        integer, allocatable :: recv_images(:)
        integer, allocatable :: recv_ptr(:)
        integer, allocatable :: recv_indices(:)

        integer :: send_count = 0
        integer :: recv_count = 0
        integer :: max_inbox_count = 0
        logical :: prepared = .false.
    contains
        procedure :: owner_of => distributed_owner_of
        procedure :: global_to_extended => distributed_global_to_extended
    end type DistributedCSR

contains

    subroutine partition_range(n,np,image,row_first,row_last)
        integer,intent(in)::n,np,image
        integer,intent(out)::row_first,row_last
        integer::base,rem

        if (np <= 0) error stop 'partition_range: invalid image count'
        if (image < 1 .or. image > np) error stop 'partition_range: invalid image index'

        base=n/np
        rem=mod(n,np)
        row_first=(image-1)*base+min(image-1,rem)+1
        row_last=row_first+base-1
        if(image<=rem) row_last=row_last+1
    end subroutine partition_range


    integer function owner_from_partition(g,n,np) result(owner)
        integer,intent(in)::g,n,np
        integer::img,first,last

        owner=0
        if (g < 1 .or. g > n) return
        do img=1,np
            call partition_range(n,np,img,first,last)
            if(g>=first .and. g<=last) then
                owner=img
                return
            end if
        end do
    end function owner_from_partition


    integer function distributed_owner_of(this,g) result(owner)
        class(DistributedCSR),intent(in)::this
        integer,intent(in)::g
        integer::img

        owner=0
        do img=1,this%image_count
            if(g>=this%owned_offsets(img) .and. &
               g<this%owned_offsets(img)+this%owned_counts(img)) then
                owner=img
                return
            end if
        end do
    end function distributed_owner_of


    integer function distributed_global_to_extended(this,g) result(idx)
        class(DistributedCSR),intent(in)::this
        integer,intent(in)::g
        integer::q

        if(g>=this%row_first .and. g<=this%row_last) then
            idx=g-this%row_first+1
            return
        end if

        idx=0
        do q=1,size(this%ghost_global)
            if(this%ghost_global(q)==g) then
                idx=this%local_nrows+q
                return
            end if
        end do
    end function distributed_global_to_extended


    subroutine find_image_ghosts(global_matrix,np,image,ghosts,owners)
        class(MatBase),intent(in)::global_matrix
        integer,intent(in)::np,image
        integer,allocatable,intent(out)::ghosts(:),owners(:)

        integer,allocatable::tmp(:)
        integer::first,last,i,j,q,ng,owner
        logical::found
        real(wp)::aij

        call partition_range(global_matrix%nrows,np,image,first,last)
        allocate(tmp(max(1,global_matrix%nnz)))
        ng=0

        do i=first,last
            do j=1,global_matrix%ncols
                aij=global_matrix%get_value(i,j)
                if(aij==0.0_wp) cycle
                if(j>=first .and. j<=last) cycle

                found=.false.
                do q=1,ng
                    if(tmp(q)==j) then
                        found=.true.
                        exit
                    end if
                end do
                if(.not.found) then
                    ng=ng+1
                    tmp(ng)=j
                end if
            end do
        end do

        allocate(ghosts(ng),owners(ng))
        if(ng>0) ghosts=tmp(1:ng)
        do q=1,ng
            owner=owner_from_partition(ghosts(q),global_matrix%nrows,np)
            if(owner==0) error stop 'find_image_ghosts: ghost has no owner'
            owners(q)=owner
        end do
    end subroutine find_image_ghosts


    subroutine build_receive_plan(dist)
        type(DistributedCSR),intent(inout)::dist
        integer,allocatable::counts(:),cursor(:)
        integer::img,q,nneighbors,pos

        allocate(counts(dist%image_count),source=0)
        do q=1,size(dist%ghost_owner)
            counts(dist%ghost_owner(q))=counts(dist%ghost_owner(q))+1
        end do

        nneighbors=count(counts>0)
        allocate(dist%recv_images(nneighbors))
        allocate(dist%recv_ptr(nneighbors+1))
        allocate(dist%recv_indices(size(dist%ghost_global)))
        allocate(cursor(dist%image_count),source=0)

        pos=1
        dist%recv_ptr(1)=1
        nneighbors=0
        do img=1,dist%image_count
            if(counts(img)==0) cycle
            nneighbors=nneighbors+1
            dist%recv_images(nneighbors)=img
            dist%recv_ptr(nneighbors)=pos
            cursor(img)=pos
            pos=pos+counts(img)
            dist%recv_ptr(nneighbors+1)=pos
        end do

        do q=1,size(dist%ghost_owner)
            img=dist%ghost_owner(q)
            pos=cursor(img)
            dist%recv_indices(pos)=q
            cursor(img)=pos+1
        end do

        dist%recv_count=size(dist%recv_indices)
    end subroutine build_receive_plan


    subroutine build_send_plan(global_matrix,dist)
        class(MatBase),intent(in)::global_matrix
        type(DistributedCSR),intent(inout)::dist

        integer,allocatable::counts(:),cursor(:)
        integer,allocatable::ghosts(:),owners(:)
        integer::dst,q,nneighbors,pos,g,owner

        allocate(counts(dist%image_count),source=0)

        ! Every image can derive all requests deterministically from the
        ! replicated setup matrix. This setup-only work avoids exchanging
        ! variable-length metadata and leaves iteration communication compact.
        do dst=1,dist%image_count
            if(dst==dist%image_index) cycle
            call find_image_ghosts(global_matrix,dist%image_count,dst,ghosts,owners)
            counts(dst)=count(owners==dist%image_index)
            deallocate(ghosts,owners)
        end do

        nneighbors=count(counts>0)
        allocate(dist%send_images(nneighbors))
        allocate(dist%send_ptr(nneighbors+1))
        allocate(dist%send_remote_offsets(nneighbors))
        allocate(dist%send_indices(sum(counts)))
        allocate(cursor(dist%image_count),source=0)

        pos=1
        dist%send_ptr(1)=1
        nneighbors=0
        do dst=1,dist%image_count
            if(counts(dst)==0) cycle
            nneighbors=nneighbors+1
            dist%send_images(nneighbors)=dst
            dist%send_ptr(nneighbors)=pos
            cursor(dst)=pos
            pos=pos+counts(dst)
            dist%send_ptr(nneighbors+1)=pos
        end do

        nneighbors=0
        do dst=1,dist%image_count
            if(counts(dst)==0) cycle
            nneighbors=nneighbors+1
            call find_image_ghosts(global_matrix,dist%image_count,dst,ghosts,owners)

            ! Destination receive segments are grouped by source image in
            ! ascending order, so this offset is known without communication.
            dist%send_remote_offsets(nneighbors)=1+count(owners<dist%image_index)

            pos=cursor(dst)
            do q=1,size(ghosts)
                owner=owners(q)
                if(owner/=dist%image_index) cycle
                g=ghosts(q)
                if(g<dist%row_first .or. g>dist%row_last) then
                    error stop 'build_send_plan: requested value is not locally owned'
                end if
                dist%send_indices(pos)=g-dist%row_first+1
                pos=pos+1
            end do
            if(pos/=cursor(dst)+counts(dst)) then
                error stop 'build_send_plan: inconsistent send count'
            end if
            deallocate(ghosts,owners)
        end do

        dist%send_count=size(dist%send_indices)
    end subroutine build_send_plan


    subroutine distributed_setup(global_matrix,dist,params)
        class(MatBase),intent(in)::global_matrix
        type(DistributedCSR),intent(inout)::dist
        type(IterLinAlgParams),intent(in),optional::params

        integer::me,np,rs,re,i,j,k,nnz,q,ng,max_inbox
        integer,allocatable::ghosts(:),owners(:)
        real(wp)::aij

        call distributed_release(dist)

        if(global_matrix%nrows/=global_matrix%ncols) then
            error stop 'distributed_setup: current owned-vector layout requires a square matrix'
        end if

#ifdef USE_COARRAY
        me=this_image()
        np=num_images()
#else
        me=1
        np=1
#endif
        dist%image_index=me
        dist%image_count=np
        dist%global_nrows=global_matrix%nrows
        dist%global_ncols=global_matrix%ncols

        call partition_range(global_matrix%nrows,np,me,rs,re)
        dist%row_first=rs
        dist%row_last=re
        dist%local_nrows=max(0,re-rs+1)

        allocate(dist%owned_counts(np),dist%owned_offsets(np))
        do i=1,np
            call partition_range(global_matrix%nrows,np,i,j,k)
            dist%owned_offsets(i)=j
            dist%owned_counts(i)=max(0,k-j+1)
        end do

        nnz=0
        do i=rs,re
            do j=1,global_matrix%ncols
                if(global_matrix%get_value(i,j)/=0.0_wp) nnz=nnz+1
            end do
        end do

        dist%local_nnz=nnz
        allocate(dist%rowptr(dist%local_nrows+1))
        allocate(dist%global_col(nnz),dist%local_col(nnz),dist%values(nnz))

        k=0
        dist%rowptr(1)=1
        do i=rs,re
            do j=1,global_matrix%ncols
                aij=global_matrix%get_value(i,j)
                if(aij==0.0_wp) cycle
                k=k+1
                dist%global_col(k)=j
                dist%values(k)=aij
            end do
            dist%rowptr(i-rs+2)=k+1
        end do

        call find_image_ghosts(global_matrix,np,me,ghosts,owners)
        ng=size(ghosts)
        allocate(dist%ghost_global(ng),dist%ghost_owner(ng),dist%ghost_values(ng))
        if(ng>0) then
            dist%ghost_global=ghosts
            dist%ghost_owner=owners
            dist%ghost_values=0.0_wp
        end if
        deallocate(ghosts,owners)

        do k=1,nnz
            dist%local_col(k)=dist%global_to_extended(dist%global_col(k))
            if(dist%local_col(k)==0) error stop 'distributed_setup: column map failed'
        end do

        call build_receive_plan(dist)
        call build_send_plan(global_matrix,dist)

        max_inbox=dist%recv_count
#ifdef USE_COARRAY
        call co_max(max_inbox)
#endif
        dist%max_inbox_count=max_inbox

#ifdef USE_COARRAY
        if(allocated(halo_inbox)) deallocate(halo_inbox)
        allocate(halo_inbox(max(1,max_inbox))[*],source=0.0_wp)
#else
        if(allocated(halo_inbox)) deallocate(halo_inbox)
        allocate(halo_inbox(max(1,max_inbox)),source=0.0_wp)
#endif

        dist%prepared=.true.
    end subroutine distributed_setup


    subroutine distributed_halo_exchange(dist,x_owned)
        type(DistributedCSR),intent(inout)::dist
        real(wp),intent(in)::x_owned(:)

        integer::neighbor,first,last,dst,remote_first,count_values,q

        if(.not.dist%prepared) error stop 'distributed_halo_exchange: not prepared'
        if(size(x_owned)/=dist%local_nrows) then
            error stop 'distributed_halo_exchange: owned size mismatch'
        end if

#ifdef USE_COARRAY
        ! Ensure all consumers have finished reading the previous exchange
        ! before any producer overwrites a remote inbox.
        sync all

        do neighbor=1,size(dist%send_images)
            first=dist%send_ptr(neighbor)
            last=dist%send_ptr(neighbor+1)-1
            if(last<first) cycle
            dst=dist%send_images(neighbor)
            remote_first=dist%send_remote_offsets(neighbor)
            count_values=last-first+1
            halo_inbox(remote_first:remote_first+count_values-1)[dst] = &
                x_owned(dist%send_indices(first:last))
        end do

        sync all

        do q=1,dist%recv_count
            dist%ghost_values(dist%recv_indices(q))=halo_inbox(q)
        end do
#else
        ! A single-image build owns every vector entry and has no halo.
        if(dist%recv_count/=0 .or. dist%send_count/=0) then
            error stop 'distributed_halo_exchange: invalid serial communication plan'
        end if
#endif
    end subroutine distributed_halo_exchange


    subroutine distributed_matvec(dist,x_owned,y_owned)
        type(DistributedCSR),intent(inout)::dist
        real(wp),intent(in)::x_owned(:)
        real(wp),intent(out)::y_owned(:)

        real(wp),allocatable::xext(:)
        integer::i,k

        if(size(x_owned)/=dist%local_nrows) error stop 'distributed_matvec: input mismatch'
        if(size(y_owned)/=dist%local_nrows) error stop 'distributed_matvec: output mismatch'

        call distributed_halo_exchange(dist,x_owned)

        allocate(xext(dist%local_nrows+size(dist%ghost_values)))
        if(dist%local_nrows>0) xext(1:dist%local_nrows)=x_owned
        if(size(dist%ghost_values)>0) xext(dist%local_nrows+1:)=dist%ghost_values

        y_owned=0.0_wp
        do i=1,dist%local_nrows
            do k=dist%rowptr(i),dist%rowptr(i+1)-1
                y_owned(i)=y_owned(i)+dist%values(k)*xext(dist%local_col(k))
            end do
        end do
    end subroutine distributed_matvec


    subroutine distributed_gather_vector(dist,x_owned,x_global,root_image)
        type(DistributedCSR),intent(in)::dist
        real(wp),intent(in)::x_owned(:)
        real(wp),intent(out)::x_global(:)
        integer,intent(in),optional::root_image

        integer::root

        root=1
        if(present(root_image)) root=root_image
        if(root<1 .or. root>dist%image_count) then
            error stop 'distributed_gather_vector: invalid root image'
        end if
        if(size(x_owned)/=dist%local_nrows) then
            error stop 'distributed_gather_vector: owned size mismatch'
        end if
        if(size(x_global)/=dist%global_ncols) then
            error stop 'distributed_gather_vector: global size mismatch'
        end if

        x_global=0.0_wp
        if(dist%local_nrows>0) x_global(dist%row_first:dist%row_last)=x_owned
#ifdef USE_COARRAY
        call co_sum(x_global,result_image=root)
        sync all
#endif
    end subroutine distributed_gather_vector


    subroutine distributed_release(dist)
        type(DistributedCSR),intent(inout)::dist

#ifdef USE_COARRAY
        if(allocated(halo_inbox)) then
            sync all
            deallocate(halo_inbox)
        end if
#else
        if(allocated(halo_inbox)) deallocate(halo_inbox)
#endif

        if(allocated(dist%rowptr)) deallocate(dist%rowptr)
        if(allocated(dist%global_col)) deallocate(dist%global_col)
        if(allocated(dist%local_col)) deallocate(dist%local_col)
        if(allocated(dist%values)) deallocate(dist%values)
        if(allocated(dist%ghost_global)) deallocate(dist%ghost_global)
        if(allocated(dist%ghost_owner)) deallocate(dist%ghost_owner)
        if(allocated(dist%ghost_values)) deallocate(dist%ghost_values)
        if(allocated(dist%owned_counts)) deallocate(dist%owned_counts)
        if(allocated(dist%owned_offsets)) deallocate(dist%owned_offsets)
        if(allocated(dist%send_images)) deallocate(dist%send_images)
        if(allocated(dist%send_ptr)) deallocate(dist%send_ptr)
        if(allocated(dist%send_indices)) deallocate(dist%send_indices)
        if(allocated(dist%send_remote_offsets)) deallocate(dist%send_remote_offsets)
        if(allocated(dist%recv_images)) deallocate(dist%recv_images)
        if(allocated(dist%recv_ptr)) deallocate(dist%recv_ptr)
        if(allocated(dist%recv_indices)) deallocate(dist%recv_indices)

        dist%global_nrows=0
        dist%global_ncols=0
        dist%row_first=1
        dist%row_last=0
        dist%local_nrows=0
        dist%local_nnz=0
        dist%image_index=1
        dist%image_count=1
        dist%send_count=0
        dist%recv_count=0
        dist%max_inbox_count=0
        dist%prepared=.false.
    end subroutine distributed_release

end module distributed_matrix
