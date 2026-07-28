module coarray_decomposition
    use matrix_types, only: MatBase, int_vector, extract_block
    use iterlinalg_params, only: IterLinAlgParams, default_params
    implicit none
    private
    public :: block_partition, print_decomposition_info, local_row_range, extract_local_block
contains
    subroutine print_decomposition_info(params)
        type(IterLinAlgParams), intent(in), optional :: params
        type(IterLinAlgParams) :: p
        integer :: me, np
        p = default_params(); if (present(params)) p = params
#ifdef USE_COARRAY
        me = this_image(); np = num_images()
#else
        me = 1; np = 1
#endif
        if (me == 1) then
            print '(a,i0)', 'Decomposition images: ', np
            print '(a,i0)', 'Requested blocks     : ', p%num_blocks
            print '(a,i0)', 'Requested block size : ', p%block_size
            if (p%num_blocks == 0 .and. p%block_size == 0) then
                print '(a)', 'Automated decomposition: stub policy, defaults to one block per image.'
            end if
        end if
    end subroutine print_decomposition_info

    subroutine local_row_range(n, params, row_start, row_end)
        integer, intent(in) :: n
        type(IterLinAlgParams), intent(in), optional :: params
        integer, intent(out) :: row_start, row_end
        type(IterLinAlgParams) :: p
        integer :: me, np, nb, base, rem
        p = default_params(); if (present(params)) p = params
#ifdef USE_COARRAY
        me = this_image(); np = num_images()
#else
        me = 1; np = 1
#endif
        nb = np
        if (p%num_blocks > 0) nb = min(max(1,p%num_blocks), n)
        if (me > nb) then
            row_start = 1; row_end = 0; return
        end if
        base = n / nb
        rem = mod(n, nb)
        row_start = (me-1)*base + min(me-1, rem) + 1
        row_end = row_start + base - 1
        if (me <= rem) row_end = row_end + 1
    end subroutine local_row_range

    subroutine block_partition(n, params, decomp)
        integer, intent(in) :: n
        type(IterLinAlgParams), intent(in), optional :: params
        type(int_vector), allocatable, intent(out) :: decomp(:)
        type(IterLinAlgParams) :: p
        integer :: nb, b, start_row, end_row, base, rem, len, i
        p = default_params(); if (present(params)) p = params
#ifdef USE_COARRAY
        nb = num_images()
#else
        nb = 1
#endif
        if (p%num_blocks > 0) nb = min(max(1,p%num_blocks), n)
        if (p%block_size > 0) nb = max(1, (n + p%block_size - 1) / p%block_size)
        allocate(decomp(nb))
        base = n / nb; rem = mod(n, nb)
        start_row = 1
        do b = 1, nb
            len = base; if (b <= rem) len = len + 1
            end_row = start_row + len - 1
            allocate(decomp(b)%data(len))
            do i = 1, len
                decomp(b)%data(i) = start_row + i - 1
            end do
            start_row = end_row + 1
        end do
    end subroutine block_partition

    function extract_local_block(mat, params) result(block)
        class(MatBase), intent(in) :: mat
        type(IterLinAlgParams), intent(in), optional :: params
        class(MatBase), allocatable :: block
        integer :: rs, re
        call local_row_range(mat%nd, params, rs, re)
        if (re < rs) then
            block = extract_block(mat, 1, 1, 1, 1)
        else
            block = extract_block(mat, rs, re, rs, re)
        end if
    end function extract_local_block
end module coarray_decomposition
