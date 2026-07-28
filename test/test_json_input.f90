program test_json_input
    use matrix_types, only: MatBase, create_from_file, wp
    implicit none
    class(MatBase),allocatable::a
    integer::u
    open(newunit=u,file='build/test_matrix.json',status='replace')
    write(u,'(a)') '{"nrows":3,"ncols":3,"rows":[1,2,3],"cols":[1,2,3],"values":[2.0,3.0,4.0]}'
    close(u)
    a=create_from_file('build/test_matrix.json','csr','json')
    if(a%nrows/=3 .or. a%nnz/=3) error stop 'JSON dimensions failed'
    if(abs(a%get_value(2,2)-3.0_wp)>1e-12_wp) error stop 'JSON values failed'
    print *,'JSON input test passed'
end program
