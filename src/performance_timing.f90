module performance_timing
    use, intrinsic :: iso_fortran_env, only: int64, real64
    implicit none
    private
    public :: Timer, BenchmarkReport

    type, public :: Timer
        integer(int64) :: tick_start=0
        integer(int64) :: tick_rate=1
    contains
        procedure :: start => timer_start
        procedure :: elapsed => timer_elapsed
    end type Timer

    type, public :: BenchmarkReport
        real(real64) :: matrix_setup_seconds=0.0_real64
        real(real64) :: backend_setup_seconds=0.0_real64
        real(real64) :: solver_setup_seconds=0.0_real64
        real(real64) :: iteration_seconds=0.0_real64
        real(real64) :: validation_seconds=0.0_real64
        integer :: repetitions=1
    contains
        procedure :: print => benchmark_print
    end type BenchmarkReport
contains
    subroutine timer_start(this)
        class(Timer),intent(inout)::this
        call system_clock(this%tick_start,this%tick_rate)
    end subroutine
    real(real64) function timer_elapsed(this) result(seconds)
        class(Timer),intent(in)::this
        integer(int64)::now
        call system_clock(now)
        seconds=real(now-this%tick_start,real64)/real(max(1_int64,this%tick_rate),real64)
    end function
    subroutine benchmark_print(this,unit)
        class(BenchmarkReport),intent(in)::this
        integer,intent(in),optional::unit
        integer::u
        u=6;if(present(unit))u=unit
        write(u,'(a,es14.6)')'timing.matrix_setup_seconds = ',this%matrix_setup_seconds
        write(u,'(a,es14.6)')'timing.backend_setup_seconds = ',this%backend_setup_seconds
        write(u,'(a,es14.6)')'timing.solver_setup_seconds = ',this%solver_setup_seconds
        write(u,'(a,es14.6)')'timing.iteration_seconds = ',this%iteration_seconds
        write(u,'(a,es14.6)')'timing.validation_seconds = ',this%validation_seconds
        write(u,'(a,i0)')'timing.repetitions = ',this%repetitions
    end subroutine
end module performance_timing
