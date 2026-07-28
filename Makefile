FC := gfortran
NVFC ?= nvfortran

STD ?= f2018
COMMON_FLAGS ?= -O2 -cpp -std=$(STD) -ffree-line-length-none -Wall -Wextra -Wimplicit-interface -fcheck=all
RELEASE_FLAGS ?= -O3 -cpp -std=$(STD) -ffree-line-length-none
OPENMP_FLAGS ?= -fopenmp
COARRAY_FLAGS ?= -fcoarray=single -DUSE_COARRAY

NV_COMMON_FLAGS ?= -O3 -cpp -DUSE_CUDA -Mfree -Mextend
NV_OPENMP_FLAGS ?= -mp
NV_COARRAY_FLAGS ?= -Mcoarray=single -DUSE_COARRAY

SRC_DIR := src
APP_SRC := app/main.f90
DIST_BENCH_SRC := app/distributed_benchmark.f90
TEST_DIR := test

HOST_MODULES := \
  backend_vector_abstraction \
  params \
  par_vector_ops \
  iterlinalg_backend \
  matrix_types \
  distributed_matrix \
  performance_timing \
  structured_matrices \
  matrix_relaxation_ops \
  relaxation_context \
  coarray_decomposition \
  iterlinalgbasic

HOST_SOURCES := $(addprefix $(SRC_DIR)/,$(addsuffix .f90,$(HOST_MODULES)))
TEST_PROGRAMS := test_matrix_formats test_solver_methods test_json_input test_distributed_matrix

.PHONY: all distributed-benchmark validate-cuda cuda-smoke serial openmp coarray cuda cuda-openmp cuda-coarray \
        test test-serial test-openmp test-coarray test-cuda test-cuda-openmp \
        matrix-sweep backend-info clean debug

all: openmp test-openmp

# -----------------------------------------------------------------------------
# Host builds
# -----------------------------------------------------------------------------
serial: build/serial/SolveILABasic
openmp: build/openmp/SolveILABasic
coarray: build/coarray/SolveILABasic

define build_host_executable
build/$(1)/SolveILABasic: $(HOST_SOURCES) $(APP_SRC)
	@mkdir -p $$(@D)
	$(FC) $(2) -J$$(@D) -I$$(@D) $(HOST_SOURCES) $(APP_SRC) $(3) -o $$@

build/$(1)/%: $(HOST_SOURCES) $(TEST_DIR)/%.f90
	@mkdir -p $$(@D)
	$(FC) $(2) -J$$(@D) -I$$(@D) $(HOST_SOURCES) $(TEST_DIR)/$$*.f90 $(3) -o $$@
endef

$(eval $(call build_host_executable,serial,$(RELEASE_FLAGS),))
$(eval $(call build_host_executable,openmp,$(RELEASE_FLAGS) $(OPENMP_FLAGS),$(OPENMP_FLAGS)))
$(eval $(call build_host_executable,coarray,$(RELEASE_FLAGS) $(OPENMP_FLAGS) $(COARRAY_FLAGS),$(OPENMP_FLAGS) $(COARRAY_FLAGS)))

debug:
	@mkdir -p build/debug
	$(FC) $(COMMON_FLAGS) $(OPENMP_FLAGS) -Jbuild/debug -Ibuild/debug \
	  $(HOST_SOURCES) $(APP_SRC) $(OPENMP_FLAGS) -o build/debug/SolveILABasic


# Distributed coarray benchmark. Override FC/COARRAY_FLAGS for a multi-image runtime.
distributed-benchmark: build/coarray/distributed_benchmark

build/coarray/distributed_benchmark: $(HOST_SOURCES) $(DIST_BENCH_SRC)
	@mkdir -p $(@D)
	$(FC) $(RELEASE_FLAGS) $(OPENMP_FLAGS) $(COARRAY_FLAGS) -J$(@D) -I$(@D) \
	  $(HOST_SOURCES) $(DIST_BENCH_SRC) $(OPENMP_FLAGS) $(COARRAY_FLAGS) -o $@

# -----------------------------------------------------------------------------
# CUDA builds. Compile in dependency order because CUDA Fortran module files are
# compiler-specific. CUDA + OpenMP and CUDA + coarray are separate targets.
# -----------------------------------------------------------------------------
cuda: build/cuda/SolveILABasic_cuda
cuda-openmp: build/cuda_openmp/SolveILABasic_cuda
cuda-coarray: build/cuda_coarray/SolveILABasic_cuda

define build_cuda_tree
build/$(1)/SolveILABasic_cuda: $(HOST_SOURCES) $(SRC_DIR)/*.cuf $(APP_SRC)
	@rm -rf build/$(1)
	@mkdir -p build/$(1)
	$(NVFC) $(2) -c $(SRC_DIR)/backend_vector_cuda.cuf -module build/$(1) -o build/$(1)/backend_vector_cuda.o
	$(NVFC) $(2) -c $(SRC_DIR)/backend_vector_abstraction.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/backend_vector_abstraction.o
	$(NVFC) $(2) -c $(SRC_DIR)/params.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/params.o
	$(NVFC) $(2) -c $(SRC_DIR)/par_vector_ops.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/par_vector_ops.o
	$(NVFC) $(2) -c $(SRC_DIR)/cuda_vector_ops.cuf -module build/$(1) -Ibuild/$(1) -o build/$(1)/cuda_vector_ops.o
	$(NVFC) $(2) -c $(SRC_DIR)/cuda_sparse_ops.cuf -module build/$(1) -Ibuild/$(1) -o build/$(1)/cuda_sparse_ops.o
	$(NVFC) $(2) -c $(SRC_DIR)/iterlinalg_backend.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/iterlinalg_backend.o
	$(NVFC) $(2) -c $(SRC_DIR)/matrix_types.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/matrix_types.o
	$(NVFC) $(2) -c $(SRC_DIR)/distributed_matrix.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/distributed_matrix.o
	$(NVFC) $(2) -c $(SRC_DIR)/performance_timing.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/performance_timing.o
	$(NVFC) $(2) -c $(SRC_DIR)/structured_matrices.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/structured_matrices.o
	$(NVFC) $(2) -c $(SRC_DIR)/matrix_relaxation_ops.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/matrix_relaxation_ops.o
	$(NVFC) $(2) -c $(SRC_DIR)/matrix_relaxation_ops.cuf -module build/$(1) -Ibuild/$(1) -o build/$(1)/matrix_relaxation_ops_cuda.o
	$(NVFC) $(2) -c $(SRC_DIR)/relaxation_context.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/relaxation_context.o
	$(NVFC) $(2) -c $(SRC_DIR)/coarray_decomposition.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/coarray_decomposition.o
	$(NVFC) $(2) -c $(SRC_DIR)/iterlinalgbasic.f90 -module build/$(1) -Ibuild/$(1) -o build/$(1)/iterlinalgbasic.o
	$(NVFC) $(2) -Ibuild/$(1) build/$(1)/*.o $(APP_SRC) $(3) -o $$@

build/$(1)/%: build/$(1)/SolveILABasic_cuda $(TEST_DIR)/%.f90
	$(NVFC) $(2) -Ibuild/$(1) build/$(1)/*.o $(TEST_DIR)/$$*.f90 $(3) -o $$@
endef

$(eval $(call build_cuda_tree,cuda,$(NV_COMMON_FLAGS),-cuda))
$(eval $(call build_cuda_tree,cuda_openmp,$(NV_COMMON_FLAGS) $(NV_OPENMP_FLAGS),-cuda $(NV_OPENMP_FLAGS)))
$(eval $(call build_cuda_tree,cuda_coarray,$(NV_COMMON_FLAGS) $(NV_OPENMP_FLAGS) $(NV_COARRAY_FLAGS),-cuda $(NV_OPENMP_FLAGS) $(NV_COARRAY_FLAGS)))

# -----------------------------------------------------------------------------
# Tests
# -----------------------------------------------------------------------------
test: test-serial test-openmp

test-serial: $(addprefix build/serial/,$(TEST_PROGRAMS))
	build/serial/test_matrix_formats serial
	build/serial/test_solver_methods serial
	build/serial/test_json_input
	build/serial/test_distributed_matrix

test-openmp: $(addprefix build/openmp/,$(TEST_PROGRAMS))
	OMP_NUM_THREADS=$${OMP_NUM_THREADS:-4} build/openmp/test_matrix_formats openmp
	OMP_NUM_THREADS=$${OMP_NUM_THREADS:-4} build/openmp/test_solver_methods openmp
	build/openmp/test_json_input
	build/openmp/test_distributed_matrix

test-coarray: $(addprefix build/coarray/,$(TEST_PROGRAMS))
	build/coarray/test_matrix_formats serial
	build/coarray/test_solver_methods serial
	build/coarray/test_json_input
	build/coarray/test_distributed_matrix

test-cuda: $(addprefix build/cuda/,$(TEST_PROGRAMS))
	build/cuda/test_matrix_formats cuda
	build/cuda/test_solver_methods cuda

test-cuda-openmp: $(addprefix build/cuda_openmp/,$(TEST_PROGRAMS))
	OMP_NUM_THREADS=$${OMP_NUM_THREADS:-4} build/cuda_openmp/test_matrix_formats hybrid
	OMP_NUM_THREADS=$${OMP_NUM_THREADS:-4} build/cuda_openmp/test_solver_methods hybrid

matrix-sweep: openmp
	scripts/testing/run_cli_matrix.sh build/openmp/SolveILABasic openmp

backend-info: openmp
	build/openmp/SolveILABasic --backend-info

clean:
	rm -rf build *.mod

validate-cuda:
	scripts/cuda/validate_cuda_toolchain.sh

cuda-smoke: cuda
	scripts/cuda/run_cuda_smoke.sh build/cuda/SolveILABasic_cuda
