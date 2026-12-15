# Loup-F v2 Gate 0 Standalone CUDA Verification & Benchmark Suite
# Compiles with zero PyTorch dependencies for sm_80, sm_86, sm_89, sm_120.

NVCC      ?= /usr/local/cuda-13.3/bin/nvcc
CUOBJDUMP ?= $(dir $(NVCC))cuobjdump
ARCH      ?= sm_120

CXXFLAGS  := -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -Xcompiler "-Wall -Wextra -Wno-unused-function"
PTXFLAGS  := --ptxas-options=-v
INCLUDES  := -Icommon -Igate0a -Igate0b -Igate0c

BINS      := gate0a_b2p14 gate0b_s1_dual gate0c_split_nve

.PHONY: all clean census

all: $(BINS)

gate0a_b2p14: gate0a/gate0a_main.cu gate0a/b2p14_math.cuh gate0a/b2p14_kernels.cuh \
              common/cuda_helpers.cuh common/spline_lut.hpp common/cell_gen.hpp common/bench_abba.cuh
	$(NVCC) $(CXXFLAGS) $(PTXFLAGS) $(INCLUDES) -o $@ gate0a/gate0a_main.cu

gate0b_s1_dual: gate0b/gate0b_main.cu gate0b/s1_sh4.cuh gate0b/s1_dual_kernels.cuh \
                common/cuda_helpers.cuh common/spline_lut.hpp common/cell_gen.hpp common/bench_abba.cuh
	$(NVCC) $(CXXFLAGS) $(PTXFLAGS) $(INCLUDES) -o $@ gate0b/gate0b_main.cu

gate0c_split_nve: gate0c/gate0c_split_nve.cu gate0a/b2p14_math.cuh \
                  common/cuda_helpers.cuh common/spline_lut.hpp common/cell_gen.hpp
	$(NVCC) $(CXXFLAGS) $(PTXFLAGS) $(INCLUDES) -o $@ gate0c/gate0c_split_nve.cu

census: $(BINS)
	@echo "=== cuobjdump Resource Usage Census ($(ARCH)) ==="
	@for bin in $(BINS); do \
		echo "--- $$bin ---"; \
		$(CUOBJDUMP) --dump-resource-usage $$bin | grep -E "Function|REG:|STACK:|SHARED:"; \
	done
	@echo "=== Checking STACK == 0 for all production kernels ==="
	@for bin in gate0a_b2p14 gate0b_s1_dual; do \
		bad=$$($(CUOBJDUMP) --dump-resource-usage $$bin | awk '/Function /{fn=$$2} /STACK:[1-9]/{if (fn !~ /fp64_ref/) print fn, $$0}'); \
		if [ -n "$$bad" ]; then \
			echo "FAIL: non-zero stack in production kernel of $$bin:"; \
			echo "$$bad"; \
			exit 1; \
		fi; \
	done
	@echo "PASS: All Gate 0A & 0B production kernels have STACK=0 B."

clean:
	rm -f $(BINS) *.o
