GPU ?= cuda
ifneq ($(filter $(GPU),cuda hip),$(GPU))
$(error GPU must be 'cuda' or 'hip', got '$(GPU)')
endif

comma := ,
empty :=
space := $(empty) $(empty)

SRCS = src/bundle.cu src/generic.cu src/ilmlip.cu src/ilmlip_lrsk_fast.cu src/generated_generic.cu src/polar.cu src/polar_mesh.cu src/neighbors.cu src/integrator.cu src/minimize.cu src/cell.cu src/thermo.cu src/sgemm.cu src/hgemm2.cu src/l1_op_fuse.cu src/tile_plan.cu src/engine.cu \
       src/jit.cu src/kernel_ir.cu src/dispersion/d3_pair.cu

# Kernel headers the library also compiles at run time (src/jit.cu, JIT_DESIGN.md): each one embedded as a raw string.
JIT_HDRS = src/gpu_compat.cuh src/kernels_common.cuh src/generated_sh16.cuh src/layer0_kernels.cuh src/generated_conv.cuh

ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
HIP_ARCH ?= gfx90a,gfx942,gfx1100
ifeq ($(strip $(HIP_ARCH)),)
# An empty HIP_ARCH (from the environment, say) is the default list, not a build without --offload-arch.
override HIP_ARCH = gfx90a,gfx942,gfx1100
endif
HIP_ARCH_LIST = $(strip $(subst $(comma),$(space),$(HIP_ARCH)))
HIP_ARCH_TAG = $(subst $(space),-,$(HIP_ARCH_LIST))
HIP_ARCH_FLAGS = $(foreach a,$(HIP_ARCH_LIST),--offload-arch=$(a))

ifeq ($(GPU),hip)
# AMD ROCm / HIP build of the same sources: objects and shared libraries stay under build/hip/<arch>/
# so they never overwrite a CUDA build at ./libloupmd.so.
OBJDIR = build/hip/$(HIP_ARCH_TAG)
HIPFLAGS = -O3 -std=c++17 -x hip -DLOUP_HIP -fPIC -Iinclude -Isrc $(HIP_ARCH_FLAGS) -MMD -MP -Wno-unused-value $(CPPFLAGS) $(EXTRA_HIPFLAGS)
LDFLAGS = -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lhipblas -lamdhip64 -ldl $(EXTRA_LDFLAGS)

OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(SRCS))
DEPS = $(OBJS:.o=.d)
JIT_INCS = $(patsubst src/%,$(OBJDIR)/jit_src/%.inc,$(JIT_HDRS))

WHEEL_HIP_DIR = build/wheel-hip
WHEEL_HIP_OBJS = $(patsubst src/%.cu,$(WHEEL_HIP_DIR)/%.o,$(SRCS))
WHEEL_HIP_JIT_INCS = $(patsubst src/%,$(WHEEL_HIP_DIR)/jit_src/%.inc,$(JIT_HDRS))
WHEEL_HIP_FLAGS = -O3 -std=c++17 -x hip -DLOUP_HIP -fPIC -Wno-unused-value -Iinclude -Isrc -I$(WHEEL_HIP_DIR) $(HIP_ARCH_FLAGS) -MMD -MP $(CPPFLAGS) $(EXTRA_HIPFLAGS)
WHEEL_HIP_LDFLAGS = -fno-rtlib-add-rpath -L$(ROCM_PATH)/lib -Wl,-rpath,/opt/rocm/lib -lhipblas -lamdhip64 -ldl $(EXTRA_LDFLAGS)

.PHONY: all objects label-lib wheel-hip-lib hip-all hip-census clean

all: $(OBJDIR)/libloupmd.so

objects: $(OBJS)

label-lib:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" \
		OBJDIR=build/hip/$(HIP_ARCH_TAG)-label CPPFLAGS="$(CPPFLAGS) -DLOUP_CONV_TABLE_FP32=1" \
		build/hip/$(HIP_ARCH_TAG)-label/libloupmd.so

$(OBJDIR):
	mkdir -p $@

$(OBJDIR)/jit_src/%.inc: src/% | $(OBJDIR)
	mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@

$(OBJDIR)/jit.o: $(JIT_INCS)
$(OBJDIR)/jit.o: HIPFLAGS += -I$(OBJDIR)

$(OBJDIR)/%.o: src/%.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(OBJDIR)/libloupmd.so: $(OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(OBJS) $(LDFLAGS) -o $@

# Fat ROCm/HIP engine library for the dual-backend release wheel (loupmd/_lib/hip/libloupmd.so).
wheel-hip-lib: $(WHEEL_HIP_DIR)/libloupmd.so

$(WHEEL_HIP_DIR):
	mkdir -p $@

$(WHEEL_HIP_DIR)/jit_src/%.inc: src/% | $(WHEEL_HIP_DIR)
	mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@

$(WHEEL_HIP_DIR)/jit.o: $(WHEEL_HIP_JIT_INCS)

$(WHEEL_HIP_DIR)/%.o: src/%.cu | $(WHEEL_HIP_DIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(WHEEL_HIP_FLAGS) -MF $(@:.o=.d) -c $< -o $@

$(WHEEL_HIP_DIR)/libloupmd.so: $(WHEEL_HIP_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(WHEEL_HIP_OBJS) $(WHEEL_HIP_LDFLAGS) -o $@

hip-all: $(OBJDIR)/libloupmd.so

hip-census:
	@mkdir -p build/hip
	@for arch in $(HIP_ARCH_LIST); do \
		echo "=== HIP register census: $$arch ==="; \
		$(MAKE) GPU=hip HIP_ARCH="$$arch" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" \
			OBJDIR="build/hip/census-$$arch" \
			EXTRA_HIPFLAGS="$(EXTRA_HIPFLAGS) -Rpass-analysis=kernel-resource-usage" \
			objects >"build/hip/census-$$arch.log" 2>&1 || { tail -n 40 "build/hip/census-$$arch.log" >&2; exit 1; }; \
		python3 -c 'import re, sys; txt = open(sys.argv[1]).read(); blocks = re.split(r"remark: Function Name:\s*", txt)[1:]; vg = [int(m.group(1)) for b in blocks for m in [re.search(r"VGPRs:\s*(\d+)", b)] if m]; sc = [int(m.group(1)) for b in blocks for m in [re.search(r"ScratchSize \[bytes/lane\]:\s*(\d+)", b)] if m]; sp = sum(1 for x in sc if x > 0); print(f"{sys.argv[2]}: {len(blocks)} kernels, {sp} spilling, max VGPRs={max(vg, default=0)}, max scratch={max(sc, default=0)} B/lane (log: {sys.argv[1]})")' "build/hip/census-$$arch.log" "$$arch"; \
	done

clean:
	rm -rf build libloupmd.so

-include $(DEPS) $(WHEEL_HIP_OBJS:.o=.d)

else

NVCC ?= /usr/local/cuda/bin/nvcc
CUDA_ARCH ?= sm_120
# One object directory per target architecture. Objects of another -arch link and load without complaint, and every
# kernel launch then fails with an invalid device function, which once looked like a physics bug.
OBJDIR = build/$(CUDA_ARCH)
NVCCFLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -Isrc -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS)
LDFLAGS = -lcublas -lcublasLt -lcudart -ldl

OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(SRCS))
DEPS = $(OBJS:.o=.d)

.PHONY: all objects label-lib wheel-lib wheel-hip-lib hip-all hip-census clean

# `make` builds for CUDA_ARCH and installs the library at ./libloupmd.so, where the loupmd package looks for it.
# `make CUDA_ARCH=sm_89 objects` only compiles, for linking on the machine that has that GPU.
all: $(OBJDIR)/libloupmd.so
	cp $(OBJDIR)/libloupmd.so libloupmd.so

objects: $(OBJS)

# Strict teacher library: independent objects and artifact; never installs over the MD library.
label-lib:
	$(MAKE) OBJDIR=build/$(CUDA_ARCH)-label CPPFLAGS="$(CPPFLAGS) -DLOUP_CONV_TABLE_FP32=1" build/$(CUDA_ARCH)-label/libloupmd.so

$(OBJDIR)/%.o: src/%.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@
$(OBJDIR):
	mkdir -p $@

JIT_INCS = $(patsubst src/%,$(OBJDIR)/jit_src/%.inc,$(JIT_HDRS))
$(OBJDIR)/jit_src/%.inc: src/% | $(OBJDIR)
	mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@
$(OBJDIR)/jit.o: $(JIT_INCS)
$(OBJDIR)/jit.o: NVCCFLAGS += -I$(OBJDIR)

$(OBJDIR)/libloupmd.so: $(OBJS)
	$(NVCC) -shared -arch=$(CUDA_ARCH) $(OBJS) $(LDFLAGS) -o $@

# The library of the wheel (PLAN.md S2-T02): every kernel for each GPU generation the release supports, in one
# file; a GPU loads the code of its own architecture. `make wheel-lib` writes build/wheel/libloupmd.so and leaves
# ./libloupmd.so alone. WHEEL_ARCHS narrows the list (for example WHEEL_ARCHS="89 120" for a quick build).
WHEEL_ARCHS ?= 80 86 89 90 100 120
ifeq ($(strip $(WHEEL_ARCHS)),)
# An empty WHEEL_ARCHS (from the environment, say) is the default list, not a build without -gencode.
override WHEEL_ARCHS = 80 86 89 90 100 120
endif
WHEEL_GENCODE = $(foreach a,$(WHEEL_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
# The device code of the wheel is compressed for size (nvcc's --compress-mode; drivers from CUDA 12.4 on read it, and
# the wheel's CUDA 13 runtime needs a later driver anyway): about a quarter smaller than nvcc's default, which keeps
# the wheel under PyPI's limit of 100 MB per file. A GPU decompresses only its own architecture's code, when the
# library loads. WHEEL_COMPRESS= builds with nvcc's default.
WHEEL_COMPRESS ?= --compress-mode=size
# nvcc compiles a file's architectures in parallel threads (--threads; 0: as many as the machine has CPUs, at most one
# per architecture). The output is the same as with one thread; only the wall time changes.
WHEEL_THREADS ?= 0
WHEELDIR = build/wheel
WHEEL_OBJS = $(patsubst src/%.cu,$(WHEELDIR)/%.o,$(SRCS))

wheel-lib: $(WHEELDIR)/libloupmd.so

$(WHEELDIR)/%.o: src/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -I$(WHEELDIR) -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@
$(WHEELDIR):
	mkdir -p $@
# src/jit.cu embeds the kernel headers here as above (JIT_HDRS)
WHEEL_JIT_INCS = $(patsubst src/%,$(WHEELDIR)/jit_src/%.inc,$(JIT_HDRS))
$(WHEELDIR)/jit_src/%.inc: src/% | $(WHEELDIR)
	mkdir -p $(dir $@)
	{ printf 'R"LOUPJIT('; cat $<; printf ')LOUPJIT"\n'; } > $@
$(WHEELDIR)/jit.o: $(WHEEL_JIT_INCS)

$(WHEELDIR)/libloupmd.so: $(WHEEL_OBJS)
	$(NVCC) -shared $(WHEEL_OBJS) $(LDFLAGS) -o $@

wheel-hip-lib:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" wheel-hip-lib

hip-all:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" hip-all

hip-census:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" hip-census

clean:
	rm -rf build libloupmd.so

-include $(DEPS) $(WHEEL_OBJS:.o=.d)

endif
