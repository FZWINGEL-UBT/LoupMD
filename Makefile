GPU ?= cuda
ifneq ($(filter $(GPU),cuda hip),$(GPU))
$(error GPU must be 'cuda' or 'hip', got '$(GPU)')
endif

comma := ,
empty :=
space := $(empty) $(empty)

SRCS = src/bundle.cu src/generic.cu src/ilmlip.cu src/ilmlip_lrsk_fast.cu src/generated_generic.cu src/polar.cu src/polar_mesh.cu src/neighbors.cu src/integrator.cu src/minimize.cu src/cell.cu src/thermo.cu src/sgemm.cu src/hgemm2.cu src/tile_plan.cu src/engine.cu \
       src/jit.cu src/kernel_ir.cu src/dispersion/d3_pair.cu

# Kernel headers the library also compiles at run time (src/jit.cu, JIT_DESIGN.md): each one embedded as a raw string.
JIT_HDRS = src/gpu_compat.cuh src/kernels_common.cuh src/generated_sh16.cuh src/layer0_kernels.cuh src/generated_conv.cuh

# Training library sources (never part of libloupmd.so).
TRAIN_SRCS = src/train/strain/strain.cu
LRSK_TRAIN_SRCS = src/train/lrsk/lrsk_train.cu src/train/lrsk/lrsk_full_train.cu
TRAIN_LEAN ?= 0
TRAIN_DEFS = $(if $(filter 1,$(TRAIN_LEAN)),-DLST_LEAN=1,)

ROCM_PATH ?= /opt/rocm
HIPCC ?= $(ROCM_PATH)/bin/hipcc
HIP_ARCH ?= gfx90a,gfx942,gfx1100
HIP_ARCH_LIST = $(strip $(subst $(comma),$(space),$(HIP_ARCH)))
HIP_ARCH_TAG = $(subst $(space),-,$(HIP_ARCH_LIST))
HIP_ARCH_FLAGS = $(foreach a,$(HIP_ARCH_LIST),--offload-arch=$(a))

ifeq ($(GPU),hip)
# AMD ROCm / HIP build of the same sources: objects and shared libraries stay under build/hip/<arch>/
# so they never overwrite a CUDA build at ./libloupmd.so or ./libloupmd_ft.so.
OBJDIR = build/hip/$(HIP_ARCH_TAG)
HIPFLAGS = -O3 -std=c++17 -x hip -DLOUP_HIP -fPIC -Iinclude -Isrc $(HIP_ARCH_FLAGS) -MMD -MP -Wno-unused-value $(CPPFLAGS) $(EXTRA_HIPFLAGS)
LDFLAGS = -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lhipblas -lamdhip64 -ldl $(EXTRA_LDFLAGS)
TRAIN_LDFLAGS = -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lhipblas -lamdhip64 $(EXTRA_LDFLAGS)

OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(SRCS))
DEPS = $(OBJS:.o=.d)
JIT_INCS = $(patsubst src/%,$(OBJDIR)/jit_src/%.inc,$(JIT_HDRS))
TRAIN_OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(TRAIN_SRCS))
LRSK_TRAIN_OBJS = $(patsubst src/train/lrsk/%.cu,$(OBJDIR)/train/lrsk/%.o,$(LRSK_TRAIN_SRCS))
MACE_FT_OBJS = $(OBJDIR)/train/mace_ft/mace_ft_train.o $(OBJDIR)/bundle.o $(OBJDIR)/jit.o $(OBJDIR)/polar.o $(OBJDIR)/polar_mesh.o $(OBJDIR)/hgemm2.o

.PHONY: all objects label-lib train-lib train-cli lrsk-train-lib mace-ft-lib hip-all hip-census clean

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

$(OBJDIR)/train/strain/strain.o: src/train/strain/strain.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) $(TRAIN_DEFS) -Isrc/train/strain -MF $(@:.o=.d) -c $< -o $@

train-lib: $(OBJDIR)/libloupstrain.so
$(OBJDIR)/libloupstrain.so: $(TRAIN_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(TRAIN_OBJS) $(TRAIN_LDFLAGS) -o $@

$(OBJDIR)/train/lrsk/lrsk_train.o: src/train/lrsk/lrsk_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -Isrc/train/lrsk -MF $(@:.o=.d) -c $< -o $@

$(OBJDIR)/train/lrsk/lrsk_full_train.o: src/train/lrsk/lrsk_full_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -Isrc/train/lrsk -MF $(@:.o=.d) -c $< -o $@

lrsk-train-lib: $(OBJDIR)/libloup_lrsk_full_train_v3.so
$(OBJDIR)/libloup_lrsk_full_train_v3.so: $(LRSK_TRAIN_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(LRSK_TRAIN_OBJS) $(TRAIN_LDFLAGS) -o $@

$(OBJDIR)/train/mace_ft/mace_ft_train.o: src/train/mace_ft/mace_ft_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(HIPCC) $(HIPFLAGS) -Isrc/train/mace_ft -MF $(@:.o=.d) -c $< -o $@

mace-ft-lib: $(OBJDIR)/libloupmd_ft.so
$(OBJDIR)/libloupmd_ft.so: $(MACE_FT_OBJS)
	$(HIPCC) -shared $(HIP_ARCH_FLAGS) $(MACE_FT_OBJS) $(LDFLAGS) -o $@

train-cli: $(OBJDIR)/loupstrain_cli
$(OBJDIR)/loupstrain_cli: src/train/strain/loupstrain_cli.cu $(OBJDIR)/libloupstrain.so | $(OBJDIR)
	$(HIPCC) -O3 -std=c++17 -x hip -DLOUP_HIP $(HIP_ARCH_FLAGS) -Iinclude -Isrc -Isrc/train/strain -Wno-unused-value $(CPPFLAGS) $< -pthread -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,$(ROCM_PATH)/lib -L$(OBJDIR) -lloupstrain -L$(ROCM_PATH)/lib -lamdhip64 -o $@

hip-all: $(OBJDIR)/libloupmd.so $(OBJDIR)/libloupmd_ft.so $(OBJDIR)/libloup_lrsk_full_train_v3.so $(OBJDIR)/libloupstrain.so $(OBJDIR)/loupstrain_cli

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
	rm -rf build libloupmd.so libloupmd_ft.so

-include $(DEPS) $(TRAIN_OBJS:.o=.d) $(LRSK_TRAIN_OBJS:.o=.d) $(MACE_FT_OBJS:.o=.d)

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

.PHONY: all objects clean hip-all hip-census

# `make` builds for CUDA_ARCH and installs the library at ./libloupmd.so, where the loupmd package looks for it.
# `make CUDA_ARCH=sm_89 objects` only compiles, for linking on the machine that has that GPU.
all: $(OBJDIR)/libloupmd.so
	cp $(OBJDIR)/libloupmd.so libloupmd.so

objects: $(OBJS)

# Strict teacher library: independent objects and artifact; never installs over the MD library.
.PHONY: label-lib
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

.PHONY: wheel-lib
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

# Loup-S training library (loupgym/fasttrain/cuda.py): its own objects and artifact, never part of libloupmd.so.
# src/train/strain/generated_train.cuh comes from tools/dev/gen_strain_kernels.py.
TRAIN_OBJS = $(patsubst src/%.cu,$(OBJDIR)/%.o,$(TRAIN_SRCS))
TRAIN_CC = $(patsubst sm_%,%,$(CUDA_ARCH))
TRAIN_GENCODE ?= -gencode arch=compute_$(TRAIN_CC),code=$(CUDA_ARCH)
.PHONY: train-lib train-cli lrsk-train-lib
$(OBJDIR)/train/strain/strain.o: src/train/strain/strain.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) $(TRAIN_DEFS) -Iinclude -Isrc -Isrc/train/strain -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@
train-lib: $(OBJDIR)/libloupstrain.so
$(OBJDIR)/libloupstrain.so: $(TRAIN_OBJS)
	$(NVCC) -shared $(TRAIN_GENCODE) $(TRAIN_OBJS) -lcublas -lcudart -o $@

LRSK_TRAIN_OBJS = $(patsubst src/train/lrsk/%.cu,$(OBJDIR)/train/lrsk/%.o,$(LRSK_TRAIN_SRCS))
$(OBJDIR)/train/lrsk/lrsk_train.o: src/train/lrsk/lrsk_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/lrsk -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@
$(OBJDIR)/train/lrsk/lrsk_full_train.o: src/train/lrsk/lrsk_full_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/lrsk -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@
lrsk-train-lib: build/libloup_lrsk_full_train_v3.so
build/libloup_lrsk_full_train_v3.so: $(LRSK_TRAIN_OBJS)
	@mkdir -p build
	$(NVCC) -shared $(TRAIN_GENCODE) $(LRSK_TRAIN_OBJS) -lcublas -lcudart -o $@

# Full pure-CUDA foundation MACE fine-tuning library (libloupmd_ft.so): zero PyTorch, never part of libloupmd.so.
MACE_FT_OBJS = $(OBJDIR)/train/mace_ft/mace_ft_train.o $(OBJDIR)/bundle.o $(OBJDIR)/jit.o $(OBJDIR)/polar.o $(OBJDIR)/polar_mesh.o $(OBJDIR)/hgemm2.o
$(OBJDIR)/train/mace_ft/mace_ft_train.o: src/train/mace_ft/mace_ft_train.cu | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/mace_ft -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP $(CPPFLAGS) -MF $(@:.o=.d) -c $< -o $@
.PHONY: mace-ft-lib
mace-ft-lib: $(OBJDIR)/libloupmd_ft.so
	cp $(OBJDIR)/libloupmd_ft.so libloupmd_ft.so
$(OBJDIR)/libloupmd_ft.so: $(MACE_FT_OBJS)
	$(NVCC) -shared $(TRAIN_GENCODE) $(MACE_FT_OBJS) -lcublas -lcudart -ldl -o $@

# The training libraries of the wheel (loupgym/_lib, tools/release/wheel_in_container.sh): the three above for the
# GPU generations of WHEEL_ARCHS, in build/wheel beside its libloupmd.so, whose objects the fine-tuning library links.
WHEEL_TRAIN_LIBS = $(WHEELDIR)/libloupstrain.so $(WHEELDIR)/libloup_lrsk_full_train_v3.so $(WHEELDIR)/libloupmd_ft.so
WHEEL_TRAIN_OBJS = $(WHEELDIR)/train/strain/strain.o $(patsubst src/%.cu,$(WHEELDIR)/%.o,$(LRSK_TRAIN_SRCS)) \
                   $(WHEELDIR)/train/mace_ft/mace_ft_train.o
WHEEL_FT_OBJS = $(WHEELDIR)/train/mace_ft/mace_ft_train.o $(WHEELDIR)/bundle.o $(WHEELDIR)/jit.o $(WHEELDIR)/polar.o $(WHEELDIR)/polar_mesh.o \
                $(WHEELDIR)/hgemm2.o
.PHONY: wheel-train-libs
wheel-train-libs: $(WHEEL_TRAIN_LIBS)
$(WHEELDIR)/train/strain/%.o: src/train/strain/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -Isrc/train/strain -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@
$(WHEELDIR)/train/lrsk/%.o: src/train/lrsk/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -Isrc/train/lrsk -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@
$(WHEELDIR)/train/mace_ft/%.o: src/train/mace_ft/%.cu | $(WHEELDIR)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 $(WHEEL_GENCODE) $(WHEEL_COMPRESS) --threads $(WHEEL_THREADS) -Iinclude -Isrc -Isrc/train/mace_ft -diag-suppress=1046 -Xcompiler -fPIC -MMD -MP -MF $(@:.o=.d) -c $< -o $@
$(WHEELDIR)/libloupstrain.so: $(WHEELDIR)/train/strain/strain.o
	$(NVCC) -shared $^ -lcublas -lcudart -o $@
$(WHEELDIR)/libloup_lrsk_full_train_v3.so: $(patsubst src/%.cu,$(WHEELDIR)/%.o,$(LRSK_TRAIN_SRCS))
	$(NVCC) -shared $^ -lcublas -lcudart -o $@
$(WHEELDIR)/libloupmd_ft.so: $(WHEEL_FT_OBJS)
	$(NVCC) -shared $^ -lcublas -lcudart -ldl -o $@

train-cli: $(OBJDIR)/loupstrain_cli
$(OBJDIR)/loupstrain_cli: src/train/strain/loupstrain_cli.cu $(OBJDIR)/libloupstrain.so | $(OBJDIR)
	$(NVCC) -O3 -std=c++17 $(TRAIN_GENCODE) -Iinclude -Isrc -Isrc/train/strain $< -Xcompiler -pthread -Xlinker -rpath -Xlinker '$$ORIGIN' -Xlinker -L$(OBJDIR) -Xlinker -lloupstrain -lcudart -o $@

hip-all:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" hip-all

hip-census:
	$(MAKE) GPU=hip HIP_ARCH="$(HIP_ARCH)" ROCM_PATH="$(ROCM_PATH)" HIPCC="$(HIPCC)" hip-census

clean:
	rm -rf build libloupmd.so libloupmd_ft.so

-include $(DEPS) $(WHEEL_OBJS:.o=.d) $(TRAIN_OBJS:.o=.d) $(LRSK_TRAIN_OBJS:.o=.d) $(MACE_FT_OBJS:.o=.d) $(WHEEL_TRAIN_OBJS:.o=.d)

endif
