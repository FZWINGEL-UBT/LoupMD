# ============================================================================
# Loup-F v2 Gate 1 Native CUDA Trainer & Frozen-Encoder Ridge Screen Makefile
# Pure C++/CUDA — ZERO PyTorch dependencies!
# ============================================================================

NVCC ?= /usr/local/cuda-13.3/bin/nvcc
ARCH ?= sm_120
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -Xcompiler "-Wall -Wextra -Wno-unused-function"

BIN_DIR := bin
TARGETS := $(BIN_DIR)/loup_f_train $(BIN_DIR)/loup_f_train_f64 $(BIN_DIR)/gate1a_ridge

GATE0_HDRS := ../loup_f_gate0/common/cuda_helpers.cuh ../loup_f_gate0/common/spline_lut.hpp ../loup_f_gate0/gate0a/b2p14_math.cuh ../loup_f_gate0/gate0a/b2p14_kernels.cuh
COMMON_HDRS := common/extxyz_dataset.hpp common/loup_f_dual.cuh common/loup_f_soap.cuh common/loup_f_soap_kernels.cuh loup_f_model.cuh message.cuh radial.cuh refine.cuh relay.cuh pooled.cuh compact.cuh site_joint.cuh angular.cuh ace.cuh ace_high.cuh ace_mix.cuh $(GATE0_HDRS)

COMMON_HDRS += mirap.cuh mirap_moments.cuh mirap_descriptor.cuh mirap_fit.cuh
COMMON_HDRS += $(wildcard facto*.cuh) facto_elements.hpp facto_core.h
COMMON_HDRS += $(wildcard f4*.cuh)

.PHONY: all clean

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/loup_f_train: loup_f_train.cu overlap.cuh pair_basis.cuh common/parent_draw.hpp $(COMMON_HDRS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -lcublas -o $@

$(BIN_DIR)/loup_f_train_f64: loup_f_train.cu overlap.cuh pair_basis.cuh common/parent_draw.hpp $(COMMON_HDRS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) -DLOUPF_F64 $< -lcublas -o $@

$(BIN_DIR)/gate1a_ridge: gate1a_ridge.cu $(COMMON_HDRS) | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -lcublas -o $@

$(BIN_DIR)/loup_f_forces: loup_f_forces.cu $(COMMON_HDRS) ../loup_f_gate0/gate0b/s1_sh4.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $< -lcublas -o $@

$(BIN_DIR)/force_components: force_components.cu $(COMMON_HDRS) ../loup_f_gate0/gate0b/s1_sh4.cuh | $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) -DLOUPF_F64 $< -lcublas -o $@

clean:
	rm -rf $(BIN_DIR)
