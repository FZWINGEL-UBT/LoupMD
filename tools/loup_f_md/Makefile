NVCC ?= /usr/local/cuda-13.3/bin/nvcc
ARCH ?= sm_120
BUILD = ../../build/loup_f_md/$(ARCH)
BIN = $(BUILD)/loup_f_md

.PHONY: all census
all: $(BIN)

$(BUILD)/loup_f_md.o: loup_f_md.cu
	mkdir -p $(@D)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -I../../include -I../../src -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BIN): $(BUILD)/loup_f_md.o
	$(NVCC) -arch=$(ARCH) $< -ldl -o $@

census: $(BIN)
	$(dir $(NVCC))cuobjdump --dump-resource-usage $< | grep -A1 -E 'k_b2p_simt|k_s1_dual|k_g1_s1_atom'

-include $(BUILD)/loup_f_md.d
