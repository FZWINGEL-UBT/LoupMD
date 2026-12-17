NVCC ?= /usr/local/cuda-13.3/bin/nvcc
ARCH ?= sm_120
BUILD = ../../build/loup_f_md/$(ARCH)
BIN = $(BUILD)/loup_f_md
TEST = $(BUILD)/test_integrator
HARMONIC = $(BUILD)/harmonic
ORACLE = $(BUILD)/oracle_verlet
PANEL = $(BUILD)/oracle_panel

.PHONY: all census integrator-test harmonic oracle-verlet oracle-panel
all: $(BIN)
harmonic: $(HARMONIC)
oracle-verlet: $(ORACLE)
oracle-panel: $(PANEL)
integrator-test: $(TEST)

$(BUILD)/%.o: %.cu
	mkdir -p $(@D)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -I../../include -I../../src -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BIN) $(TEST) $(HARMONIC) $(ORACLE) $(PANEL): %: %.o
	$(NVCC) -arch=$(ARCH) $< -ldl -o $@

census: $(BIN)
	$(dir $(NVCC))cuobjdump --dump-resource-usage $< | grep -A1 -E 'k_b2p_simt|k_s1_dual|k_g1_s1_atom|message_gather'

-include $(BIN).d $(TEST).d $(HARMONIC).d $(ORACLE).d $(PANEL).d
