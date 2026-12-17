NVCC ?= /usr/local/cuda-13.3/bin/nvcc
ARCH ?= sm_120
BUILD ?= ../../build/loup_f3r_md/$(ARCH)
SRC = ../../src/loup_f3r
FLAGS = -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -I../../include -I../../src $(EXTRA_FLAGS)

.PHONY: all engine check loup_f3r_md census
all: loup_f3r_md check
engine: $(BUILD)/engine.o
check: $(BUILD)/check
loup_f3r_md: $(BUILD)/loup_f3r_md

$(BUILD)/engine.o: $(SRC)/engine.cu
$(BUILD)/driver.o: driver.cu
$(BUILD)/check.o: check.cu
$(BUILD)/engine.o $(BUILD)/driver.o $(BUILD)/check.o:
	mkdir -p $(@D)
	$(NVCC) $(FLAGS) -MMD -MP -MF $(@:.o=.d) -c $< -o $@

$(BUILD)/loup_f3r_md: $(BUILD)/driver.o $(BUILD)/engine.o
$(BUILD)/check: $(BUILD)/check.o $(BUILD)/engine.o
$(BUILD)/loup_f3r_md $(BUILD)/check:
	$(NVCC) -arch=$(ARCH) $^ -ldl $(LDFLAGS) -o $@

census: $(BUILD)/engine.o
	$(dir $(NVCC))cuobjdump --dump-resource-usage $<
	$(dir $(NVCC))cuobjdump --dump-sass $< > $(BUILD)/engine.sass

-include $(BUILD)/engine.d $(BUILD)/driver.d $(BUILD)/check.d
