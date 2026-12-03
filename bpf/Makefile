# SPDX-License-Identifier: GPL-2.0
# Makefile for eBPF miner governor
# Builds: ebpf_miner_jev.bpf.o (eBPF object), warden (userspace loader)

KBUILD_CFLAGS   += -I$(CURDIR)
BPFTOOL         ?= bpftool
CLANG           ?= clang
LLC             ?= llc
ARCH            ?= bpf
VMLINUX         ?= /sys/kernel/btf/vmlinux

# libbpf headers
LIBBPF_INCLUDE  ?= /usr/include/bpf
LIBBPF_LIB      ?= -lbpf

# eBPF target
BPF_OBJ         := ebpf_miner_jev.bpf.o
BPF_SRC         := ebpf_miner_jev.bpf.c
BPF_COMMON      := ebpf_miner_jev_common.h

# Userspace warden
WARDEN_SRC      := ../src/warden.c
WARDEN_BIN      := warden

# Python training
PYTHON          ?= python3
ML_DIR          := ../ml
SCRIPTS_DIR     := ../scripts

.PHONY: all clean load unload train gen-weights test

all: $(BPF_OBJ) $(WARDEN_BIN)

# Build eBPF object with CO-RE (Compile Once - Run Everywhere)
$(BPF_OBJ): $(BPF_SRC) $(BPF_COMMON)
	$(CLANG) -g -O2 -target $(ARCH) -D__BPF_TRACING__ \
		-I$(LIBBPF_INCLUDE) \
		-I$(CURDIR) \
		-DVMLINUX_PATH=\"$(VMLINUX)\" \
		-c $(BPF_SRC) -o $@

# Build userspace warden (links against libbpf and libnvidia-ml)
$(WARDEN_BIN): $(WARDEN_SRC)
	$(CC) -g -O2 -I/opt/cuda/include -o $@ $(WARDEN_SRC) -lbpf -lnvidia-ml -lm -lpthread

load: $(BPF_OBJ)
	bpftool prog load $< /sys/fs/bpf/miner_jev \
		&& bpftool prog pin /sys/fs/bpf/miner_jev /sys/fs/bpf/miner_jev.pinned

unload:
	bpftool prog unpinned /sys/fs/bpf/miner_jev.pinned 2>/dev/null || true
	rm -f /sys/fs/bpf/miner_jev.pinned

train: gen-weights

# Generate INT8 Q7.1 weight packs for all three tuning modes
gen-weights:
	$(PYTHON) $(SCRIPTS_DIR)/weight_pack_gen.py $(CURDIR)/../weights

# Run NN math unit tests
test:
	$(PYTHON) $(SCRIPTS_DIR)/test_nn_math.py
	$(PYTHON) $(SCRIPTS_DIR)/test_with_real_weights.py

clean:
	rm -f $(BPF_OBJ) $(WARDEN_BIN)

# Help
help:
	@echo "Targets:"
	@echo "  all        - Build eBPF object + warden binary"
	@echo "  load       - Load eBPF program into kernel"
	@echo "  unload     - Unload eBPF program"
	@echo "  train      - Generate INT8 NN weight packs (alias for gen-weights)"
	@echo "  gen-weights - Generate weight packs for all three tuning modes"
	@echo "  test       - Run NN math unit tests"
	@echo "  clean      - Remove build artifacts"
