# Zephyr RTX 3090 — Efficiency Mode Deployment
# Host: zephyr (100.91.11.2)
# GPU: index 1 = NVIDIA GeForce RTX 3090
# Mode: efficiency (MODE_EFFICIENCY = 0)
# Weight pack: weights/efficiency_gen0.bin (6476 bytes, generation 0)

# Circuit assignment for zephyr:
#   Circuit 0: GPU 0 (3060Ti)
#   Circuit 1: GPU 1 (3090)  <-- efficiency mode applied here
#
# Each circuit has its own budget. The 3090 on circuit 1 gets
# its own budget so it doesn't throttle the 3060Ti on circuit 0.

# --- Circuit map for zephyr (eBPF circuit_map) ---
# key=0: circuit 0 (3060Ti)  budget=1000W, draw=0, scale=128 (full boost), 1 member
# key=1: circuit 1 (3090)    budget=1000W, draw=0, scale=128 (full boost), 1 member

# --- Weight pack ---
# efficiency_gen0.bin -> weights_map[0] (gen0)
# active_gen_map[0] = 0

# --- Expected behavior (efficiency mode) ---
# NN outputs negative power deltas (~-0.3W per cycle) to reduce power
# Circuit scale starts at 128 (1.0 = full boost) and throttles if circuit draw
# exceeds budget. No clock locks — PBO handles clock boosting.
# Panic at 85°C: slam power to 75W. Recovery at 80°C.

# --- Deployment commands (run on zephyr) ---
# 1. Build eBPF + warden:
#    cd /home/j_kro/Work/miner-pbo-tuner/bpf && make all
#
# 2. Load eBPF program:
#    sudo make load
#
# 3. Set circuit 1 budget (3090's circuit):
#    sudo bpftool map update pinned /sys/fs/bpf/miner_jev/circuit_map key 1 \
#      value 10000 0 128 1
#
# 4. Load efficiency weight pack (gen0):
#    sudo bpftool map update pinned /sys/fs/bpf/miner_jev/weights_map key 0 \
#      value file /home/j_kro/Work/miner-pbo-tuner/weights/efficiency_gen0.bin
#
# 5. Set active generation:
#    sudo bpftool map update pinned /sys/fs/bpf/miner_jev/active_gen_map key 0 value 0
#
# 6. Start warden:
#    sudo ./warden --dry-run    # test without applying
#    sudo ./warden              # apply efficiency power adjustments

# --- Verification ---
# nvidia-smi -i 1 --query-gpu=power.draw,power.limit,clocks.current.graphics --format=csv
# Expect: power.draw trending down from 250W, power.limit below 250W, clocks free (not locked)
