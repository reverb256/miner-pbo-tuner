# miner-pbo-tuner

eBPF-based GPU miner governor with circuit-aware power budgeting.

Runs an **INT8 recurrent neural network inside Linux eBPF** — inspired by
[alesha-pro/llm.asm `05-ebpf-jev`](https://github.com/alesha-pro/llm.asm/tree/main/05-ebpf-jev),
which demonstrated running a 21 KB INT8 RNN in-kernel via eBPF LSM hooks
with µs latency and double-buffered weight hot-swap.

## The Problem

Static GPU power limits (`--gpu-power 105`) are blind to:
- Circuit load from other appliances (TVs kicking on)
- Ambient temperature changes
- Other GPUs on the same 15A circuit boosting simultaneously

A single host's tuner only sees its own GPUs via NVML. If multiple hosts share
one 15A circuit — each running its own tuner — they'd each independently think
they have the full circuit budget. They don't know about each other.

## The Solution: eBPF Kernel Governor

```
┌─────────────────────────────────────────────────────────────┐
│                    Userspace (warden)                       │
│  NVML reads → post to eBPF map                              │
│  Read circuit_scale ← eBPF map                              │
│  Apply NVML changes × circuit_scale                         │
│  Weight hot-swap manager                                    │
└──────────┬──────────────────────────────────────────────────┘
           │ BPF syscall
           ▼
┌─────────────────────────────────────────────────────────────┐
│                    Linux Kernel                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  kprobe: nvidia_unlocked_ioctl                      │   │
│  │    → safety gate: block -EPERM if circuit over budget│   │
│  │                                                      │   │
│  │  INT8 NN: 64 → 64 → 4 (Q7.1 fixed-point)             │   │
│  │    Input:  [temp, power, limit, core, mem, util,     │   │
│  │            circuit_scale, emergency, ...recurrent]   │   │
│  │    Output: [power_delta, core_delta, mem_delta, conf]│   │
│  │                                                      │   │
│  │  Circuit PID: budget_w − total_draw_w → scale_q71    │   │
│  │  BPF_MAP_TYPE_PERCPU_ARRAY: per-GPU state            │   │
│  │  BPF_MAP_TYPE_HASH: circuit budget & members         │   │
│  │  BPF_MAP_TYPE_ARRAY[2]: double-buffered weights      │   │
│  │  BPF_RINGBUF: telemetry events → userspace HUD       │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### Control flow (in-kernel)

1. **Userspace posts GPU telemetry** (temp, power draw, limit, clocks) to `gpu_state_map` via BPF syscall
2. **eBPF circuit PID** sums all GPU draws on the circuit, computes `circuit_scale` (0.10–1.00)
3. **INT8 NN** reads telemetry + circuit_scale, outputs power/core/mem adjustments
4. **Userspace warden** reads `circuit_scale`, applies NVML changes scaled by it
5. **kprobe safety gate**: if circuit is severely over budget (`scale < 0.25`), blocks NVML ioctl with `-EPERM`

### Circuit-awareness across hosts

All tuners on the same circuit share a single `budget_w` (e.g. 1000W) and read
the same `circuit_scale` from the shared `circuit_map`. If total circuit draw
exceeds budget, every GPU on that circuit throttles proportionally — no single
GPU hogs the circuit.

| Circuit | Budget | Headroom for non-mining |
|---------|--------|------------------------|
| Circuit A | 1000W | ~440W |
| Circuit B | 1000W | ~440W |

## Repository Structure

```
miner-pbo-tuner/
├── README.md               # This file
├── SPEC_CONTRACT.md        # Frozen contract: weight pack, maps, Q7.1 format
├── LICENSE                 # MIT license
├── Cargo.toml              # Rust workspace manifest (warden)
├── bpf/
│   ├── ebpf_miner_jev.bpf.c    # eBPF kernel program
│   ├── ebpf_miner_jev_common.h # Shared structs (eBPF + userspace)
│   ├── Makefile                # Build: clang BPF target + libbpf
│   ├── loader.c                # Test loader
│   ├── test_load.c             # Functional test
│   └── ebpf_miner_jev.bpf.o    # Compiled eBPF object (build artifact, gitignored)
├── ml/
│   ├── train_and_eval.py   # Weight pack generator (+ forward-pass tests)
│   └── out/
│       └── weight_pack_gen1.bin  # Trained INT8 weight pack (build artifact, gitignored)
├── src/
│   ├── main.rs             # Rust warden (NVML actuator)
│   └── warden.c            # C warden prototype
└── .gitignore
```

## Build

### eBPF program

Requires `clang`, `llc`, kernel headers with BTF (`/sys/kernel/btf/vmlinux`):

```bash
cd bpf
make                    # Builds ebpf_miner_jev.bpf.o
make load               # Load into kernel (requires bpftool)
make unload
```

### Userspace warden (C prototype)

```bash
cd bpf
cc -o loader loader.c -lbpf
cc -o test_load test_load.c -lbpf
```

### Rust warden

```bash
cargo build --release   # Requires nvml headers (libnvidia-ml-dev)
```

## Deploy

### 1. Load eBPF program

```bash
sudo ./test_load ebpf_miner_jev.bpf.o   # loads program + maps into kernel
```

### 2. Load weight pack

```bash
# gen0 into index 0
bpftool map update pinned /sys/fs/bpf/weights_map key 0 \
  value file ../ml/out/weight_pack_gen1.bin
# Set active generation
bpftool map update pinned /sys/fs/bpf/active_gen_map key 0 value 0
```

### 3. Configure circuit budget

```bash
# Circuit 0: budget=1000W (W*10 = 10000), draw=0, scale=128 (full boost), 1 member
bpftool map update pinned /sys/fs/bpf/circuit_map key 0 \
  value 10000 0 128 1
```

### 4. Run warden

```bash
sudo ./warden --circuit-budget-w 1000
```

### 5. Hot-swap weights (zero downtime)

```bash
# Train new weights
cd ml && python3 train_and_eval.py

# Load gen1 into index 1
bpftool map update pinned /sys/fs/bpf/weights_map key 1 \
  value file out/weight_pack_gen2.bin
# Flip active generation
bpftool map update pinned /sys/fs/bpf/active_gen_map key 0 value 1
```

## Circuit Configuration

Each host's warden needs a circuit map file mapping GPU labels to circuit IDs:

```json
[
  {"gpu_label": "host1-gpu0", "circuit_id": 0},
  {"gpu_label": "host2-gpu0", "circuit_id": 0},
  {"gpu_label": "host3-gpu0", "circuit_id": 1},
  {"gpu_label": "host3-gpu1", "circuit_id": 1}
]
```

| Parameter | Min | Max |
|-----------|-----|-----|
| Power limit | 75 W | 350 W |
| Core offset | -200 MHz | +200 MHz |
| Memory offset | -400 MHz | +400 MHz |
| Circuit scale | 0.10 | 1.00 |
| Panic temp | 85 °C | — |
| Recovery temp | 80 °C | — |

Panic mode (temp ≥ 85°C): slam power to 75W, lock offsets to minimum.
Recovery (temp ≤ 80°C): return to NN control, reset integrator.

## Tuning Modes

Three weight-pack modes are generated by `scripts/weight_pack_gen.py`:

| Mode | Value | Behavior |
|------|-------|----------|
| `efficiency` | 0 | Maximize TH/W. Conservative power adjustments, strong thermal back-off. Best for 24/7 mining where electricity cost matters. |
| `max_hashrate` | 1 | Maximize TH/s regardless of power. Aggressive scaling, weak thermal back-off. Best when power is cheap and raw output matters most. |
| `max_hashrate_min_envelope` | 2 | Best TH/W within a power budget envelope. Balanced, circuit-scale aware. Best when you have a hard circuit cap and want maximum output within it. |

Each mode produces a double-buffered pair (gen0/gen1) of 6476-byte INT8 weight packs
under `weights/`. Switch modes at runtime via `active_gen_map`:

```bash
# Switch from efficiency (gen0) to max_hashrate (gen1)
bpftool map update pinned /sys/fs/bpf/miner_jev/weights_map key 1 \
  value file weights/max_hashrate_gen1.bin
bpftool map update pinned /sys/fs/bpf/miner_jev/active_gen_map key 0 value 1
```

Deploy a specific mode with the loader script:

```bash
./scripts/load_bpf.sh efficiency          # deploy efficiency mode
./scripts/load_bpf.sh max_hashrate        # deploy max hashrate mode
./scripts/load_bpf.sh max_hashrate_min_envelope --dry-run  # test without applying
```

## Design Principles (from 05-ebpf-jev)

- **Kernel-speed control**: ~5µs per hook, no context switches for steady-state
- **INT8 fixed-point**: Q7.1 format throughout, no floating point in kernel
- **Double-buffered weights**: gen0/gen1, atomic hot-swap via `active_gen_map`
- **Ringbuf telemetry**: live events to userspace HUD
- **Verifier-safe**: bounded loops, `#pragma unroll`, no unbounded iteration

## License

MIT — see LICENSE
