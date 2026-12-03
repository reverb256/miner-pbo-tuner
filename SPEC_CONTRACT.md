# eBPF Miner Governor — Weight Pack & Fixed-Point Contract

This is the **frozen contract** between the userspace warden, the Python
training pipeline, and the in-kernel eBPF program. Changing this file
requires updating all three components together.

## Inspiration

The eBPF INT8 recurrent neural network architecture — kernel-speed
inference, Q7.1 fixed-point math, double-buffered weight hot-swap, and
ringbuf telemetry — is adapted from
[alesha-pro/llm.asm `05-ebpf-jev`](https://github.com/alesha-pro/llm.asm/tree/main/05-ebpf-jev),
which demonstrated running a 21 KB INT8 RNN inside Linux eBPF LSM hooks
at µs latency. This project applies the same pattern to GPU miner
circuit-aware power budgeting.

## Weight Pack Binary Layout

The weight pack is a flat binary file loaded into the eBPF
`weights_map` (BPF_MAP_TYPE_ARRAY, max_entries=2). Index 0 = gen0,
index 1 = gen1. Atomic hot-swap: userspace writes gen1, then flips
`active_gen_map` to 1; eBPF reads the new generation on the next cycle.

```
Offset  Size  Field              Description
------  ----  -----------------  -------------------------------------------
0       6144  w1[64*96]          Layer 1 weights: 64 hidden x (64 input + 32 recurrent)
6144    64    b1[64]             Layer 1 biases: 64 hidden
6208    256   w2[64*4]           Layer 2 weights: 4 output x 64 hidden
6464    4     b2[4]              Layer 2 biases: 4 output
6468    4     generation         Weight generation counter (uint32 LE)
6472    4     pad                Reserved (uint32 LE)
------  ----  -----------------  -------------------------------------------
Total   6476 bytes
```

## Fixed-Point Format: Q7.1

All weights, biases, activations, and map values use Q7.1 fixed-point:
`real_value = raw_int8 / 128.0`

| Raw | Real |
|-----|------|
| 128 | 1.0  |
| 64  | 0.5  |
| 32  | 0.25 |
| 0   | 0.0  |
| -128| -1.0 |

Multiplication: `result_q71 = (a_q71 * b_q71) >> 7` — the `q71_mul()`
helper in both C and Python handles this identically.

## Map Contracts

### gpu_state_map (PERCPU_ARRAY, max_entries=8)

Userspace writes per-GPU telemetry after each NVML read. eBPF reads
these values for the NN forward pass.

Key: GPU index (uint32)
Value: struct gpu_state

### circuit_map (HASH, max_entries=4)

Userspace posts total circuit draw. eBPF computes circuit_scale and
stores it here for userspace to read back.

Key: circuit_id (uint32)
Value: struct circuit_budget

### gpu_circuit_map (ARRAY, max_entries=8)

Static mapping from GPU index to circuit_id. Set at warden startup.

Key: GPU index (uint32)
Value: circuit_id (uint32)

### weights_map (ARRAY, max_entries=2)

Double-buffered weight packs. gen0 at index 0, gen1 at index 1.

Key: generation index (uint32: 0 or 1)
Value: struct weight_pack (4428 bytes)

### active_gen_map (ARRAY, max_entries=1)

Userspace flips this to switch which weight pack eBPF uses. Zero-copy
atomic hot-swap — no reboot, no eBPF reload.

Key: 0 (uint32)
Value: active generation (uint32: 0 or 1)

### events_map (RINGBUF, max_entries=4096)

eBPF writes telemetry events on every control cycle. Userspace reads
via ringbuf consumer for HUD / observability.

## Input Feature Vector (64 elements, Q7.1)

```
[0]   temp_c / 10             GPU die temp (°C * 10, clamped to int8)
[1]   power_draw_w / 10       Current power draw (W * 10)
[2]   power_limit_w / 10      Current power limit (W * 10)
[3]   core_offset_mhz / 10    Core clock offset (MHz * 10)
[4]   mem_offset_mhz / 10     Memory clock offset (MHz * 10)
[5]   utilization_pct         GPU utilization (0-100)
[6]   circuit_scale / 10      Circuit scale Q7.1 (0-128)
[7]   emergency flag          0 or 127
[8-31] padded zeros
[32-63] recurrent state h_prev (32 elements, overlaps positions)
```

Positions 8-31 are zero-padded inputs. The recurrent state lives at
positions 32-63 in the weight matrix (w1 columns 64-95), but in the
input vector they are passed separately via `h_prev`.

## Output Vector (4 elements, Q7.1)

```
[0]   power_delta_w           Power adjustment (W * 10, clamped)
[1]   core_offset_delta_mhz   Core clock offset adjustment (MHz * 10)
[2]   mem_offset_delta_mhz    Memory clock offset adjustment (MHz * 10)
[3]   confidence              0-127, higher = more confident
```

## Circuit Scale Computation

eBPF circuit PID computes:
```
error = budget_w - total_draw_w
output = kp*error + ki*integral + kd*derivative
scale_q71 = clamp(128 + output / budget_w * 128, 13, 128)
```

Scale of 128 = 1.0 (full boost), scale of 13 = 0.10 (near-minimum).
All GPUs on the same circuit share the same scale.

## Guard Rails (Hard Limits)

| Parameter | Min | Max |
|-----------|-----|-----|
| Power limit | 75 W | 350 W |
| Core offset | -200 MHz | +200 MHz |
| Memory offset | -400 MHz | +400 MHz |
| Circuit scale | 0.10 | 1.00 |
| Panic temp | 85 °C | — |
| Recovery temp | 80 °C | — |

Panic mode: temp >= 85°C → slam power to 75W, lock offsets to minimum.
Recovery: temp <= 80°C → return to NN control, reset integrator.

## Weight Hot-Swap Procedure

1. Train new weights with `make train` → `ml/out/weight_pack_genN.bin`
2. Load genN into eBPF map at index N%2:
   ```
   bpftool map update pinned /sys/fs/bpf/weights_map key <N%2> \
     value file ml/out/weight_pack_genN.bin
   ```
3. Flip active generation:
   ```
   bpftool map update pinned /sys/fs/bpf/active_gen_map key 0 value <N%2>
   ```
4. eBPF reads new weights on next control cycle — zero downtime.

## Training Pipeline

```
ml/train_and_eval.py  →  ml/out/weight_pack_genN.bin
```

The trainer generates synthetic telemetry states, computes optimal
adjustments via a heuristic policy, and trains the INT8 recurrent
model with straight-through-estimator SGD. Output is the binary
weight pack ready for step 2 above.

## Versioning

Weight pack format version: 1
eBPF program version: 0x050000 (5.x)
Userspace warden version: 1.0

Backward compatibility: weight packs are forward-compatible within
major version 1. The `generation` field allows tracking which pack
is active without reloading eBPF.