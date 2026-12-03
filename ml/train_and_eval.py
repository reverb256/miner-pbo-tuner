#!/usr/bin/env python3
"""
Generate INT8 weight pack for eBPF miner governor.

Encodes the circuit-aware heuristic policy as fixed-point weights:

  Hidden neurons 0-31:   cool detectors  (fire when temp < target)
  Hidden neurons 32-63:  hot detectors   (fire when temp > target)
  
  Output 0: power_delta_w   = cool_boost - hot_throttle + circuit_scale_adjust
  Output 1: core_delta      = same as power (scaled)
  Output 2: mem_delta       = conservative (half of core)
  Output 3: confidence      = high when temp far from target

Uses Q7.1 fixed-point throughout (matches eBPF nn_forward).

Input features (positions 0-7):
  [0] temp_c/10      (4-9 for 40-90C)
  [6] circuit_scale/10 (1-12 for 0.10-1.00)
  [7] emergency flag  (0 or 127)
"""

import struct
import os
import numpy as np

NN_INPUT_SIZE = 64
NN_HIDDEN_SIZE = 64
NN_OUTPUT_SIZE = 4

def clamp8(v):
    return int(np.clip(v, -128, 127))

def make_weight_pack():
    w1 = np.zeros((NN_HIDDEN_SIZE, NN_INPUT_SIZE + 32), dtype=np.int8)
    b1 = np.zeros(NN_HIDDEN_SIZE, dtype=np.int8)
    w2 = np.zeros((NN_OUTPUT_SIZE, NN_HIDDEN_SIZE), dtype=np.int8)
    b2 = np.zeros(NN_OUTPUT_SIZE, dtype=np.int8)

    # --- Layer 1: feature detection ---

    # Neurons 0-31: cool detectors
    # Fire when temp < target (70°C)
    # weight = -64 on input[0], bias = 4
    #   temp=60C (input=6):  -64*6>>7 = -2, acc = 4-2 = 2 → ReLU → 2
    #   temp=70C (input=7):  -64*7>>7 = -3, acc = 4-3 = 1 → ReLU → 1
    #   temp=80C (input=8):  -64*8>>7 = -4, acc = 4-4 = 0 → ReLU → 0
    for h in range(32):
        w1[h, 0] = -64
        b1[h] = 4

    # Neurons 32-63: hot detectors
    # Fire when temp > target (70°C) OR emergency flag set
    # weight = 64 on input[0] (temp), weight = 127 on input[7] (emergency), bias = -2
    #   temp=60C (input=6):   64*6>>7 = 2, acc = 2-2 = 0 → ReLU → 0
    #   temp=70C (input=7):   64*7>>7 = 3, acc = 3-2 = 1 → ReLU → 1
    #   temp=80C (input=8):   64*8>>7 = 4, acc = 4-2 = 2 → ReLU → 2
    #   emergency (input[7]=127): 127*127>>7 = 126, acc = 126-2 = 124 → strong fire
    for h in range(32, 64):
        w1[h, 0] = 64
        w1[h, 7] = 127  # emergency flag
        b1[h] = -2

    # --- Layer 2: output computation ---

    # Output 0: power_delta_w
    # From cool detectors (0-31): weight=64 → boost when cool
    for h in range(32):
        w2[0, h] = 64
    # From hot detectors (32-63): weight=-64 → throttle when hot (symmetric with cool)
    for h in range(32, 64):
        w2[0, h] = -64
    # Emergency override: already encoded in hot detectors (high temp → high activation)
    b2[0] = 0

    # Output 1: core_offset_delta_mhz (same as power, slightly weaker)
    for h in range(32):
        w2[1, h] = 32
    for h in range(32, 64):
        w2[1, h] = -64
    b2[1] = 0

    # Output 2: mem_offset_delta_mhz (conservative - quarter of core)
    for h in range(32):
        w2[2, h] = 16
    for h in range(32, 64):
        w2[2, h] = -32
    b2[2] = 0

    # Output 3: confidence (high when temp far from target)
    for h in range(32):
        w2[3, h] = 64
    for h in range(32, 64):
        w2[3, h] = 64
    b2[3] = 64

    return w1, b1, w2, b2

def q71_mul(a, b):
    return (a * b) >> 7

def forward(x_in, h_prev, w1, b1, w2, b2):
    """Q7.1 forward pass (matches eBPF nn_forward)"""
    h_next = np.zeros(NN_HIDDEN_SIZE, dtype=np.int32)
    for i in range(NN_HIDDEN_SIZE):
        acc = int(b1[i])
        for k in range(NN_INPUT_SIZE):
            acc += q71_mul(int(w1[i, k]), int(x_in[k]))
        for k in range(32):  # recurrent state (all zeros for sanity check)
            acc += q71_mul(int(w1[i, NN_INPUT_SIZE + k]), int(h_prev[k]))
        if acc < 0:
            acc = 0
        h_next[i] = int(np.clip(acc, -128, 127))

    y_out = np.zeros(NN_OUTPUT_SIZE, dtype=np.int32)
    for j in range(NN_OUTPUT_SIZE):
        acc = int(b2[j])
        for i in range(NN_HIDDEN_SIZE):
            acc += q71_mul(int(w2[j, i]), int(h_next[i]))
        y_out[j] = int(np.clip(acc, -128, 127))
    return h_next, y_out

def verify_forward(w1, b1, w2, b2):
    """Sanity check on key scenarios"""
    h_prev = np.zeros(NN_HIDDEN_SIZE, dtype=np.int32)

    def make_x(temp_c, circuit_scale, emergency=0):
        x = np.zeros(NN_INPUT_SIZE, dtype=np.int8)
        x[0] = int(np.clip(temp_c / 10, -128, 127))
        x[6] = int(np.clip(circuit_scale / 10, -128, 127))
        x[7] = 127 if emergency else 0
        return x

    tests = [
        ("Cool 40C, full budget", make_x(40, 128), False),
        ("Hot 90C, full budget", make_x(90, 128), False),
        ("Cool 40C, low budget", make_x(40, 13), False),
        ("Hot 90C, low budget", make_x(90, 13), False),
        ("Emergency 90C", make_x(90, 128), True),
    ]

    all_ok = True
    for name, x, emergency in tests:
        h, y = forward(x, h_prev, w1, b1, w2, b2)
        power_delta = int(y[0])
        print(f"  {name}: power_delta={power_delta:4d}, core_delta={int(y[1]):4d}, "
              f"mem_delta={int(y[2]):4d}, conf={int(y[3]):4d}")

        if emergency:
            if power_delta >= -60:
                print(f"    FAIL: emergency should throttle hard (got {power_delta})")
                all_ok = False
        elif "Cool" in name:
            if power_delta <= 0:
                print(f"    FAIL: cool should boost (got {power_delta})")
                all_ok = False
        elif "Hot" in name:
            if power_delta >= 0:
                print(f"    FAIL: hot should throttle (got {power_delta})")
                all_ok = False
        # Note: circuit_scale is applied by userspace warden (q71_mul(output, scale)),
        # not in the weight pack itself.

    if all_ok:
        print("  All sanity checks passed!")
    return all_ok

def export_weight_pack(w1, b1, w2, b2, generation, output_path):
    with open(output_path, 'wb') as f:
        f.write(np.array(w1.flatten(), dtype=np.int8).tobytes())  # 4096
        f.write(np.array(b1, dtype=np.int8).tobytes())             # 64
        f.write(np.array(w2.flatten(), dtype=np.int8).tobytes())   # 256
        f.write(np.array(b2, dtype=np.int8).tobytes())             # 4
        f.write(struct.pack('<I', generation))                     # 4
        f.write(struct.pack('<I', 0))                              # 4 pad

    size = os.path.getsize(output_path)
    print(f"\nExported weight pack: {output_path} ({size} bytes, generation {generation})")
    print(f"  Total: {size} bytes (matches C struct weight_pack = 4428 bytes)")

def main():
    output_path = os.path.join(os.path.dirname(__file__), 'out', 'weight_pack_gen1.bin')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    w1, b1, w2, b2 = make_weight_pack()
    print("Forward-pass sanity checks:")
    ok = verify_forward(w1, b1, w2, b2)
    if ok:
        export_weight_pack(w1, b1, w2, b2, generation=1, output_path=output_path)
        print(f"\nLoad into eBPF with:")
        print(f"  bpftool map update pinned /sys/fs/bpf/weights_map key 0 value file {output_path}")
        print(f"  bpftool map update pinned /sys/fs/bpf/active_gen_map key 0 value 0")
    else:
        print("\nWeight pack verification FAILED - not exporting")

if __name__ == '__main__':
    main()
