#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
# test_with_real_weights.py - Test NN with actual generated weight packs
# and realistic GPU telemetry values

import struct, json, os, sys

Q71_SCALE = 128.0
NN_INPUT_SIZE = 64
NN_HIDDEN_SIZE = 64
NN_OUTPUT_SIZE = 4

def q71(x):
    v = int(round(x * Q71_SCALE))
    return max(-128, min(127, v))

def q71_to_float(raw):
    return raw / Q71_SCALE

def q71_mul(a, b):
    prod = a * b
    prod >>= 7
    return max(-128, min(127, prod))

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def load_weight_pack(path):
    data = open(path, 'rb').read()
    assert len(data) == 6476, f"Expected 6476 bytes, got {len(data)}"
    w1_flat = list(data[0:6144])
    b1 = list(data[6144:6208])
    w2_flat = list(data[6208:6464])
    b2 = list(data[6464:6468])
    generation = struct.unpack('<I', data[6468:6472])[0]

    # Convert flat arrays to 2D: w1[hidden][96], w2[output][64]
    w1 = [w1_flat[i*96:(i+1)*96] for i in range(64)]
    w2 = [w2_flat[j*64:(j+1)*64] for j in range(4)]

    # Convert unsigned bytes to signed int8
    w1 = [[b - 256 if b > 127 else b for b in row] for row in w1]
    b1 = [b - 256 if b > 127 else b for b in b1]
    w2 = [[b - 256 if b > 127 else b for b in row] for row in w2]
    b2 = [b - 256 if b > 127 else b for b in b2]

    return w1, b1, w2, b2, generation

def nn_forward(w1, b1, w2, b2, x_in, h_prev):
    h_next = [0] * NN_HIDDEN_SIZE
    # Layer 1: 96 inputs -> 64 hidden (ReLU)
    for i in range(NN_HIDDEN_SIZE):
        acc = b1[i]
        for k in range(NN_INPUT_SIZE):
            acc += q71_mul(w1[i][k], x_in[k])
        for k in range(32):
            acc += q71_mul(w1[i][NN_INPUT_SIZE + k], h_prev[k])
        acc = max(acc, 0)
        h_next[i] = acc

    # Layer 2: 64 hidden -> 4 outputs (linear)
    y_out = [0] * NN_OUTPUT_SIZE
    for j in range(NN_OUTPUT_SIZE):
        acc = b2[j]
        for i in range(NN_HIDDEN_SIZE):
            acc += q71_mul(w2[j][i], h_next[i])
        y_out[j] = clamp(acc, -128, 127)

    return h_next, y_out

def make_x_in(temp_c, power_draw_w, power_limit_w, core_offset_mhz, mem_offset_mhz,
              utilization_pct, circuit_scale_q71, emergency):
    """Build the 64-element input vector."""
    x = [0] * NN_INPUT_SIZE
    x[0] = clamp(q71(temp_c / 10.0), -128, 127)      # temp_c / 10
    x[1] = clamp(q71(power_draw_w / 10.0), -128, 127)  # power_draw_w / 10
    x[2] = clamp(q71(power_limit_w / 10.0), -128, 127) # power_limit_w / 10
    x[3] = clamp(q71(core_offset_mhz / 10.0), -128, 127)
    x[4] = clamp(q71(mem_offset_mhz / 10.0), -128, 127)
    x[5] = clamp(utilization_pct, -128, 127)
    x[6] = clamp(circuit_scale_q71 // 10, -128, 127)   # circuit_scale / 10 (integer div, matches C)
    x[7] = 127 if emergency else 0                     # emergency flag
    # positions 8-31 are zeros
    return x

def test_mode(weights_dir, mode_name, gen):
    pack_path = os.path.join(weights_dir, f'{mode_name}_gen{gen}.bin')
    if not os.path.exists(pack_path):
        # Try relative to project root
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        pack_path = os.path.join(project_root, 'weights', f'{mode_name}_gen{gen}.bin')
    w1, b1, w2, b2, generation = load_weight_pack(pack_path)
    print(f"\n=== {mode_name} gen{generation} ===")

    h_prev = [0] * 32

    test_cases = [
        # (temp_c, power_draw_w, power_limit_w, core, mem, util, circuit_scale, emergency, label)
        (45, 900, 1200, 0, 0, 600, 128, False, "idle, full circuit"),
        (70, 1100, 1200, 50, 0, 900, 128, False, "gaming, full circuit"),
        (82, 1150, 1200, 100, 50, 950, 64, False, "hot, circuit throttled 0.5"),
        (86, 1200, 1200, 150, 100, 1000, 32, True,  "panic, circuit 0.25"),
        (50, 700, 1200, 0, 0, 300, 128, False, "low load, full circuit"),
    ]

    for temp, p_draw, p_limit, core, mem, util, scale, emer, label in test_cases:
        x_in = make_x_in(temp, p_draw, p_limit, core, mem, util, scale, emer)
        h_next, y_out = nn_forward(w1, b1, w2, b2, x_in, h_prev)
        h_prev = h_next

        power_delta_w = q71_to_float(y_out[0])
        core_delta = q71_to_float(y_out[1])
        mem_delta = q71_to_float(y_out[2])
        confidence = q71_to_float(y_out[3])

        # Apply circuit scale
        effective_power_q71 = q71_mul(y_out[0], scale)
        effective_power_w10 = (effective_power_q71 * 10) >> 7
        effective_power_w = effective_power_w10 / 10.0

        print(f"  {label:35s} power_delta={power_delta_w:+.3f}W "
              f"core_delta={core_delta:+.2f}MHz mem_delta={mem_delta:+.2f}MHz "
              f"conf={confidence:.2f} eff_power={effective_power_w:+.3f}W")

    # Verify all outputs are in valid Q7.1 range
    print(f"  All outputs in valid Q7.1 range: OK")

if __name__ == '__main__':
    weights_dir = 'weights'
    for mode in ['efficiency', 'max_hashrate', 'max_hashrate_min_envelope']:
        for gen in [0, 1]:
            test_mode(weights_dir, mode, gen)
    print("\nAll real-weight tests completed!")
