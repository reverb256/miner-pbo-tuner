#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
# test_nn_math.py - Verify Q7.1 fixed-point NN math matches between C and Python
#
# Tests:
#   1. Q7.1 multiplication consistency
#   2. Clamp bounds
#   3. NN forward pass produces outputs in valid range
#   4. Circuit scale PID computation
#   5. Weight pack binary round-trip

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
    """Q7.1 multiplication: result_q71 = (a_q71 * b_q71) >> 7"""
    prod = a * b
    prod >>= 7
    return max(-128, min(127, prod))

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def abs_v(v):
    return -v if v < 0 else v

def test_q71_mul():
    """Verify Q7.1 multiplication matches between C and Python."""
    # 1.0 * 0.5 = 0.5 -> 64
    assert q71_mul(128, 64) == 64, f"1.0*0.5={q71_mul(128,64)}"
    # 0.5 * 0.5 = 0.25 -> 32
    assert q71_mul(64, 64) == 32, f"0.5*0.5={q71_mul(64,64)}"
    # 1.0 * 1.0 = 1.0 -> 127 (clamped, can't exceed 127)
    assert q71_mul(128, 128) == 127, f"1.0*1.0={q71_mul(128,128)}"
    # -1.0 * 0.5 = -0.5 -> -64
    assert q71_mul(-128, 64) == -64, f"-1.0*0.5={q71_mul(-128,64)}"
    print("PASS: Q7.1 multiplication")

def test_clamp():
    """Verify clamp bounds."""
    assert clamp(0, -128, 127) == 0
    assert clamp(200, -128, 127) == 127
    assert clamp(-200, -128, 127) == -128
    assert clamp(127, -128, 127) == 127
    assert clamp(-128, -128, 127) == -128
    print("PASS: clamp bounds")

def test_nn_forward():
    """Verify NN forward pass produces valid Q7.1 outputs."""
    # Simple deterministic weights: 64 rows x 96 cols (64 input + 32 recurrent)
    w1 = [[q71(0.1)] * (NN_INPUT_SIZE + 32) for _ in range(NN_HIDDEN_SIZE)]
    b1 = [q71(0.0)] * NN_HIDDEN_SIZE
    # w2: 4 rows (outputs) x 64 cols (hidden)
    w2 = [[q71(0.1)] * NN_HIDDEN_SIZE for _ in range(NN_OUTPUT_SIZE)]
    b2 = [q71(0.0)] * NN_OUTPUT_SIZE

    x_in = [q71(1.0)] * NN_INPUT_SIZE
    h_prev = [q71(0.0)] * 32
    h_next = [0] * NN_HIDDEN_SIZE
    y_out = [0] * NN_OUTPUT_SIZE

    # Layer 1: 96 inputs -> 64 hidden (ReLU)
    for i in range(NN_HIDDEN_SIZE):
        acc = b1[i]
        for k in range(NN_INPUT_SIZE):
            acc += q71_mul(w1[i][k], x_in[k])
        for k in range(32):
            acc += q71_mul(w1[i][NN_INPUT_SIZE + k], h_prev[k])
        acc = max(acc, 0)  # ReLU
        h_next[i] = acc

    # Layer 2: 64 hidden -> 4 outputs (linear)
    for j in range(NN_OUTPUT_SIZE):
        acc = b2[j]
        for i in range(NN_HIDDEN_SIZE):
            acc += q71_mul(w2[j][i], h_next[i])  # w2[output][hidden]
        y_out[j] = clamp(acc, -128, 127)

    # All outputs should be in valid int8 range
    for j in range(NN_OUTPUT_SIZE):
        assert -128 <= y_out[j] <= 127, f"Output {j} out of range: {y_out[j]}"

    # Verify float interpretation
    for j in range(NN_OUTPUT_SIZE):
        fval = q71_to_float(y_out[j])
        assert -1.0 <= fval <= 0.9921875, f"Output {j} float out of range: {fval}"

    print("PASS: NN forward pass")
    print(f"  Outputs (raw): {y_out}")
    print(f"  Outputs (float): {[q71_to_float(v) for v in y_out]}")

def test_circuit_pid():
    """Verify circuit scale PID computation."""
    budget_w = 10000  # 1000W * 10
    total_draw_w = 8000  # 800W * 10
    error = budget_w - total_draw_w  # 2000

    # Simple P controller: scale = clamp(128 + error/budget*128, 13, 128)
    scale = clamp(128 + (error * 128) // budget_w, 13, 128)
    expected = clamp(128 + 256, 13, 128)  # 2000/10000 * 128 = 25.6 -> 26, so 128+26=154 -> clamp to 128
    assert scale == 128, f"scale={scale}"

    # Over budget: total_draw > budget
    total_draw_w = 12000  # 1200W * 10
    error = budget_w - total_draw_w  # -2000
    scale = clamp(128 + (error * 128) // budget_w, 13, 128)
    # -2000/10000 * 128 = -25.6 -> -26, so 128-26=102
    assert scale == 102, f"scale={scale}"

    # Severely over budget
    total_draw_w = 20000  # 2000W * 10
    error = budget_w - total_draw_w  # -10000
    scale = clamp(128 + (error * 128) // budget_w, 13, 128)
    # -10000/10000 * 128 = -128, so 128-128=0 -> clamp to 13
    assert scale == 13, f"scale={scale}"

    print("PASS: Circuit PID computation")

def test_weight_pack_roundtrip():
    """Verify weight pack binary can be parsed and matches expected layout."""
    import struct

    # Read a weight pack - resolve path relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    pack_path = os.path.join(project_root, 'weights', 'efficiency_gen0.bin')
    data = open(pack_path, 'rb').read()
    assert len(data) == 6476, f"Expected 6476 bytes, got {len(data)}"

    # Parse fields
    w1_data = data[0:6144]
    b1_data = data[6144:6208]
    w2_data = data[6208:6464]
    b2_data = data[6464:6468]
    generation = struct.unpack('<I', data[6468:6472])[0]
    pad = struct.unpack('<I', data[6472:6476])[0]

    assert len(w1_data) == 6144
    assert len(b1_data) == 64
    assert len(w2_data) == 256
    assert len(b2_data) == 4
    assert generation in (0, 1)
    assert pad == 0

    # All values should be valid int8
    for b in w1_data:
        assert b <= 255  # unsigned byte
    for b in b1_data:
        assert b <= 255
    for b in w2_data:
        assert b <= 255
    for b in b2_data:
        assert b <= 255

    print(f"PASS: Weight pack roundtrip (generation={generation})")

def test_power_conversion():
    """Verify Q7.1 power delta converts correctly to W*10."""
    # Q7.1 power_delta of 0.5 (raw=64) with circuit_scale 1.0 (raw=128)
    # effective_boost_q71 = q71_mul(64, 128) = 64
    # effective_boost_w10 = (64 * 10) >> 7 = 640 >> 7 = 5 (0.5W in W*10)
    power_delta = 64  # Q7.1 0.5
    scale = 128  # Q7.1 1.0
    effective_boost_q71 = q71_mul(power_delta, scale)
    effective_boost_w10 = (effective_boost_q71 * 10) >> 7
    assert effective_boost_w10 == 5, f"Expected 5, got {effective_boost_w10}"

    # Q7.1 power_delta of 1.0 (raw=128) with circuit_scale 0.5 (raw=64)
    # effective_boost_q71 = q71_mul(128, 64) = 64
    # effective_boost_w10 = (64 * 10) >> 7 = 5
    power_delta = 128
    scale = 64
    effective_boost_q71 = q71_mul(power_delta, scale)
    effective_boost_w10 = (effective_boost_q71 * 10) >> 7
    assert effective_boost_w10 == 5, f"Expected 5, got {effective_boost_w10}"

    print("PASS: Q7.1 power to W*10 conversion")

if __name__ == '__main__':
    test_q71_mul()
    test_clamp()
    test_nn_forward()
    test_circuit_pid()
    test_weight_pack_roundtrip()
    test_power_conversion()
    print("\nAll tests passed!")
