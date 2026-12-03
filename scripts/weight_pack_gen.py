#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
# weight_pack_gen.py - Generate INT8 Q7.1 weight packs for eBPF miner governor
#
# Produces three tuning modes:
#   MODE_EFFICIENCY (0)            - maximize TH/W (minimize power for given hashrate)
#   MODE_MAX_HASHRATE (1)          - maximize TH/s regardless of power
#   MODE_MAX_HASHRATE_MIN_ENVELOPE (2) - best TH/W within a power budget envelope
#
# Architecture: INT8 recurrent NN: 64 -> 64 -> 4
#   Layer 1: 96 inputs (64 features + 32 recurrent) -> 64 hidden
#   Layer 2: 64 hidden -> 4 outputs
#   Fixed-point Q7.1: raw / 128.0
#   Activation: ReLU on hidden layer, tanh-like clamp on outputs
#
# Output: binary weight_pack blob per mode + gen files for double-buffered hot-swap
#
# stdlib only - no numpy

import struct, json, os, math
from pathlib import Path

NN_INPUT_SIZE = 64
NN_HIDDEN_SIZE = 64
NN_OUTPUT_SIZE = 4
Q71_SCALE = 128.0

# Layer 1 weight matrix: [96 x 64] = 6144 INT8
#   [0-63] = 64 input features
#   [64-95] = 32 recurrent state
W1_SHAPE = (NN_INPUT_SIZE + 32, NN_HIDDEN_SIZE)
B1_SHAPE = (NN_HIDDEN_SIZE,)
# Layer 2 weight matrix: [64 x 4] = 256 INT8
W2_SHAPE = (NN_HIDDEN_SIZE, NN_OUTPUT_SIZE)
B2_SHAPE = (NN_OUTPUT_SIZE,)

def q71(x):
    """Convert float to Q7.1 int8 (-128..127)."""
    v = int(round(x * Q71_SCALE))
    return max(-128, min(127, v))

def q71_to_float(raw):
    return raw / Q71_SCALE

def clamp_int8(v):
    return max(-128, min(127, v))

def make_weight_pack(mode, generation):
    """Generate a weight pack for the given tuning mode.

    mode: MODE_EFFICIENCY=0, MODE_MAX_HASHRATE=1,
          MODE_MAX_HASHRATE_MIN_ENVELOPE=2
    """
    random = __import__('random').Random(generation * 1000 + mode)

    w1 = [[0]*NN_HIDDEN_SIZE for _ in range(NN_INPUT_SIZE + 32)]
    b1 = [0]*NN_HIDDEN_SIZE
    w2 = [[0]*NN_OUTPUT_SIZE for _ in range(NN_HIDDEN_SIZE)]
    b2 = [0]*NN_OUTPUT_SIZE

    # Tuning parameters per mode
    if mode == 0:  # EFFICIENCY: minimize power, favor moderate clocks
        power_lr = 0.08    # conservative power adjustments
        core_lr = 0.10
        mem_lr = 0.10
        temp_pressure = 1.0
        circuit_scale_weight = 1.0
    elif mode == 1:  # MAX_HASHRATE: maximize raw hashrate
        power_lr = 0.15    # aggressive power scaling
        core_lr = 0.20
        mem_lr = 0.15
        temp_pressure = 0.5
        circuit_scale_weight = 0.5
    else:  # MODE_MAX_HASHRATE_MIN_ENVELOPE: best TH/W within power budget
        power_lr = 0.10
        core_lr = 0.12
        mem_lr = 0.10
        temp_pressure = 1.5
        circuit_scale_weight = 1.25

    # Layer 1: input -> hidden (ReLU)
    # Hidden neurons specialize:
    #   h[0-15]  : temperature response (lower power when hot)
    #   h[16-31] : power draw response (reduce when drawing too much)
    #   h[32-47] : circuit scale response (back off when circuit constrained)
    #   h[48-63] : utilization response (boost when underutilized)
    for i in range(NN_INPUT_SIZE + 32):
        for h in range(NN_HIDDEN_SIZE):
            w = 0.0
            if i == 0:  # temp_c / 10
                w = -temp_pressure * 0.8 if h < 16 else 0.0
            elif i == 1:  # power_draw_w / 10
                w = -temp_pressure * 0.6 if h < 16 else (-0.3 if h < 32 else 0.0)
            elif i == 2:  # power_limit_w / 10
                w = power_lr * 0.5 if h < 16 else (power_lr * 0.3 if h < 32 else 0.0)
            elif i == 3:  # core_offset
                w = core_lr * 0.6 if h < 48 else 0.0
            elif i == 4:  # mem_offset
                w = mem_lr * 0.4 if h < 48 else 0.0
            elif i == 5:  # utilization
                w = 0.5 if h >= 48 else 0.0
            elif i == 6:  # circuit_scale / 10
                w = -circuit_scale_weight * 0.8 if h < 32 else 0.0
            elif i == 7:  # emergency
                w = -1.0 if h < 16 else 0.0
            elif 64 <= i < 96:  # recurrent state h_prev
                w = 0.3 if h == (i - 64) % NN_HIDDEN_SIZE else 0.05
            else:
                w = random.uniform(-0.1, 0.1)
            w1[i][h] = clamp_int8(q71(w))

    # Layer 1 biases
    for h in range(NN_HIDDEN_SIZE):
        if h < 16:      # temp response
            b1[h] = clamp_int8(q71(-20.0))
        elif h < 32:    # power response
            b1[h] = clamp_int8(q71(-10.0))
        elif h < 48:    # circuit response
            b1[h] = clamp_int8(q71(-5.0))
        else:           # utilization response
            b1[h] = clamp_int8(q71(15.0))

    # Layer 2: hidden -> output (no activation, clamped)
    for j in range(NN_OUTPUT_SIZE):
        for h in range(NN_HIDDEN_SIZE):
            w = 0.0
            if j == 0:  # power_delta_w
                w = power_lr * (1.0 if h < 16 else 0.5 if h < 32 else -0.3)
            elif j == 1:  # core_delta_mhz
                w = core_lr * (0.8 if h >= 48 else 0.4)
            elif j == 2:  # mem_delta_mhz
                w = mem_lr * (0.6 if h >= 48 else 0.3)
            else:  # confidence
                w = 0.5 if h >= 48 else -0.2
            w2[h][j] = clamp_int8(q71(w))

    # Layer 2 biases
    b2[0] = clamp_int8(q71(0.0))   # power_delta bias
    b2[1] = clamp_int8(q71(5.0))   # core_delta bias (slight positive)
    b2[2] = clamp_int8(q71(5.0))   # mem_delta bias
    b2[3] = clamp_int8(q71(60.0))  # confidence baseline

    return w1, b1, w2, b2

def serialize_weight_pack(w1, b1, w2, b2, generation):
    """Serialize weight pack to binary blob."""
    buf = bytearray()
    # w1: 96 x 64 = 6144 bytes
    for i in range(NN_INPUT_SIZE + 32):
        for h in range(NN_HIDDEN_SIZE):
            buf.append(w1[i][h] & 0xFF)
    # b1: 64 bytes
    for h in range(NN_HIDDEN_SIZE):
        buf.append(b1[h] & 0xFF)
    # w2: 64 x 4 = 256 bytes
    for h in range(NN_HIDDEN_SIZE):
        for j in range(NN_OUTPUT_SIZE):
            buf.append(w2[h][j] & 0xFF)
    # b2: 4 bytes
    for j in range(NN_OUTPUT_SIZE):
        buf.append(b2[j] & 0xFF)
    # generation: 4 bytes (little-endian u32)
    buf += struct.pack('<I', generation)
    # pad: 4 bytes
    buf += struct.pack('<I', 0)
    return bytes(buf)

def main():
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('./weights')
    outdir.mkdir(parents=True, exist_ok=True)

    modes = {
        0: 'efficiency',
        1: 'max_hashrate',
        2: 'max_hashrate_min_envelope',
    }

    manifest = {
        'format': 'q71_int8',
        'nn': {'input': NN_INPUT_SIZE, 'hidden': NN_HIDDEN_SIZE, 'output': NN_OUTPUT_SIZE},
        'modes': modes,
        'packs': {},
    }

    for mode, name in modes.items():
        for gen in [0, 1]:
            w1, b1, w2, b2 = make_weight_pack(mode, gen)
            blob = serialize_weight_pack(w1, b1, w2, b2, gen)
            fname = outdir / f'{name}_gen{gen}.bin'
            fname.write_bytes(blob)
            manifest['packs'][f'{name}_gen{gen}'] = f'{name}_gen{gen}.bin'
            print(f'wrote {fname} ({len(blob)} bytes)')

    manifest_path = outdir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f'wrote {manifest_path}')

if __name__ == '__main__':
    import sys
    main()
