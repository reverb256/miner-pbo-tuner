#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
# weight_pack_gen.py - Generate INT8 Q7.1 weight packs for eBPF miner governor
#
# Produces three tuning modes with deterministic weights:
#   MODE_EFFICIENCY (0)            - maximize TH/W (reduce power + clocks)
#   MODE_MAX_HASHRATE (1)          - maximize TH/s (increase power + clocks)
#   MODE_MAX_HASHRATE_MIN_ENVELOPE (2) - best TH/W within power budget (slight reduction)
#
# Architecture: INT8 recurrent NN: 64 -> 64 -> 5
#   Layer 1: 96 inputs (64 features + 32 recurrent) -> 64 hidden (ReLU)
#   Layer 2: 64 hidden -> 5 outputs (linear, clamped)
#   Fixed-point Q7.1: raw / 128.0
#
# Outputs:
#   [0] power_delta_w         (Q7.1 W)
#   [1] core_clock_delta_mhz  (Q7.1 MHz)
#   [2] mem_clock_delta_mhz   (Q7.1 MHz)
#   [3] fan_speed_delta_pct   (Q7.1 %)
#   [4] confidence            (0-127)
#
# Deterministic weights: no random seed needed. Each mode produces identical
# packs across generations (gen0/gen1 are for hot-swap, not training).
#
# stdlib only - no numpy

import struct, json, os
from pathlib import Path

NN_INPUT_SIZE = 64
NN_HIDDEN_SIZE = 64
NN_OUTPUT_SIZE = 5
Q71_SCALE = 128.0

# Layer 1 weight matrix: [96 x 64] = 6144 INT8
#   [0-63] = 64 input features
#   [64-95] = 32 recurrent state
W1_ROWS = NN_INPUT_SIZE + 32
W1_COLS = NN_HIDDEN_SIZE
# Layer 2 weight matrix: [64 x 5] = 320 INT8
W2_ROWS = NN_HIDDEN_SIZE
W2_COLS = NN_OUTPUT_SIZE

def q71(x):
    """Convert float to Q7.1 int8 (-128..127)."""
    v = int(round(x * Q71_SCALE))
    return max(-128, min(127, v))

def q71_to_float(raw):
    return raw / Q71_SCALE

def clamp_int8(v):
    return max(-128, min(127, v))

def make_weight_pack(mode, generation):
    """
    Generate a weight pack for the given tuning mode.

    mode: MODE_EFFICIENCY=0, MODE_MAX_HASHRATE=1,
          MODE_MAX_HASHRATE_MIN_ENVELOPE=2
    """
    w1 = [[0] * W1_COLS for _ in range(W1_ROWS)]
    b1 = [0] * W1_COLS
    w2 = [[0] * W2_COLS for _ in range(W2_ROWS)]
    b2 = [0] * W2_COLS

    # =======================================================================
    # Layer 1: input -> hidden (ReLU activation)
    #
    # Hidden neuron specialization:
    #   h[0-7]   : temperature response (higher temp → higher activation)
    #   h[8-15]  : power draw response (higher power → higher activation)
    #   h[16-23] : circuit scale response (lower scale → higher activation)
    #   h[24-31] : utilization response (lower util → higher activation)
    #   h[32-63] : pass-through recurrent state (identity-ish)
    # =======================================================================

    for h in range(W1_COLS):
        for i in range(W1_ROWS):
            w = 0.0

            if i == 0:  # x[0] = temp_c / 10
                if h < 8:
                    w = 0.5   # temp response: hotter → more activation
            elif i == 1:  # x[1] = power_draw_w / 10
                if 8 <= h < 16:
                    w = 0.5   # power response: more draw → more activation
            elif i == 2:  # x[2] = power_limit_w / 10
                if 8 <= h < 16:
                    w = 0.3   # power limit context
            elif i == 3:  # x[3] = core_offset_mhz / 10
                if 32 <= h < 64:
                    w = 0.1   # recurrent pass-through
            elif i == 4:  # x[4] = mem_offset_mhz / 10
                if 32 <= h < 64:
                    w = 0.1   # recurrent pass-through
            elif i == 5:  # x[5] = utilization_pct
                if 24 <= h < 32:
                    w = -0.5  # util response: lower util → more activation (negative weight)
            elif i == 6:  # x[6] = circuit_scale / 10
                if 16 <= h < 24:
                    w = -1.0  # circuit response: lower scale → more activation (negative weight)
            elif i == 7:  # x[7] = emergency flag (0 or 127)
                if h < 8:
                    w = -1.0  # emergency: suppress temp response
            elif 64 <= i < 96:  # recurrent state h_prev
                if h == (i - 64) % W1_COLS:
                    w = 0.5   # identity pass-through for recurrent state
                else:
                    w = 0.05  # weak cross-coupling
            # else: i == 8-63 (unused inputs 8-31, recurrent 32-63): w = 0

            w1[i][h] = clamp_int8(q71(w))

    # Layer 1 biases: set activation thresholds
    for h in range(W1_COLS):
        if h < 8:
            # Temp response: activate when temp > ~50°C (x[0] > 5)
            # acc = b1 + w1[0][h] * x[0] = b1 + 0.5 * x[0]
            # At x[0]=5: acc = b1 + 2.5. Want ReLU ≈ 0 at 50°C, positive above.
            b1[h] = clamp_int8(q71(-2.5))   # threshold at ~50°C
        elif 8 <= h < 16:
            # Power response: activate when power > ~150W (x[1] > 15)
            # acc = b1 + 0.5 * x[1]. At x[1]=15: acc = b1 + 7.5
            b1[h] = clamp_int8(q71(-7.5))   # threshold at ~150W
        elif 16 <= h < 24:
            # Circuit response: activate when scale < 1.0 (x[6] < 12)
            # acc = b1 + (-1.0) * x[6]. At x[6]=12: acc = b1 - 12
            # Want activation when scale < 1.0: acc > 0 when x[6] < 12
            # b1 - x[6] > 0 when x[6] < b1. So b1 = 12 → activate when scale < 12/10 = 1.2
            b1[h] = clamp_int8(q71(12.0))   # activate when circuit constrained
        elif 24 <= h < 32:
            # Utilization response: activate when util < 50% (x[5] < 50)
            # acc = b1 + (-0.5) * x[5]. At x[5]=50: acc = b1 - 25
            b1[h] = clamp_int8(q71(25.0))   # activate when underutilized
        else:
            # Recurrent pass-through: no bias
            b1[h] = 0

    # =======================================================================
    # Layer 2: hidden -> output (linear, clamped)
    #
    # Output [0]: power_delta_w         (Q7.1 W)
    # Output [1]: core_clock_delta_mhz  (Q7.1 MHz)
    # Output [2]: mem_clock_delta_mhz   (Q7.1 MHz)
    # Output [3]: fan_speed_delta_pct   (Q7.1 %)
    # Output [4]: confidence            (0-127)
    # =======================================================================

    if mode == 0:  # EFFICIENCY: reduce power + clocks for TH/W
        # Base power reduction
        b2[0] = clamp_int8(q71(-0.25))   # -0.25W base
        # Temp response: hotter -> reduce power + clocks, increase fan
        for h in range(8):
            w2[h][0] = clamp_int8(q71(-0.15))  # reduce power
            w2[h][1] = clamp_int8(q71(-0.05))  # reduce core clock
            w2[h][2] = clamp_int8(q71(-0.05))  # reduce mem clock
            w2[h][3] = clamp_int8(q71(0.20))   # increase fan speed
        # Power response: higher draw -> more reduction
        for h in range(8, 16):
            w2[h][0] = clamp_int8(q71(-0.10))
            w2[h][3] = clamp_int8(q71(0.10))   # increase fan when drawing more
        # Circuit response: constrained circuit -> reduce more
        for h in range(16, 24):
            w2[h][0] = clamp_int8(q71(-0.20))
        # Utilization response: underutilized -> less reduction
        for h in range(24, 32):
            w2[h][0] = clamp_int8(q71(0.10))
            w2[h][1] = clamp_int8(q71(0.05))   # slight core boost
            w2[h][2] = clamp_int8(q71(0.05))   # slight mem boost

    elif mode == 1:  # MAX_HASHRATE: increase power + clocks for max TH/s
        b2[0] = clamp_int8(q71(0.50))    # +0.5W base (aggressive power seeking)
        for h in range(8):
            w2[h][0] = clamp_int8(q71(0.15))   # hot -> still boost power (thermal back-off weaker)
            w2[h][1] = clamp_int8(q71(0.08))   # hot -> boost core clock
            w2[h][2] = clamp_int8(q71(0.08))   # hot -> boost mem clock
        for h in range(8, 16):
            w2[h][0] = clamp_int8(q71(0.10))   # high power -> push even more toward cap
            w2[h][3] = clamp_int8(q71(0.20))   # increase fan at high power
        for h in range(16, 24):
            w2[h][0] = clamp_int8(q71(0.20))   # circuit constrained -> boost less
        for h in range(24, 32):
            w2[h][0] = clamp_int8(q71(0.05))   # underutilized -> boost more
            w2[h][1] = clamp_int8(q71(0.15))   # underutilized -> boost core clock
            w2[h][2] = clamp_int8(q71(0.15))   # underutilized -> boost mem clock

    else:  # MODE_MAX_HASHRATE_MIN_ENVELOPE: slight reduction within budget
        b2[0] = clamp_int8(q71(-0.10))   # -0.1W base
        for h in range(8):
            w2[h][0] = clamp_int8(q71(-0.08))
            w2[h][1] = clamp_int8(q71(-0.03))  # slight core reduction when hot
            w2[h][2] = clamp_int8(q71(-0.03))  # slight mem reduction when hot
            w2[h][3] = clamp_int8(q71(0.10))   # increase fan when hot
        for h in range(8, 16):
            w2[h][0] = clamp_int8(q71(-0.05))
        for h in range(16, 24):
            w2[h][0] = clamp_int8(q71(-0.10))
        for h in range(24, 32):
            w2[h][0] = clamp_int8(q71(0.05))
            w2[h][1] = clamp_int8(q71(0.03))
            w2[h][2] = clamp_int8(q71(0.03))

    # Fan speed baseline: always have some fan
    b2[3] = clamp_int8(q71(0.0))   # no fan delta by default

    # Confidence: baseline
    b2[4] = clamp_int8(q71(60.0))   # baseline confidence
    for h in range(24, 32):
        w2[h][4] = clamp_int8(q71(0.5))

    return w1, b1, w2, b2

def serialize_weight_pack(w1, b1, w2, b2, generation):
    """Serialize weight pack to binary blob.
    
    Serialization order matches C access pattern:
      w1: row-major [hidden_row=64][input_col=96]  -> C accesses w1[hidden][input]
      w2: row-major [output_row=5][hidden_col=64]  -> C accesses w2[output][hidden]
    """
    buf = bytearray()
    # w1: 64 x 96 = 6144 bytes (row-major: w1[hidden_row][input_col])
    for h in range(W1_COLS):       # hidden row
        for i in range(W1_ROWS):   # input col
            buf.append(w1[i][h] & 0xFF)
    # b1: 64 bytes
    for h in range(W1_COLS):
        buf.append(b1[h] & 0xFF)
    # w2: 5 x 64 = 320 bytes (row-major: w2[output_row][hidden_col])
    for j in range(W2_COLS):       # output row
        for h in range(W2_ROWS):   # hidden col
            buf.append(w2[h][j] & 0xFF)
    # b2: 5 bytes
    for j in range(W2_COLS):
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
