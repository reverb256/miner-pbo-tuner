// SPDX-License-Identifier: GPL-2.0
// Shared structures for eBPF miner governor
// Userspace and eBPF agree on this layout

#ifndef __BPF_JEV_MINER_COMMON_H__
#define __BPF_JEV_MINER_COMMON_H__

#include <stdint.h>

// Fixed-point Q7.1: raw / 128.0
#define Q71_ONE       128
#define Q71_HALF       64
#define Q71_MIN      -128
#define Q71_MAX       127

// Tuning modes for weight pack generation
#define MODE_EFFICIENCY                 0   // maximize TH/W (minimize power for given hashrate)
#define MODE_MAX_HASHRATE               1   // maximize TH/s regardless of power
#define MODE_MAX_HASHRATE_MIN_ENVELOPE  2   // best TH/W within a power budget envelope

#define CIRCUIT_SCALE_ONE  128
#define CIRCUIT_SCALE_MIN   13

#define POWER_MIN_W     75
#define POWER_MAX_W     350

#define CORE_OFFSET_MIN  -200
#define CORE_OFFSET_MAX   200
#define MEM_OFFSET_MIN    -400
#define MEM_OFFSET_MAX    400

#define PANIC_TEMP_C     85
#define RECOVERY_TEMP_C  80
#define DEADBAND_C        2

#define MAX_GPUS           8
#define MAX_CIRCUITS       4
#define NN_INPUT_SIZE      64
#define NN_HIDDEN_SIZE     64
#define NN_OUTPUT_SIZE     5

struct gpu_state {
    __s32 temp_c;
    __s32 power_draw_w;
    __s32 power_limit_w;
    __s32 core_offset_mhz;
    __s32 mem_offset_mhz;
    __s32 utilization_pct;
    __s32 fan_speed_pct;          // current fan speed percent
    __u64 last_update_ns;
    __u8  emergency;
    __u8  pad[3];
};

struct circuit_budget {
    __s32 budget_w;
    __s32 total_draw_w;
    __s32 scale_q71;
    __u32 member_count;
};

struct weight_pack {
    __s8 w1[NN_INPUT_SIZE * NN_HIDDEN_SIZE + NN_HIDDEN_SIZE * 32];  // 64*64 + 64*32 = 6144 (input + recurrent)
    __s8 b1[NN_HIDDEN_SIZE];                                         // 64
    __s8 w2[NN_HIDDEN_SIZE * NN_OUTPUT_SIZE];                        // 64*5 = 320
    __s8 b2[NN_OUTPUT_SIZE];                                         // 5
    __u32 generation;
    __u32 pad;
};

struct event {
    __u64 ts_ns;
    __u32 gpu_index;
    __u32 circuit_id;
    __s32 temp_c;
    __s32 power_draw_w;
    __s32 power_limit_w;
    __s32 core_offset_mhz;
    __s32 mem_offset_mhz;
    __s32 fan_speed_pct;
    __s32 circuit_scale_q71;
    __s32 nn_power_delta_w;
    __s32 nn_core_delta_mhz;
    __s32 nn_mem_delta_mhz;
    __s32 nn_fan_delta_pct;
    __u8  emergency;
    __u8  circuit_limited;
    __u8  pad[2];
};

#endif
