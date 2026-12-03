// SPDX-License-Identifier: GPL-2.0
// warden.c - Userspace actuator for eBPF miner governor
//
// Full PBO control: power limit + core clock + memory clock + fan speed
//
// Responsibilities:
//   1. Read NVML telemetry and post to eBPF map
//   2. Read circuit_scale from eBPF map
//   3. Apply NVML power/clock/fan changes scaled by circuit_scale
//   4. Manage weight hot-swap (double-buffered)
//   5. Read ringbuf telemetry for HUD
//
// Usage: ./warden [--dry-run]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <signal.h>
#include <errno.h>
#include <time.h>
#include <getopt.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>

#include "../bpf/ebpf_miner_jev_common.h"

/* Minimal NVML declarations (avoid including nvml.h which breaks bpf_obj_get) */
typedef void* nvmlDevice_t;
typedef int nvmlReturn_t;
typedef int nvmlTemperatureSensors_t;
typedef struct { unsigned int gpu; unsigned int memory; } nvmlUtilization_t;

#define NVML_SUCCESS 0
#define NVML_TEMPERATURE_GPU 0

typedef nvmlReturn_t (*nvmlInit_t)(void);
typedef nvmlReturn_t (*nvmlShutdown_t)(void);
typedef nvmlReturn_t (*nvmlDeviceGetCount_t)(unsigned int *);
typedef nvmlReturn_t (*nvmlDeviceGetHandleByIndex_t)(unsigned int, nvmlDevice_t *);
typedef nvmlReturn_t (*nvmlDeviceGetName_t)(nvmlDevice_t, char *, unsigned int);
typedef nvmlReturn_t (*nvmlDeviceGetTemperature_t)(nvmlDevice_t, nvmlTemperatureSensors_t, unsigned int *);
typedef nvmlReturn_t (*nvmlDeviceGetPowerUsage_t)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*nvmlDeviceGetPowerManagementLimit_t)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*nvmlDeviceSetPowerManagementLimit_t)(nvmlDevice_t, unsigned int);
typedef nvmlReturn_t (*nvmlDeviceSetGpcClkVfOffset_t)(nvmlDevice_t, int);
typedef nvmlReturn_t (*nvmlDeviceSetMemClkVfOffset_t)(nvmlDevice_t, int);
typedef nvmlReturn_t (*nvmlDeviceGetUtilizationRates_t)(nvmlDevice_t, nvmlUtilization_t *);
typedef nvmlReturn_t (*nvmlDeviceGetFanSpeed_t)(nvmlDevice_t, unsigned int *);
typedef nvmlReturn_t (*nvmlDeviceSetFanSpeed_v2_t)(nvmlDevice_t, unsigned int, unsigned int);
typedef const char *(*nvmlErrorString_t)(nvmlReturn_t);

/* Actual NVML function declarations (linked against -lnvidia-ml) */
extern nvmlReturn_t nvmlInit(void);
extern nvmlReturn_t nvmlShutdown(void);
extern nvmlReturn_t nvmlDeviceGetCount(unsigned int *);
extern nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int, nvmlDevice_t *);
extern nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t, char *, unsigned int);
extern nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t, nvmlTemperatureSensors_t, unsigned int *);
extern nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t, unsigned int *);
extern nvmlReturn_t nvmlDeviceGetPowerManagementLimit(nvmlDevice_t, unsigned int *);
extern nvmlReturn_t nvmlDeviceSetPowerManagementLimit(nvmlDevice_t, unsigned int);
extern nvmlReturn_t nvmlDeviceSetGpcClkVfOffset(nvmlDevice_t, int);
extern nvmlReturn_t nvmlDeviceSetMemClkVfOffset(nvmlDevice_t, int);
extern nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t, nvmlUtilization_t *);
extern nvmlReturn_t nvmlDeviceGetFanSpeed(nvmlDevice_t, unsigned int *);
extern nvmlReturn_t nvmlDeviceSetFanSpeed_v2(nvmlDevice_t, unsigned int, unsigned int);
extern const char *nvmlErrorString(nvmlReturn_t);

static nvmlDevice_t devices[MAX_GPUS];
static int device_count = 0;
static int gpu_to_circuit[MAX_GPUS];
static __u32 active_gen = 0;
static int dry_run = 0;

/* Fixed-point INT8 helpers (Q7.1: raw / 128.0) -- duplicated from eBPF */
static __s32 q71_mul(__s32 a, __s32 b) {
    __s64 prod = (__s64)a * (__s64)b;
    prod >>= 7;
    if (prod > 127) prod = 127;
    if (prod < -128) prod = -128;
    return (__s32)prod;
}

static __s32 clamp_s32(__s32 v, __s32 lo, __s32 hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static __s32 abs_s32(__s32 v) {
    return v < 0 ? -v : v;
}

#define NS_PER_S 1000000000ULL

static volatile sig_atomic_t running = 1;

static void sig_handler(int sig) {
    (void)sig;
    running = 0;
}

/* eBPF map fds */
static int gpu_state_map_fd;
static int circuit_map_fd;
static int weights_map_fd;
static int gpu_circuit_map_fd;
static int active_gen_map_fd;

/* Circuit budgets (shared across hosts via broker in future) */
static __s32 circuit_budget_w[MAX_CIRCUITS] = {10000, 10000, 10000, 10000}; // W*10
static int num_circuits = 1;

/* Per-GPU max power cap (W*10). Override per-GPU via env MAX_POWER_W_<index>. */
static __s32 max_power_w[MAX_GPUS];

/*--------------------------------------------------------------
// NVML helpers
//--------------------------------------------------------------*/

static int nvml_init(void) {
    nvmlReturn_t ret = nvmlInit();
    if (ret != NVML_SUCCESS) {
        fprintf(stderr, "Failed to initialize NVML: %s\n", nvmlErrorString(ret));
        return -1;
    }
    ret = nvmlDeviceGetCount(&device_count);
    if (ret != NVML_SUCCESS) {
        fprintf(stderr, "Failed to get device count: %s\n", nvmlErrorString(ret));
        return -1;
    }
    for (int i = 0; i < device_count; i++) {
        ret = nvmlDeviceGetHandleByIndex(i, &devices[i]);
        if (ret != NVML_SUCCESS) {
            fprintf(stderr, "Failed to get handle for GPU %d: %s\n", i, nvmlErrorString(ret));
            return -1;
        }
    }
    printf("NVML initialized: %d GPU(s)\n", device_count);
    return 0;
}

static int nvml_read_gpu(int index, struct gpu_state *gs) {
    nvmlDevice_t dev = devices[index];
    nvmlReturn_t ret;

    unsigned int temp;
    ret = nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
    gs->temp_c = (ret == NVML_SUCCESS) ? (__s32)temp : 0;

    unsigned int power_mw;
    ret = nvmlDeviceGetPowerUsage(dev, &power_mw);
    gs->power_draw_w = (ret == NVML_SUCCESS) ? (__s32)(power_mw / 100) : 0;

    unsigned int limit_mw;
    ret = nvmlDeviceGetPowerManagementLimit(dev, &limit_mw);
    gs->power_limit_w = (ret == NVML_SUCCESS) ? (__s32)(limit_mw / 100) : 1200;

    nvmlUtilization_t util;
    ret = nvmlDeviceGetUtilizationRates(dev, &util);
    gs->utilization_pct = (ret == NVML_SUCCESS) ? (__s32)(util.gpu * 10) : 0;

    unsigned int fan_speed;
    ret = nvmlDeviceGetFanSpeed(dev, &fan_speed);
    gs->fan_speed_pct = (ret == NVML_SUCCESS) ? (__s32)(fan_speed * 10) : 0; // *10 for internal consistency

    gs->last_update_ns = (unsigned long)time(NULL) * NS_PER_S;
    gs->emergency = (gs->temp_c >= PANIC_TEMP_C) ? 1 : 0;

    return 0;
}

static int nvml_set_power_limit(int index, __s32 power_w) {
    nvmlDevice_t dev = devices[index];
    unsigned int limit_mw = (unsigned int)(power_w * 100);
    return nvmlDeviceSetPowerManagementLimit(dev, limit_mw);
}

static int nvml_set_gpc_clk_vf_offset(int index, __s32 offset_mhz) {
    /* offset_mhz is MHz*10, convert to MHz */
    int offset = offset_mhz / 10;
    return nvmlDeviceSetGpcClkVfOffset(devices[index], offset);
}

static int nvml_set_mem_clk_vf_offset(int index, __s32 offset_mhz) {
    /* offset_mhz is MHz*10, convert to MHz. On 3090, NVML takes 2x MHz. */
    int offset = offset_mhz / 10;
    return nvmlDeviceSetMemClkVfOffset(devices[index], offset);
}

static int nvml_set_fan_speed(int index, __s32 fan_pct10) {
    /* fan_pct10 is in 0.1% units (0-1000), convert to raw percent for NVML */
    unsigned int speed = (unsigned int)clamp_s32(fan_pct10 / 10, 0, 100);
    return nvmlDeviceSetFanSpeed_v2(devices[index], 0, speed);
}

/*--------------------------------------------------------------
// eBPF map helpers
//--------------------------------------------------------------*/

static int post_gpu_telemetry(int index, struct gpu_state *gs) {
    __u32 key = (__u32)index;
    return bpf_map_update_elem(gpu_state_map_fd, &key, gs, BPF_ANY);
}

static __s32 read_circuit_scale(__u32 circuit_id) {
    struct circuit_budget cb;
    __u32 key = circuit_id;
    int err = bpf_map_lookup_elem(circuit_map_fd, &key, &cb);
    if (err != 0) return CIRCUIT_SCALE_ONE; // Default: full boost
    return cb.scale_q71;
}

static int post_circuit_draw(__u32 circuit_id, __s32 total_draw_w) {
    struct circuit_budget cb = {0};
    cb.budget_w = circuit_budget_w[circuit_id];
    cb.total_draw_w = total_draw_w;
    cb.scale_q71 = CIRCUIT_SCALE_ONE; // Will be computed by eBPF PID
    cb.member_count = 0;
    __u32 key = circuit_id;
    return bpf_map_update_elem(circuit_map_fd, &key, &cb, BPF_ANY);
}

/*--------------------------------------------------------------
// INT8 NN inference (userspace, matches eBPF math exactly)
//--------------------------------------------------------------*/

static void nn_forward_userspace(
    const __s8 *w1, const __s8 *b1,
    const __s8 *w2, const __s8 *b2,
    const __s8 *x_in, const __s8 *h_prev,
    __s8 *h_next, __s8 *y_out
) {
    /* Layer 1: 96 inputs -> 64 hidden (ReLU).
     * w1 is serialized as [hidden_row=64][input_col=96].
     * Input connections: w1[i * 96 + k] for k in 0..63
     * Recurrent connections: w1[i * 96 + 64 + k] for k in 0..31 */
    for (__s32 i = 0; i < NN_HIDDEN_SIZE; i++) {
        __s32 acc = b1[i];
        for (__s32 k = 0; k < NN_INPUT_SIZE; k++)
            acc += q71_mul(w1[i * 96 + k], x_in[k]);
        for (__s32 k = 0; k < 32; k++)
            acc += q71_mul(w1[i * 96 + NN_INPUT_SIZE + k], h_prev[k]);
        if (acc < 0) acc = 0;
        h_next[i] = (__s8)acc;
    }
    /* Layer 2: 64 hidden -> 5 outputs (linear, clamped).
     * w2 is serialized as [output_row=5][hidden_col=64]. */
    for (__s32 j = 0; j < NN_OUTPUT_SIZE; j++) {
        __s32 acc = b2[j];
        for (__s32 i = 0; i < NN_HIDDEN_SIZE; i++)
            acc += q71_mul(w2[j * NN_HIDDEN_SIZE + i], h_next[i]);
        y_out[j] = (__s8)acc;
    }
}

/*--------------------------------------------------------------
// Main control loop
//--------------------------------------------------------------*/

static __s8 h_prev[NN_HIDDEN_SIZE] = {0}; // Recurrent state per GPU

static int run_control_cycle(void) {
    struct gpu_state gs_states[MAX_GPUS];
    __s32 circuit_draws[MAX_CIRCUITS] = {0};
    int circuit_counts[MAX_CIRCUITS] = {0};

    /* Step 1: Read all GPU metrics via NVML */
    for (int i = 0; i < device_count; i++) {
        if (nvml_read_gpu(i, &gs_states[i]) != 0)
            continue;

        __u32 circuit_id = gpu_to_circuit[i];
        circuit_draws[circuit_id] += gs_states[i].power_draw_w;
        circuit_counts[circuit_id]++;

        /* Post telemetry to eBPF map */
        post_gpu_telemetry(i, &gs_states[i]);
    }

    /* Step 2: Post circuit draws to eBPF map */
    for (__u32 c = 0; c < num_circuits; c++) {
        post_circuit_draw(c, circuit_draws[c]);
    }

    /* Step 3: Read circuit scales from eBPF map */
    __s32 circuit_scales[MAX_CIRCUITS];
    for (__u32 c = 0; c < num_circuits; c++) {
        circuit_scales[c] = read_circuit_scale(c);
    }

    /* Step 4: Staggered - apply to ONE GPU per cycle */
    int best_gpu = -1;
    __s32 best_urgency = -99999;

    for (int i = 0; i < device_count; i++) {
        struct gpu_state *gs = &gs_states[i];
        __u32 circuit_id = gpu_to_circuit[i];
        __s32 temp_error = abs_s32(gs->temp_c - 700); // 70.0C target
        __s32 scale = circuit_scales[circuit_id];
        __s32 scale_pressure = abs_s32(CIRCUIT_SCALE_ONE - scale);
        __s32 urgency = temp_error + scale_pressure * 10;

        if (urgency > best_urgency) {
            best_urgency = urgency;
            best_gpu = i;
        }
    }

    if (best_gpu < 0) return 0;

    struct gpu_state *gs = &gs_states[best_gpu];
    __u32 circuit_id = gpu_to_circuit[best_gpu];
    __s32 scale = circuit_scales[circuit_id];

    /* Step 5: Compute NN input features */
    __s8 x_in[NN_INPUT_SIZE] = {0};
    x_in[0] = (__s8)(gs->temp_c / 10);          // temp_c / 10
    x_in[1] = (__s8)(gs->power_draw_w / 10);   // power_draw_w / 10
    x_in[2] = (__s8)(gs->power_limit_w / 10);  // power_limit_w / 10
    x_in[3] = (__s8)(gs->core_offset_mhz / 10);// core_offset / 10
    x_in[4] = (__s8)(gs->mem_offset_mhz / 10); // mem_offset / 10
    x_in[5] = (__s8)gs->utilization_pct;       // utilization
    x_in[6] = (__s8)(scale / 10);              // circuit_scale / 10
    x_in[7] = gs->emergency ? 127 : 0;         // emergency flag

    /* Copy recurrent state */
    __s8 h_next[NN_HIDDEN_SIZE];
    __s8 y_out[NN_OUTPUT_SIZE];

    /* Get active weight generation */
    __u32 gen_key = 0;
    __s32 gen_value_buf[1];
    __u32 *gen_ptr = NULL;
    if (bpf_map_lookup_elem(active_gen_map_fd, &gen_key, gen_value_buf) == 0)
        gen_ptr = (__u32 *)gen_value_buf;
    if (gen_ptr) active_gen = *gen_ptr;

    __s8 *w1 = NULL, *b1 = NULL, *w2 = NULL, *b2 = NULL;
    if (gen_ptr) {
        __s32 wp_value_buf[6541 / 4];
        if (bpf_map_lookup_elem(weights_map_fd, &active_gen, wp_value_buf) == 0) {
            struct weight_pack *wp = (struct weight_pack *)wp_value_buf;
            w1 = wp->w1;
            b1 = wp->b1;
            w2 = wp->w2;
            b2 = wp->b2;
        }
    }

    /* Run NN (userspace fallback) */
    if (w1 && b1 && w2 && b2) {
        nn_forward_userspace(w1, b1, w2, b2, x_in, h_prev, h_next, y_out);
        memcpy(h_prev, h_next, NN_HIDDEN_SIZE);

        /* Apply outputs with circuit scale */
        /* Output [0]: power_delta_w (Q7.1 W) */
        __s32 power_delta_q71 = y_out[0];
        __s32 effective_power_q71 = q71_mul(power_delta_q71, scale);
        __s32 effective_power_w10 = (effective_power_q71 * 10) >> 7;
        __s32 new_power = clamp_s32(gs->power_limit_w + effective_power_w10,
                                    POWER_MIN_W * 10, max_power_w[best_gpu]);

        /* Output [1]: core_clock_delta_mhz (Q7.1 MHz) */
        __s32 core_delta_q71 = y_out[1];
        __s32 effective_core_q71 = q71_mul(core_delta_q71, scale);
        __s32 effective_core_mhz10 = effective_core_q71; /* Q7.1 MHz -> MHz*10 via >>7 */
        effective_core_mhz10 = (effective_core_q71 * 10) >> 7;
        __s32 new_core = clamp_s32(gs->core_offset_mhz + effective_core_mhz10,
                                   CORE_OFFSET_MIN * 10, CORE_OFFSET_MAX * 10);

        /* Output [2]: mem_clock_delta_mhz (Q7.1 MHz) */
        __s32 mem_delta_q71 = y_out[2];
        __s32 effective_mem_q71 = q71_mul(mem_delta_q71, scale);
        __s32 effective_mem_mhz10 = (effective_mem_q71 * 10) >> 7;
        __s32 new_mem = clamp_s32(gs->mem_offset_mhz + effective_mem_mhz10,
                                  MEM_OFFSET_MIN * 10, MEM_OFFSET_MAX * 10);

        /* Output [3]: fan_speed_delta_pct (Q7.1 %) */
        __s32 fan_delta_q71 = y_out[3];
        __s32 effective_fan_q71 = q71_mul(fan_delta_q71, scale);
        __s32 effective_fan_pct10 = (effective_fan_q71 * 10) >> 7;
        __s32 new_fan = clamp_s32(gs->fan_speed_pct + effective_fan_pct10, 0, 1000);

        /* Apply if meaningful change */
        __s32 power_diff = new_power - gs->power_limit_w;
        __s32 core_diff = new_core - gs->core_offset_mhz;
        __s32 mem_diff = new_mem - gs->mem_offset_mhz;
        __s32 fan_diff = new_fan - gs->fan_speed_pct;

        int applied = 0;

        if (abs_s32(power_diff) >= 1) { // 0.1W threshold
            if (!dry_run)
                nvml_set_power_limit(best_gpu, new_power);
            printf("GPU %d [circuit %u]: power %dW->%dW (scale %d/128, temp %dC)\n",
                   best_gpu, circuit_id, gs->power_limit_w / 10, new_power / 10,
                   scale, gs->temp_c / 10);
            applied = 1;
        }
        if (abs_s32(core_diff) >= 5) { // 0.5MHz threshold
            if (!dry_run)
                nvml_set_gpc_clk_vf_offset(best_gpu, new_core);
            printf("GPU %d [circuit %u]: core_offset %dMHz->%dMHz\n",
                   best_gpu, circuit_id, gs->core_offset_mhz / 10, new_core / 10);
            applied = 1;
        }
        if (abs_s32(mem_diff) >= 5) { // 0.5MHz threshold
            if (!dry_run)
                nvml_set_mem_clk_vf_offset(best_gpu, new_mem);
            printf("GPU %d [circuit %u]: mem_offset %dMHz->%dMHz\n",
                   best_gpu, circuit_id, gs->mem_offset_mhz / 10, new_mem / 10);
            applied = 1;
        }
        if (abs_s32(fan_diff) >= 10) { // 1% threshold
            if (!dry_run)
                nvml_set_fan_speed(best_gpu, new_fan);
            printf("GPU %d [circuit %u]: fan %d%%->%d%%\n",
                   best_gpu, circuit_id, gs->fan_speed_pct / 10, new_fan / 10);
            applied = 1;
        }

        if (!applied && gs->temp_c >= PANIC_TEMP_C) {
            /* Emergency: slam power to minimum regardless of threshold */
            __s32 panic_power = POWER_MIN_W * 10;
            if (!dry_run)
                nvml_set_power_limit(best_gpu, panic_power);
            printf("GPU %d [circuit %u]: PANIC temp %dC -> power %dW\n",
                   best_gpu, circuit_id, gs->temp_c / 10, panic_power / 10);
        }
    }

    return 0;
}

int main(int argc, char **argv) {
    int opt;

    while ((opt = getopt(argc, argv, "d")) != -1) {
        if (opt == 'd') dry_run = 1;
    }

    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);

    /* Open pinned eBPF maps */
    gpu_state_map_fd = bpf_obj_get("/sys/fs/bpf/miner_jev/gpu_state_map");
    circuit_map_fd = bpf_obj_get("/sys/fs/bpf/miner_jev/circuit_map");
    weights_map_fd = bpf_obj_get("/sys/fs/bpf/miner_jev/weights_map");
    gpu_circuit_map_fd = bpf_obj_get("/sys/fs/bpf/miner_jev/gpu_circuit_map");
    active_gen_map_fd = bpf_obj_get("/sys/fs/bpf/miner_jev/active_gen_map");

    if (gpu_state_map_fd < 0 || circuit_map_fd < 0 || weights_map_fd < 0 ||
        gpu_circuit_map_fd < 0 || active_gen_map_fd < 0) {
        fprintf(stderr, "Failed to open one or more pinned eBPF maps\n");
        return 1;
    }

    if (nvml_init() != 0) return 1;

    /* Initialize per-GPU max power caps */
    for (int i = 0; i < MAX_GPUS; i++)
        max_power_w[i] = POWER_MAX_W * 10;
    for (int i = 0; i < device_count; i++) {
        char env[64];
        snprintf(env, sizeof(env), "MAX_POWER_W_%d", i);
        const char *envval = getenv(env);
        if (envval)
            max_power_w[i] = (__s32)(atof(envval) * 10);
    }

    printf("eBPF warden started (dry_run=%d)\n", dry_run);
    printf("  GPUs: %d\n", device_count);
    for (int i = 0; i < device_count; i++) {
        char name[64];
        nvmlDeviceGetName(devices[i], name, sizeof(name));
        gpu_to_circuit[i] = i; // Each GPU on its own circuit
        printf("  GPU %d: %s -> circuit %d\n", i, name, gpu_to_circuit[i]);
    }
    num_circuits = device_count;

    /* Main control loop */
    struct timespec next = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &next);

    while (running) {
        run_control_cycle();

        next.tv_nsec += 250 * 1000000LL; // 250ms cycle
        if (next.tv_nsec >= NS_PER_S) {
            next.tv_sec++;
            next.tv_nsec -= NS_PER_S;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
    }

    printf("\nWarden shutting down\n");
    nvmlShutdown();
    return 0;
}
