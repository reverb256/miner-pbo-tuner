// SPDX-License-Identifier: GPL-2.0
// deploy_efficiency.c - Deploy eBPF-PBO efficiency mode to a host
//
// Loads ebpf_miner_jev.bpf.o into the kernel, pins maps, configures
// circuit budget, loads efficiency weight pack, sets active generation.
//
// Usage: sudo ./deploy_efficiency <bpf_obj> <weight_pack_bin> <circuit_id_for_3090>
//
// Steps:
//   1. Open eBPF object file
//   2. Load program into kernel
//   3. Pin all maps under /sys/fs/bpf/miner_jev_<name>
//   4. Set circuit budget for the 3090's circuit
//   5. Load weight pack into weights_map[gen0]
//   6. Set active_gen_map[0] = 0

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>

#include "ebpf_miner_jev_common.h"

#define PIN_BASE "/sys/fs/bpf/miner_jev"

static int pin_map(const char *name, struct bpf_map *map) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", PIN_BASE, name);
    int err = bpf_map__pin(map, path);
    if (err < 0 && err != -EEXIST) {
        fprintf(stderr, "Failed to pin map %s to %s: %s\n",
                name, path, strerror(-err));
        return -1;
    }
    if (err == 0)
        printf("  Pinned map %s -> %s\n", name, path);
    else
        printf("  Map %s already pinned at %s\n", name, path);
    return 0;
}

static int load_file(const char *path, unsigned char **buf_out, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open %s: %s\n", path, strerror(errno));
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(len);
    if (!buf) {
        fclose(f);
        return -1;
    }
    if (fread(buf, 1, len, f) != (size_t)len) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *buf_out = buf;
    *len_out = (size_t)len;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <bpf_obj> <weight_pack_bin>\n", argv[0]);
        return 1;
    }
    const char *bpf_obj = argv[1];
    const char *weight_pack = argv[2];

    struct bpf_object *obj;
    int err;

    // Create pin directory
    mkdir(PIN_BASE, 0755);

    // 1. Open eBPF object
    printf("Loading eBPF object: %s\n", bpf_obj);
    obj = bpf_object__open_file(bpf_obj, NULL);
    if (!obj) {
        fprintf(stderr, "Failed to open eBPF object: %s\n", strerror(errno));
        return 1;
    }

    // 2. Load program
    err = bpf_object__load(obj);
    if (err) {
        fprintf(stderr, "Failed to load eBPF object: %s\n", strerror(-err));
        bpf_object__close(obj);
        return 1;
    }
    printf("eBPF program loaded successfully\n");

    // List programs
    struct bpf_program *prog;
    bpf_object__for_each_program(prog, obj) {
        const char *name = bpf_program__name(prog);
        int prog_fd = bpf_program__fd(prog);
        printf("  Program: %s (fd=%d)\n", name, prog_fd);
    }

    // 3. Pin all maps
    struct bpf_map *map;
    bpf_object__for_each_map(map, obj) {
        const char *name = bpf_map__name(map);
        int map_fd = bpf_map__fd(map);
        (void)map_fd;  // fd not needed for pinning
        if (pin_map(name, map) < 0) {
            bpf_object__close(obj);
            return 1;
        }
    }

    // 4. Set circuit budgets for both circuits
    // Circuit 0: GPU 0 (3060Ti) - full boost, won't throttle at 1000W budget
    // Circuit 1: GPU 1 (3090) - efficiency mode, budget-based throttling
    printf("Setting circuit budgets\n");
    {
        char circuit_path[512];
        snprintf(circuit_path, sizeof(circuit_path), "%s/circuit_map", PIN_BASE);
        int circuit_fd = bpf_obj_get(circuit_path);
        if (circuit_fd < 0) {
            fprintf(stderr, "Failed to open circuit_map: %s\n", strerror(-circuit_fd));
            bpf_object__close(obj);
            return 1;
        }

        int circuits[] = {0, 1};
        int num_circuits = sizeof(circuits) / sizeof(circuits[0]);
        for (int ci = 0; ci < num_circuits; ci++) {
            int circuit_id = circuits[ci];
            struct circuit_budget cb = {0};
            cb.budget_w = 10000;   // 1000W * 10
            cb.total_draw_w = 0;   // Will be updated by warden
            cb.scale_q71 = 128;    // Full boost initially
            cb.member_count = 1;   // One GPU on this circuit
            __u32 key = (__u32)circuit_id;

            err = bpf_map_update_elem(circuit_fd, &key, &cb, BPF_ANY);
            if (err < 0) {
                fprintf(stderr, "Failed to set circuit %d budget: %s\n",
                        circuit_id, strerror(-err));
                close(circuit_fd);
                bpf_object__close(obj);
                return 1;
            }
            printf("  Circuit %d: budget=1000W, draw=0, scale=128, members=1\n", circuit_id);
        }
        close(circuit_fd);
    }

    // 5. Load weight pack into weights_map[gen0]
    printf("Loading weight pack: %s\n", weight_pack);
    {
        char weights_path[512];
        snprintf(weights_path, sizeof(weights_path), "%s/weights_map", PIN_BASE);
        int weights_fd = bpf_obj_get(weights_path);
        if (weights_fd < 0) {
            fprintf(stderr, "Failed to open weights_map: %s\n", strerror(-weights_fd));
            bpf_object__close(obj);
            return 1;
        }

        unsigned char *wdata = NULL;
        size_t wlen = 0;
        if (load_file(weight_pack, &wdata, &wlen) < 0) {
            close(weights_fd);
            bpf_object__close(obj);
            return 1;
        }
        if (wlen != 6541) {
            fprintf(stderr, "Weight pack has wrong size: %zu (expected 6541)\n", wlen);
            free(wdata);
            close(weights_fd);
            bpf_object__close(obj);
            return 1;
        }

        __u32 gen_key = 0;  // gen0
        err = bpf_map_update_elem(weights_fd, &gen_key, wdata, BPF_ANY);
        if (err < 0) {
            fprintf(stderr, "Failed to load weight pack: %s\n", strerror(-err));
            free(wdata);
            close(weights_fd);
            bpf_object__close(obj);
            return 1;
        }
        printf("  Weight pack loaded into weights_map[0] (%zu bytes)\n", wlen);
        free(wdata);
        close(weights_fd);
    }

    // 6. Set active generation to 0
    printf("Setting active generation to 0\n");
    {
        char gen_path[512];
        snprintf(gen_path, sizeof(gen_path), "%s/active_gen_map", PIN_BASE);
        int gen_fd = bpf_obj_get(gen_path);
        if (gen_fd < 0) {
            fprintf(stderr, "Failed to open active_gen_map: %s\n", strerror(-gen_fd));
            bpf_object__close(obj);
            return 1;
        }

        __u32 gen_key = 0;
        __u32 gen_val = 0;
        err = bpf_map_update_elem(gen_fd, &gen_key, &gen_val, BPF_ANY);
        if (err < 0) {
            fprintf(stderr, "Failed to set active generation: %s\n", strerror(-err));
            close(gen_fd);
            bpf_object__close(obj);
            return 1;
        }
        printf("  active_gen_map[0] = 0\n");
        close(gen_fd);
    }

    bpf_object__close(obj);
    printf("\nDeployment complete. Efficiency mode active on both circuits.\n");
    printf("Next: start the warden to apply NVML power adjustments.\n");
    return 0;
}
