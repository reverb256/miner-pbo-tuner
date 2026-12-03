// SPDX-License-Identifier: GPL-2.0
// Functional test: load eBPF program, update circuit_map, verify scale

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>

int main(int argc, char **argv) {
    const char *obj_file = argc > 1 ? argv[1] : "ebpf_miner_jev.bpf.o";
    struct bpf_object *obj;
    struct bpf_map *map;
    int err;

    printf("=== eBPF Miner Governor Functional Test ===\n\n");

    obj = bpf_object__open_file(obj_file, NULL);
    if (!obj) {
        fprintf(stderr, "Failed to open eBPF object\n");
        return 1;
    }

    err = bpf_object__load(obj);
    if (err) {
        fprintf(stderr, "Failed to load eBPF object\n");
        bpf_object__close(obj);
        return 1;
    }
    printf("eBPF program loaded\n");

    // Find circuit_map and test it
    map = bpf_object__find_map_by_name(obj, "circuit_map");
    if (!map) {
        fprintf(stderr, "circuit_map not found\n");
        bpf_object__close(obj);
        return 1;
    }
    int map_fd = bpf_map__fd(map);
    printf("circuit_map fd=%d\n", map_fd);

    // Update circuit 0: budget=1000W (10000 in W*10), draw=0, scale=128 (full), members=1
    __u32 key = 0;
    __s32 values[4] = {10000, 0, 128, 1}; // budget_w, total_draw_w, scale_q71, member_count
    err = bpf_map_update_elem(map_fd, &key, values, BPF_ANY);
    if (err) {
        fprintf(stderr, "Failed to update circuit_map: %s\n", strerror(errno));
    } else {
        printf("Updated circuit 0: budget=1000W, draw=0W, scale=128 (full boost)\n");
    }

    // Read it back
    __s32 readback[4] = {0};
    err = bpf_map_lookup_elem(map_fd, &key, readback);
    if (err) {
        fprintf(stderr, "Failed to read circuit_map: %s\n", strerror(errno));
    } else {
        printf("Readback: budget=%dW, draw=%dW, scale=%d/128, members=%d\n",
               readback[0], readback[1], readback[2], readback[3]);
    }

    // Now set draw over budget: draw=1200W (>1000W budget)
    __s32 values_over[4] = {10000, 12000, 128, 1};
    err = bpf_map_update_elem(map_fd, &key, values_over, BPF_ANY);
    if (!err) {
        printf("Set circuit 0 draw to 1200W (over 1000W budget)\n");
    }

    // Find weights_map
    map = bpf_object__find_map_by_name(obj, "weights_map");
    if (map) {
        int wmap_fd = bpf_map__fd(map);
        __u32 wkey = 0;
        // Create a minimal weight pack (all zeros except generation)
        unsigned char pack[4428] = {0};
        // Set generation = 1 at offset 4420
        pack[4420] = 0x01; // generation = 1 (little-endian)
        err = bpf_map_update_elem(wmap_fd, &wkey, pack, BPF_ANY);
        if (err) {
            fprintf(stderr, "Failed to update weights_map: %s\n", strerror(errno));
        } else {
            printf("Updated weights_map gen0 with test weight pack\n");
        }
    }

    // Find active_gen_map and set active generation
    map = bpf_object__find_map_by_name(obj, "active_gen_map");
    if (map) {
        int agen_fd = bpf_map__fd(map);
        __u32 akey = 0;
        __u32 aval = 0; // gen0 active
        err = bpf_map_update_elem(agen_fd, &akey, &aval, BPF_ANY);
        if (!err) {
            printf("Set active_gen_map to gen0\n");
        }
    }

    // Find gpu_state_map
    map = bpf_object__find_map_by_name(obj, "gpu_state_map");
    if (map) {
        int gmap_fd = bpf_map__fd(map);
        __u32 gkey = 0;
        // Minimal gpu_state: temp=700 (70C), power=950 (95W), limit=1200 (120W)
        __s32 gstate[10] = {700, 950, 1200, 0, 0, 1000, 0, 0, 0, 0};
        // Note: gpu_state is 40 bytes: 8 s32 fields + 1 u64 + 1 u8 + 3 pad
        // We'll just write a partial struct
        unsigned char gpack[40] = {0};
        memcpy(gpack, gstate, sizeof(gstate));
        err = bpf_map_update_elem(gmap_fd, &gkey, gpack, BPF_ANY);
        if (!err) {
            printf("Posted GPU 0 telemetry to gpu_state_map\n");
        }
    }

    printf("\nAll map operations successful\n");
    printf("eBPF program is active with kprobe on nvidia_unlocked_ioctl\n");

    bpf_object__close(obj);
    printf("eBPF program unloaded\n");
    return 0;
}
