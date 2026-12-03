// SPDX-License-Identifier: GPL-2.0
// Minimal BPF loader for ebpf_miner_jev.bpf.o
// Loads the eBPF program and pins maps for userspace access.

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
    int err;

    printf("Loading eBPF program: %s\n", obj_file);

    obj = bpf_object__open_file(obj_file, NULL);
    if (!obj) {
        fprintf(stderr, "Failed to open eBPF object: %s\n", strerror(errno));
        return 1;
    }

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

    // List maps
    struct bpf_map *map;
    bpf_object__for_each_map(map, obj) {
        const char *name = bpf_map__name(map);
        int map_fd = bpf_map__fd(map);
        __u32 key_size = bpf_map__key_size(map);
        __u32 value_size = bpf_map__value_size(map);
        __u32 max_entries = bpf_map__max_entries(map);
        printf("  Map: %s (fd=%d, key=%u, value=%u, max=%u)\n",
               name, map_fd, key_size, value_size, max_entries);
    }

    // Keep running
    printf("Press Enter to unload...\n");
    getchar();

    bpf_object__close(obj);
    printf("eBPF program unloaded\n");
    return 0;
}
