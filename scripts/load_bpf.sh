#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0
# load_bpf.sh - Deploy eBPF-PBO miner governor
#
# Usage: ./load_bpf.sh [--mode efficiency|max_hashrate|max_hashrate_min_envelope] [--dry-run]
#
# Steps:
#   1. Build eBPF object + warden
#   2. Load eBPF program via bpftool
#   3. Pin maps under /sys/fs/bpf/miner_jev_*
#   4. Load weight pack for selected mode into weights_map[gen0]
#   5. Set active_gen_map to 0
#   6. Start warden (background)
#
# Requires: root, clang, llc, bpftool, libbpf, libnvidia-ml

set -euo pipefail

MODE="${1:-efficiency}"
DRY_RUN="${2:-}"

MODE_MAP=(
  "efficiency=0"
  "max_hashrate=1"
  "max_hashrate_min_envelope=2"
)

MODE_NUM=""
for entry in "${MODE_MAP[@]}"; do
  name="${entry%%=*}"
  num="${entry##*=}"
  if [ "$name" = "$MODE" ]; then
    MODE_NUM="$num"
    break
  fi
done

if [ -z "$MODE_NUM" ]; then
  echo "Unknown mode: $MODE" >&2
  echo "Available: efficiency, max_hashrate, max_hashrate_min_envelope" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BPF_DIR="$PROJECT_DIR/bpf"
WEIGHTS_DIR="$PROJECT_DIR/weights"

echo "=== eBPF-PBO Miner Governor Deployment ==="
echo "Mode: $MODE ($MODE_NUM)"
echo "Dry run: ${DRY_RUN:-no}"

# 1. Build
echo "[1/6] Building eBPF object and warden..."
make -C "$BPF_DIR" all

# 2. Load eBPF program
echo "[2/6] Loading eBPF program..."
bpftool prog load "$BPF_DIR/ebpf_miner_jev.bpf.o" /sys/fs/bpf/miner_jev \
  || { echo "Failed to load eBPF program"; exit 1; }

# 3. Pin maps
echo "[3/6] Pinning eBPF maps..."
mkdir -p /sys/fs/bpf/miner_jev
for map in gpu_state_map circuit_map weights_map gpu_circuit_map events_map active_gen_map; do
  bpftool map pin pinned /sys/fs/bpf/miner_jev/$map \
    || echo "Warning: could not pin $map (may already exist)"
done

# 4. Load weight pack
echo "[4/6] Loading weight pack: $MODE gen0..."
WEIGHT_FILE="$WEIGHTS_DIR/${MODE}_gen0.bin"
if [ ! -f "$WEIGHT_FILE" ]; then
  echo "Weight file not found: $WEIGHT_FILE" >&2
  exit 1
fi
bpftool map update pinned /sys/fs/bpf/miner_jev/weights_map key 0 value file "$WEIGHT_FILE"

# 5. Set active generation
echo "[5/6] Setting active generation to 0..."
bpftool map update pinned /sys/fs/bpf/miner_jev/active_gen_map key 0 value 0

# 6. Start warden
echo "[6/6] Starting warden..."
if [ "$DRY_RUN" = "--dry-run" ]; then
  "$BPF_DIR/warden" --dry-run &
else
  "$BPF_DIR/warden" &
fi
WARDEN_PID=$!
echo "Warden PID: $WARDEN_PID"

echo ""
echo "=== Deployment complete ==="
echo "  Mode:        $MODE ($MODE_NUM)"
echo "  Weight pack: $WEIGHT_FILE"
echo "  Warden PID:  $WARDEN_PID"
echo ""
echo "To switch modes at runtime:"
echo "  bpftool map update pinned /sys/fs/bpf/miner_jev/weights_map key 1 value file weights/<mode>_gen1.bin"
echo "  bpftool map update pinned /sys/fs/bpf/miner_jev/active_gen_map key 0 value 1"
echo ""
echo "To stop:"
echo "  kill $WARDEN_PID"
