#!/bin/bash
# Runs vx and vx-noslp in turn, 5 rounds, pinned to vCPU 3. Each run waits for a 1-minute load
# below 1.0 and no build process on the machine.
set -euo pipefail
d=$(dirname "$0")
mkdir -p "$d/logs"
builds() { pgrep -c -x 'cargo|rustc|cc1|cc1plus|ld|vxc|FileCheck|make|qemu-riscv64|clang' || true; }
idle() {
    for _ in $(seq 1080); do
        if awk -v l="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN { exit !(l < 1.0) }' && [ "$(builds)" = 0 ]; then
            return 0
        fi
        sleep 10
    done
    echo "the machine did not become idle in 3 hours" >&2
    exit 1
}
for round in 1 2 3 4 5; do
    if ((round % 2 == 1)); then order=(vx vx-noslp); else order=(vx-noslp vx); fi
    for p in "${order[@]}"; do
        idle
        before=$(cut -d' ' -f1 /proc/loadavg)
        start=$(date +%T)
        taskset -c 3 "$d/$p" > "$d/logs/round$round-$p.txt"
        echo "round $round: $p, $start-$(date +%T), load $before before and $(cut -d' ' -f1 /proc/loadavg) after"
    done
done
echo "A/B done"
