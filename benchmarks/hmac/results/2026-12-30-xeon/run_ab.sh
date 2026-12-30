#!/bin/bash
# Runs hmac-main and hmac-pr in turn, 5 rounds, pinned to vCPU 3. Odd rounds run hmac-main first.
# Each run waits for a 1-minute load below 1.0 and no build process on the machine. Writes
# logs/round<N>-<program>.csv and runs.csv.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
bin=${BIN:-$d/bin}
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
echo "round,program,case,tags,total_ns,sum,load_before,load_after" > "$d/runs.csv"
for round in 1 2 3 4 5; do
    if ((round % 2 == 1)); then order=(hmac-main hmac-pr); else order=(hmac-pr hmac-main); fi
    for p in "${order[@]}"; do
        idle
        before=$(cut -d' ' -f1 /proc/loadavg)
        start=$(date +%T)
        taskset -c 3 "$bin/$p" > "$d/logs/round$round-$p.csv"
        after=$(cut -d' ' -f1 /proc/loadavg)
        tail -n +2 "$d/logs/round$round-$p.csv" | sed "s/^/$round,$p,/; s/\$/,$before,$after/" >> "$d/runs.csv"
        echo "round $round: $p, $start-$(date +%T), load $before before and $after after"
    done
done
echo "A/B done"
