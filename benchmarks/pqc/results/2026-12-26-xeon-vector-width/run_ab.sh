#!/bin/bash
# Runs the old and new build of each benchmark in turn, 5 rounds, pinned to vCPU 3. The
# order of the two builds changes in every second round. Each run waits for a 1-minute load
# below 1.0 and no build process on the machine. sat_solver runs once for each CNF file.
set -uo pipefail
d=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$d/logs"
progs=(ml_kem math matmul powi rank2 reduce statistics benchmark_scalar benchmark_simd cpu_fusion spawn_dispatch)
cnfs=(r3-250-1 r3-250-2 r3-250-3 r3-250-4 r3-250-5 r3-250-6)
builds() { pgrep -c -x 'cargo|rustc|cc1|cc1plus|ld|vxc|FileCheck|make|qemu-riscv64|clang' || true; }
idle() {
    for _ in $(seq 2880); do
        if awk -v l="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN { exit !(l < 1.0) }' && [ "$(builds)" = 0 ]; then
            return 0
        fi
        sleep 10
    done
    echo "the machine did not become idle in 8 hours" >&2
    exit 1
}
# run <round> <program> <build> <log name> [CNF file]
run() {
    idle
    local before start code
    before=$(cut -d' ' -f1 /proc/loadavg)
    start=$(date +%T)
    if [ -n "${5:-}" ]; then
        VX_SAT_CNF="$5" taskset -c 3 "$d/bin/$2-$3" > "$d/logs/$4.txt" 2> "$d/logs/$4.err"
    else
        taskset -c 3 "$d/bin/$2-$3" > "$d/logs/$4.txt" 2> "$d/logs/$4.err"
    fi
    code=$?
    echo "$1,$2,$3,$4,$code,$start,$(date +%T),$before,$(cut -d' ' -f1 /proc/loadavg)" >> "$d/logs/index.csv"
}
echo "round,program,build,log,exit,start,end,load_before,load_after" > "$d/logs/index.csv"
for round in 1 2 3 4 5; do
    if ((round % 2 == 1)); then order=(old new); else order=(new old); fi
    for p in "${progs[@]}"; do
        for b in "${order[@]}"; do run "$round" "$p" "$b" "round$round-$p-$b"; done
    done
    for c in "${cnfs[@]}"; do
        for b in "${order[@]}"; do run "$round" sat_solver "$b" "round$round-sat_solver-$c-$b" "$d/cnf/$c.cnf"; done
    done
    echo "round $round done at $(date +%T)"
done
echo "A/B done"
