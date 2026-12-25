#!/usr/bin/env bash
# Runs the 4 alternating A/B rounds of this folder again:
#   ./run.sh <base checkout> <new checkout> <output folder>
#
# <base checkout> is commit 3725ad512, and <new checkout> is commit 8a5741288 (or later with the
# same compiler and kernels). Build both checkouts first:
#   source config.local
#   cargo build --release --bin vxc && cargo build --release -p vx_std_core
set -euo pipefail
base=$(cd "$1" && pwd) new=$(cd "$2" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)

for name in expert_product_q4 flash_attention; do
  for round in 1 2 3 4; do
    if (( round % 2 == 1 )); then
      sides=(base new)
    else
      sides=(new base)
    fi
    for side in "${sides[@]}"; do
      root=${!side}
      cd "$root"
      source config.local
      printf '%s\t%s\tr%d\t%s\t%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$name" "$round" "$side" "$(uptime)" \
        >>"$out/schedule.tsv"
      VX_RUNTIME_LIB_DIR="$root/target/release" target/release/vxc \
        "benchmarks/apple_gpu_mlir_kernels/$name.vx" --host default \
        --machine "$root/fleet/m4-uma.vx" --run -O2 \
        >"$out/${name}_r${round}_${side}.txt" 2>"$out/${name}_r${round}_${side}.stderr.txt"
      sleep 2
    done
  done
done
