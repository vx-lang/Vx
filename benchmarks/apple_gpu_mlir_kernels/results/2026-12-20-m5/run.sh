#!/usr/bin/env bash
# Runs the 3 rounds of this folder again: ./run.sh <base checkout> <new checkout> <output folder>
#
# Written after the runs of 2026-12-20, from their record. <base checkout> is commit 937567f31, and
# <new checkout> has the pure Vx kernels. Build both first, in each checkout:
#   source config.local
#   cargo build --release --bin vxc && cargo build --release -p vx_std_core
set -euo pipefail
base=$(cd "$1" && pwd) new=$(cd "$2" && pwd)
mkdir -p "$3"
out=$(cd "$3" && pwd)

for name in expert_product_q4 flash_attention; do
  for round in 1 2 3; do
    for side in base new; do
      root=${!side}
      cd "$root"
      source config.local
      # Both sides use the machine file of the new checkout.
      VX_RUNTIME_LIB_DIR="$root/target/release" target/release/vxc \
        "benchmarks/apple_gpu_mlir_kernels/$name.vx" --host default \
        --machine "$new/fleet/m4-uma.vx" --run -O2 \
        >"$out/${name}_r${round}_${side}.txt" 2>"$out/${name}_r${round}_${side}.stderr.txt"
    done
  done
done
