#!/usr/bin/env bash
#===- run_census.sh - the bits of the f32 functions on one chip ----------===#
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
#===----------------------------------------------------------------------===#
#
# Builds census_f32.vx for one chip, runs it, and writes into <out dir>:
#   census_f32.txt   the lines of census_f32 (its header says what they mean)
#   about.txt        the chip, the driver, vxc and the C library of the host
#
# Usage: run_census.sh <chip> <out dir> [op | all] [first chunk] [chunks]
#   chip is an NVIDIA chip such as sm_75, sm_80, sm_90a or sm_120, or cpu for the CPU copy.
#
# The program is built with the machine file of the B200, because it admits every narrow
# type, and VX_GPU_CHIP gives the chip. For a chip, the run stops with an error when a kernel
# ran on the CPU copy, so that a run can never record CPU bits as the chip's.
#
#===----------------------------------------------------------------------===#

set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 <chip> <out dir> [op | all] [first chunk] [chunks]" >&2
  exit 2
fi
CHIP="$1"
OUT="$2"
shift 2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The root is the nearest ancestor holding stdlib/: the bundle root on a pod, the repo root in
# a checkout.
ROOT="$SCRIPT_DIR"
for _ in 1 2 3 4; do
  [ -d "$ROOT/stdlib" ] && break
  ROOT="$(cd "$ROOT/.." && pwd)"
done
if [ -z "${VXC:-}" ]; then
  for c in "$ROOT/vxc" "$ROOT/target/release/vxc" "$ROOT/target/debug/vxc"; do
    if [ -x "$c" ]; then
      VXC="$c"
      break
    fi
  done
fi
if [ -z "${VXC:-}" ]; then
  echo "error: no vxc found (set VXC=/path/to/vxc)" >&2
  exit 1
fi

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
EXE="$OUT/census_f32"

# vxc resolves `import core::...` against the directory it runs in.
cd "$ROOT"
if [ "$CHIP" = cpu ]; then
  env -u VX_GPU_CHIP "$VXC" -O2 --action emit-exe --host default --machine fleet/b200.vx \
    "$SCRIPT_DIR/census_f32.vx" -o "$EXE"
else
  VX_GPU_CHIP="$CHIP" "$VXC" -O2 --action emit-exe --host default --machine fleet/b200.vx \
    "$SCRIPT_DIR/census_f32.vx" -o "$EXE"
fi

{
  echo "chip: $CHIP"
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "vxc: $("$VXC" --version 2>&1 | head -1)"
  echo "machine: $(uname -m)"
  echo "C library: $(ldd --version 2>&1 | head -1)"
  if [ "$CHIP" != cpu ]; then
    echo "GPU: $(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader | head -1)"
  fi
} > "$OUT/about.txt"

if [ "$CHIP" = cpu ]; then
  CUDA_VISIBLE_DEVICES= "$EXE" "$@" > "$OUT/census_f32.txt"
  exit 0
fi

# Each kernel that runs on the GPU prints one line "ran on GPU" to the log.
VX_DISPATCH_VERBOSE=1 "$EXE" "$@" > "$OUT/census_f32.txt" 2> "$OUT/dispatch.log"
kernels=$(grep -c '^chunk ' "$OUT/census_f32.txt" || true)
on_gpu=$(grep -c 'ran on GPU' "$OUT/dispatch.log" || true)
if [ "$kernels" -eq 0 ] || [ "$on_gpu" -ne "$kernels" ]; then
  echo "error: $on_gpu of $kernels kernels ran on the GPU; see $OUT/dispatch.log" >&2
  exit 1
fi
rm "$OUT/dispatch.log"
