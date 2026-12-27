#!/bin/bash
# Builds each benchmark with the old and the new vxc at -O2. Run it from the root of the Vx
# checkout, after `source config.local`.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd)
progs=(
  ml_kem=benchmarks/pqc/ml_kem.vx
  math=benchmarks/stdlib/math/math.vx
  matmul=benchmarks/stdlib/matmul/matmul.vx
  powi=benchmarks/stdlib/powi/powi.vx
  rank2=benchmarks/stdlib/rank2/rank2.vx
  reduce=benchmarks/stdlib/reduce/reduce.vx
  statistics=benchmarks/stdlib/statistics/statistics.vx
  benchmark_scalar=benchmarks/benchmark_scalar.vx
  benchmark_simd=benchmarks/benchmark_simd.vx
  cpu_fusion=benchmarks/cpu_fusion.vx
  spawn_dispatch=benchmarks/spawn_dispatch.vx
  sat_solver=benchmarks/sat_solver/solve.vx
)
for build in old new; do
  vxc=/mnt/scratch/vx-ab-$build-target/release/vxc
  for p in "${progs[@]}"; do
    name=${p%%=*}; src=${p#*=}
    extra=()
    [ "$name" = ml_kem ] && extra=(--package vx_pqc=packages/vx_pqc)
    env VX_NO_AST_FALLBACK=1 "$vxc" -O2 --action emit-exe "${extra[@]}" "$src" -o "$S/bin/$name-$build" \
      > "$S/prog-logs/$name-$build.log" 2>&1
    echo "$name $build: exit $?"
  done
done
