#!/bin/bash
# Builds each benchmark twice with the same release vxc: `old` as is, and `new` with OPT_PATH
# naming opt-gvn, which adds function(gvn) after default<O2> or default<O3>.
# It records the compile time of each build and whether the two programs are the same file
# after the build ID is removed. Run it from the root of the Vx checkout after `source config.local`.
set -uo pipefail
S=$(cd "$(dirname "$0")" && pwd)
vxc=${VXC:-target/release/vxc}
ST=${SPEEDTEST:-$HOME/go/SpeedTest}/suites
progs=(
  "math|3|benchmarks/stdlib/math/math.vx|"
  "matmul|3|benchmarks/stdlib/matmul/matmul.vx|"
  "powi|3|benchmarks/stdlib/powi/powi.vx|"
  "rank2|3|benchmarks/stdlib/rank2/rank2.vx|"
  "reduce|3|benchmarks/stdlib/reduce/reduce.vx|"
  "statistics|3|benchmarks/stdlib/statistics/statistics.vx|"
  "hash_table|3|benchmarks/stdlib/hash_table/hash_table.vx|"
  "benchmark_scalar|3|benchmarks/benchmark_scalar.vx|"
  "benchmark_simd|3|benchmarks/benchmark_simd.vx|"
  "spawn_dispatch|3|benchmarks/spawn_dispatch.vx|"
  "cpu_fusion|3|benchmarks/cpu_fusion.vx|"
  "ml_kem|2|benchmarks/pqc/ml_kem.vx|--package vx_pqc=packages/vx_pqc"
  "sat_solver|2|benchmarks/sat_solver/solve.vx|"
  "st_bench|3|$ST/benchlang/vx/bench.vx|"
  "binarytrees|3|$ST/benchmarksgame/binarytrees/vx/binarytrees.vx|"
  "fannkuchredux|3|$ST/benchmarksgame/fannkuchredux/vx/fannkuchredux.vx|"
  "fasta|3|$ST/benchmarksgame/fasta/vx/fasta.vx|"
  "knucleotide|3|$ST/benchmarksgame/knucleotide/vx/knucleotide.vx|"
  "mandelbrot|3|$ST/benchmarksgame/mandelbrot/vx/mandelbrot.vx|"
  "nbody|3|$ST/benchmarksgame/nbody/vx/nbody.vx|"
  "pidigits|3|$ST/benchmarksgame/pidigits/vx/pidigits.vx|"
  "regexredux|3|$ST/benchmarksgame/regexredux/vx/regexredux.vx|"
  "revcomp|3|$ST/benchmarksgame/revcomp/vx/revcomp.vx|"
  "spectralnorm|3|$ST/benchmarksgame/spectralnorm/vx/spectralnorm.vx|"
  "step_bench|2|$S/index_check_loop.vx|"
)
mkdir -p "$S/bin" "$S/logs"
printf 'program\tlevel\tbuild\tcompile_seconds\n' > "$S/compile_times.tsv"
: > "$S/same.txt"
for p in "${progs[@]}"; do
  IFS='|' read -r name level src extra <<< "$p"
  for build in old new; do
    envs=(VX_NO_AST_FALLBACK=1)
    [ "$build" = new ] && envs+=(OPT_PATH="$S/opt-gvn")
    start=$(date +%s.%N)
    # shellcheck disable=SC2086
    env "${envs[@]}" taskset -c 0-5 "$vxc" -O"$level" --action emit-exe $extra "$src" \
      -o "$S/bin/$name-$build" > "$S/logs/$name-$build.log" 2>&1
    rc=$?
    end=$(date +%s.%N)
    printf '%s\t%s\t%s\t%.2f\n' "$name" "$level" "$build" "$(echo "$end - $start" | bc)" >> "$S/compile_times.tsv"
    [ $rc -ne 0 ] && echo "$name $build: exit $rc" && continue
    llvm-objcopy --remove-section=.note.gnu.build-id "$S/bin/$name-$build" "$S/bin/$name-$build.nobuildid"
  done
  if cmp -s "$S/bin/$name-old.nobuildid" "$S/bin/$name-new.nobuildid"; then
    echo "$name same" | tee -a "$S/same.txt"
  else
    echo "$name different" | tee -a "$S/same.txt"
  fi
done
