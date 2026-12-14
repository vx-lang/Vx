#!/bin/bash
# Times two builds of the runtime libvx_std_core on two programs: drops.vx, a loop that makes and
# drops a Vec, and queries.vx on the integer queries of tests/solver/queries/ and its folder
# slow/. Each program is compiled once at -O2 and linked with each runtime. Each round runs both
# runtimes, and the next round runs them in the other order. Before each run, the script waits
# until the 1-minute load average is below LOAD_MAX (default 2). It writes setup.txt, runs.csv and
# the output of each run into <output folder>.
#
# Usage: run.sh <vxc> <runtime folder A> <runtime folder B> <rounds> <output folder>
# A runtime folder holds a release build of libvx_std_core, from
# `cargo build --release -p vx_std_core`. Run the script from the root of a Vx checkout, after
# `source config.local`.
set -e
vxc=$1
runtime_a=$(cd "$2" && pwd)
runtime_b=$(cd "$3" && pwd)
rounds=$4
out=$5
here=$(dirname "$0")
load_max=${LOAD_MAX:-2}
mkdir -p "$out/logs"

load() {
  if [ -r /proc/loadavg ]; then cut -d' ' -f1 /proc/loadavg; else sysctl -n vm.loadavg | awk '{print $2}'; fi
}

wait_for_load() {
  while awk -v l="$(load)" -v m="$load_max" 'BEGIN { exit !(l >= m) }'; do
    sleep 10
  done
}

libdir=$(llvm-config --libdir)
suffix=$([ "$(uname)" = Darwin ] && echo dylib || echo so)
for prog in drops queries; do
  "$vxc" -O2 "$here/$prog.vx" --action emit-obj -o "$out/$prog.o" > "$out/logs/compile_$prog.txt" 2>&1
  for side in a b; do
    runtime=$([ $side = a ] && echo "$runtime_a" || echo "$runtime_b")
    clang "$out/$prog.o" -o "$out/${prog}_$side" -Wl,-rpath,"$libdir" -Wl,-rpath,"$runtime" \
      "$libdir/libmlir_c_runner_utils.$suffix" "$libdir/libmlir_runner_utils.$suffix" \
      "$runtime/libvx_std_core.$suffix"
  done
done
find tests/solver/queries -name '*.smt2' | sort > "$out/queries.txt"

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "system: $(uname -srm)"
  if [ "$(uname)" = Darwin ]; then
    echo "os: macOS $(sw_vers -productVersion)"
    echo "cpu: $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
  else
    echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //'), $(nproc) cores"
  fi
  echo "vxc: $($vxc --version 2>&1 | head -1), $vxc"
  echo "vx commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "runtime a: $runtime_a"
  echo "runtime b: $runtime_b"
  echo "clang: $(clang --version 2>&1 | head -1)"
  echo "compile: $vxc -O2 <program> --action emit-obj, then clang as in run.sh"
  echo "queries: $(wc -l < "$out/queries.txt" | tr -d ' ') files of tests/solver/queries"
  echo "rounds: $rounds, LOAD_MAX $load_max"
} > "$out/setup.txt"

echo "round,load_1min,runtime,program,input,value,unit,answer" > "$out/runs.csv"
for r in $(seq 1 "$rounds"); do
  order=$([ $(( r % 2 )) = 1 ] && echo "a b" || echo "b a")
  for side in $order; do
    wait_for_load
    l=$(load)
    "$out/drops_$side" > "$out/logs/drops_${side}_r$r.txt"
    ns=$(sed -n 's/.*ns_per_round=//p' "$out/logs/drops_${side}_r$r.txt")
    echo "$r,$l,$side,drops,,$ns,ns per round," >> "$out/runs.csv"
    wait_for_load
    l=$(load)
    VX_SMT_LIST="$out/queries.txt" "$out/queries_$side" > "$out/logs/queries_${side}_r$r.txt"
    awk -v r="$r" -v l="$l" -v s="$side" '{ print r "," l "," s ",queries," $1 "," $2 ",us," $3 }' \
      "$out/logs/queries_${side}_r$r.txt" >> "$out/runs.csv"
  done
done
