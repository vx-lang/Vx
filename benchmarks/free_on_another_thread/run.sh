#!/bin/bash
# Times messages.vx with the system allocator and with each allocator named on the command line.
# The program is compiled once at -O2. Each allocator library is loaded before libc with
# LD_PRELOAD (Linux) or DYLD_INSERT_LIBRARIES (macOS), so the program and the runtime both use
# it. On Linux with glibc, the script also runs glibc with a larger thread cache (glibc_tcache).
#
# Each round runs every allocator, both task runtimes (one thread for each task, and shared), both
# modes (same and cross) and each count in TASK_COUNTS. The next round runs the allocators in the
# other order. Before each run, the script waits until the 1-minute load average is below
# LOAD_MAX. It writes setup.txt, runs.csv, summary.csv and the output of each run into
# <output folder>.
#
# Usage: run.sh <vxc> <runtime folder> <rounds> <output folder> [<name>=<library> ...]
# Example: run.sh target/release/vxc target/release 5 /tmp/frees \
#            jemalloc=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2
# The runtime folder holds a release build of libvx_std_core, from
# `cargo build --release -p vx_std_core`. Run the script from the root of a Vx checkout, after
# `source config.local`.
#
# Settings from the environment, with their defaults: TASK_COUNTS ("2 16"), MESSAGES (960000),
# NODES (64), RUNTIMES ("thread shared"), TCACHE_COUNT (1024), LOAD_MAX (2).
set -e
vxc=$1
runtime=$(cd "$2" && pwd)
rounds=$3
out=$4
shift 4
here=$(dirname "$0")
task_counts=${TASK_COUNTS:-2 16}
messages=${MESSAGES:-960000}
nodes=${NODES:-64}
runtimes=${RUNTIMES:-thread shared}
tcache_count=${TCACHE_COUNT:-1024}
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

# The allocators, as "name=library". The system allocator has no library.
allocators=("system=")
if [ "$(uname)" = Linux ] && ldd --version 2>&1 | head -1 | grep -qi -e glibc -e "gnu libc"; then
  allocators+=("glibc_tcache=")
fi
for a in "$@"; do
  lib=${a#*=}
  [ -r "$lib" ] || { echo "cannot read the allocator library $lib" >&2; exit 1; }
  allocators+=("$a")
done

# The program is built in a temporary folder, so the output folder holds only text.
build=$(mktemp -d "${TMPDIR:-/tmp}/free_on_another_thread.XXXXXX")
trap 'rm -rf "$build"' EXIT
libdir=$(llvm-config --libdir)
suffix=$([ "$(uname)" = Darwin ] && echo dylib || echo so)
linux_flags=$([ "$(uname)" = Linux ] && echo "-Wl,--allow-shlib-undefined" || true)
"$vxc" -O2 "$here/messages.vx" --action emit-obj -o "$build/messages.o" > "$out/logs/compile.txt" 2>&1
clang "$build/messages.o" -o "$build/messages" -Wl,-rpath,"$libdir" -Wl,-rpath,"$runtime" \
  "$libdir/libmlir_c_runner_utils.$suffix" "$libdir/libmlir_runner_utils.$suffix" \
  "$runtime/libvx_std_core.$suffix" $linux_flags -lm

# Run the program with one allocator. The arguments are the allocator, the runtime, the mode and
# the task count. It prints the line of the program.
run_one() {
  local name=$1 lib=$2 task_runtime=$3 mode=$4 tasks=$5
  local preload=() runtime_env=()
  if [ "$name" = glibc_tcache ]; then
    preload=("GLIBC_TUNABLES=glibc.malloc.tcache_count=$tcache_count")
  elif [ -n "$lib" ] && [ "$(uname)" = Darwin ]; then
    preload=("DYLD_INSERT_LIBRARIES=$lib")
  elif [ -n "$lib" ]; then
    preload=("LD_PRELOAD=$lib")
  fi
  if [ "$task_runtime" = shared ]; then
    runtime_env=("VX_TASK_RUNTIME=shared")
  fi
  env "${preload[@]}" "${runtime_env[@]}" MODE="$mode" TASKS="$tasks" MESSAGES="$messages" \
    NODES="$nodes" "$build/messages"
}

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "system: $(uname -srm)"
  if [ "$(uname)" = Darwin ]; then
    echo "os: macOS $(sw_vers -productVersion)"
    echo "cpu: $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
  else
    echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //'), $(nproc) cores"
    echo "libc: $(ldd --version 2>&1 | head -1)"
  fi
  echo "vxc: $($vxc --version 2>&1 | head -1), $vxc"
  echo "vx commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "runtime: $runtime"
  echo "clang: $(clang --version 2>&1 | head -1)"
  echo "compile: $vxc -O2 messages.vx --action emit-obj, then clang as in run.sh"
  for a in "${allocators[@]}"; do
    name=${a%%=*}
    lib=${a#*=}
    if [ "$name" = glibc_tcache ]; then
      echo "allocator $name: glibc with GLIBC_TUNABLES=glibc.malloc.tcache_count=$tcache_count"
    elif [ -n "$lib" ]; then
      package=""
      if command -v dpkg > /dev/null; then
        package=$(dpkg -S "$(readlink -f "$lib")" 2>/dev/null | cut -d: -f1 | head -1)
        [ -n "$package" ] && package=", package $package $(dpkg-query -W -f '${Version}' "$package")"
      fi
      echo "allocator $name: $(readlink -f "$lib")$package"
    else
      echo "allocator $name: the C library's malloc"
    fi
  done
  echo "task runtimes: $runtimes"
  echo "task counts: $task_counts"
  echo "messages: $messages, nodes: $nodes"
  echo "rounds: $rounds, LOAD_MAX $load_max"
} > "$out/setup.txt"

echo "round,load_1min,allocator,runtime,mode,tasks,messages,nodes,seconds,messages_per_second" > "$out/runs.csv"
for r in $(seq 1 "$rounds"); do
  order=("${allocators[@]}")
  if [ $(( r % 2 )) = 0 ]; then
    order=()
    for (( i = ${#allocators[@]} - 1; i >= 0; i-- )); do order+=("${allocators[$i]}"); done
  fi
  for a in "${order[@]}"; do
    name=${a%%=*}
    lib=${a#*=}
    for task_runtime in $runtimes; do
      for mode in same cross; do
        for tasks in $task_counts; do
          wait_for_load
          l=$(load)
          log="$out/logs/${name}_${task_runtime}_${mode}_${tasks}_r$r.txt"
          run_one "$name" "$lib" "$task_runtime" "$mode" "$tasks" > "$log" 2>&1
          line=$(grep '^mode=' "$log")
          seconds=$(echo "$line" | sed 's/.* seconds=\([^ ]*\).*/\1/')
          rate=$(echo "$line" | sed 's/.*messages_per_second=//')
          echo "$r,$l,$name,$task_runtime,$mode,$tasks,$messages,$nodes,$seconds,$rate" >> "$out/runs.csv"
        done
      done
    done
  done
done

# The median, the slowest and the fastest run of each case.
echo "allocator,runtime,mode,tasks,runs,median_messages_per_second,min,max" > "$out/summary.csv"
tail -n +2 "$out/runs.csv" | cut -d, -f3-6 | sort -u | while IFS=, read -r name task_runtime mode tasks; do
  awk -F, -v a="$name" -v t="$task_runtime" -v m="$mode" -v n="$tasks" \
    '$3 == a && $4 == t && $5 == m && $6 == n { print $10 }' "$out/runs.csv" | sort -g | awk \
    -v key="$name,$task_runtime,$mode,$tasks" '
      { v[NR] = $1 }
      END {
        median = (NR % 2) ? v[(NR + 1) / 2] : (v[NR / 2] + v[NR / 2 + 1]) / 2
        printf "%s,%d,%.0f,%.0f,%.0f\n", key, NR, median, v[1], v[NR]
      }'
done >> "$out/summary.csv"
