#!/bin/bash
# Times ML-KEM key generation, encapsulation and decapsulation in Vx, libcrux-ml-kem and
# mlkem-native, as docs/benchmarking_policy.md says. It builds each program, and then runs
# each one once in each round. It waits for an idle machine before each run.
#
# Usage: benchmarks/pqc/run.sh <results folder> [rounds]
#
# Run it from the root of the repository, after `source config.local`. MLKEM_NATIVE must name a
# checkout of github.com/pq-code-package/mlkem-native at v2.1.0. VXC names the compiler, and
# target/release/vxc is the default. On Linux, PIN_CPU=<core> pins each run to one core. The
# results folder gets runs.csv, env.txt and logs/.
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

out=$1
rounds=${2:-5}
vxc=${VXC:-target/release/vxc}
native=${MLKEM_NATIVE:?MLKEM_NATIVE must name a checkout of mlkem-native v2.1.0}
here=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
bin=$work/bin
mkdir -p "$out/logs" "$bin"

# A run starts when the 1-minute load average is below this. A busy machine gives wrong times, so
# the script stops if the load stays higher for 10 minutes.
idle_load=${IDLE_LOAD:-2.0}

load() {
    python3 -c 'import os; print(f"{os.getloadavg()[0]:.2f}")'
}

wait_for_idle() {
    for _ in $(seq 120); do
        if python3 -c "import os, sys; sys.exit(os.getloadavg()[0] >= $idle_load)"; then
            return
        fi
        sleep 5
    done
    echo "FAIL: the load average was still $(load) after 10 minutes. A run starts only below $idle_load." >&2
    exit 1
}

# Keeps a Mac awake during a run. On Linux, PIN_CPU=<core> runs the program on that core.
awake() {
    if command -v caffeinate > /dev/null; then
        caffeinate -dims "$@"
    elif [ -n "${PIN_CPU:-}" ]; then
        taskset -c "$PIN_CPU" "$@"
    else
        "$@"
    fi
}

echo "Building the programs"
env VX_NO_AST_FALLBACK=1 "$vxc" -O2 --action emit-exe --package vx_pqc=packages/vx_pqc \
    "$here/ml_kem.vx" -o "$bin/vx"
env VX_NO_AST_FALLBACK=1 "$vxc" -O2 -fno-bounds-checks --action emit-exe \
    --package vx_pqc=packages/vx_pqc "$here/ml_kem.vx" -o "$bin/vx-no-bounds-checks"
make -s -C "$native" lib OPT=1 AUTO=1 BUILD_DIR=build-native > "$out/logs/build-mlkem-native.txt" 2>&1
make -s -C "$native" lib OPT=0 AUTO=1 BUILD_DIR=build-c > "$out/logs/build-mlkem-native-c.txt" 2>&1
cc -O3 -std=c99 -o "$bin/mlkem-native" "$here/mlkem_native.c" "$native/build-native/libmlkem.a"
cc -O3 -std=c99 -o "$bin/mlkem-native-c" "$here/mlkem_native.c" "$native/build-c/libmlkem.a"
CARGO_TARGET_DIR="$work/cargo-target" cargo build -q --release \
    --manifest-path "$here/libcrux/Cargo.toml"
cp "$work/cargo-target/release/ml_kem_libcrux_bench" "$bin/libcrux"

{
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "uname: $(uname -srm)"
    if command -v sw_vers > /dev/null; then
        echo "macOS: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
        echo "cpu: $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores"
        echo "memory: $(($(sysctl -n hw.memsize) / 1073741824)) GB"
    else
        echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
        echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //'), $(nproc) cores"
        echo "cpu flags: $(grep -m1 '^flags' /proc/cpuinfo | grep -o -w 'avx2\|bmi2\|avx512f' | tr '\n' ' ')"
        echo "memory: $(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo) GB"
    fi
    echo "vx commit: $(git rev-parse HEAD)"
    echo "vxc: $vxc, $("$vxc" --version 2>&1 | head -1), which compiles for -mcpu=native"
    echo "mlkem-native commit: $(git -C "$native" rev-parse HEAD)"
    echo "libcrux-ml-kem: $(grep -A1 'name = "libcrux-ml-kem"' "$here/libcrux/Cargo.lock" | grep version)"
    echo "cc: $(cc --version | head -1)"
    echo "rustc: $(rustc --version)"
    echo "idle load: below $idle_load"
    echo "pinned core: ${PIN_CPU:-none}"
} > "$out/env.txt"

programs=(vx vx-no-bounds-checks libcrux libcrux-portable mlkem-native mlkem-native-c)
echo "round,program,set,operation,runs,total_ns,ns_per_op,load_before,load_after" > "$out/runs.csv"
for round in $(seq "$rounds"); do
    # Each round starts one program later in the list, and odd rounds go backwards.
    order=()
    for i in "${!programs[@]}"; do
        order+=("${programs[$(((i + round) % ${#programs[@]}))]}")
    done
    if ((round % 2 == 1)); then
        backwards=()
        for ((i = ${#order[@]} - 1; i >= 0; i--)); do
            backwards+=("${order[$i]}")
        done
        order=("${backwards[@]}")
    fi
    for program in "${order[@]}"; do
        wait_for_idle
        before=$(load)
        log=$out/logs/round$round-$program.txt
        case $program in
        libcrux-portable) awake "$bin/libcrux" portable > "$log" ;;
        mlkem-native-c) awake "$bin/mlkem-native-c" mlkem-native-c > "$log" ;;
        vx-no-bounds-checks) awake "$bin/vx-no-bounds-checks" | sed 's/^vx /vx-no-bounds-checks /' > "$log" ;;
        *) awake "$bin/$program" > "$log" ;;
        esac
        after=$(load)
        awk -v round="$round" -v before="$before" -v after="$after" \
            'NF == 5 && $3 != "check" { printf "%s,%s,%s,%s,%s,%s,%.1f,%s,%s\n", round, $1, $2, $3, $4, $5, $5 / $4, before, after }' \
            "$log" >> "$out/runs.csv"
        echo "round $round: $program, load $before before the run and $after after it"
    done
done

# Every program must give the same shared secret and ciphertext for each parameter set.
if [ "$(cat "$out"/logs/round*.txt | awk '$3 == "check" { print $2, $4, $5 }' | sort -u | wc -l)" -ne 3 ]; then
    echo "FAIL: the programs gave different shared secrets or ciphertexts" >&2
    exit 1
fi
echo "Every program gave the same shared secrets and ciphertexts."
