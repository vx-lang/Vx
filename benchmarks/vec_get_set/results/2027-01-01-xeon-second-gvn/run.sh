#!/bin/bash
# Runs the old and new build of each benchmark that changed, 5 rounds, pinned to vCPU 4 (its
# other thread, vCPU 12, runs nothing of ours). The order of the two builds changes in every
# second round. Each run records the 1-minute load before and after it. The benchmarksgame
# programs are timed from outside, and their output is kept as a SHA-256.
set -uo pipefail
d=$(cd "$(dirname "$0")" && pwd)
IN=${SPEEDTEST:-$HOME/go/SpeedTest}/build/benchmarksgame/input
CPU=${CPU:-4}
mkdir -p "$d/runs"
cnfs=(r3-250-1 r3-250-2 r3-250-3 r3-250-4 r3-250-5 r3-250-6)
# run <round> <name> <build> <command...>: stdout goes to runs/<round>-<name>-<build>.txt.
run() {
  local round=$1 name=$2 build=$3; shift 3
  local out="$d/runs/$round-$name-$build"
  local before start end code
  before=$(cut -d' ' -f1 /proc/loadavg)
  start=$(date +%s.%N)
  "$@" > "$out.txt" 2> "$out.err"
  code=$?
  end=$(date +%s.%N)
  echo "$round,$name,$build,$code,$(echo "$end - $start" | bc),$before,$(cut -d' ' -f1 /proc/loadavg)" >> "$d/runs/index.csv"
}
# hashed <file to read or -> <command...>: keeps only the SHA-256 of a large output.
hashed() {
  local input=$1; shift
  if [ "$input" = - ]; then "$@" | sha256sum; else "$@" < "$input" | sha256sum; fi
}
echo "round,name,build,exit,wall_seconds,load_before,load_after" > "$d/runs/index.csv"
for round in 1 2 3 4 5; do
  if ((round % 2 == 1)); then order=(old new); else order=(new old); fi
  for b in "${order[@]}"; do
    B="$d/bin"
    run "$round" math "$b" taskset -c "$CPU" "$B/math-$b"
    run "$round" powi "$b" taskset -c "$CPU" "$B/powi-$b"
    run "$round" ml_kem "$b" taskset -c "$CPU" "$B/ml_kem-$b"
    run "$round" st_bench "$b" taskset -c "$CPU" "$B/st_bench-$b"
    run "$round" step_4576 "$b" taskset -c "$CPU" "$B/step_bench-$b"
    for c in "${cnfs[@]}"; do
      run "$round" "sat_solver-$c" "$b" env VX_SAT_CNF="$d/cnf/$c.cnf" taskset -c "$CPU" "$B/sat_solver-$b"
    done
    run "$round" binarytrees "$b" taskset -c "$CPU" "$B/binarytrees-$b" 21
    run "$round" fannkuchredux "$b" taskset -c "$CPU" "$B/fannkuchredux-$b" 12
    run "$round" fasta "$b" hashed - taskset -c "$CPU" "$B/fasta-$b" 25000000
    run "$round" knucleotide "$b" hashed "$IN/fasta-25000000.txt" taskset -c "$CPU" "$B/knucleotide-$b" 0
    run "$round" revcomp "$b" hashed "$IN/fasta-100000001.txt" taskset -c "$CPU" "$B/revcomp-$b" 0
    run "$round" spectralnorm "$b" taskset -c "$CPU" "$B/spectralnorm-$b" 5500
  done
  echo "round $round done at $(date +%T), load $(cut -d' ' -f1 /proc/loadavg)"
done
echo "A/B done"
