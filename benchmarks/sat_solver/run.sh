#!/bin/bash
# Runs the solver of std::algo::sat, CaDiCaL and Kissat on each .cnf file under <folder>, <runs>
# times, with a limit of <seconds> on each run. Writes setup.txt, runs.csv and summary.txt into
# <output folder>. Before each run it waits until the 1-minute load average is below LOAD_MAX
# (default 2).
#
# Usage: run.sh <vxc> <cadical> <kissat> <folder> <runs> <seconds> <output folder>
# Run it from the root of a Vx checkout, after `source config.local`, with a release build of vxc.
set -e
vxc=$1
cadical=$2
kissat=$3
folder=$4
runs=$5
limit=$6
out=$7
src=$(dirname "$0")/solve.vx
load_max=${LOAD_MAX:-2}
mkdir -p "$out"

load() {
  if [ -r /proc/loadavg ]; then cut -d' ' -f1 /proc/loadavg; else sysctl -n vm.loadavg | awk '{print $2}'; fi
}

# The Vx program, compiled once at -O2 and linked as the JIT of vxc links it.
"$vxc" -O2 "$src" --action emit-obj -o "$out/solve.o" > "$out/compile.log" 2>&1
libdir=$(llvm-config --libdir)
runtime=$(cd "$(dirname "$vxc")" && pwd)
suffix=$([ "$(uname)" = Darwin ] && echo dylib || echo so)
clang "$out/solve.o" -o "$out/solve" -Wl,-rpath,"$libdir" -Wl,-rpath,"$runtime" \
  "$libdir/libmlir_c_runner_utils.$suffix" "$libdir/libmlir_runner_utils.$suffix" "$runtime/libvx_std_core.$suffix"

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
  echo "vxc: $($vxc --version 2>&1 | head -1)"
  echo "vx commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "cadical: $($cadical --version 2>&1 | head -1)"
  echo "kissat: $($kissat --version 2>&1 | head -1)"
  echo "clang: $(clang --version 2>&1 | head -1)"
  echo "commands: VX_SAT_CNF=<file> $out/solve | $cadical -q <file> | $kissat -q <file>"
  echo "compile: $vxc -O2 $src --action emit-obj, then clang as in run.sh"
  echo "limit: $limit s for each run, $runs runs, LOAD_MAX $load_max"
  echo "folder: $folder ($(find "$folder" -name '*.cnf' | wc -l | tr -d ' ') files)"
} > "$out/setup.txt"

echo "run,load_1min,family,file,solver,answer,seconds" > "$out/runs.csv"
files=$(find "$folder" -name '*.cnf' | sort)
for r in $(seq 1 "$runs"); do
  # Each run takes the solvers in another order.
  case $(( r % 3 )) in
    1) order="vx cadical kissat" ;;
    2) order="cadical kissat vx" ;;
    0) order="kissat vx cadical" ;;
  esac
  for f in $files; do
    family=$(basename "$(dirname "$f")")
    for solver in $order; do
      while (( $(echo "$(load) > $load_max" | bc) )); do sleep 5; done
      l=$(load)
      case $solver in
        vx) cmd=(env VX_SAT_CNF="$f" "$out/solve") ;;
        cadical) cmd=("$cadical" -q "$f") ;;
        kissat) cmd=("$kissat" -q "$f") ;;
      esac
      result=$(python3 -I - "$limit" "${cmd[@]}" <<'PY'
import subprocess, sys, time
limit = float(sys.argv[1])
start = time.monotonic()
try:
    p = subprocess.run(sys.argv[2:], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=limit)
    seconds = time.monotonic() - start
    out = p.stdout.decode(errors="replace")
    answer = {10: "sat", 20: "unsat"}.get(p.returncode, "error")
    if "model=wrong" in out:
        answer = "wrong_model"
except subprocess.TimeoutExpired:
    seconds, answer = limit, "timeout"
print(f"{answer},{seconds:.3f}")
PY
)
      echo "$r,$l,$family,$(basename "$f"),$solver,$result" >> "$out/runs.csv"
    done
  done
done

# For each family and solver: the instances solved in every run, the PAR-2 score (the mean time,
# with each unsolved run counted as twice the limit), and the median, fastest and slowest time
# of the runs. It also lists each instance where two solvers gave different answers.
python3 -I - "$out/runs.csv" "$limit" <<'PY' | tee "$out/summary.txt"
import csv, statistics, sys
from collections import defaultdict
limit = float(sys.argv[2])
rows = list(csv.DictReader(open(sys.argv[1])))
times = defaultdict(list)
answers = defaultdict(set)
for r in rows:
    key = (r["family"], r["solver"])
    t = float(r["seconds"]) if r["answer"] in ("sat", "unsat") else 2 * limit
    times[key + (r["file"],)].append(t)
    if r["answer"] in ("sat", "unsat"):
        answers[(r["family"], r["file"])].add(r["answer"])
families = sorted({r["family"] for r in rows})
solvers = ["vx", "cadical", "kissat"]
print(f"seconds; an unsolved run counts as {2 * limit:g} (PAR-2)")
print("| family | solver | solved | PAR-2 | median | fastest | slowest |")
print("|---|---|---|---|---|---|---|")
for fam in families:
    for s in solvers:
        per_file = {k[2]: v for k, v in times.items() if k[0] == fam and k[1] == s}
        if not per_file:
            continue
        medians = [statistics.median(v) for v in per_file.values()]
        solved = sum(1 for v in per_file.values() if max(v) < 2 * limit)
        every = [t for v in per_file.values() for t in v]
        print(f"| {fam} | {s} | {solved}/{len(per_file)} | {statistics.mean(medians):.3f} | "
              f"{statistics.median(every):.3f} | {min(every):.3f} | {max(every):.3f} |")
wrong = [r for r in rows if r["answer"] in ("wrong_model", "error")]
disagree = [k for k, v in answers.items() if len(v) > 1]
print(f"runs with a wrong model or an error: {len(wrong)}")
print(f"instances where two solvers disagree: {len(disagree)} {disagree[:5]}")
PY
