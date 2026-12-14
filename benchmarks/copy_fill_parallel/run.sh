#!/bin/bash
# Runs copy_fill.vx <runs> times and writes runs.csv, setup.txt, summary.txt and one log for each
# run into <output folder>. Before each run it waits until the 1-minute load average is below
# LOAD_MAX (default 2), and it records the load in runs.csv.
#
# Usage: run.sh <vxc> <runs> <output folder>
# Run it from the root of a Vx checkout, after `source config.local`. It needs Linux: the fresh
# fills use the mmap flags of Linux.
set -e
vxc=$1
runs=$2
out=$3
src=$(dirname "$0")/copy_fill.vx
load_max=${LOAD_MAX:-2}
mkdir -p "$out/logs"

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "system: $(uname -srm)"
  echo "os: $(. /etc/os-release && echo "$PRETTY_NAME")"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
  echo "cpus: $(nproc)"
  echo "numa nodes: $(ls -d /sys/devices/system/node/node* | wc -l)"
  for n in /sys/devices/system/node/node*; do echo "  $(basename "$n"): cpus $(cat "$n/cpulist")"; done
  echo "c library: $(ldd --version 2>&1 | head -1)"
  echo "VX_COPY_THREADS: ${VX_COPY_THREADS:-not set, so one thread for each CPU}"
  echo "vxc: $($vxc --version 2>&1 | head -1)"
  echo "vx commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "llc: $(llc --version 2>&1 | grep -m1 -i 'llvm version' | sed 's/^ *//')"
  echo "command: $vxc -O2 $src"
} > "$out/setup.txt"

echo "run,load_1min,bytes,round,routine,gb_per_s" > "$out/runs.csv"
for r in $(seq 1 "$runs"); do
  while (( $(echo "$(cut -d' ' -f1 /proc/loadavg) > $load_max" | bc) )); do sleep 5; done
  l=$(cut -d' ' -f1 /proc/loadavg)
  log=$out/logs/run$r.txt
  if ! "$vxc" -O2 "$src" > "$log" 2>&1; then
    echo "run $r: vxc failed, see $log"
    exit 1
  fi
  grep -E '^[0-9]+,' "$log" | sed "s/^/$r,$l,/" >> "$out/runs.csv"
  if grep -q 'wrong result' "$log"; then echo "run $r: a routine gave a wrong result, see $log"; fi
done

# The median, the slowest and the fastest of each routine at each size, over every round of every
# run, and the median of each parallel routine divided by the median of its one-thread routine.
python3 -I - "$out/runs.csv" <<'PY' | tee "$out/summary.txt"
import csv, statistics, sys
rates = {}
for row in csv.DictReader(open(sys.argv[1])):
    rates.setdefault((int(row['bytes']), row['routine']), []).append(float(row['gb_per_s']))
pairs = [('copy_parallel', 'memcpy'), ('fill_parallel', 'memset'), ('fresh_fill_parallel', 'fresh_memset')]
print('GB/s: median (slowest-fastest)')
print('| MiB | ' + ' | '.join(f'{p} | {o} | ratio' for p, o in pairs) + ' |')
print('|---' * (1 + 3 * len(pairs)) + '|')
for n in sorted({k[0] for k in rates}):
    cells = []
    for p, o in pairs:
        mp, mo = statistics.median(rates[(n, p)]), statistics.median(rates[(n, o)])
        for r, m in [(p, mp), (o, mo)]:
            cells.append(f'{m:.1f} ({min(rates[(n, r)]):.1f}-{max(rates[(n, r)]):.1f})')
        cells.append(f'{mp / mo:.2f}')
    print(f'| {n >> 20} | ' + ' | '.join(cells) + ' |')
PY
