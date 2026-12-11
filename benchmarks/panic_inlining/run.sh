#!/bin/zsh
# Runs panic_loops.vx with two release builds of vxc, at -O2 and at -O3, alternating the
# compilers. Writes runs.csv and one log for each run into <output folder>. Runs only on macOS:
# it uses zsh and `sysctl vm.loadavg`.
#
# Usage: run.sh <vxc of main> <vxc of the PR> <rounds> <output folder>
# Run it from the root of a Vx checkout, after `source config.local`.
set -e
base=$1
pr=$2
rounds=$3
out=$4
src=$(dirname $0)/panic_loops.vx
mkdir -p $out/logs
echo "round,opt,compiler,loop,microseconds,result,load_1min" > $out/runs.csv
for r in $(seq 1 $rounds); do
  # Alternate which compiler goes first in each round.
  if (( r % 2 == 1 )); then order=(main pr); else order=(pr main); fi
  for opt in O2 O3; do
    for c in $order; do
      if [[ $c == main ]]; then vxc=$base; else vxc=$pr; fi
      # Wait until the 1-minute load average is below 6. The program uses one core, and the M2
      # Pro has 6 performance cores. A virtual machine kept about 2 cores busy.
      while (( $(sysctl -n vm.loadavg | awk '{print $2}') > 6.0 )); do sleep 5; done
      load=$(sysctl -n vm.loadavg | awk '{print $2}')
      log=$out/logs/round${r}_${opt}_$c.txt
      $vxc -$opt $src > $log 2>&1
      grep -E '^(no_check|one_check|two_checks|unwrap|expect) ' $log | while read -r loop us result; do
        echo "$r,$opt,$c,$loop,$us,$result,$load" >> $out/runs.csv
      done
    done
  done
done
