#!/bin/bash
# Times `vxc <file> --action <ACTION>` with two builds of vxc, <rounds> times for each file in
# <list>. Each round takes the builds in the other order. Before each run it waits until the
# 1-minute load average is below LOAD_MAX (default 2). Writes env.txt, runs.csv and one log for
# each run into <output folder>.
#
# ACTION (default emit-llvm) sets the --action. FLAGS (default none) adds flags, for example
# FLAGS="-j 8". STDOUT (default /dev/null) is the file that gets the stdout of each run.
#
# Usage: run.sh <vxc A> <vxc B> <list of .vx files> <rounds> <output folder>
# Run it from the root of a Vx checkout, after `source config.local`. Give A and B the same build
# profile, release or debug. Each vxc needs libvx_std_core and libvx_solver beside it.
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
set -eu
a=$1
b=$2
list=$3
rounds=$4
out=$5
load_max=${LOAD_MAX:-2}
action=${ACTION:-emit-llvm}
flags=${FLAGS:-}
stdout=${STDOUT:-/dev/null}
mkdir -p "$out/logs"

load() {
  if [ -r /proc/loadavg ]; then cut -d' ' -f1 /proc/loadavg; else sysctl -n vm.loadavg | awk '{print $2}'; fi
}
now() { perl -MTime::HiRes=time -e 'printf "%.3f", time'; }

{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "system: $(uname -srm)"
  if [ "$(uname)" = Darwin ]; then
    echo "os: macOS $(sw_vers -productVersion)"
    echo "cpu: $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.ncpu) cores, $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
  fi
  echo "commit: $(git rev-parse HEAD)"
  echo "A: $a ($("$a" --version 2>&1 | head -1))"
  echo "B: $b ($("$b" --version 2>&1 | head -1))"
  echo "load_max: $load_max"
  echo "command: <vxc> <file> --action $action $flags -o /dev/null > $stdout"
} > "$out/env.txt"

echo "round,build,file,seconds,exit,load_1min" > "$out/runs.csv"
for r in $(seq 1 "$rounds"); do
  if [ $((r % 2)) -eq 1 ]; then order="A B"; else order="B A"; fi
  while IFS= read -r f; do
    for name in $order; do
      if [ "$name" = A ]; then vxc=$a; else vxc=$b; fi
      while [ "$(echo "$(load) >= $load_max" | bc)" -eq 1 ]; do sleep 5; done
      l=$(load)
      log="$out/logs/r$r-$name-$(basename "$f" .vx).log"
      start=$(now)
      set +e
      # FLAGS holds several words, so it is not quoted.
      # shellcheck disable=SC2086
      "$vxc" "$f" --action "$action" $flags -o /dev/null > "$stdout" 2> "$log"
      code=$?
      set -e
      end=$(now)
      echo "$r,$name,$f,$(echo "$end - $start" | bc),$code,$l" >> "$out/runs.csv"
    done
  done < "$list"
done
