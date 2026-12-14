#!/usr/bin/env python3
# Prints the median, fastest and slowest run of each build for each file in a runs.csv of
# run.sh, the ratio B/A of the medians, and the geometric mean of the ratios.
#
# Usage: summary.py <runs.csv>
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
import csv
import math
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
files = list(dict.fromkeys(r["file"] for r in rows))
loads = [float(r["load_1min"]) for r in rows]
failed = [r for r in rows if r["exit"] != "0"]
print(f"{len(rows)} runs, {len({r['round'] for r in rows})} rounds, {len(failed)} with a nonzero exit code.")
print(f"The 1-minute load at the start of a run: mean {statistics.mean(loads):.2f}, highest {max(loads):.2f}.")
print()
print("| file | A (s) | B (s) | B / A |")
print("|---|---|---|---|")
ratios = []
for f in files:
    t = {b: sorted(float(r["seconds"]) for r in rows if r["file"] == f and r["build"] == b) for b in "AB"}
    a, b = statistics.median(t["A"]), statistics.median(t["B"])
    ratios.append(b / a)
    name = f.split("/")[-1]
    print(f"| {name} | {a:.3f} ({t['A'][0]:.3f}–{t['A'][-1]:.3f}) "
          f"| {b:.3f} ({t['B'][0]:.3f}–{t['B'][-1]:.3f}) | {b / a:.3f} |")
print()
geo = math.exp(statistics.mean(math.log(x) for x in ratios))
print(f"Geometric mean of B / A: {geo:.3f}, from {min(ratios):.3f} to {max(ratios):.3f}. "
      f"B is faster on {sum(x < 1 for x in ratios)} of {len(ratios)} files.")
