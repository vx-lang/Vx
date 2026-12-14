#!/usr/bin/env python3
"""Prints the tables of the README from a runs.csv that run.sh wrote.

Usage: summarize.py <runs.csv>

For each -O level and loop: the median of the runs in milliseconds, with the fastest and the
slowest run, for main and for the PR, and main / PR. Then the geometric mean of main / PR over
the loops, and the number of loops where the PR was faster.
"""
import csv
import math
import statistics
import sys
from collections import defaultdict

LOOPS = ["no_check", "one_check", "two_checks", "unwrap", "expect"]

times = defaultdict(list)
results = set()
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        times[(row["opt"], row["compiler"], row["loop"])].append(int(row["microseconds"]) / 1000)
        results.add(row["result"])

print(f"Results printed by the runs: {sorted(results)}")
for opt in ["O2", "O3"]:
    print(f"\n-{opt}\n")
    print("| Loop | `main` | PR | `main` / PR |")
    print("|---|---|---|---|")
    ratios = []
    for loop in LOOPS:
        cells = []
        medians = []
        for c in ["main", "pr"]:
            t = times[(opt, c, loop)]
            m = statistics.median(t)
            medians.append(m)
            cells.append(f"{m:.1f} ({min(t):.1f}–{max(t):.1f})")
        ratio = medians[0] / medians[1]
        ratios.append(ratio)
        runs = len(times[(opt, "main", loop)])
        print(f"| `{loop}` | {cells[0]} | {cells[1]} | {ratio:.2f}× |")
    geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    faster = sum(r > 1 for r in ratios)
    print(f"\nGeometric mean of main / PR: {geo:.2f}×. The PR was faster on {faster} of "
          f"{len(ratios)} loops. Smallest {min(ratios):.2f}×, largest {max(ratios):.2f}×. "
          f"{runs} runs each.")
