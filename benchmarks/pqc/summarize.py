#!/usr/bin/env python3
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Prints the tables of a results folder of benchmarks/pqc/run.sh, in Markdown.

Usage: summarize.py <results folder>

The first table gives the median time of each operation in microseconds, with the fastest and
the slowest run. The second gives the speed of Vx against each other program: the time of the
other program over the time of Vx. Below 1, Vx is slower. The summary row gives the geometric
mean over the 9 operations, how many of them Vx did faster, and the smallest and largest ratio.
"""
import csv
import math
import statistics
import sys

SETS = ["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"]
OPERATIONS = ["keygen", "encaps", "decaps"]
PROGRAMS = ["vx", "vx-no-bounds-checks", "libcrux", "libcrux-portable", "mlkem-native",
            "mlkem-native-c"]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    times = {}
    with open(sys.argv[1] + "/runs.csv") as f:
        for row in csv.DictReader(f):
            key = (row["program"], row["set"], row["operation"])
            times.setdefault(key, []).append(float(row["ns_per_op"]) / 1000)
    rounds = {len(v) for v in times.values()}

    print(f"Median time in µs, with the fastest and the slowest of {'/'.join(map(str, rounds))} runs.")
    print()
    print("| Set | Operation | " + " | ".join(PROGRAMS) + " |")
    print("|---|---|" + "---:|" * len(PROGRAMS))
    for s in SETS:
        for op in OPERATIONS:
            cells = []
            for p in PROGRAMS:
                t = times[(p, s, op)]
                cells.append(f"{statistics.median(t):.2f} ({min(t):.2f}–{max(t):.2f})")
            print(f"| {s} | {op} | " + " | ".join(cells) + " |")
    print()

    others = PROGRAMS[2:]
    print("Speed of Vx against each program: its median time over the median time of Vx.")
    print()
    print("| Set | Operation | " + " | ".join(others) + " |")
    print("|---|---|" + "---:|" * len(others))
    ratios = {p: [] for p in others}
    for s in SETS:
        for op in OPERATIONS:
            vx = statistics.median(times[("vx", s, op)])
            cells = []
            for p in others:
                r = statistics.median(times[(p, s, op)]) / vx
                ratios[p].append(r)
                cells.append(f"{r:.2f}×")
            print(f"| {s} | {op} | " + " | ".join(cells) + " |")
    cells = []
    for p in others:
        r = ratios[p]
        geo = math.exp(sum(math.log(x) for x in r) / len(r))
        faster = sum(1 for x in r if x > 1)
        cells.append(f"{geo:.2f}× ({faster} of {len(r)} faster, {min(r):.2f}–{max(r):.2f})")
    print("| all | geometric mean | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
