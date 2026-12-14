"""Runs the simplifying build on each competition file with a step limit of 1, 3 times.

Writes a CSV: the counts of the simplification and the median, fastest and slowest simplify_s.
Usage: simplify_counts.py <solve program> <file list> <input folder> <out csv>
"""
import csv
import os
import statistics
import subprocess
import sys


def fields(text):
    d = {}
    for word in text.split():
        if "=" in word:
            k, v = word.split("=", 1)
            d[k] = v
    return d


def header(path):
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("p "):
                p = line.split()
                return p[2], p[3]
    return "", ""


def main(program, listing, folder, out):
    files = [l.split()[0] for l in open(listing) if l.startswith("main2025/")]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "variables", "clauses", "eliminated", "subsumed", "strengthened",
                    "simplify_s_median", "simplify_s_fastest", "simplify_s_slowest"])
        for name in files:
            path = os.path.join(folder, name)
            env = dict(os.environ, VX_SAT_CNF=path, VX_SAT_STEPS="1")
            times, counts = [], None
            for _ in range(3):
                p = subprocess.run([program], env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, timeout=600)
                d = fields(p.stdout.decode(errors="replace"))
                times.append(float(d["simplify_s"]))
                c = (d["eliminated"], d["subsumed"], d["strengthened"])
                assert counts in (None, c), f"{name}: the counts changed between runs"
                counts = c
            v, c = header(path)
            w.writerow([os.path.basename(name)[:8], v, c, *counts,
                        f"{statistics.median(times):.3f}", f"{min(times):.3f}",
                        f"{max(times):.3f}"])
            f.flush()
            print(name, counts, statistics.median(times), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
