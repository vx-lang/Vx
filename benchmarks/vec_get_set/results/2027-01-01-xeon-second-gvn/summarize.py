"""Usage: summarize.py <this folder> <SpeedTest>/suites/benchmarksgame/expected.json

Summarizes runs/ of run.sh: the median time of each quantity for the old and the new build,
the ratio old / new (above 1 means new is faster), and whether the results match."""
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1])  # the folder of run.sh
expected = json.loads(Path(sys.argv[2]).read_text())["outputs"]
times = defaultdict(lambda: defaultdict(list))  # quantity -> build -> [seconds]
results = defaultdict(lambda: defaultdict(set))  # quantity -> build -> {result text}
loads = []
bad = []
for row in csv.DictReader(open(d / "runs/index.csv")):
    r, name, b = row["round"], row["name"], row["build"]
    loads.append(float(row["load_before"]))
    if row["exit"] != "0":
        bad.append(f"{r} {name} {b} exit {row['exit']}")
    text = (d / f"runs/{r}-{name}-{b}.txt").read_text()
    if name in ("math", "powi"):
        for m in re.finditer(r"^vx-bench (\S+) (seconds|result) (\S+)$", text, re.M):
            q = f"{name}/{m[1]}"
            (times[q][b].append(float(m[3])) if m[2] == "seconds" else results[q][b].add(m[3]))
    elif name == "ml_kem":
        for m in re.finditer(r"^vx (ML-KEM-\d+) (\w+) (\S+)(?: (\S+))?$", text, re.M):
            q = f"ml_kem/{m[1]}/{m[2]}"
            if m[2] == "check":
                results[q][b].add(m[3] + " " + (m[4] or ""))
            else:
                times[q][b].append(int(m[4]) * 1e-9 / int(m[3]))
    elif name == "st_bench":
        for m in re.finditer(r"^(\w+) (\S+) (\S+)$", text, re.M):
            q = f"benchlang/{m[1]}"
            times[q][b].append(float(m[3]))
            results[q][b].add(m[2])
    elif name == "step_4576":
        times[name][b].append(float(re.search(r"seconds (\S+)", text)[1]))
        results[name][b].add(re.search(r"result (.*)", text)[1])
    elif name.startswith("sat_solver"):
        times[name][b].append(float(re.search(r"solve_s=(\S+)", text)[1]))

        results[name][b].add(" ".join(re.findall(r"(?:answer|conflicts|decisions|propagations|model)=\S+", text)))
    else:
        times[name][b].append(float(row["wall_seconds"]))
        digest = text.split()[0] if name in ("fasta", "knucleotide", "revcomp") else hashlib.sha256(text.encode()).hexdigest()
        ok = digest == expected[name]["sha256"]
        results[name][b].add("expected output" if ok else f"WRONG {digest[:12]}")

rows = []
for q in sorted(times):
    o, n = times[q]["old"], times[q]["new"]
    mo, mn = statistics.median(o), statistics.median(n)
    apart = max(o) < min(n) or max(n) < min(o)
    same = results[q]["old"] == results[q]["new"] and len(results[q]["old"]) <= 1
    rows.append((q, mo, min(o), max(o), mn, min(n), max(n), mo / mn, apart, same, len(o), len(n)))

print("| quantity | old median (s) | new median (s) | old / new | runs apart | same results |")
print("|---|---:|---:|---:|---|---|")
for q, mo, lo, ho, mn, ln, hn, ratio, apart, same, c1, c2 in rows:
    print(f"| {q} | {mo:.6g} ({lo:.6g}-{ho:.6g}) | {mn:.6g} ({ln:.6g}-{hn:.6g}) | {ratio:.3f} | {'yes' if apart else 'no'} | {'yes' if same else 'NO'} |")

def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")

groups = defaultdict(list)
for row in rows:
    groups[row[0].split("/")[0].split("-")[0]].append(row[7])
print()
print(f"all {len(rows)} quantities: geometric mean of old / new {geo([r[7] for r in rows]):.3f}, "
      f"new faster in {sum(r[7] > 1 for r in rows)}, runs apart in {sum(r[8] for r in rows)}")
for g, rs in sorted(groups.items()):
    print(f"  {g}: {len(rs)} quantities, geomean {geo(rs):.3f}, min {min(rs):.3f}, max {max(rs):.3f}")
print(f"apart and new faster: {[r[0] for r in rows if r[8] and r[7] > 1]}")
print(f"apart and new slower: {[r[0] for r in rows if r[8] and r[7] < 1]}")
print(f"results differ: {[r[0] for r in rows if not r[9]]}")
print(f"load before runs: min {min(loads):.2f} max {max(loads):.2f}; failed runs: {bad}")
