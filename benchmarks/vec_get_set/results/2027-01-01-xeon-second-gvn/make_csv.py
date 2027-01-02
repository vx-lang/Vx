"""Writes runs.csv from runs/ of run_ab.sh: one row for each quantity of each run."""
import csv
import hashlib
import re
import sys
from pathlib import Path

d = Path(sys.argv[1])
out = csv.writer(open(sys.argv[2], "w", newline=""), lineterminator="\n")
out.writerow(["round", "program", "build", "quantity", "seconds", "result", "load_before", "load_after"])
for row in csv.DictReader(open(d / "runs/index.csv")):
    r, name, b = row["round"], row["name"], row["build"]
    text = (d / f"runs/{r}-{name}-{b}.txt").read_text()
    loads = [row["load_before"], row["load_after"]]
    rows = []
    if name in ("math", "powi"):
        res = dict(re.findall(r"^vx-bench (\S+) result (\S+)$", text, re.M))
        for q, s in re.findall(r"^vx-bench (\S+) seconds (\S+)$", text, re.M):
            rows.append((q, s, res.get(q, "")))
    elif name == "ml_kem":
        checks = dict(re.findall(r"^vx (ML-KEM-\d+) check (.*)$", text, re.M))
        for kem, op, n, ns in re.findall(r"^vx (ML-KEM-\d+) (keygen|encaps|decaps) (\d+) (\d+)$", text, re.M):
            rows.append((f"{kem}/{op}", f"{int(ns) * 1e-9 / int(n):.9g}", checks.get(kem, "")))
    elif name == "st_bench":
        for q, res, s in re.findall(r"^(\w+) (\S+) (\S+)$", text, re.M):
            rows.append((q, s, res))
    elif name == "step_4576":
        rows.append(("step", re.search(r"seconds (\S+)", text)[1], re.search(r"result (.*)", text)[1]))
    elif name.startswith("sat_solver"):
        res = " ".join(re.findall(r"(?:answer|conflicts|decisions|propagations|model)=\S+", text))
        rows.append((name.split("-", 1)[1], re.search(r"solve_s=(\S+)", text)[1], res))
    else:
        digest = text.split()[0] if name in ("fasta", "knucleotide", "revcomp") else hashlib.sha256(text.encode()).hexdigest()
        rows.append(("wall", row["wall_seconds"], f"sha256 {digest}"))
    program = "sat_solver" if name.startswith("sat_solver") else name
    for q, s, res in rows:
        out.writerow([r, program, b, q, s, res] + loads)
