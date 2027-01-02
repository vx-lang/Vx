"""Writes a random 3-SAT formula in DIMACS CNF: `vars` variables and round(ratio * vars)
clauses, each of 3 different variables with random signs, from Python's random with `seed`.
Usage: gen_cnf.py <vars> <ratio> <seed> <output file>"""
import random, sys

n, ratio, seed, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = random.Random(seed)
m = round(ratio * n)
with open(out, "w") as f:
    f.write(f"c random 3-SAT, {n} variables, ratio {ratio}, seed {seed}\n")
    f.write(f"p cnf {n} {m}\n")
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        f.write(" ".join(str(v if rng.random() < 0.5 else -v) for v in vs) + " 0\n")
