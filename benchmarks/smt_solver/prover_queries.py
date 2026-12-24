# ===- prover_queries.py - Vx Compiler -------------------------------------===#
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ===------------------------------------------------------------------------===#
"""Times the solver written in Vx against z3 on the queries of prover.rs.

README.md in this folder says what it measures. Run it from a checkout, after `source config.local`:

    caffeinate -dims venv/bin/python benchmarks/smt_solver/prover_queries.py <queries> /tmp/prover-bench

<queries> is a folder that `VX_SOLVER=z3 VX_SOLVER_QUERIES=<queries> cargo test` wrote. The script
writes setup.txt, round<N>.csv and summary.txt into the second folder.
"""

import argparse
import math
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import build, cargo_env, first_line, library, machine, run, wait_for_quiet  # noqa: E402

TEST = "hir::prover::tests::bench_queries_against_z3"
SOLVERS = ("z3", "vx")


def rounds(queries, out, n, load_max, env, setup):
    count = len(list(queries.glob("*.smt2")))
    for r in range(1, n + 1):
        order = "vx,z3" if r % 2 == 0 else "z3,vx"
        load = wait_for_quiet(load_max)
        setup.append(f"round {r}: order {order}, load {load}")
        print(f"==> round {r} ({order})", flush=True)
        cmd = ["cargo", "test", "--release", "--lib", TEST, "--", "--ignored", "--nocapture",
               "--test-threads", "1"]
        e = dict(env, VX_BENCH_ORDER=order, VX_BENCH_QUERIES=str(queries))
        result = run(cmd, env=e, check=False)
        # libtest prints the name of the test and the first line of output on one line.
        lines = re.findall(r"csv,.*", result.stdout)
        if result.returncode != 0 or len(lines) != 2 * count:
            sys.exit(f"error: round {r} gave {len(lines)} lines for {count} queries:\n"
                     f"{result.stdout[-2000:]}{result.stderr[-2000:]}")
        (out / f"round{r}.csv").write_text("\n".join(lines) + "\n")


def summary(out):
    times, logic, answers = {}, {}, {}
    files = sorted(out.glob("round*.csv"))
    totals = {(s, f.name): 0.0 for s in SOLVERS for f in files}
    for f in files:
        for line in f.read_text().split():
            _, name, lg, solver, us, answer = line.split(",")
            times.setdefault((name, solver), []).append(float(us))
            logic[name] = lg
            answers.setdefault((name, solver), set()).add(answer)
            totals[(solver, f.name)] += float(us) / 1e6
    text = [f"{len(logic)} queries, {len(files)} rounds. A time is the median of the rounds, with the",
            "fastest and the slowest round in brackets.", ""]
    text.append("All queries, the sum of each round, in seconds:")
    for s in SOLVERS:
        t = [totals[(s, f.name)] for f in files]
        text.append(f"  {s}: {statistics.median(t):.3f} ({min(t):.3f}..{max(t):.3f})")
    text += ["", "Each logic: queries | the sum of the medians, in s: z3 | vx | geometric mean of vx/z3 "
             "| vx faster on"]
    for lg in sorted(set(logic.values())):
        names = [n for n in logic if logic[n] == lg]
        med = {s: [statistics.median(times[(n, s)]) for n in names] for s in SOLVERS}
        ratios = [v / z for z, v in zip(med["z3"], med["vx"])]
        mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
        faster = sum(r < 1 for r in ratios)
        text.append(f"  {lg}: {len(names)} | {sum(med['z3']) / 1e6:.3f} | {sum(med['vx']) / 1e6:.3f} "
                    f"| {mean:.2f} | {faster} of {len(names)}")
    text += ["", "The 10 queries with the longest median time of vx, in ms: z3 | vx"]
    slow = sorted(logic, key=lambda n: -statistics.median(times[(n, "vx")]))[:10]
    for n in slow:
        cells = []
        for s in SOLVERS:
            t = [x / 1000 for x in times[(n, s)]]
            cells.append(f"{statistics.median(t):.2f} ({min(t):.2f}..{max(t):.2f})")
        text.append(f"  {n} {logic[n]}: {cells[0]} | {cells[1]}")
    text += ["", "Answers that differ (unknown counts as no answer):"]
    differ = 0
    for n in sorted(logic):
        z, v = answers[(n, "z3")], answers[(n, "vx")]
        if z != v:
            differ += 1
            text.append(f"  {n}: z3 {'/'.join(sorted(z))}, vx {'/'.join(sorted(v))}")
    if differ == 0:
        text.append("  none")
    (out / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("queries", type=Path, help="a folder of .smt2 queries of VX_SOLVER_QUERIES")
    p.add_argument("out", type=Path, help="the folder for the results")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--load-max", type=float, default=2.0,
                   help="before each round, wait until the 1-minute load average is below this")
    p.add_argument("--no-build", action="store_true", help="use the builds in target/release")
    args = p.parse_args()
    for tool in ("clang", "llvm-config", "z3"):
        if shutil.which(tool) is None:
            sys.exit(f"error: {tool} is not on PATH. Run `source config.local` first, and install z3.")
    queries = args.queries.resolve()
    if not any(queries.glob("*.smt2")):
        sys.exit(f"error: {queries} has no .smt2 file")
    env = cargo_env()
    if not args.no_build:
        build(env)
    if not library().exists():
        sys.exit(f"error: {library()} is missing. Run without --no-build.")
    args.out.mkdir(parents=True, exist_ok=True)
    built = "at -O2 by scripts/build_solver_library.sh" if not args.no_build else "before this run"
    setup = [f"date: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}"] + machine() + [
        f"z3: {first_line(['z3', '--version'])}",
        f"rustc: {first_line(['rustc', '--version'])}",
        f"commit: {first_line(['git', 'rev-parse', 'HEAD'])}",
        f"uncommitted changes: {'yes' if run(['git', 'status', '--porcelain']).stdout.strip() else 'no'}",
        f"library: {library()}, built {built}",
        f"queries: {queries}, {len(list(queries.glob('*.smt2')))} files",
    ]
    rounds(queries, args.out, args.rounds, args.load_max, env, setup)
    (args.out / "setup.txt").write_text("\n".join(setup) + "\n")
    summary(args.out)


if __name__ == "__main__":
    main()
