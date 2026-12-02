#!/usr/bin/env python3
# ===- run.py - Vx Compiler -------------------------------------------------===#
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# ===------------------------------------------------------------------------===#
"""Times the solver written in Vx against z3 on the obligations of seam.rs.

README.md in this folder says what it measures. Run it from a checkout, after `source config.local`:

    caffeinate -dims venv/bin/python benchmarks/smt_solver/run.py /tmp/smt-bench

It writes setup.txt, round<N>.csv, compile.csv and summary.txt into the folder.
"""

import argparse
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST = "seam::tests::bench_vx_against_z3"
# 8 lines for each solver (the start and 7 obligations), and 3 for each obligation of the split.
LINES_PER_ROUND = 37
# A program with one relaxed transfer: one seam obligation, which gets the warning W1027.
FIXTURE = "tests/warnings/pass/w1027_relaxed_transfer_loses_visibility.vx"


def run(cmd, env=None, check=True):
    return subprocess.run(cmd, cwd=ROOT, env=env, check=check, capture_output=True, text=True)


def first_line(cmd):
    try:
        return run(cmd).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown"


def cargo_env():
    env = dict(os.environ)
    env.setdefault("CARGO_BUILD_JOBS", str(max(1, (os.cpu_count() or 4) - 2)))
    # On macOS 27, the strip of the release profile makes proc-macro libraries that the loader
    # refuses. Stripping does not change the speed of the code.
    if platform.system() == "Darwin":
        env["CARGO_PROFILE_RELEASE_STRIP"] = "none"
    env.pop("VX_SOLVER", None)
    return env


def build(env):
    for cmd in (
        ["cargo", "build", "--release"],
        ["cargo", "test", "--release", "--lib", "--no-run"],
        ["scripts/build_solver_library.sh", "target/release/vxc"],
    ):
        print("==>", " ".join(cmd), flush=True)
        out = subprocess.run(cmd, cwd=ROOT, env=env)
        if out.returncode != 0:
            sys.exit(f"error: {' '.join(cmd)} failed")


def machine():
    if platform.system() == "Darwin":
        model = first_line(["sysctl", "-n", "hw.model"])
        cpu = first_line(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = int(first_line(["sysctl", "-n", "hw.memsize"])) // 2**30
        os_name = " ".join(first_line(["sw_vers", f"-{k}"]) for k in ("productName", "productVersion"))
        power = first_line(["pmset", "-g", "batt"])
        return [f"machine: {model}, {cpu}, {os.cpu_count()} cores, {mem} GB", f"os: {os_name}", f"power: {power}"]
    cpu = "unknown"
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    mem = int(Path("/proc/meminfo").read_text().split()[1]) // 2**20
    product = Path("/sys/devices/virtual/dmi/id/product_name")
    kind = product.read_text().strip() if product.exists() else "unknown"
    os_name = "unknown"
    for line in Path("/etc/os-release").read_text().splitlines():
        if line.startswith("PRETTY_NAME="):
            os_name = line.split("=", 1)[1].strip('"')
    return [
        f"machine: {kind}, {cpu}, {os.cpu_count()} cores, {mem} GB",
        f"os: {os_name}, kernel {platform.release()}",
    ]


def library():
    suffix = "dylib" if platform.system() == "Darwin" else "so"
    return ROOT / "target" / "release" / f"libvx_solver.{suffix}"


def wait_for_quiet(load_max):
    while os.getloadavg()[0] >= load_max:
        time.sleep(10)
    return " ".join(f"{x:.2f}" for x in os.getloadavg())


def rounds(out, n, load_max, env, setup):
    for r in range(1, n + 1):
        order = "vx,z3" if r % 2 == 0 else "z3,vx"
        load = wait_for_quiet(load_max)
        setup.append(f"round {r}: order {order}, load {load}")
        print(f"==> round {r} ({order})", flush=True)
        cmd = ["cargo", "test", "--release", "--lib", TEST, "--", "--ignored", "--nocapture",
               "--test-threads", "1"]
        result = run(cmd, env=dict(env, VX_BENCH_ORDER=order), check=False)
        # libtest prints the name of the test and the first line of output on one line.
        lines = re.findall(r"csv,.*", result.stdout)
        if result.returncode != 0 or len(lines) != LINES_PER_ROUND:
            sys.exit(f"error: round {r} gave {len(lines)} lines:\n{result.stdout}{result.stderr}")
        (out / f"round{r}.csv").write_text("\n".join(lines) + "\n")


def compiles(out, n, load_max, env, setup):
    vxc = str(ROOT / "target" / "release" / "vxc")
    setup.append(f"compile: {vxc} {FIXTURE} --action emit-mlir, load {wait_for_quiet(load_max)}")
    rows = ["run,solver,ms"]
    for i in range(n + 3):
        for solver in (["z3", "vx"] if i % 2 == 0 else ["vx", "z3"]):
            e = dict(env)
            if solver == "vx":
                e["VX_SOLVER"] = "vx"
            t = time.perf_counter()
            result = run([vxc, FIXTURE, "--action", "emit-mlir"], env=e, check=False)
            ms = (time.perf_counter() - t) * 1000
            if "W1027" not in result.stdout + result.stderr:
                sys.exit(f"error: the compile with {solver} gave no W1027:\n{result.stderr}")
            # The first 3 runs of each solver warm the file cache, and are not kept.
            if i >= 3:
                rows.append(f"{i - 2},{solver},{ms:.2f}")
    (out / "compile.csv").write_text("\n".join(rows) + "\n")


def summary(out):
    per = {}
    for f in sorted(out.glob("round*.csv")):
        for line in f.read_text().split():
            _, kind, solver, what, _, _, median, _, _ = line.split(",")
            per.setdefault((kind, solver, what), []).append(float(median))
    text = ["Each figure is the median of the medians of the rounds, with the fastest and the slowest",
            "round in brackets, in microseconds.", ""]
    text.append("Start: a new solver and its first answer (20 starts in each round)")
    for s in ("z3", "vx"):
        m = per[("start", s, "first_answer")]
        text.append(f"  {s}: {statistics.median(m):.0f} ({min(m):.0f}..{max(m):.0f})")
    text += ["", "Each obligation, warm, in one session (1000 runs in each round): z3 | vx | vx/z3"]
    ratios = []
    for (kind, s, what), m in per.items():
        if kind != "obligation" or s != "z3":
            continue
        v = per[("obligation", "vx", what)]
        z, x = statistics.median(m), statistics.median(v)
        ratios.append(x / z)
        text.append(f"  {what:24} {z:7.1f} ({min(m):.1f}..{max(m):.1f}) | {x:7.1f} "
                    f"({min(v):.1f}..{max(v):.1f}) | {x / z:.2f}")
    mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
    text.append(f"  geometric mean of vx/z3: {mean:.2f}. vx is faster on {sum(r < 1 for r in ratios)} "
                f"of {len(ratios)}. Smallest ratio {min(ratios):.2f}, largest {max(ratios):.2f}.")
    text += ["", "Where the time of vx goes: parse (vxc reads the query) | solve (one call into the "
             "library, with the text of its reply) | check (vxc checks the reply)"]
    split = {}
    for (kind, _, what), m in per.items():
        if kind == "split":
            name, part, *size = what.split(":")
            split.setdefault(name, {})[part] = statistics.median(m)
            split[name]["size"] = ", ".join(size)
    for name, parts in split.items():
        text.append(f"  {name:20} {parts['parse']:6.1f} | {parts['solve']:7.1f} | "
                    f"{parts['check']:6.1f}   {parts['size']}")
    compile_ms = {"z3": [], "vx": []}
    for line in (out / "compile.csv").read_text().split()[1:]:
        _, solver, ms = line.split(",")
        compile_ms[solver].append(float(ms))
    text += ["", f"Whole compile of {FIXTURE}, in ms ({len(compile_ms['z3'])} runs each):"]
    for s, v in compile_ms.items():
        text.append(f"  {s}: median {statistics.median(v):.1f}, fastest {min(v):.1f}, slowest {max(v):.1f}")
    (out / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path, help="the folder for the results")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--compile-runs", type=int, default=10)
    p.add_argument("--load-max", type=float, default=2.0,
                   help="before each round, wait until the 1-minute load average is below this")
    p.add_argument("--no-build", action="store_true", help="use the builds in target/release")
    args = p.parse_args()
    for tool in ("clang", "llvm-config", "z3"):
        if shutil.which(tool) is None:
            sys.exit(f"error: {tool} is not on PATH. Run `source config.local` first, and install z3.")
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
        f"clang: {first_line(['clang', '--version'])}",
        f"commit: {first_line(['git', 'rev-parse', 'HEAD'])}",
        f"uncommitted changes: {'yes' if run(['git', 'status', '--porcelain']).stdout.strip() else 'no'}",
        f"library: {library()}, built {built}",
        f"cargo build jobs: {env['CARGO_BUILD_JOBS']}",
    ]
    rounds(args.out, args.rounds, args.load_max, env, setup)
    compiles(args.out, args.compile_runs, args.load_max, env, setup)
    (args.out / "setup.txt").write_text("\n".join(setup) + "\n")
    summary(args.out)


if __name__ == "__main__":
    main()
