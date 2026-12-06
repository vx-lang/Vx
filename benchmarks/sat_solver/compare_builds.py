#!/usr/bin/env python3
"""Compares the speed of several builds of solve.vx on the same files.

Use it for a change that must not change the search, such as a prefetch. It times the search only
(solve_s), not the reading of the file, and it checks that each build searched the same way.

  compare_builds.py build <vxc> <program>
      Compiles solve.vx with <vxc> at -O2 and links it into <program>, as run.sh does. vxc reads
      the stdlib in <folder of vxc>/../stdlib, else the stdlib of its build tree.
  compare_builds.py time <csv> <rounds> <file list> <input folder> <name>=<program> ...
      Runs each program on each file, in rounds. Each round takes the programs in another order.
      Before each run, it waits until the 1-minute load average is below LOAD_MAX (default 2).
      Each line of the file list is "<path> <steps>". The path is relative to <input folder>, and
      steps 0 means no limit (VX_SAT_STEPS).
  compare_builds.py summary <csv> <name of the base program>
      For each file, the median, fastest and slowest solve_s of each program. Then, for each set
      of files, the geometric mean of the time of each program divided by the time of the base.
"""
import csv
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def build(vxc, program):
    log = open(program + ".compile.log", "w")
    subprocess.run([vxc, "-O2", os.path.join(HERE, "solve.vx"), "--action", "emit-obj", "-o",
                    program + ".o"], stdout=log, stderr=subprocess.STDOUT, check=True)
    libdir = subprocess.run(["llvm-config", "--libdir"], stdout=subprocess.PIPE, check=True,
                            text=True).stdout.strip()
    runtime = os.path.dirname(os.path.abspath(vxc))
    suffix = "dylib" if sys.platform == "darwin" else "so"
    subprocess.run(["clang", program + ".o", "-o", program, "-Wl,-rpath," + libdir,
                    "-Wl,-rpath," + runtime, f"{libdir}/libmlir_c_runner_utils.{suffix}",
                    f"{libdir}/libmlir_runner_utils.{suffix}",
                    f"{runtime}/libvx_std_core.{suffix}"], check=True)


def fields(text):
    return dict(p.split("=", 1) for p in text.split() if "=" in p)


def time_runs(out, rounds, listing, inputs, programs):
    load_max = float(os.environ.get("LOAD_MAX", "2"))
    files = [line.split() for line in open(listing) if line.strip()]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "load_1min", "file", "steps", "program", "answer", "solve_s",
                    "conflicts", "decisions", "propagations"])
        for r in range(rounds):
            order = programs[r % len(programs):] + programs[:r % len(programs)]
            for path, steps in files:
                for name, program in order:
                    while os.getloadavg()[0] >= load_max:
                        time.sleep(5)
                    load = os.getloadavg()[0]
                    env = dict(os.environ, VX_SAT_CNF=os.path.join(inputs, path),
                               VX_SAT_STEPS=steps)
                    p = subprocess.run([program], env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL, timeout=600)
                    d = fields(p.stdout.decode(errors="replace"))
                    w.writerow([r, f"{load:.2f}", path, steps, name, d.get("answer", "error"),
                                d.get("solve_s", ""), d.get("conflicts", ""),
                                d.get("decisions", ""), d.get("propagations", "")])
                    f.flush()
            print(f"round {r} done {time.strftime('%H:%M:%S')}", flush=True)


def summary(out, base):
    rows = list(csv.DictReader(open(out)))
    times = defaultdict(list)
    searches = defaultdict(set)
    programs = []
    for r in rows:
        if r["program"] not in programs:
            programs.append(r["program"])
        if r["solve_s"]:
            times[(r["file"], r["program"])].append(float(r["solve_s"]))
        searches[r["file"]].add((r["answer"], r["conflicts"], r["decisions"], r["propagations"]))
    files = sorted({r["file"] for r in rows})
    loads = [float(r["load_1min"]) for r in rows]
    print(f"{len(rows)} runs in {len({r['round'] for r in rows})} rounds. The 1-minute load at "
          f"the start of a run: mean {statistics.mean(loads):.2f}, highest {max(loads):.2f}.")
    print()
    print("| file | " + " | ".join(f"{p} (s)" for p in programs) + " |")
    print("|---|" + "---|" * len(programs))
    ratios = defaultdict(list)
    for fl in files:
        cells = []
        for p in programs:
            v = times[(fl, p)]
            cells.append(f"{statistics.median(v):.3f} ({min(v):.3f}–{max(v):.3f})")
            if p != base:
                ratio = statistics.median(v) / statistics.median(times[(fl, base)])
                ratios[(p, os.path.dirname(fl))].append(ratio)
                ratios[(p, "all")].append(ratio)
        name = os.path.basename(fl).removesuffix(".cnf")
        print(f"| {name[:8] if len(name) > 30 else name} | " + " | ".join(cells) + " |")
    print()
    print(f"| set | files | program | geometric mean of the time / {base} | lowest | highest "
          "| faster on |")
    print("|---|---|---|---|---|---|---|")
    for s in ["all"] + sorted({os.path.dirname(fl) for fl in files}):
        for p in programs:
            if p == base:
                continue
            rs = ratios[(p, s)]
            mean = math.exp(statistics.mean(math.log(x) for x in rs))
            print(f"| {s} | {len(rs)} | {p} | {mean:.3f} | {min(rs):.3f} | {max(rs):.3f} "
                  f"| {sum(1 for x in rs if x < 1)} of {len(rs)} |")
    differ = [fl for fl in files if len(searches[fl]) != 1]
    print()
    print(f"Files where the builds searched differently: {len(differ)} {differ[:5]}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 7 and sys.argv[1] == "time":
        time_runs(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5],
                  [a.split("=", 1) for a in sys.argv[6:]])
    elif len(sys.argv) == 4 and sys.argv[1] == "summary":
        summary(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
