#!/usr/bin/env python3
"""Compares the speed of several builds of solve.vx on the same files.

For a change that must not change the search, such as a prefetch, it times the search only
(solve_s), not the reading of the file, and it checks that each build searched the same way. For a
change of the search, it also counts the files that each build solves, with the PAR-2 score.

  compare_builds.py build <vxc> <program>
      Compiles solve.vx with <vxc> at -O2 and links it into <program>, as run.sh does. vxc reads
      the stdlib in <folder of vxc>/../stdlib, else the stdlib of its build tree.
  compare_builds.py time <csv> <rounds> <file list> <input folder> <name>=<program> ...
      Runs each program on each file, in rounds. Each round takes the programs in another order.
      Before each run, it waits until the 1-minute load average is below LOAD_MAX (default 2).
      Each line of the file list is "<path> <steps>". The path is relative to <input folder>, and
      steps 0 means no limit (VX_SAT_STEPS). A run stops after TIME_LIMIT seconds (default 600),
      with the answer "timeout".
  compare_builds.py summary <csv> <name of the base program> [solve_s|seconds]
      For each file, the median, fastest and slowest time of each program: solve_s (the default)
      or seconds, the time of the whole run. A run that did not end counts as twice the limit.
      Then, for each set of files, the geometric mean of the time of each program divided by the
      time of the base, the files that each program solved in each run, and the PAR-2 score: the
      mean of the median times, with each run that did not answer sat or unsat counted as twice
      the limit.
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
    limit = float(os.environ.get("TIME_LIMIT", "600"))
    files = [line.split() for line in open(listing) if line.strip()]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "load_1min", "file", "steps", "program", "answer", "solve_s",
                    "conflicts", "decisions", "propagations", "seconds", "limit_s", "probes",
                    "failed_probes", "hyper_binary", "forced_both_ways"])
        for r in range(rounds):
            order = programs[r % len(programs):] + programs[:r % len(programs)]
            for path, steps in files:
                for name, program in order:
                    while os.getloadavg()[0] >= load_max:
                        time.sleep(5)
                    load = os.getloadavg()[0]
                    env = dict(os.environ, VX_SAT_CNF=os.path.join(inputs, path),
                               VX_SAT_STEPS=steps)
                    start = time.monotonic()
                    try:
                        p = subprocess.run([program], env=env, stdout=subprocess.PIPE,
                                           stderr=subprocess.DEVNULL, timeout=limit)
                        d = fields(p.stdout.decode(errors="replace"))
                        seconds = time.monotonic() - start
                        if d.get("model") == "wrong":
                            d["answer"] = "wrong_model"
                    except subprocess.TimeoutExpired:
                        d = {"answer": "timeout"}
                        seconds = limit
                    w.writerow([r, f"{load:.2f}", path, steps, name, d.get("answer", "error"),
                                d.get("solve_s", ""), d.get("conflicts", ""),
                                d.get("decisions", ""), d.get("propagations", ""),
                                f"{seconds:.3f}", f"{limit:g}", d.get("probes", ""),
                                d.get("failed_probes", ""), d.get("hyper_binary", ""),
                                d.get("forced_both_ways", "")])
                    f.flush()
            print(f"round {r} done {time.strftime('%H:%M:%S')}", flush=True)


def summary(out, base, column="solve_s"):
    rows = list(csv.DictReader(open(out)))
    times = defaultdict(list)
    par2 = defaultdict(list)
    solved = defaultdict(list)
    searches = defaultdict(set)
    programs = []
    for r in rows:
        if r["program"] not in programs:
            programs.append(r["program"])
        key = (r["file"], r["program"])
        done = r["answer"] in ("sat", "unsat")
        twice = 2 * float(r.get("limit_s") or 600)
        t = float(r[column]) if r["answer"] != "timeout" and r[column] else twice
        times[key].append(t)
        par2[key].append(t if done else twice)
        solved[key].append(done)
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
    print(f"Time: {column}. A run that did not end counts as twice the limit.")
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
    print()
    print("| set | files | program | solved in each run | PAR-2 (s) |")
    print("|---|---|---|---|---|")
    for s in ["all"] + sorted({os.path.dirname(fl) for fl in files}):
        in_set = [fl for fl in files if s == "all" or os.path.dirname(fl) == s]
        for p in programs:
            count = sum(1 for fl in in_set if all(solved[(fl, p)]))
            score = statistics.mean(statistics.median(par2[(fl, p)]) for fl in in_set)
            print(f"| {s} | {len(in_set)} | {p} | {count} | {score:.2f} |")
    wrong = [r for r in rows if r["answer"] in ("wrong_model", "error")]
    differ = [fl for fl in files if len(searches[fl]) != 1]
    print()
    print(f"Runs with a wrong model or an error: {len(wrong)}")
    print(f"Files where the builds searched differently: {len(differ)} {differ[:5]}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 7 and sys.argv[1] == "time":
        time_runs(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5],
                  [a.split("=", 1) for a in sys.argv[6:]])
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "summary":
        summary(*sys.argv[2:])
    else:
        sys.exit(__doc__)
