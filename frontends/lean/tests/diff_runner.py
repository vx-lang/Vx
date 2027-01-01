#!/usr/bin/env python3
"""Run each Lean test twice, and compare: once built by Lean, once built by vxlc and vxc.

    venv/bin/python3 frontends/lean/tests/diff_runner.py              # every test of the corpus
    venv/bin/python3 frontends/lean/tests/diff_runner.py corpus/m0_runner/fib.lean

Run it with the Python of the repository's `venv`. It needs the Lean toolchain that
`frontends/lean/lean-toolchain` names (through elan), the vxlc binaries
(`cd frontends/lean && lake build`), and `vxc` and `vx-format` (`cargo build --release`).

For each test, the runner compares the standard output, the standard error and the exit code of
two programs:

- Lean's own program, built with Lean's C backend: `lean -c`, then `leanc -O3 -DNDEBUG`.
  `lean --run` is Lean's interpreter, so it is not the reference.
- The program that `vxlc` builds, with `vxc -O2`.

A test can start with these lines:

    -- vxlc-fixture: NAME    The Vx side is the syntax tree NAME, written by hand, built with
                             vxlc-fixture, for a test that vxlc cannot translate yet.
    -- vxlc-expect: differ   The two programs must differ. This checks that the runner reports
                             a difference.
    -- vxlc-opt: 0,2         Build the Vx program at each of these levels (-O0 and -O2), and
                             compare each one with Lean's program. The default is 2.
    -- vxlc-allocations: N   The Vx program must allocate exactly N cells of `Shared`, and
                             free each one before the end of `main`. vxlc builds it with
                             `--count-allocations`, so that `main` prints both counts to
                             standard error at its end. The runner removes that line before it
                             compares the standard error with Lean's.

The runner writes the programs to `frontends/lean/tests/out/`. It exits with 1 when a test fails.

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FRONTEND = TESTS.parent
BIN = FRONTEND / ".lake" / "build" / "bin"
OUT = TESTS / "out"

# A program that runs longer than this is stopped, and its test fails.
RUN_SECONDS = 120

# A line that starts with `-- vxlc-` is a directive. The runner stops on one that it cannot read,
# so that a typing mistake does not change what the test checks.
DIRECTIVE_START = re.compile(r"^--\s*vxlc-")
DIRECTIVE = re.compile(r"^--\s*vxlc-(fixture|expect|opt|allocations):\s*(\S.*?)\s*$")

# The last line that `--count-allocations` adds to the standard error of the Vx program.
ALLOCATIONS = re.compile(rb"vxlc allocations: (\d+), live: (\d+)\n\Z")


class Failure(Exception):
    """A step of a test failed. The message says which step, and shows its output."""


def directives(test):
    """The `-- vxlc-...` lines at the start of the test."""
    found = {}
    for line in test.read_text().splitlines():
        if not line.startswith("--"):
            break
        if not DIRECTIVE_START.match(line):
            continue
        match = DIRECTIVE.match(line)
        if not match:
            raise Failure(
                f"the runner cannot read '{line}'. Write vxlc-fixture, vxlc-expect, "
                "vxlc-opt or vxlc-allocations, then ':' and a value"
            )
        found[match.group(1)] = match.group(2)
    if found.get("expect", "same") not in ("same", "differ"):
        raise Failure(f"'-- vxlc-expect: {found['expect']}' must be 'same' or 'differ'")
    if not found.get("allocations", "0").isdigit():
        raise Failure(f"'-- vxlc-allocations: {found['allocations']}' must be a number")
    if not all(level in ("0", "1", "2", "3") for level in opt_levels(found)):
        raise Failure(f"'-- vxlc-opt: {found['opt']}' must list levels from 0 to 3, such as 0,2")
    return found


def opt_levels(found):
    """The levels that the runner builds the Vx program at."""
    return [level.strip() for level in found.get("opt", "2").split(",")]


def step(what, args, cwd=None, env=None):
    """Run one step of a build. A step that fails stops the test."""
    done = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise Failure(f"{what} failed (exit {done.returncode}):\n{done.stdout}{done.stderr}")


def run_program(program):
    """Run a program. Returns its standard output, its standard error and its exit code. The
    output stays bytes: text mode turns "\\r\\n" into "\\n", and the test would miss that change."""
    env = dict(os.environ, LEAN_BACKTRACE="0")
    try:
        done = subprocess.run([str(program)], capture_output=True, timeout=RUN_SECONDS, env=env)
    except subprocess.TimeoutExpired:
        raise Failure(f"{program} ran longer than {RUN_SECONDS} seconds")
    return done.stdout, done.stderr, done.returncode


def build_lean(test, work):
    """Build the test with Lean's C backend. elan takes the Lean version from the lean-toolchain
    file of the frontend, because the tools run in that directory."""
    c_file = work / "lean.c"
    program = work / "lean_program"
    step("lean -c", ["lean", "-c", str(c_file), str(test)], cwd=FRONTEND)
    step("leanc", ["leanc", "-O3", "-DNDEBUG", str(c_file), "-o", str(program)], cwd=FRONTEND)
    return program


def build_vx(test, work, found, vxc, level):
    """Build the test with vxlc, or with vxlc-fixture when the test names a fixture."""
    program = work / f"vx_program_O{level}"
    if "fixture" in found:
        args = [str(BIN / "vxlc-fixture"), found["fixture"]]
    else:
        args = [str(BIN / "vxlc"), str(test)]
    if "allocations" in found:
        args.append("--count-allocations")
    args += [f"-O{level}", "-o", str(program)]
    if vxc:
        args += ["--vxc", str(vxc)]
    step("vxlc", args)
    return program


def differences(lean, vx):
    """The parts of the two results that differ, each with both values."""
    names = ("stdout", "stderr", "exit code")
    return [
        f"  {name}:\n    Lean: {a!r}\n    Vx:   {b!r}"
        for name, a, b in zip(names, lean, vx)
        if a != b
    ]


def run_test(test, vxc):
    """Run one test. Returns None when it passes, and the reason when it fails."""
    work = OUT / test.relative_to(TESTS / "corpus").with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    try:
        found = directives(test)
        lean = run_program(build_lean(test, work))
        for level in opt_levels(found):
            vx = run_program(build_vx(test, work, found, vxc, level))
            if "allocations" in found:
                stdout, stderr, code = vx
                count = ALLOCATIONS.search(stderr)
                if not count:
                    return f"at -O{level}, the Vx program printed no allocation count"
                if int(count.group(1)) != int(found["allocations"]):
                    return (
                        f"at -O{level}, the Vx program allocated {count.group(1).decode()} "
                        f"cells, but the test expects {found['allocations']}"
                    )
                if int(count.group(2)) != 0:
                    return (
                        f"at -O{level}, {count.group(2).decode()} cells were not freed at the "
                        "end of main"
                    )
                vx = (stdout, stderr[: count.start()], code)
            diff = differences(lean, vx)
            if found.get("expect", "same") == "differ":
                if not diff:
                    return f"at -O{level}, the programs agree, but the test expects a difference"
            elif diff:
                return "\n".join([f"the two programs differ (Vx at -O{level}):"] + diff)
    except Failure as e:
        return str(e)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tests", nargs="*", type=Path, help="tests or directories to run")
    parser.add_argument("--vxc", type=Path, help="the vxc to use (default: vxlc finds it)")
    args = parser.parse_args()

    for tool in ("vxlc", "vxlc-fixture"):
        if not (BIN / tool).exists():
            sys.exit(f"{BIN / tool} is missing. Build it with: cd {FRONTEND} && lake build")

    roots = [p if p.is_absolute() else TESTS / p for p in args.tests] or [TESTS / "corpus"]
    tests = sorted(
        t for root in roots for t in ([root] if root.is_file() else root.rglob("*.lean"))
    )
    if not tests:
        sys.exit("no tests found")

    failed = 0
    for test in tests:
        name = test.relative_to(TESTS / "corpus")
        reason = run_test(test, args.vxc)
        if reason is None:
            print(f"PASS {name}")
        else:
            failed += 1
            print(f"FAIL {name}: {reason}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
