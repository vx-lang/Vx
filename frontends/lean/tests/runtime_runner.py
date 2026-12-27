#!/usr/bin/env python3
"""Run the tests of the runtime packages lean_trusted and lean_core.

    venv/bin/python3 frontends/lean/tests/runtime_runner.py              # every test
    venv/bin/python3 frontends/lean/tests/runtime_runner.py shared_counts.vx
    venv/bin/python3 frontends/lean/tests/runtime_runner.py --no-lean    # without Lean

Run it with the Python of the repository's `venv`. It needs `vxc` (`cargo build --release`), and
the Lean toolchain that `frontends/lean/lean-toolchain` names (through elan). With `--no-lean`,
it needs no Lean: it builds and audits a test that has a Lean file beside it, but does not run it.

Each test is a Vx program in `frontends/lean/runtime/tests/`. The runner builds it with both
packages, as vxlc does, and with `--no-trusted-code lean_core`. Then it runs the program and
checks its standard output in one of two ways:

- When a Lean file with the same name is beside the test, the runner builds that file with
  Lean's C backend and runs it. The two programs must give the same standard output, standard
  error and exit code.
- Otherwise, each `// EXPECT: ` line of the test is one line of the output, in order. The exit
  code must be 0, or the number of a `// EXIT: ` line. A negative number is the signal that
  stopped the program: a Vx `panic` gives -6 (SIGABRT). The standard error must contain the
  text of each `// STDERR: ` line, such as the message of the panic.

A test path is first tried as given, and then in `frontends/lean/runtime/tests/`. A test that
the runner cannot find fails.

A test with `// ERROR: ` lines must not compile. The output of vxc must contain the text of each
`// ERROR: ` line.

It also runs `vxc --audit` on each test that compiles. The audit must list trusted code in the
frontend only in `lean_trusted`. When the test imports `lean_trusted`, directly or through
modules of `lean_core` at any depth, the audit must list at least one line in `lean_trusted`.

The runner writes the programs to `frontends/lean/tests/out/runtime/`. It exits with 1 when a test
fails.

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import argparse
import functools
import os
import re
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FRONTEND = TESTS.parent
REPO = FRONTEND.parent.parent
RUNTIME = FRONTEND / "runtime"
RUNTIME_TESTS = RUNTIME / "tests"
TRUSTED = RUNTIME / "lean_trusted"
OUT = TESTS / "out" / "runtime"

# A program that runs longer than this is stopped, and its test fails.
RUN_SECONDS = 120

EXPECT = re.compile(r"^// EXPECT: ?(.*)$")
EXIT = re.compile(r"^// EXIT: (-?\d+)$")
ERROR = re.compile(r"^// ERROR: (.*)$")
STDERR = re.compile(r"^// STDERR: (.*)$")
IMPORT = re.compile(r"^import (lean_core|lean_trusted)::(\w+);", re.MULTILINE)
# A line of the audit: the file, the line and the column of one trusted fact.
AUDIT_LINE = re.compile(r"^(\S+):\d+:\d+: ")


class Failure(Exception):
    """A step of a test failed. The message says which step, and shows its output."""


def step(what, args, cwd=None):
    """Run one step of a build. A step that fails stops the test. Answers the output."""
    done = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise Failure(f"{what} failed (exit {done.returncode}):\n{done.stdout}{done.stderr}")
    return done.stdout + done.stderr


def run_program(program):
    """Run a program. Answers its standard output, its standard error and its exit code."""
    # A Lean program that panics prints a backtrace to stderr, and the Vx program does not.
    env = dict(os.environ, LEAN_BACKTRACE="0")
    try:
        done = subprocess.run([str(program)], capture_output=True, timeout=RUN_SECONDS, env=env)
    except subprocess.TimeoutExpired:
        raise Failure(f"{program} ran longer than {RUN_SECONDS} seconds")
    return done.stdout, done.stderr, done.returncode


def package_args():
    """The arguments that give vxc the two runtime packages, as vxlc gives them."""
    return [
        "--package", f"lean_core={RUNTIME / 'lean_core'}",
        "--package", f"lean_trusted={TRUSTED}",
    ]


@functools.cache
def has_emit_exe(vxc):
    """Whether this vxc can link a program itself (`--action emit-exe`)."""
    done = subprocess.run([str(vxc), "--help"], capture_output=True, text=True)
    return "emit-exe" in done.stdout


def shared_library(name):
    """The file name of a shared library on this system, such as `libvx_std_core.dylib`."""
    return f"lib{name}{'.dylib' if sys.platform == 'darwin' else '.so'}"


@functools.cache
def llvm_libdir():
    """The directory of the LLVM and MLIR libraries."""
    llvm_config = os.environ.get("LLVM_CONFIG_PATH", "llvm-config")
    return step("llvm-config --libdir", [llvm_config, "--libdir"]).strip()


def link(vxc, obj, program):
    """Link an object file from `vxc --action emit-obj` with the libraries that `run-jit` links.
    It is the link step of vxlc (`linkObject` in Vxlc/Build.lean), for a vxc without emit-exe."""
    llvm_lib = llvm_libdir()
    named = [Path(os.environ["VX_RUNTIME_LIB_DIR"])] if "VX_RUNTIME_LIB_DIR" in os.environ else []
    candidates = [d / shared_library("vx_std_core") for d in named + [vxc.parent / ".." / "lib", vxc.parent]]
    runtime_lib = next((c for c in candidates if c.exists()), None)
    if runtime_lib is None:
        raise Failure(f"cannot find the Vx runtime library. It looked for {candidates}")
    args = [
        os.environ.get("CLANG_PATH", "clang"),
        f"-Wl,-rpath,{llvm_lib}", f"-Wl,-rpath,{runtime_lib.parent}",
        str(obj), "-o", str(program),
        f"{llvm_lib}/{shared_library('mlir_c_runner_utils')}",
        f"{llvm_lib}/{shared_library('mlir_runner_utils')}",
        str(runtime_lib),
    ]
    if sys.platform.startswith("linux"):
        args.append("-Wl,--allow-shlib-undefined")
    step("clang", args + ["-lm"])


def vxc_args(test, target, vxc):
    """The vxc command that builds the test with both packages, and refuses trusted code in
    lean_core, as vxlc does."""
    return [str(vxc), "--action", "emit-exe" if has_emit_exe(vxc) else "emit-obj", "-O2",
            *package_args(), "--no-trusted-code", "lean_core", str(test), "-o", str(target)]


def build_vx(test, work, vxc):
    """Build the test into a program."""
    program = work / "vx_program"
    target = program if has_emit_exe(vxc) else work / "vx_program.o"
    step("vxc", vxc_args(test, target, vxc), cwd=REPO)
    if not has_emit_exe(vxc):
        link(vxc, target, program)
    return program


def check_errors(test, work, vxc, errors):
    """vxc must refuse the test, and its output must contain the text of each error."""
    done = subprocess.run(vxc_args(test, work / "vx_program", vxc), cwd=REPO,
                          capture_output=True, text=True)
    output = done.stdout + done.stderr
    if done.returncode == 0:
        raise Failure("vxc compiled the test, but the test has `// ERROR:` lines")
    missing = [e for e in errors if e not in output]
    if missing:
        raise Failure(f"vxc did not report {missing[0]!r}. Its output:\n{output}")


def uses_trusted(test):
    """Whether the test imports lean_trusted, directly or through modules of lean_core at any
    depth."""
    seen = set()
    sources = [test]
    while sources:
        for package, module in IMPORT.findall(sources.pop().read_text()):
            if package == "lean_trusted":
                return True
            source = RUNTIME / "lean_core" / f"{module}.vx"
            if source not in seen and source.exists():
                seen.add(source)
                sources.append(source)
    return False


def build_lean(test, work):
    """Build the Lean file with Lean's C backend. elan takes the Lean version from the
    lean-toolchain file of the frontend, because the tools run in that directory."""
    c_file = work / "lean.c"
    program = work / "lean_program"
    step("lean -c", ["lean", "-c", str(c_file), str(test)], cwd=FRONTEND)
    step("leanc", ["leanc", "-O3", "-DNDEBUG", str(c_file), "-o", str(program)], cwd=FRONTEND)
    return program


def check_audit(test, vxc):
    """The audit may list trusted code in the frontend only in lean_trusted."""
    output = step("vxc --audit", [str(vxc), "--audit", *package_args(), str(test)], cwd=REPO)
    in_trusted = 0
    for line in output.splitlines():
        match = AUDIT_LINE.match(line)
        if not match:
            continue
        place = (REPO / match.group(1)).resolve()
        # A path that does not exist means that the runner no longer reads the audit right.
        if not place.exists():
            raise Failure(f"the audit names a file that does not exist:\n  {line}")
        if place.is_relative_to(TRUSTED):
            in_trusted += 1
        elif place.is_relative_to(FRONTEND):
            raise Failure(f"the audit lists trusted code outside lean_trusted:\n  {line}")
    # Without this, a change in the form of the audit would let every test pass.
    if in_trusted == 0 and uses_trusted(test):
        raise Failure(f"the test uses lean_trusted, but the audit lists no line in it:\n{output}")


def first_difference(expected, actual):
    """The first line of two outputs that differs, with its number."""
    a, b = expected.split(b"\n"), actual.split(b"\n")
    for number, (x, y) in enumerate(zip(a, b), start=1):
        if x != y:
            return f"line {number}:\n    expected: {x!r}\n    got:      {y!r}"
    shorter = "expected" if len(a) < len(b) else "got"
    return f"the {shorter} output ends after line {min(len(a), len(b))}"


def differences(expected, actual):
    """The parts of the two results that differ. For an output, the first line that differs."""
    found = []
    for name, a, b in zip(("stdout", "stderr"), expected, actual):
        if a != b:
            found.append(f"  {name}, {first_difference(a, b)}")
    if expected[2] != actual[2]:
        found.append(f"  exit code: expected {expected[2]}, got {actual[2]}")
    return found


def run_test(test, vxc, with_lean):
    """Run one test. Answers None when it passes, and the reason when it fails. Without Lean, a
    test with a Lean file beside it passes when it builds and its audit is right."""
    if not test.is_file():
        return f"{test} does not exist"
    work = OUT / test.stem
    work.mkdir(parents=True, exist_ok=True)
    try:
        errors = [m.group(1) for m in map(ERROR.match, test.read_text().splitlines()) if m]
        if errors:
            check_errors(test, work, vxc, errors)
            return None
        check_audit(test, vxc)
        lean_file = test.with_suffix(".lean")
        if lean_file.exists() and not with_lean:
            build_vx(test, work, vxc)
            return None
        actual = run_program(build_vx(test, work, vxc))
        if lean_file.exists():
            expected = run_program(build_lean(lean_file, work))
        else:
            text = test.read_text().splitlines()
            lines = [m.group(1) for m in map(EXPECT.match, text) if m]
            if not lines:
                raise Failure("the test has no `// EXPECT:` line and no Lean file beside it")
            stdout = "".join(line + "\n" for line in lines).encode()
            exits = [int(m.group(1)) for m in map(EXIT.match, text) if m]
            # The stderr of a test with EXPECT lines is checked only for its STDERR lines.
            expected = (stdout, actual[1], exits[0] if exits else 0)
            stderr = actual[1].decode(errors="replace")
            for want in (m.group(1) for m in map(STDERR.match, text) if m):
                if want not in stderr:
                    raise Failure(f"the standard error does not contain {want!r}. It is:\n{stderr}")
    except Failure as e:
        return str(e)
    diff = differences(expected, actual)
    return "\n".join(["the output differs:"] + diff) if diff else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tests", nargs="*", type=Path, help="tests to run")
    parser.add_argument("--vxc", type=Path, default=REPO / "target" / "release" / "vxc",
                        help="the vxc to use (default: target/release/vxc)")
    parser.add_argument("--no-lean", action="store_true",
                        help="do not use Lean: only build a test that has a Lean file beside it")
    args = parser.parse_args()
    with_lean = not args.no_lean

    if not args.vxc.exists():
        sys.exit(f"{args.vxc} is missing. Build it with: cargo build --release --bin vxc")

    tests = sorted(
        t.resolve() if t.exists() else RUNTIME_TESTS / t for t in args.tests
    ) or sorted(RUNTIME_TESTS.glob("*.vx"))
    if not tests:
        sys.exit("no tests found")

    failed = 0
    built = 0
    for test in tests:
        reason = run_test(test, args.vxc, with_lean)
        if reason is not None:
            failed += 1
            print(f"FAIL {test.name}: {reason}")
        elif not with_lean and test.with_suffix(".lean").exists():
            built += 1
            print(f"BUILT {test.name}: not run, because it needs Lean")
        else:
            print(f"PASS {test.name}")
    summary = f"{len(tests) - failed - built} passed, {failed} failed"
    if built:
        summary += f", {built} only built"
    print(summary)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
