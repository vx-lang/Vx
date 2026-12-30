#!/usr/bin/env python3
"""Compile every Vx example in the documentation.

Documentation drifts silently because nothing executes it. An audit of this repository found the
README's own headline example did not parse, a tutorial teaching a topology syntax that was never
implemented, `grad` documented with the wrong arity, and a grammar production admitting two types
the parser rejects. Every one of those had been correct when written.

This makes that class of error a build failure.

    python3 scripts/tools/check_doc_examples.py                 # check everything
    python3 scripts/tools/check_doc_examples.py --list          # show what would be checked
    python3 scripts/tools/check_doc_examples.py README.md       # check specific files
    python3 scripts/tools/check_doc_examples.py --jobs 4        # run at most 4 vxc at once (or -j 4)
    python3 scripts/tools/check_doc_examples.py -- --odd.md     # a file whose name starts with --

The examples are checked in parallel, by default one vxc for each available CPU. The `run` blocks
start first because they take most of the time.

A block is checked when it is fenced ```vx or ```rust, contains a top-level declaration, and is
not skipped by one of the rules below. To exempt a block deliberately, put

    <!-- vx-doctest: skip -->

on the line before its fence, ideally with a reason.

Most blocks are only parsed. A block marked

    <!-- vx-doctest: run -->

is compiled and run instead, and what it prints must equal the ```text block that follows it
(one short line, such as "It prints:", may come between them).

An example in `packages/NAME/` can import every package in `packages/`: vxc gets
`--package NAME=packages/NAME` for each of them, because one package can use another.

The hand-written pages under `www/` are checked as well, through their `<pre><code>` blocks. The
landing page carries the most-read Vx code on the site and was the only code on it that nothing
compiled -- everything in the book is covered because the book is markdown. The same skip comment
works there, on the line before the `<pre>`.

The `///` comments in `stdlib/` are checked too, because the standard library reference shows them.
Their examples and markers are written as in markdown, behind the `///`.

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

USAGE = "usage: check_doc_examples.py [--list] [-j N | --jobs N] [-h | --help] [--] [FILE ...]"
SHORT_JOBS = re.compile(r"-j([+-]?\d+)")

FENCE = re.compile(
    r"(?:<!--\s*vx-doctest:\s*(skip|run).*?-->\s*\n)?```(vx|rust)\n(.*?)```", re.S
)
# The expected output, after at most one short line such as "It prints:".
OUTPUT = re.compile(r"\s*(?:[^`\n]+\n\s*)?```text\n(.*?)```", re.S)

# The same idea for the hand-written pages: a <pre><code> block, optionally preceded by the skip
# comment. Their code carries syntax highlighting as <span> tags, which are stripped before the
# body is compiled.
HTML_BLOCK = re.compile(
    r"(?:(<!--\s*vx-doctest:\s*skip.*?-->)\s*\n?\s*)?<pre><code>(.*?)</code></pre>", re.S
)
TAG = re.compile(r"<[^>]+>")

# A block has to declare something to be a compilable unit. Bare statements are illustrative
# fragments and are left alone.
DECLARES = re.compile(r"^\s*(fn |pub fn |unsafe fn |safe fn |struct |enum |trait |impl |extern |macro_rules!|Memory |Topology )", re.M)

# Constructs that exist in Rust and not in Vx. Architecture documents embed compiler internals in
# ```rust fences, and those are Rust, not examples of the language.
RUST_ONLY = re.compile(
    r"^\s*use\s+\w|#\[|#!\[|\bpub\s+(struct|enum|mod|const|trait)\b|\bcrate::|"
    r"&self\b|&mut self\b|\bimpl\s+\w+\s+for\s+\w+\s*\{[^}]*fn\s+\w+\s*\(\s*&|"
    # Types and idioms from the standard Rust library that Vx has no equivalent of. The
    # architecture documents embed real compiler internals, and these are what give them away.
    r"\bArc<|\bRc<|\bWeak<|\bRefCell<|\bMutex<|\bRwLock<|\bBox<dyn\b|\bOption<&|"
    r"&\[|\.par_iter\(|\.iter\(\)\.|\bSelf::|\bmatches!\(|\bVec::<|::<",
    re.M,
)

# An elision is not a program.
ELIDED = re.compile(r"(^|\s)\.\.\.(\s|$)|/\*\s*\.\.\.\s*\*/|\$\{|<<")


def doc_comments(source):
    """The text of each run of `///` lines in a .vx file, with the number of its first line."""
    comment = []
    # The empty line at the end closes a comment on the last line of the file.
    for number, line in enumerate([*source.split("\n"), ""], 1):
        line = line.strip()
        if line.startswith("///"):
            comment.append(line[3:].removeprefix(" "))
        elif comment:
            yield number - len(comment), "\n".join(comment) + "\n"
            comment = []


def blocks(path):
    text = path.read_text()

    if path.suffix == ".vx":
        # One comment at a time, so that a fence with no end cannot take in the next comment.
        for first_line, comment in doc_comments(text):
            yield from markdown_blocks(path, comment, first_line)
        return

    if path.suffix == ".html":
        for m in HTML_BLOCK.finditer(text):
            skip_marker, body = m.group(1), m.group(2)
            # Highlighting spans first, then entities -- in that order, or an escaped &lt;span&gt;
            # shown as literal text in a page about markup would be unescaped into a real tag and
            # then stripped.
            body = html.unescape(TAG.sub("", body))
            line = text[: m.start()].count("\n") + 1
            yield line, "vx", body, bool(skip_marker), None
        return

    yield from markdown_blocks(path, text, 1)


def markdown_blocks(path, text, first_line):
    """The fenced blocks of `text`, which starts at line `first_line` of the file."""
    for m in FENCE.finditer(text):
        marker, lang, body = m.group(1), m.group(2), m.group(3)
        line = text[: m.start()].count("\n") + first_line
        expected = None
        if marker == "run":
            out = OUTPUT.match(text, m.end())
            if not out:
                raise SystemExit(f"{path}:{line}: a `run` block needs a ```text block after it")
            expected = out.group(1)
        yield line, lang, body, marker == "skip", expected


def classify(body, lang, skipped):
    if skipped:
        return "explicitly skipped"
    if not DECLARES.search(body):
        return "fragment (no declaration)"
    if ELIDED.search(body):
        return "contains an elision"
    if RUST_ONLY.search(body):
        return "Rust, not Vx"
    return None


def package_flags(path: Path) -> list[str]:
    """The flags that let an example in packages/NAME/ import every package in packages/."""
    parts = path.parts
    if len(parts) > 2 and parts[0] == "packages":
        names = sorted(p.name for p in Path("packages").iterdir() if p.is_dir())
        return [flag for name in names for flag in ("--package", f"{name}=packages/{name}")]
    return []


def run_and_compare(vxc, source, expected, flags):
    """Compile and run one program; an error message, or None when it printed `expected`."""
    ran = subprocess.run([vxc, *flags, source], capture_output=True, text=True)
    # The compiler's own progress lines are printed beside the program's output.
    printed = "".join(
        l for l in ran.stdout.splitlines(keepends=True) if not l.startswith(("[JIT]", "[flat-codegen]"))
    )
    if ran.returncode != 0:
        lines = (ran.stdout + ran.stderr).strip().splitlines()
        return next((l for l in lines if re.search(r"\berror\b", l, re.I)), lines[-1] if lines else "failed")
    # The runner ends with an empty line of its own.
    if printed.rstrip("\n") != expected.rstrip("\n"):
        return f"printed {printed!r}, the text block after it says {expected!r}"
    return None


def parse_only(vxc, source, flags):
    """Parse one program; the first error line, or None when it parses."""
    proc = subprocess.run([vxc, "--parse-only", *flags, source], capture_output=True, text=True)
    combined = proc.stdout + proc.stderr
    if proc.returncode == 0 and not re.search(r"\berror\b", combined, re.I):
        return None
    return next(
        (l.strip() for l in combined.splitlines() if re.search(r"\berror\b", l, re.I)),
        combined.strip().splitlines()[0] if combined.strip() else "unknown",
    )


@dataclass(frozen=True)
class Options:
    files: list[Path]
    list_only: bool
    jobs: int


@dataclass(frozen=True)
class BlockTask:
    # The position of the block in a serial check, which sets the order of the failure report.
    order: int
    path: Path
    line: int
    body: str
    # What a `run` block must print. None for a block that is only parsed.
    expected: str | None


@dataclass(frozen=True)
class Failure:
    order: int
    path: Path
    line: int
    message: str


def default_jobs() -> int:
    """The number of CPUs this process may use."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return os.cpu_count() or 1


def usage_error(message: str):
    print(f"error: {message}\n{USAGE}", file=sys.stderr)
    raise SystemExit(2)


def parse_jobs(value: str | None) -> int:
    if value is None:
        usage_error("--jobs needs a number")
    try:
        jobs = int(value)
    except ValueError:
        usage_error(f"--jobs needs a whole number, not {value!r}")
    if jobs < 1:
        usage_error(f"--jobs needs a number of at least 1, not {jobs}")
    return jobs


def parse_args(argv: list[str]) -> Options:
    # Not argparse: classify_ci_changes.py passes file names such as `-single.md` as they are,
    # and argparse reads those as options. Only exact `-h`, `-j`, and `-j<digits>` act as short
    # options, so single-dash doc file names stay file paths.
    files = []
    list_only = False
    jobs = None
    args = iter(argv)
    for arg in args:
        if arg == "--":
            files.extend(Path(a) for a in args)
        elif arg in ("-h", "--help"):
            print(__doc__)
            raise SystemExit(0)
        elif arg in ("-j", "--jobs"):
            jobs = parse_jobs(next(args, None))
        elif m := SHORT_JOBS.fullmatch(arg):
            jobs = parse_jobs(m.group(1))
        elif not arg.startswith("--"):
            files.append(Path(arg))
        elif arg == "--list":
            list_only = True
        elif arg.startswith("--jobs="):
            jobs = parse_jobs(arg.removeprefix("--jobs="))
        else:
            usage_error(f"unknown option {arg}")
    return Options(files, list_only, jobs if jobs is not None else default_jobs())


def collect_tasks(files: list[Path], list_only: bool) -> tuple[list[BlockTask], int]:
    """The blocks to check, in serial order, and the number of skipped blocks."""
    tasks = []
    skipped = 0
    for path in sorted(files):
        if not path.exists():
            continue
        for line, lang, body, marked, expected in blocks(path):
            reason = classify(body, lang, marked)
            if reason:
                skipped += 1
                if list_only:
                    print(f"  skip  {path}:{line}  ({reason})")
                continue
            if list_only:
                print(f"  CHECK {path}:{line}")
            tasks.append(BlockTask(len(tasks), path, line, body, expected))
    return tasks, skipped


def check_block(vxc: str, task: BlockTask) -> Failure | None:
    # Each block gets its own file, so blocks checked at the same time do not share one.
    with tempfile.NamedTemporaryFile("w", suffix=".vx", delete=False, encoding="utf-8") as fh:
        fh.write(task.body)
        tmp = fh.name
    flags = package_flags(task.path)
    try:
        if task.expected is not None:
            err = run_and_compare(vxc, tmp, task.expected, flags)
        else:
            err = parse_only(vxc, tmp, flags)
    finally:
        os.unlink(tmp)
    if err is None:
        return None
    return Failure(task.order, task.path, task.line, err.replace(tmp, f"{task.path}:{task.line}"))


def check_blocks(vxc: str, tasks: list[BlockTask], jobs: int) -> list[Failure]:
    """Check every block, at most `jobs` at a time. The failures come back in serial order."""
    if not tasks:
        return []
    # The `run` blocks take most of the time, so start them first. A slow one that started last
    # would leave the other workers idle at the end.
    scheduled = sorted(tasks, key=lambda t: (t.expected is None, t.order))
    check = partial(check_block, vxc)
    workers = min(jobs, len(scheduled))
    if workers == 1:
        results = [check(task) for task in scheduled]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(check, scheduled))
    # Sort by `order`, not by path and line: a file given twice is then reported twice in a row,
    # as a serial check reports it.
    return sorted((f for f in results if f is not None), key=lambda f: f.order)


def main(argv: list[str] | None = None) -> int:
    options = parse_args(sys.argv[1:] if argv is None else argv)

    vxc = os.environ.get("VXC", "target/release/vxc")
    if not options.list_only and not Path(vxc).exists():
        print(f"error: {vxc} not found. Build it first, or set VXC.", file=sys.stderr)
        return 1

    files = options.files
    if not files:
        out = subprocess.run(
            ["git", "ls-files", "*.md", "www/*.html", "www/blog/*.html", "stdlib/*.vx"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        files = [Path(p) for p in out.split() if p]

    tasks, skipped = collect_tasks(files, options.list_only)
    checked = len(tasks)

    if options.list_only:
        print(f"\n{checked} blocks would be checked, {skipped} skipped")
        return 0

    failures = check_blocks(vxc, tasks, options.jobs)
    for failure in failures:
        print(f"{failure.path}:{failure.line}: {failure.message}")

    print(f"\n{checked} documentation examples compiled, {skipped} skipped, {len(failures)} failed")

    if failures:
        print(
            "\nAn example in the documentation no longer compiles. Either fix the example, or if\n"
            "the block is deliberately not a complete program, mark it:\n"
            "    <!-- vx-doctest: skip -->  (with a reason)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
