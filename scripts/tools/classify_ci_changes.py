#!/usr/bin/env python3
"""Decide how much of CI a pull request needs, from the files it changed.

A pull request that changes only documentation does not need the compiler tests, which take more
than an hour. It still needs the documentation checks. When a changed page has Vx examples, CI
must build vxc to check them, and a `run` example also needs the runtime library.

    python3 scripts/tools/classify_ci_changes.py                          # print the mode
    python3 scripts/tools/classify_ci_changes.py --github-output "$GITHUB_OUTPUT"

The mode is one of:

    docs        only documentation changed, and no changed page has a Vx example to check
    docs-parse  only documentation changed, and a changed page has Vx examples to parse
    docs-run    only documentation changed, and a changed page has a `vx-doctest: run` example
    full        anything else, so CI runs every job

With --github-output, the script writes `mode=<mode>` and `doc_example_files=<json list>` to the
given file.

Without --base, the script reads the merge commit that GitHub checks out for a pull request:
HEAD^1 is main and HEAD^2 is the pull request. It needs `fetch-depth: 2`. If either parent is
missing, git fails, or scanning a changed page fails, the mode is `full`. With --base, it compares
that commit to the checked-out HEAD, since the file contents come from the working tree. Run it
from the repository root.

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath

import check_doc_examples

# Files under docs/ or www/ that no build step and no test reads. A script, a program or a
# Vx file under those directories still needs the full CI.
SITE_SUFFIXES = {
    ".html", ".xml", ".css", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf", ".txt", ".hbs",
}
DOCS_ONLY_FILES = {"www/CNAME", "www/book/book.toml", "LICENSE", "CITATION.cff", "lychee.toml"}
# Directories whose contents are scanned directly by tests or lints in the `test` job, even for
# markdown files: `ci.yml` greps every file under src/, and differential_pairs_hold.rs requires
# pair.env in every subdirectory under utils/differential/pairs/.
TESTED_PREFIXES = ("src/", "utils/differential/pairs/")


class Mode(str, Enum):
    DOCS = "docs"
    DOCS_PARSE = "docs-parse"
    DOCS_RUN = "docs-run"
    FULL = "full"


@dataclass(frozen=True)
class Classification:
    mode: Mode
    # The changed files that have at least one Vx example that check_doc_examples.py checks.
    doc_example_files: tuple[str, ...]


def is_docs_only_path(path: str) -> bool:
    path = path.replace("\\", "/")
    if not path or path.startswith(TESTED_PREFIXES):
        return False
    if path.endswith(".md") or path in DOCS_ONLY_FILES:
        return True
    under_site = path.startswith(("docs/", "www/"))
    return under_site and PurePosixPath(path).suffix.lower() in SITE_SUFFIXES


def is_doc_example_path(path: str) -> bool:
    """True for the documentation pages that check_doc_examples.py reads when it gets no arguments."""
    return path.endswith(".md") or (path.startswith("www/") and path.endswith(".html"))


def classify(repo_root: Path, paths: list[str]) -> Classification:
    if not paths or not all(is_docs_only_path(p) for p in paths):
        return Classification(Mode.FULL, ())

    has_run = False
    example_files = []
    for path in sorted(set(paths)):
        full_path = repo_root / path
        # A deleted file has no examples left to check.
        if not is_doc_example_path(path) or not full_path.is_file():
            continue
        has_checked_block = False
        # blocks() raises SystemExit when a `run` example has no ```text block after it, and
        # read_text() can raise UnicodeDecodeError. Fall back to `full` so the `test` job reports
        # the broken page in its usual step instead of stopping CI during classification.
        try:
            file_blocks = list(check_doc_examples.blocks(full_path))
        except (SystemExit, UnicodeDecodeError) as err:
            print(f"warning: could not scan {path} ({err}); falling back to full", file=sys.stderr)
            return Classification(Mode.FULL, ())
        for _line, lang, body, skipped, expected in file_blocks:
            if check_doc_examples.classify(body, lang, skipped) is None:
                has_checked_block = True
                has_run = has_run or expected is not None
        if has_checked_block:
            example_files.append(path)

    if has_run:
        return Classification(Mode.DOCS_RUN, tuple(example_files))
    if example_files:
        return Classification(Mode.DOCS_PARSE, tuple(example_files))
    return Classification(Mode.DOCS, ())


def git(repo_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True)


def changed_files_from_git(repo_root: Path, base: str | None) -> list[str] | None:
    """The files that differ between `base` and HEAD, or None when git cannot tell."""
    if base is None:
        for parent in ("HEAD^1", "HEAD^2"):
            if git(repo_root, "rev-parse", "--verify", "--quiet", parent).returncode != 0:
                return None
        base = "HEAD^1"

    # --no-renames lists both the old and the new path of a moved file, so moving code into
    # docs/ still counts as a code change. -z keeps paths with spaces or quotes as they are.
    diff = git(repo_root, "diff", "--no-renames", "--name-only", "-z", base, "HEAD")
    if diff.returncode != 0:
        print(diff.stderr.decode(errors="replace"), file=sys.stderr, end="")
        return None
    try:
        decoded = diff.stdout.decode("utf-8")
    except UnicodeDecodeError as err:
        print(f"warning: non-UTF-8 path in git diff ({err}); falling back to full", file=sys.stderr)
        return None
    return [p for p in decoded.split("\0") if p]


def safe_doc_example_paths(paths: tuple[str, ...]) -> list[str]:
    # check_doc_examples.py reads arguments that start with `--` as options. Prefix those with
    # `./` so it still checks a root-level page whose name begins with `--`.
    return [f"./{p}" if p.startswith("--") else p for p in paths]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", help="compare this commit to the checked-out HEAD (default: HEAD^1)")
    parser.add_argument(
        "--github-output",
        metavar="PATH",
        help="append mode=<mode> and doc_example_files=<json list> to this file",
    )
    args = parser.parse_args()

    root = Path.cwd()
    paths = changed_files_from_git(root, args.base)
    result = classify(root, paths) if paths is not None else Classification(Mode.FULL, ())

    if args.github_output:
        example_files = safe_doc_example_paths(result.doc_example_files)
        with open(args.github_output, "a") as out:
            out.write(f"mode={result.mode.value}\n")
            out.write(f"doc_example_files={json.dumps(example_files)}\n")
    print(result.mode.value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
