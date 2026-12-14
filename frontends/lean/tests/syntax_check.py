#!/usr/bin/env python3
"""Check that the Vx that vxlc prints still matches the Vx grammar.

    venv/bin/python3 frontends/lean/tests/syntax_check.py [--vxc PATH]

vxlc knows the Vx grammar only through its syntax tree and its printer, which are Lean code
written by hand. This script compares them with the real compiler, so that a change of the Vx
grammar that breaks vxlc fails here:

1. `vxlc-syntax-samples` writes a Vx file that uses every constructor of the syntax tree. It fails
   when a constructor has no sample, or when a checked constructor accepts a value that Vx
   refuses.
2. `vxc --action parse-only` must parse that file.
3. Every keyword of the Vx lexer (`KEYWORDS` in `src/lexer.rs`) must be in `reservedWords` of
   `Vxlc/IR/VxAST.lean`. Otherwise vxlc can give a name that Vx reads as a keyword.

It needs the vxlc binaries (`cd frontends/lean && lake build`) and `vxc` (`cargo build --release`).
It exits with 1 when a check fails.

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FRONTEND = TESTS.parent
REPO = FRONTEND.parent.parent
SAMPLES = FRONTEND / ".lake" / "build" / "bin" / "vxlc-syntax-samples"
OUT = TESTS / "out" / "syntax"
LEXER = REPO / "src" / "lexer.rs"

# The lines of the KEYWORDS table: m.insert("fn", TokenTypeBase::Fn);
KEYWORD = re.compile(r'm\.insert\("([^"]+)",\s*TokenTypeBase::')


def find_vxc(named):
    """The vxc that --vxc names, or else the one that cargo built."""
    candidates = [named] if named else [REPO / "target" / p / "vxc" for p in ("release", "debug")]
    for c in candidates:
        if c.is_file():
            return c
    sys.exit(f"cannot find vxc. It looked for {', '.join(map(str, candidates))}.")


def check_samples(vxc):
    """Write the sample file, and parse it with vxc. Returns the failures."""
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / "samples.vx"
    done = subprocess.run([str(SAMPLES), str(file)], capture_output=True, text=True)
    if done.returncode != 0:
        return [f"vxlc-syntax-samples failed (exit {done.returncode}):\n{done.stderr}"]
    # parse-only prints the syntax tree to stdout, so only the errors are kept.
    done = subprocess.run(
        [str(vxc), "--action", "parse-only", str(file)], capture_output=True, text=True
    )
    if done.returncode != 0:
        return [f"vxc cannot parse the Vx that vxlc prints, in {file}:\n{done.stderr}"]
    return []


def check_keywords():
    """Each keyword of the lexer must be a reserved word of vxlc. Returns the failures."""
    lexer_words = KEYWORD.findall(LEXER.read_text())
    if not lexer_words:
        return [f"found no keywords in {LEXER}. Its KEYWORDS table changed, so fix KEYWORD here."]
    done = subprocess.run(
        [str(SAMPLES), "--reserved-words"], capture_output=True, text=True, check=True
    )
    reserved = set(done.stdout.split())
    return [
        f"the Vx keyword '{w}' is not in reservedWords of Vxlc/IR/VxAST.lean"
        for w in lexer_words
        if w not in reserved
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--vxc", type=Path, help="the vxc to use (default: the one cargo built)")
    args = parser.parse_args()

    if not SAMPLES.exists():
        sys.exit(f"{SAMPLES} is missing. Build it with: cd {FRONTEND} && lake build")
    failures = check_samples(find_vxc(args.vxc)) + check_keywords()
    for f in failures:
        print(f"FAIL {f}")
    if not failures:
        print("PASS the printed Vx parses, and the reserved words cover the Vx keywords")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
