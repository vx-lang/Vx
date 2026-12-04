#!/usr/bin/env python3
"""Copy a sample of the integer queries that VX_SOLVER_QUERIES wrote to a folder.

For QF_LIA, the sample is the first queries by name for each answer of z3, and the largest
queries. A file name is a hash of the query, so the first names are a choice that does not depend on
the order of the tests. For QF_NIA, it is each `unsat` query and the smallest `sat` queries, because
a large nonlinear query can take seconds. tests/solver/queries/README.md says how to use it.
"""

import argparse
import pathlib
import re
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=pathlib.Path, help="the folder of VX_SOLVER_QUERIES")
    parser.add_argument("sample", type=pathlib.Path, help="the folder to write the sample to")
    parser.add_argument("--per-answer", type=int, default=20, help="queries for each answer")
    parser.add_argument("--largest", type=int, default=5, help="the largest queries to add")
    parser.add_argument(
        "--logic", choices=["QF_LIA", "QF_NIA"], default="QF_LIA", help="the logic to sample"
    )
    args = parser.parse_args()

    by_answer: dict[str, list[pathlib.Path]] = {"sat": [], "unsat": []}
    linear = []
    for path in sorted(args.corpus.glob("*.smt2")):
        text = path.read_text()
        if f"(set-logic {args.logic})" not in text:
            continue
        status = re.match(r"\(set-info :status (\w+)\)", text)
        if status is None:
            raise SystemExit(f"{path}: the first line does not give the answer of z3")
        linear.append(path)
        if status.group(1) in by_answer:
            by_answer[status.group(1)].append(path)

    chosen = set()
    if args.logic == "QF_NIA":
        chosen.update(by_answer["unsat"])
        smallest = sorted(by_answer["sat"], key=lambda p: (p.stat().st_size, p.name))
        chosen.update(smallest[: args.per_answer])
    else:
        for paths in by_answer.values():
            chosen.update(paths[: args.per_answer])
        largest = sorted(linear, key=lambda p: (-p.stat().st_size, p.name))
        chosen.update(largest[: args.largest])

    args.sample.mkdir(parents=True, exist_ok=True)
    for old in args.sample.glob("*.smt2"):
        old.unlink()
    for path in sorted(chosen):
        shutil.copyfile(path, args.sample / path.name)
    print(f"{len(chosen)} of {len(linear)} {args.logic} queries in {args.sample}")


if __name__ == "__main__":
    main()
