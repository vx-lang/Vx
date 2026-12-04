# The solver written in Vx against z3 on an Apple M4, after the speedups

`benchmarks/smt_solver/run.py` timed the obligations of `src/hir/seam.rs` on 2026-11-30 at commit
cac88ce34. That commit is on no branch now, because PR #4355 was rebuilt on a newer `main`. Commit
014e9d793 of the PR has the same files of the solver, of vxc and of `run.py`. It differs only in
three methods of `Vec` from `main`, which the solver does not call. The run of [2026-11-30-m4-and-xeon](../2026-11-30-m4-and-xeon/README.md) measured the
same obligations on the same machine with the same z3, before the changes that this report lists.

## The claim

Each figure is the median of the 3 round medians.

- **Each obligation.** Vx took 3.6 to 9.9 µs, against 45.7 to 127.5 µs for z3 4.15.4 (0.05× to
  0.13×). Vx was faster on each of the 7 obligations. The geometric mean of the ratio Vx/z3 was
  0.08, against 1.11 before the changes.
- **Safe obligations** (the answer `unsat`, the obligations of a correct program). Vx took 3.8 to
  8.0 µs, against 45.7 to 60.9 µs for z3 (0.08× to 0.13×). Before the changes, Vx took 104 to
  209 µs.
- **The start.** A new Vx solver gave its first answer after 0.155 ms, against 2.77 ms for a new z3
  process (0.06×).
- **A whole compile** of `tests/warnings/pass/w1027_relaxed_transfer_loses_visibility.vx`, which
  has one obligation, took 71.2 ms with Vx against 74.2 ms with z3 (0.96×).

vxc checked each answer of Vx, as before: the values of each `sat`, and the LRAT proof of each
`unsat` against the clauses of its own bit-blaster. The two solvers gave the same answer on each
obligation.

## Setup

The setup of the run before the changes applies, with these differences:

| | Before | After |
|---|---|---|
| Commit | 331fdc59f, with the files of ec69033dd | cac88ce34, which has the solver of 014e9d793 |
| Load (1, 5, 15 min) before the rounds | 1.73 to 1.80, 2.31 to 2.33, 2.87 to 2.88 | 1.89 to 1.90, 2.42 to 2.43, 2.80 to 2.81 |
| The split of the Vx time | solve, reply, check | parse, solve, check |

The split changed because `seam.rs` now sends each obligation in one call. **Parse** is vxc
reading the query, **solve** is the one call into the library with the text of its reply, and
**check** is vxc checking the reply.

## Each obligation

The median of the 3 round medians, in µs, with the fastest and the slowest round in brackets.

| Obligation | Answer | z3 | Vx before | Vx after | Vx/z3 after |
|---|---|---|---|---|---|
| `contract_sync` | unsat | 60.9 (60.6..61.7) | 208.9 | 8.0 (7.9..17.8) | 0.13 |
| `buffer_sync` | unsat | 46.0 (45.4..46.4) | 104.4 | 3.8 (3.7..4.9) | 0.08 |
| `value70000_sync` | unsat | 45.7 (45.4..45.8) | 106.6 | 4.6 (4.5..5.5) | 0.10 |
| `valuemax_sync` | unsat | 46.2 (46.0..46.5) | 106.2 | 4.5 (4.5..4.8) | 0.10 |
| `contract_relaxed` | sat | 127.5 (125.0..127.7) | 115.4 | 9.9 (9.7..14.8) | 0.08 |
| `value70000_relaxed` | sat | 103.3 (101.5..103.6) | 53.5 | 6.4 (6.4..7.2) | 0.06 |
| `buffer_relaxed` | sat | 72.2 (71.6..73.3) | 12.0 | 3.6 (3.5..4.5) | 0.05 |

The start, in µs: z3 2766 (2704..2810), Vx 155 (152..350).

## Where the time of Vx goes now

The median of the round medians, in µs.

| Obligation | Variables, clauses, proof steps | Parse | Solve | Check |
|---|---|---|---|---|
| `contract_sync` | 1, 4, 1 | 2.7 | 3.1 | 1.5 |
| `buffer_sync` | 1, 2, 1 | 1.5 | 1.3 | 0.6 |
| `value70000_sync` | 1, 2, 1 | 1.6 | 1.8 | 0.8 |
| `valuemax_sync` | 1, 2, 1 | 1.5 | 1.8 | 0.8 |
| `contract_relaxed` | 65, 4, 0 | 2.4 | 5.0 | 1.6 |
| `value70000_relaxed` | 65, 2, 0 | 1.4 | 3.8 | 0.7 |
| `buffer_relaxed` | 1, 2, 0 | 1.2 | 1.2 | 0.6 |

Before the changes, `contract_sync` had 263 variables, 397 clauses and a proof of 259 steps.

## Where the gain comes from

Each row is a commit that changes the speed. Its figures come from one round of the test after that
commit, not from 3 rounds. Some of the rounds ran on a busy machine, so the steps are rough, and only the first and
the last row follow the policy.

| Change | `buffer_sync` | `contract_sync` | `value70000_relaxed` |
|---|---|---|---|
| Before (3 rounds) | 104.4 | 208.9 | 53.5 |
| A name fixed to a constant gets its bits, so each obligation folds | 8.9 | 23.7 | 51.3 |
| The bit-blaster reads and writes its table of bits in place | 8.3 | 20.0 | 50.2 |
| Each conjunct is one clause of its disjuncts | 8.2 | 15.0 | 19.1 |
| No `String` on the hot paths, and each `check-sat` reuses its tables | 5.0 | 11.1 | 17.5 |
| One call into the library, and a faster reader in vxc | 4.0 | 9.0 | 13.2 |
| `propagate` moves a list of watches with `swap` | 4.0 | 9.1 | 6.6 |
| One stack for the arguments, and literals in place | 3.7 | 7.9 | 6.3 |
| After (3 rounds) | 3.8 | 8.0 | 6.4 |

## What it does not measure

The list of the run before the changes applies:

- The obligations of `prover.rs`, which still go to z3 only.
- Queries larger than those of `seam.rs`.
- The same work on both sides: z3 writes no proof, and vxc checks no answer of z3.

## Files

`m4/` has `setup.txt`, `round1.csv` to `round3.csv`, `compile.csv` and `summary.txt`, as `run.py`
wrote them, with the path of the checkout written as `<checkout>`.

## Command

```bash
source config.local
caffeinate -dims venv/bin/python benchmarks/smt_solver/run.py /tmp/smt-bench
```
