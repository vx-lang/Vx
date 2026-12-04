# The solver written in Vx against z3 on an Intel Xeon 6975P-C, after the speedups

`benchmarks/smt_solver/run.py` timed the obligations of `src/hir/seam.rs` on 2026-11-30 at commit
ae882b290 of PR #4355. The Xeon run of [2026-11-30-m4-and-xeon](../2026-11-30-m4-and-xeon/README.md)
measured the same obligations on the same machine with the same z3, before the changes of that PR.
[2026-11-30-m4-after-the-speedups](../2026-11-30-m4-after-the-speedups/README.md) is the run on the
M4 after the changes.

## The claim

Each figure is the median of the 3 round medians.

- **Each obligation.** Vx took 4.4 to 14.2 µs, against 44.5 to 171.8 µs for z3 4.13.3 (0.06× to
  0.19×). Vx was faster on each of the 7 obligations. The geometric mean of the ratio Vx/z3 was
  0.10, against 1.92 before the changes.
- **Safe obligations** (the answer `unsat`, the obligations of a correct program). Vx took 4.6 to
  10.7 µs, against 44.5 to 56.9 µs for z3 (0.10× to 0.19×). Before the changes, Vx took 190 to
  385 µs.
- **The start.** A new Vx solver gave its first answer after 0.031 ms, against 5.55 ms for a new z3
  process. Before the changes, the Vx start took 0.23 ms.
- **A whole compile** of `tests/warnings/pass/w1027_relaxed_transfer_loses_visibility.vx`, which
  has one obligation, took 13.5 ms with Vx against 20.7 ms with z3 (0.65×). The start of z3 is
  5.5 ms of the difference of 7.2 ms. The run before the changes did not time compiles.

vxc checked each answer of Vx: the values of each `sat`, and the LRAT proof of each `unsat`
against the clauses of its own bit-blaster. The two solvers gave the same answer on each
obligation.

## Setup

The setup of the Xeon run before the changes applies, with these differences:

| | Before | After |
|---|---|---|
| Commit | 8e42f9c39 | ae882b290 |
| Load (1, 5, 15 min) before the rounds | 1.79 to 1.81, 6.41 to 6.49, 8.36 to 8.39 | 1.87 to 1.96, 2.40 to 2.41, 2.34 |
| Other work | one process of another project used 100% of one CPU in each round | the session that ran the rounds ran nothing else, but other sessions share the machine |
| The split of the Vx time | solve, reply, check | parse, solve, check |
| Compiles | not timed | 10 with each solver, in turns |

The 5-minute load of 2.40 shows that other work ran at times. In round 2, each part of the split of
the Vx time took about 1.5 times as long as in rounds 1 and 3. The load is a possible cause. The
times of each obligation, which the claim uses, were the same in the 3 rounds within 0.2 µs for Vx.

The split changed because `seam.rs` now sends each obligation in one call. **Parse** is vxc
reading the query, **solve** is the one call into the library with the text of its reply, and
**check** is vxc checking the reply.

## Each obligation

The median of the 3 round medians, in µs, with the fastest and the slowest round in brackets.

| Obligation | Answer | z3 | Vx before | Vx after | Vx/z3 after |
|---|---|---|---|---|---|
| `contract_sync` | unsat | 56.9 (56.8..56.9) | 384.8 | 10.7 (10.6..10.8) | 0.19 |
| `buffer_sync` | unsat | 45.1 (45.0..45.2) | 189.9 | 4.6 (4.5..4.6) | 0.10 |
| `value70000_sync` | unsat | 44.5 (44.0..44.6) | 192.6 | 5.7 (5.6..5.8) | 0.13 |
| `valuemax_sync` | unsat | 45.2 (45.1..45.3) | 191.8 | 5.7 (5.6..5.8) | 0.13 |
| `contract_relaxed` | sat | 171.8 (170.2..173.6) | 200.4 | 14.2 (14.2..14.3) | 0.08 |
| `value70000_relaxed` | sat | 144.6 (141.5..147.4) | 91.5 | 8.7 (8.6..8.7) | 0.06 |
| `buffer_relaxed` | sat | 74.1 (73.8..74.4) | 17.4 | 4.4 (4.3..4.4) | 0.06 |

The start, in µs: z3 5552 (5460..6073), Vx 31 (31..31).

## Where the time of Vx goes now

The median of the round medians, in µs.

| Obligation | Variables, clauses, proof steps | Parse | Solve | Check |
|---|---|---|---|---|
| `contract_sync` | 1, 4, 1 | 3.8 | 4.5 | 1.9 |
| `buffer_sync` | 1, 2, 1 | 1.8 | 1.8 | 0.7 |
| `value70000_sync` | 1, 2, 1 | 1.9 | 2.6 | 0.9 |
| `valuemax_sync` | 1, 2, 1 | 1.9 | 2.6 | 0.9 |
| `contract_relaxed` | 65, 4, 0 | 3.8 | 7.6 | 2.3 |
| `value70000_relaxed` | 65, 2, 0 | 1.7 | 5.8 | 0.9 |
| `buffer_relaxed` | 1, 2, 0 | 1.5 | 1.8 | 0.8 |

## What it does not measure

- The obligations of `prover.rs`, which still go to z3 only.
- Queries larger than those of `seam.rs`.
- The same work on both sides: z3 writes no proof, and vxc checks no answer of z3.

## Files

`xeon/` has `setup.txt`, `round1.csv` to `round3.csv`, `compile.csv` and `summary.txt`, as `run.py`
wrote them, with the path of the checkout written as `<checkout>`. The session that ran the rounds
sent the files as text.

## Command

```bash
source config.local
python3 benchmarks/smt_solver/run.py /mnt/scratch/vx-smt-bench-out
```
