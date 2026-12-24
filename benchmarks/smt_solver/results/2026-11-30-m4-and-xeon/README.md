# The solver written in Vx against z3, on an Apple M4 and an Intel Xeon 6975P-C

The measured solver is `std::algo::smt`, written in Vx, which vxc loads as the library
`libvx_solver`. vxc checks each of its answers. The baseline is z3, which vxc runs as a process.
`benchmarks/smt_solver/run.py` timed both on the obligations of `src/hir/seam.rs`, on 2026-11-30.

## The claim

Each figure is the median of the 3 round medians.

- **The start.** A new Vx solver gave its first answer after 0.28 ms on the M4, against 2.9 ms
  for a new z3 process (0.10×). On the Xeon, it took 0.23 ms against 6.1 ms (0.04×).
- **Safe obligations** (the answer `unsat`, so vxc accepts the transfer). On the M4, Vx took 104 to
  209 µs, against 50 to 65 µs for z3 (2.04× to 3.20×). On the Xeon, Vx took 190 to 385 µs,
  against 45 to 57 µs (4.21× to 6.77×). These are the obligations of a correct program, so Vx is
  slower where it matters most.
- **Stale obligations** (the answer `sat`, so a consumer can read stale data). On the M4, Vx took
  12 to 115 µs, against 74 to 134 µs (0.16× to 0.86×). On the Xeon, Vx took 17 to 200 µs,
  against 74 to 166 µs (0.23× to 1.21×).
- **All 7 obligations.** The geometric mean of the ratio Vx/z3 was 1.11 on the M4, where Vx was
  faster on 3 of the 7. It was 1.92 on the Xeon, where Vx was faster on 2.
- **A whole compile** of `tests/warnings/pass/w1027_relaxed_transfer_loses_visibility.vx`, which
  has one obligation, took 73.1 ms with Vx against 76.1 ms with z3 on the M4 (0.96×). The
  difference of 3.0 ms is close to the difference of the starts, 2.6 ms. The Xeon run did not time
  compiles.

The two solvers gave the same answer on each obligation, on both machines. The CSV files name the
answer of each solver.

## Setup

What the runs share:

| | |
|---|---|
| Test | `seam::tests::bench_vx_against_z3`, built with `cargo test --release` |
| Obligations | the 7 of `tests/integration_test/seam_uses_the_vx_solver.rs`. After bit-blasting, each has 4 to 264 variables and 6 to 399 clauses |
| Each obligation | 100 runs to warm up, then 1000 timed runs, in one session of each solver |
| Start | 20 times: a new solver and its first answer, for the obligation `buffer_sync` |
| Time | the wall time of `Solver::query`. For z3, that includes the round trip through the pipe. For Vx, it includes the call into the library and the check of vxc |
| Rounds | 3. Rounds 1 and 3 ran z3 first, and round 2 ran Vx first |
| Library | `libvx_solver`, built at `-O2` by `scripts/build_solver_library.sh` with the release vxc |
| Threads | 1 for each solver |

What differs between the machines:

| | M4 | Xeon |
|---|---|---|
| Machine | MacBook Air (Mac16,12), Apple M4, 10 cores, 32 GB, on AC power | EC2 m8id.4xlarge, Intel Xeon 6975P-C, 8 cores, 2 threads per core, 16 CPUs |
| OS | macOS 27.0.1 | Ubuntu 26.04 LTS, Linux 7.0.0-1014-aws |
| z3 | 4.15.4 | 4.13.3 |
| rustc, clang | 1.95.0, Homebrew clang 22.1.4 | 1.98.1, Ubuntu clang 22.1.8 |
| Commit | 331fdc59f, with the files of ec69033dd not yet in a commit | 8e42f9c39, the same test with the part `reply` named `answer` |
| Load (1, 5, 15 min) before the rounds | 1.73 to 1.80, 2.31 to 2.33, 2.87 to 2.88 | 1.79 to 1.81, 6.41 to 6.49, 8.36 to 8.39 |
| Other work | none that the runner knew of | one process of another project used 100% of one CPU in each round |

What differs between the solvers:

| | z3 | Vx |
|---|---|---|
| Where it runs | a process that vxc starts, with SMT-LIB text through a pipe | a library in the process of vxc, with SMT-LIB text through a function call |
| Proof | none | an LRAT proof of each `unsat` answer |
| Check by vxc | none | each answer: the values of `sat`, and the proof of `unsat` |

## Each obligation

The median of the 3 round medians, in µs, with the fastest and the slowest round in brackets.

| Obligation | Answer | M4 z3 | M4 Vx | M4 Vx/z3 | Xeon z3 | Xeon Vx | Xeon Vx/z3 |
|---|---|---|---|---|---|---|---|
| `contract_sync` | unsat | 65.3 (64.6..66.2) | 208.9 (208.7..210.8) | 3.20 | 56.8 (56.6..57.6) | 384.8 (384.7..384.9) | 6.77 |
| `buffer_sync` | unsat | 51.3 (49.7..51.5) | 104.4 (104.2..104.9) | 2.04 | 45.1 (45.0..45.3) | 189.9 (189.4..190.0) | 4.21 |
| `value70000_sync` | unsat | 50.0 (48.0..50.1) | 106.6 (105.9..106.8) | 2.13 | 44.5 (44.4..45.0) | 192.6 (191.6..192.9) | 4.33 |
| `valuemax_sync` | unsat | 50.0 (50.0..50.7) | 106.2 (105.9..107.2) | 2.12 | 45.2 (45.1..45.8) | 191.8 (190.5..194.6) | 4.24 |
| `contract_relaxed` | sat | 134.1 (133.3..136.8) | 115.4 (115.2..116.2) | 0.86 | 165.9 (163.6..169.8) | 200.4 (200.4..200.5) | 1.21 |
| `value70000_relaxed` | sat | 108.7 (107.6..111.6) | 53.5 (52.9..53.6) | 0.49 | 141.4 (139.8..141.6) | 91.5 (90.2..92.1) | 0.65 |
| `buffer_relaxed` | sat | 74.3 (73.6..76.6) | 12.0 (11.9..12.4) | 0.16 | 74.4 (73.9..75.4) | 17.4 (17.3..17.6) | 0.23 |

The start, in µs:

| | M4 z3 | M4 Vx | Xeon z3 | Xeon Vx |
|---|---|---|---|---|
| Median of the round medians | 2897 (2890..2915) | 281 (279..819) | 6088 (5486..6732) | 226 (226..228) |

On the M4, round 2 ran Vx first in a new test process. All 20 starts of that round were slower
(633 µs at the fastest), and the first took 220 ms. In rounds 1 and 3, the first start of Vx took
about 1 ms. The runs do not show the cause.

## Where the time of Vx goes

The median of the round medians, in µs. Solving includes reading the commands and bit-blasting.
The reply is the text of the values (`sat`) or of the proof (`unsat`). The check is the work of
vxc on that reply.

| Obligation | Variables, clauses, proof steps | M4 solve | M4 reply | M4 check | Xeon solve | Xeon reply | Xeon check |
|---|---|---|---|---|---|---|---|
| `contract_sync` | 263, 397, 259 | 109.3 | 28.2 | 71.8 | 194.1 | 42.2 | 148.8 |
| `buffer_sync` | 132, 199, 130 | 54.6 | 14.2 | 35.1 | 96.8 | 21.5 | 72.2 |
| `value70000_sync` | 131, 196, 129 | 55.7 | 14.1 | 36.6 | 96.8 | 21.5 | 73.0 |
| `valuemax_sync` | 131, 196, 129 | 55.7 | 14.1 | 36.8 | 96.3 | 21.4 | 72.8 |
| `contract_relaxed` | 264, 399, 0 | 103.2 | 1.5 | 5.4 | 179.9 | 2.3 | 8.8 |
| `value70000_relaxed` | 131, 195, 0 | 46.6 | 0.9 | 3.0 | 81.7 | 1.3 | 4.0 |
| `buffer_relaxed` | 4, 6, 0 | 5.5 | 0.8 | 2.7 | 8.3 | 1.2 | 3.8 |

Most variables and clauses come from the assertions `val == constant` on 64-bit values. Each
becomes a chain of 63 AND gates, and a safe obligation then needs a proof step for most of them.
On both machines, the reply and the check of a safe obligation together take 0.90 to 0.97 of the
time of solving it.

## What it does not measure

- The obligations of `prover.rs`, which still go to z3 only.
- Queries larger than those of `seam.rs`.
- The same work on both sides: z3 writes no proof, and vxc checks no answer of z3.
- A whole compile on the Xeon.
- An idle Xeon: one of its 16 CPUs was busy, and the 5-minute load was above 6, from builds that
  ended 8 minutes before the rounds.

## Files

- `m4/`: `setup.txt`, `round1.csv` to `round3.csv`, `compile.csv` (10 compiles with each solver)
  and `summary.txt`, as `run.py` wrote them.
- `xeon/`: `round1.csv` to `round3.csv`, and `setup.txt`, which records what the session on that
  machine reported. Its CSV files name the part `reply` as `answer`.

## Commands

On the M4:

```bash
source config.local
caffeinate -dims venv/bin/python benchmarks/smt_solver/run.py /tmp/smt-bench
```

On the Xeon, the steps that `run.py` takes, by hand:

```bash
source config.local
cargo build --release
cargo test --release --lib --no-run
scripts/build_solver_library.sh target/release/vxc
VX_BENCH_ORDER=z3,vx cargo test --release --lib seam::tests::bench_vx_against_z3 -- \
  --ignored --nocapture --test-threads 1 2>&1 | grep -o 'csv,.*' > round1.csv
```

Round 2 used `VX_BENCH_ORDER=vx,z3`, and round 3 `VX_BENCH_ORDER=z3,vx`.
