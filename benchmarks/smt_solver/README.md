# The solver written in Vx against z3, on the obligations of seam.rs

By default, `src/hir/seam.rs` sends each seam obligation to the solver of `std::algo::smt`, which
vxc loads as the library `libvx_solver`. vxc then checks each answer. With `VX_SOLVER=z3`, it
sends the obligations to a z3 process. This benchmark times both.

The ignored test `seam::tests::bench_vx_against_z3` measures three things:

- **The start:** a new solver and its first answer, 20 times. For z3, that includes starting the
  process. For the Vx solver, it includes loading the library.
- **Each obligation:** the 7 obligations of `tests/integration_test/seam_uses_the_vx_solver.rs`,
  1000 times each, warm, in one session. Four of them have the answer `unsat` (the transfer is
  safe), and three have `sat` (a consumer can read stale data).
- **The split of the Vx time,** as `seam.rs` spends it: vxc reads the query (parse), one call into
  the library solves it and writes the reply (solve), and vxc checks the reply (check).

`run.py` builds vxc, the test and the library in release mode. Then it runs the test 3 times, and
the second run takes the solvers in the other order. Before each run, it waits until the 1-minute
load average is below 2. Last, it compiles a program with one relaxed transfer 10 times with each
solver, in turns.

The results of 2026-11-30 on an Apple M4 and an Intel Xeon 6975P-C are in
[results/2026-11-30-m4-and-xeon](results/2026-11-30-m4-and-xeon/README.md). The results
after the speedups of that day are in
[results/2026-11-30-m4-after-the-speedups](results/2026-11-30-m4-after-the-speedups/README.md) and
[results/2026-11-30-xeon-after-the-speedups](results/2026-11-30-xeon-after-the-speedups/README.md).

## Run it

```bash
source config.local
caffeinate -dims venv/bin/python benchmarks/smt_solver/run.py /tmp/smt-bench
```

z3 must be on `PATH`. On Linux, leave out `caffeinate -dims`. `--rounds`, `--compile-runs` and
`--load-max` change the counts and the load limit. `--no-build` uses the builds already in
`target/release`.

It writes these files into the folder:

- `setup.txt`: the date, the machine, the OS, the versions of z3, rustc and clang, the commit, and
  the load before each round.
- `round<N>.csv`: one line for each measurement. The columns are the kind, the solver, the
  obligation with its answer (or the part of the split), the number of runs, and then the fastest
  run, the median, the 99th percentile and the slowest run, in microseconds.
- `compile.csv`: the time of each compile, in milliseconds.
- `summary.txt`: the median over the rounds of each median, with the fastest and the slowest round,
  the ratio of the two solvers for each obligation, and their geometric mean.

## The queries of prover.rs

`prover_queries.py` times the queries of the prover of contracts. Make the queries once with a run
of the test suite, and then time them:

```bash
source config.local
VX_SOLVER=z3 VX_SOLVER_QUERIES=/tmp/prover-queries cargo test
caffeinate -dims venv/bin/python benchmarks/smt_solver/prover_queries.py /tmp/prover-queries /tmp/prover-bench
```

The ignored test `prover::tests::bench_queries_against_z3` asks each query as `prove` asks it. z3
gets a new process, and the solver written in Vx gets a new session, the check of vxc, and no
cache. Each round asks each query once with each solver, and the second round takes the solvers in
the other order. `summary.txt` gives the sum of the times of each round, and for each logic the
geometric mean of the ratio of the two solvers. It also lists the 10 slowest queries of the solver
written in Vx, and each query where the answers differ.

## What it does not measure

- With `run.py`, the obligations of `prover.rs`. `prover_queries.py` times those.
- Queries larger than those of `seam.rs`. After the speedups of 2026-11-30, each obligation has at
  most 65 variables and 4 clauses after bit-blasting. Before them, each had at most 264 variables
  and 399 clauses.
- The same work on both sides. z3 does not check its answers, and vxc checks each answer of the
  Vx solver. The split gives the time of that check.
- A cold start. The first of the 20 starts in each round loads the library into the process, and
  it is the slowest start of the round. But the system keeps the file in memory, except in the
  first run after a build.
