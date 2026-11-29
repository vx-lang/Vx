# The SAT solver of `std::algo::sat` against CaDiCaL and Kissat

`solve.vx` reads a DIMACS CNF file, solves it with `std::algo::sat`, and prints one line: the
answer, the time to read the file, the time to solve it, and the counts of the search. After
`sat`, it checks the values against each clause of the file. `run.sh` runs it, CaDiCaL and Kissat
on a folder of `.cnf` files.

When the environment variable `VX_SAT_LRAT` names a file, `solve.vx` writes an LRAT proof of
each `unsat` answer to that file. `vx-lrat-check` checks it:

```bash
cargo build --release --bin vxc --bin vx-lrat-check
VX_SAT_CNF=f.cnf VX_SAT_LRAT=f.lrat ./target/release/vxc -O2 benchmarks/sat_solver/solve.vx
./target/release/vx-lrat-check f.cnf f.lrat
```

The results of 2026-11-29 on an Apple M4 are in
[docs/benchmarks/2026-11-29-m4-sat-solver](../../docs/benchmarks/2026-11-29-m4-sat-solver/README.md).

## Run it

```bash
source config.local
cargo build --release
caffeinate -dims benchmarks/sat_solver/run.sh ./target/release/vxc <cadical> <kissat> <folder> 3 60 /tmp/sat-bench
```

`run.sh` compiles `solve.vx` once at `-O2` and links it as the JIT of vxc links it. Then it runs
each solver on each file 3 times, with a limit of 60 seconds for each run. Each run takes the
solvers in another order. Before each run, it waits until the 1-minute load average is below
`LOAD_MAX` (default 2). It writes:

- `setup.txt`: the date, the machine, the OS, the versions of the solvers and the compilers, and
  the commands.
- `runs.csv`: one line for each run, file and solver, with the answer and the wall time.
- `summary.txt`: for each folder and solver, the files solved in each run, the PAR-2 score (the
  mean time, with each unsolved run counted as twice the limit), and the median, fastest and
  slowest run. It also counts the runs with a wrong model, and the files where two solvers gave
  different answers.

`caffeinate -dims` keeps a Mac awake during the runs. On Linux, leave it out.

## The other solvers

Build each from the source of its release, with its default settings:

- CaDiCaL 3.1.0, the tag `rel-3.1.0` of <https://github.com/arminbiere/cadical>:
  `./configure && make`. The program is `build/cadical`.
- Kissat 4.0.4, the tag `rel-4.0.4` of <https://github.com/arminbiere/kissat>:
  `./configure && make`. The program is `build/kissat`.

## Inputs

- SATLIB uniform random 3-SAT: `uf200-860`, `uuf200-860`, `uf250-1065` and `uuf250-1065`, from
  <https://www.cs.ubc.ca/~hoos/SATLIB/benchmarks/SAT/RND3SAT/>. CaDiCaL and Kissat do not read
  the `%` line at the end of these files, or the spaces in their header. So the runs use copies
  without the `%` line and with one space between the words of the header.
- SAT Competition 2025, main track: every 20th file of the list that
  `https://benchmark-database.de/getinstances?query=track%3Dmain_2025&context=cnf` gives, sorted
  by name. That is 20 of the 399 files.

## What it does not measure

- The time includes the start of the process and the reading of the file. CaDiCaL and Kissat
  read a file faster than `solve.vx`, and on a large file that time counts.
- The proof of `unsat` is off, as it is in CaDiCaL and Kissat by default.
- One machine, and the limit of 60 seconds. A solver that needs more time on a file counts as
  unsolved there.
