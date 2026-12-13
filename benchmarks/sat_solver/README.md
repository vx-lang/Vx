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

`vx-lrat-check` parses and checks the proof with one thread for each CPU core. `-j <threads>` sets
the number of threads.

The results of 2026-11-29 on an Apple M4 are in
[results/2026-11-29-m4](results/2026-11-29-m4/README.md).
[results/2026-12-06-m4-prefetch](results/2026-12-06-m4-prefetch/README.md) times the prefetches
in `Solver::propagate`. [results/2026-12-06-m4-lanes](results/2026-12-06-m4-lanes/README.md) tests
the propagation of several queued literals at once.
[results/2026-12-07-m4-simplify](results/2026-12-07-m4-simplify/README.md) times the
simplification of the clauses before the search.

When `VX_SAT_CUBES` holds a number d above 0, `solve.vx` splits the formula into at most 2^d cubes
and solves them on `VX_SAT_TASKS` tasks, one for each CPU by default. It uses `CubeSolver` of
`std::algo::sat_cubes`. After `unsat`, it writes the proof that `CubeSolver` gives. When
`VX_SAT_WHOLE` is 0, no job solves the whole problem without assumptions. `VX_SAT_SHARE` sets
the longest learned clause that a task gives the other tasks (default 8), and 0 turns this off.
[results/2026-12-10-m4-cubes](results/2026-12-10-m4-cubes/README.md) times it against one solver.
[results/2026-12-12-m4-solvers](results/2026-12-12-m4-solvers/README.md) times one solver and the
cube solver against CaDiCaL, Kissat and treengeling.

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

## Compare two builds of the solver

A change such as a prefetch must leave the search the same, and only change its speed.
`compare_builds.py` times such a change. It times the search only (`solve_s`), without the
reading of the file. It also checks that each build made the same number of conflicts, decisions
and propagations on each file.

vxc reads the stdlib in `<folder of vxc>/../stdlib` when that folder exists. So a build is a
folder with a copy of `vxc` and `libvx_std_core` in `bin/`, and a copy of the stdlib in
`stdlib/`:

```bash
for b in main change; do
  mkdir -p /tmp/$b/bin && cp target/release/vxc target/release/libvx_std_core.* /tmp/$b/bin/
done
git archive origin/main stdlib | tar -x -C /tmp/main
cp -R stdlib /tmp/change/stdlib
python3 benchmarks/sat_solver/compare_builds.py build /tmp/main/bin/vxc /tmp/main/solve
python3 benchmarks/sat_solver/compare_builds.py build /tmp/change/bin/vxc /tmp/change/solve
caffeinate -dims python3 benchmarks/sat_solver/compare_builds.py time /tmp/runs.csv 5 <file list> \
  <input folder> main=/tmp/main/solve change=/tmp/change/solve
python3 benchmarks/sat_solver/compare_builds.py summary /tmp/runs.csv main
```

Each line of the file list is a path under the input folder and a number of steps. A step is a
propagated literal or a conflict. After that many steps, the search stops with `unknown`
(`VX_SAT_STEPS`), and 0 means no limit. With a limit, a large file takes a few seconds and still
gives the same work to each build. Each round takes the builds in another order. Before each run,
the script waits until the 1-minute load average is below `LOAD_MAX` (default 2).

A change of the search, such as a new step of the solver, can solve a file in one build and not
in the other. For such a change, set `TIME_LIMIT` to the limit of each run in seconds (default
600). A run that takes longer gets the answer `timeout`. Then `summary <csv> main seconds`
compares the wall time of each run. For each set of files, it also gives the files that each
build solved in each run, and the PAR-2 score.

## Local search on the GPU

`walk.vx` solves the file in `VX_SAT_CNF` with `WalkSolver` of `std::algo::sat_gpu`: local search
on the GPU beside the search. `VX_SAT_WALKERS` sets the walkers of each walk (default 1024), and
`VX_SAT_FLIPS` the most flips of each walker (default 10000). With `VX_SAT_WALKERS=0`, it solves
with `Solver::solve` and runs no walk. With `VX_SAT_FLIPS=0`, the walks make no flip: the search
restarts on the schedule of the walks, but the phases do not change. `VX_METAL=0` runs the walkers
on one CPU core instead of the GPU. The walks need GPU memory, so compile it on a Mac with a
machine file:

```sh
./target/release/vxc -O2 benchmarks/sat_solver/walk.vx --machine fleet/m4-uma.vx --host default \
  --action emit-exe -o walk
VX_SAT_CNF=f.cnf ./walk
```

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
