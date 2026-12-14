# Cube and conquer in `std::algo::sat_cubes`, on an Apple M4, 2026-12-10

`CubeSolver` splits a problem into at most 2^d cubes with a lookahead split, and solves the cubes on several tasks. One more task solves the whole problem. When one task has the answer, the other tasks stop. These runs compare one solver with the cube solver of #4974, at depth 5 with 8 tasks.

- **Answers:** no run gave a wrong model. Each file had the same answer in each run that ended.
- **SAT Competition 2025, 20 files:** one solver solved 5 files in each round, and the cube solver 7. The PAR-2 score was 95.4 s for one solver in each round. For the cube solver, it was 87.2 s (median of 3 rounds, range 87.2 s to 87.6 s).
- **Cores:** the cube solver uses 8 tasks. One solver uses 1 core.
- **Slower files:** the cube solver was slower on 4 of the 5 files that one solver solved, by 1.44× to 2.10×.
- **Not a fresh set of files:** I chose the lookahead split over the split by clause count on these same 20 files. I did not tune the depth 5 or the 8 tasks.

## Setup

| | |
|---|---|
| Machine | Apple M4 (Mac16,12), 4 performance and 6 efficiency cores, 32 GB, macOS 27.0.1, under `caffeinate -dims` |
| vxc | one release build of vxc 0.0.6 at 73e0fa5a6, with the stdlib of 73e0fa5a6 beside it |
| Program | `benchmarks/sat_solver/solve.vx`, compiled with `-O2 --action emit-obj` and linked by clang 22.1.4, as `run.sh` does |
| Programs | one: `VX_SAT_CUBES` not set. cubes: `VX_SAT_CUBES=5 VX_SAT_TASKS=8`. Both are the same binary |
| Time | the wall time of each run: the start of the process, the reading of the file and the search |
| Limit | 60 s for each run. An unsolved run counts as 120 s (PAR-2) |
| Files | `files.txt`: the 20 SAT Competition 2025 files of [2026-11-29-m4](../2026-11-29-m4/README.md) |
| Runs | 3 rounds. Each round and file takes the programs in another order |
| Load | each run started when the CPU was at least 90% idle over 1 s. The 1-minute load average when the run ended was 3.58 on average for one, and 6.38 for cubes. A cube run on 8 cores raises it for itself |

## SAT Competition 2025

These are the files that a program solved in at least one run. The times are the median of 3 runs, with the fastest and the slowest. No program solved one of the other 13 files in a run.

| File | Answer | one (s) | cubes (s) | cubes / one |
|---|---|---|---|---|
| `3197b65e` | unsat | 51.77 (51.73–51.78) | 25.19 (24.97–27.12) | 0.49 |
| `e4ac15cf` | sat | no run ended | 19.84 (18.47–20.58) | |
| `bc5a0687` | sat | no run ended | 47.50 (46.21–50.84) | |
| `f371fb73` | sat | 33.25 (33.21–33.27) | 47.91 (45.86–51.52) | 1.44 |
| `d89fc3e9` | sat | 3.27 (3.25–3.28) | 4.80 (4.51–5.00) | 1.47 |
| `7a44efe7` | sat | 2.00 (1.99–2.09) | 3.01 (2.98–3.05) | 1.51 |
| `18d41243` | unsat | 17.44 (17.39–17.46) | 36.65 (36.43–37.99) | 2.10 |

On `3197b65e`, each of the 32 cubes had no solution. On `18d41243`, only 22 of the 32 cubes had no solution at the end, so the task of the whole problem found the answer. That task took 2.10× the time that one solver took alone. With 8 tasks on this M4, that task may run on an efficiency core. The 8 tasks also share the memory bandwidth. These runs do not show which cause matters.

## The split

`runs-split.csv` has 1 round of three programs: one solver and two cube solvers. One cube solver uses the lookahead split, and the other the split by clause count. The lookahead split looks at the 100 variables in the most clauses. For each, it counts the literals that each of its two values forces. It takes the variable with the highest product of the two counts, each plus one. The split by clause count takes the variable in the most clauses.

| File | Answer | one (s) | lookahead (s) | clause count (s) |
|---|---|---|---|---|
| `3197b65e` | unsat | 51.75 | 27.88 | 34.41 |
| `e4ac15cf` | sat | no run ended | 18.27 | 9.73 |
| `bc5a0687` | sat | no run ended | 49.26 | no run ended |
| `f371fb73` | sat | 33.24 | 46.31 | 5.15 |
| `d89fc3e9` | sat | 3.25 | 4.43 | 3.67 |
| `7a44efe7` | sat | 1.99 | 3.77 | 3.74 |
| `18d41243` | unsat | 17.35 | 36.62 | 22.97 |

The lookahead split solved 7 files, with a PAR-2 score of 87.3 s. The split by clause count solved 6 files, with 88.0 s. One solver solved 5 files, with 95.4 s. I kept the lookahead split for the one more file. The split by clause count was faster on 5 of the 6 files that both splits solved. So the choice rests on one file, `bc5a0687`, which ended about 11 s before the limit, in one round.

## Limits

- Most of the 20 files end in neither program within 60 s. On them, these runs show nothing.
- The lookahead split was chosen on these 20 files, and not on other files.
- These runs do not time CaDiCaL, Kissat, or a cube and conquer solver of another project. On 2026-11-29, [2026-11-29-m4](../2026-11-29-m4/README.md) timed CaDiCaL and Kissat on one core on these files, with an older Vx build. CaDiCaL solved 12 files and Kissat 11.
- The runs wrote no proof. The cube solver of these runs could not write one.

## Files

- `env.txt`: the machine, the builds, the times of the rounds and the commands.
- `files.txt`: the file list of the runs.
- `runs.csv`: one line for each run of the 3 rounds. `wall_s` is the wall time of the run. `idle` is the idle CPU (%) when the run started. `load` is the 1-minute load average when the run ended. `line` is the last line that `solve.vx` printed.
- `runs-split.csv`: the round of the three programs of [The split](#the-split).
- `time_runs.py`: the script that ran the programs.
