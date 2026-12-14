# Simplification before the search in `std::algo::sat`, on an Apple M4, 2026-12-07

`Solver::simplify` changes the clauses before the search, as SatELite does. It removes each clause that another clause subsumes. It removes a literal from a clause when one resolution step allows it. It eliminates a variable when its resolvents are no more than the clauses that contain it. These runs compare main with a solver that simplifies each file before the search.

- **Answers:** no run gave a wrong model. Each file had the same answer in each run that ended.
- **SAT Competition 2025, 20 files:** each build solved the same 4 files in each run. The PAR-2 score was 101.2 s for main and 100.9 s with the simplification. On the 4 files, the time with the simplification was 0.15× to 1.54× the time of main.
- **SATLIB, 60 files:** each build solved each file in each run. The time on a file changed by 0.02× to 12.2×, because the search is different. By family, the geometric mean of the ratio was 0.87 to 1.19.
- **What the results say:** the simplification makes some files much faster, but it solved no new file. On the same 20 competition files, CaDiCaL solved 12 and Kissat 11 ([2026-11-29-m4](../2026-11-29-m4/README.md)). So most of that gap has another cause.

## Setup

| | |
|---|---|
| Machine | Apple M4, 10 cores, 32 GB, macOS 27.0.1, under `caffeinate -dims` |
| vxc | one release build of vxc 0.0.6 at ed360ac6d. Each build is a copy of it with its own stdlib beside it |
| Builds | main: the stdlib and `solve.vx` of ed360ac6d. simplify: the same, with `sat.vx` and `solve.vx` of this change |
| Program | `benchmarks/sat_solver/solve.vx`, compiled with `-O2 --action emit-obj` and linked by clang 22.1.4, as `run.sh` does |
| Time | the wall time of each run: the start of the process, the reading of the file, the simplification and the search |
| Limit | 60 s for each run. An unsolved run counts as 120 s (PAR-2) |
| Files | `files.txt`: the 80 files of [2026-12-06-m4-prefetch](../2026-12-06-m4-prefetch/README.md), with no step limit |
| Runs | 3 rounds. Each round takes the builds in another order, and each build runs once on each file |
| Load | each run started when the 1-minute load average was below 2. The mean load at the start was 1.84 |

The limits of the simplification did not change after the first run on these files. A resolvent has at most 20 literals, and a variable with more than 100 occurrences stays.

## SAT Competition 2025

Each build solved these 4 files in each of the 3 runs, and no other file. The times are the median of 3 runs, with the fastest and the slowest.

| File | Answer | main (s) | simplify (s) | simplify / main |
|---|---|---|---|---|
| `d89fc3e9` | sat | 12.46 (12.44–12.47) | 1.89 (1.88–1.93) | 0.15 |
| `18d41243` | unsat | 14.31 (14.23–14.33) | 11.49 (11.33–11.69) | 0.80 |
| `3197b65e` | unsat | 56.77 (56.30–56.78) | 52.44 (52.40–52.49) | 0.92 |
| `f371fb73` | sat | 21.13 (21.10–21.14) | 32.48 (32.47–32.54) | 1.54 |

## What the simplification did on the competition files

A run with a step limit of 1 counted the work of the simplification on each competition file, 3 times. The counts were the same in each run. The time is the time of `Solver::simplify` alone: the median of 3 runs, with the fastest and the slowest.

| File | Variables | Clauses | Variables eliminated | Clauses subsumed | Literals removed | Time (s) |
|---|---|---|---|---|---|---|
| `00d5a43a` | 2,670 | 79,728 | 0 (0%) | 0 | 0 | 0.01 (0.01–0.01) |
| `0c0430a6` | 57,176 | 20,380,344 | 0 (0%) | 0 | 0 | 0.93 (0.92–0.93) |
| `18d41243` (solved) | 507,004 | 2,603,816 | 89,708 (18%) | 222,360 | 130,410 | 0.68 (0.68–0.69) |
| `22df1827` | 500 | 4,496 | 0 (0%) | 800 | 0 | 0.00 (0.00–0.00) |
| `3197b65e` (solved) | 21,782 | 60,747 | 14,698 (67%) | 976 | 516 | 0.03 (0.03–0.03) |
| `3ef7fa06` | 87,738 | 256,580 | 42,301 (48%) | 0 | 0 | 0.07 (0.07–0.07) |
| `482295be` | 2,550 | 9,915 | 2,260 (89%) | 756 | 2,063 | 0.01 (0.01–0.01) |
| `557d7d4d` | 57,935 | 229,320 | 28,028 (48%) | 0 | 0 | 0.07 (0.07–0.07) |
| `6147e666` | 1,908 | 6,232 | 32 (2%) | 0 | 0 | 0.00 (0.00–0.00) |
| `6f354fbe` | 48,032 | 448,719 | 5,281 (11%) | 5,484 | 20,788 | 0.03 (0.03–0.03) |
| `7a44efe7` | 12,845 | 51,682 | 791 (6%) | 4,356 | 0 | 0.01 (0.01–0.01) |
| `88849daa` | 1,048,686 | 4,718,581 | 6 (0%) | 0 | 1 | 1.48 (1.47–1.48) |
| `95931bb0` | 260,336 | 835,965 | 126,941 (49%) | 56,423 | 109,160 | 0.27 (0.27–0.28) |
| `9d7caee5` | 1,694,511 | 5,959,122 | 59,384 (4%) | 2,596 | 26,788 | 1.97 (1.97–1.98) |
| `ab02c7ef` | 1,019,088 | 5,830,665 | 108,965 (11%) | 181,538 | 859,945 | 1.15 (1.14–1.16) |
| `bc5a0687` | 207,919 | 691,067 | 12,267 (6%) | 642 | 0 | 0.09 (0.09–0.10) |
| `ccc66f69` | 253 | 34,014 | 0 (0%) | 0 | 0 | 0.01 (0.01–0.01) |
| `d89fc3e9` (solved) | 216,497 | 680,069 | 108,348 (50%) | 44,500 | 85,982 | 0.22 (0.22–0.22) |
| `e4ac15cf` | 5,029 | 19,934 | 1,588 (32%) | 2,610 | 5,077 | 0.01 (0.01–0.01) |
| `f371fb73` (solved) | 1,000 | 13,501 | 2 (0%) | 26 | 0 | 0.00 (0.00–0.00) |

On 7 of the 20 files, the simplification eliminated more than 30% of the variables. It took at most 2 s on each file, and less than 0.1 s on 13 files. On `f371fb73`, it eliminated 2 variables and removed 26 clauses. The search was still different from the search of main, and it took 1.54× the time of main.

## SATLIB

| Family | Files | main: sum of the medians (s) | simplify (s) | Geometric mean of simplify / main | Faster with simplify |
|---|---|---|---|---|---|
| uf200-860 (sat) | 10 | 0.76 | 0.61 | 0.865 | 5 of 10 |
| uf250-1065 (sat) | 20 | 17.62 | 17.08 | 1.192 | 10 of 20 |
| uuf200-860 (unsat) | 10 | 1.54 | 1.65 | 1.065 | 4 of 10 |
| uuf250-1065 (unsat) | 20 | 40.93 | 41.30 | 0.997 | 12 of 20 |

On a file with a model, a different search can find the model much sooner or much later. For example, `uf250-02` took 3.27 s with main and 0.08 s with the simplification. `uf250-019` took 0.04 s with main and 0.45 s with the simplification.

## Files

- `env.txt`: the machine, the builds, the times of the rounds and the commands.
- `files.txt`: the file list of the runs.
- `runs.csv`: one line for each run. `seconds` is the wall time of the run. `solve_s` is the time from the end of the reading to the answer, with the simplification.
- `simplify.csv`: the counts of the simplification on each competition file.
- `simplify_counts.py`: the script that made `simplify.csv`.
