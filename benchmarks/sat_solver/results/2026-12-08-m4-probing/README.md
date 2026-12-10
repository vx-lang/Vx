# Probing between restarts in `std::algo::sat`, on an Apple M4, 2026-12-08

At a restart, after 2000 conflicts and then after each 5000 more, the solver probes literals. A probe gives one literal the value true and propagates. A conflict gives a unit clause (a failed literal). A literal that a clause of three or more literals forced gets a binary clause with the probed literal (hyper-binary resolution). The search probes only a literal that no binary clause can force. It probes a variable again only after new values at level 0. These runs compare main with that change, #4918.

- **Answers:** no run gave a wrong model. Each file had the same answer in each run that ended.
- **SAT Competition 2025, 20 files:** main solved 4 files in each run, and probing solved 6. The PAR-2 score was 100.91 s for main and 92.33 s with probing. I chose the rules of the search with step counts on 6 of these 20 files. So these numbers do not come from a fresh set of files.
- **Slower files:** `18d41243` took 17.31 s with probing and 11.27 s with main (1.54×). `d89fc3e9` took 3.17 s and 1.92 s (1.65×).
- **SATLIB, 60 files:** each build solved each file in each run. By family, the geometric mean of probing / main was 0.897 to 0.998. One file, `uf250-014`, took 0.11× the time of main. Each other file took 0.93× to 1.04×.
- **The first version** probed both values of a variable in each round, also when nothing changed since the last round. In the same setup, it solved 4 competition files and main solved 5. Its PAR-2 score was 100.85 s, and main had 97.83 s.

## Setup

| | |
|---|---|
| Machine | Apple M4, 10 cores, 32 GB, macOS 27.0.1, under `caffeinate -dims` |
| vxc | one release build of vxc 0.0.6 at e8733e631. Each build is a copy of it with its own stdlib beside it |
| Builds | main: the stdlib and `solve.vx` of e8733e631. probe: the same, with `sat.vx` and `solve.vx` of #4918. The runs used `compare_builds.py` of #4918 |
| Program | `benchmarks/sat_solver/solve.vx`, compiled with `-O2 --action emit-obj` and linked by clang 22.1.4, as `run.sh` does |
| Time | the wall time of each run: the start of the process, the reading of the file, the simplification and the search |
| Limit | 60 s for each run. An unsolved run counts as 120 s (PAR-2) |
| Files | `files.txt`: the 80 files of [2026-12-07-m4-simplify](../2026-12-07-m4-simplify/README.md), with no step limit |
| Runs | 3 rounds. Each round takes the builds in another order, and each build runs once on each file |
| Load | each run started when the 1-minute load average was below 2. The mean load at the start was 1.85 |

## SAT Competition 2025

These are the files that a build solved in at least one run. The times are the median of 3 runs, with the fastest and the slowest. No build solved one of the other 13 files in a run.

| File | Answer | main (s) | probe (s) | probe / main |
|---|---|---|---|---|
| `7a44efe7` | sat | no run ended | 1.96 (1.94–1.98) | |
| `ccc66f69` | sat | no run ended | 59.65 (59.44–59.94) | |
| `3197b65e` | unsat | 52.49 (52.39–53.20) | 52.10 (51.82–52.64) | 0.99 |
| `f371fb73` | sat | 32.62 (32.48–32.78) | 32.51 (32.51–32.76) | 1.00 |
| `18d41243` | unsat | 11.27 (11.23–11.63) | 17.31 (17.19–17.97) | 1.54 |
| `d89fc3e9` | sat | 1.92 (1.90–1.94) | 3.17 (3.15–3.23) | 1.65 |
| `88849daa` | sat | 1 of 3 runs ended, in 58.74 | 1 of 3 runs ended, in 59.05 | |

`ccc66f69` ended within 0.6 s of the limit in each run. On `88849daa`, the search made no probe, and its counts were the same as with main. Each build needs about 59 s on this file, so a run ends or does not end by chance.

The counts of the search are the same in each run. The probes found no literal that both values force, because a round of the search probes at most one value of a variable.

| File | main: conflicts | probe: conflicts | Probes | Failed literals | Hyper-binary clauses |
|---|---|---|---|---|---|
| `7a44efe7` | | 99,765 | 3,759 | 1 | 0 |
| `ccc66f69` | | 2,055,031 | 505 | 1 | 0 |
| `3197b65e` | 2,761,142 | 2,646,035 | 258,442 | 339 | 4,707,412 |
| `f371fb73` | 710,115 | 710,115 | 2 | 0 | 0 |
| `18d41243` | 515,198 | 505,117 | 1,432,228 | 485 | 4,004,903 |
| `d89fc3e9` | 40,184 | 85,795 | 122,736 | 107 | 130,579 |
| `88849daa` | 165,754 | 165,754 | 0 | 0 | 0 |

On `18d41243`, probing made 2% fewer conflicts than main, but 1.85× the propagations of main, with those of the probes: 242.6 million against 131.4 million. A round of probes stops after a tenth of the propagations of the search since the last round. So most of the difference comes from the search.

## SATLIB

| Family | Files | main: sum of the medians (s) | probe (s) | Geometric mean of probe / main | Faster with probing |
|---|---|---|---|---|---|
| uf200-860 (sat) | 10 | 0.62 | 0.61 | 0.998 | 2 of 10 |
| uf250-1065 (sat) | 20 | 17.11 | 16.77 | 0.897 | 7 of 20 |
| uuf200-860 (unsat) | 10 | 1.66 | 1.65 | 0.997 | 3 of 10 |
| uuf250-1065 (unsat) | 20 | 41.33 | 41.12 | 0.991 | 8 of 20 |

`uf250-014` took 0.42 s with main and 0.05 s with probing. A different search can find a model much sooner or much later.

## The first version

The first version of #4918 had neither of the two search rules. Each round probed each literal that forces another literal through a binary clause. A literal that both values of a variable forced got a unit clause. The scan for binary clauses did not count against the budget of a round. `runs-first.csv` has its runs, from 18:56 to 20:54 PST in the same setup.

| File | main (s) | first version (s) | first / main |
|---|---|---|---|
| `7a44efe7` | no run ended | 15.60 (15.35–15.61) | |
| `3197b65e` | 52.34 (52.30–52.34) | 45.70 (45.68–45.77) | 0.87 |
| `18d41243` | 11.25 (11.25–11.27) | 26.79 (26.76–27.15) | 2.38 |
| `d89fc3e9` | 1.89 (1.88–1.90) | 8.97 (8.94–8.97) | 4.74 |
| `f371fb73` | 32.32 (32.28–32.34) | no run ended | |
| `88849daa` | 58.72 (58.68–59.39) | no run ended | |

On `18d41243`, the first version added 13.9 million hyper-binary clauses, and the reductions deleted most of them again. Runs on these 6 files with a limit of 1.5 billion steps picked the two rules. They compared conflicts and propagations, which do not depend on the load.

## Limits

- Most of the 20 competition files end in neither build within 60 s. On them, these runs show nothing.
- The rules were chosen on 6 of the 20 competition files, and not on other files.
- The runs do not measure the time of the probes alone.
- `solve.vx` does not write a proof. `std_algo_sat_probing.vx` checks the LRAT steps of the probes.

## Files

- `env.txt`: the machine, the builds, the times of the rounds and the commands.
- `files.txt`: the file list of the runs.
- `runs.csv`: one line for each run of #4918 and main. `seconds` is the wall time of the run. The last four columns are the counts of the probes.
- `runs-first.csv`: the runs of the first version and main.
