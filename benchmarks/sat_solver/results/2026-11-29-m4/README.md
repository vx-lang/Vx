# `std::algo::sat` against CaDiCaL 3.1.0 and Kissat 4.0.4, on an Apple M4

The measured solver is the CDCL solver of `std::algo::sat`, written in Vx. The baselines are
CaDiCaL and Kissat, two of the best SAT solvers. `benchmarks/sat_solver/run.sh` ran all three on
the same files, 3 times each, on 2026-11-29.

## The claim

- **Random 3-SAT from SATLIB, 399 files.** Over all files, Vx took 1.25× the time of CaDiCaL and
  1.69× the time of Kissat (geometric mean of the ratio of median times). Vx was faster than
  CaDiCaL on 220 of the 399 files, and faster than Kissat on 140.
- On the files with no solution (`uuf`), Vx took 0.76× to 0.88× the time of CaDiCaL. On the
  files with a solution (`uf`), it took 1.35× to 2.67× the time of CaDiCaL, and up to 98× on one
  file.
- **SAT Competition 2025, 20 files of the main track.** Vx solved 3 of the 20 files within
  60 s. CaDiCaL solved 12 and Kissat 11. The PAR-2 score was 105.4 s for Vx, against 61.0 s for
  CaDiCaL and 62.7 s for Kissat. On the 3 files that Vx solved, it took 0.94×, 2.30× and 2.35×
  the time of CaDiCaL.

The three solvers gave the same answer on each file that two or more of them solved. After each
`sat` answer of Vx, `solve.vx` checked the values against each clause of the file. No model was
wrong.

## Setup

What the three solvers share:

| | |
|---|---|
| Machine | MacBook Air (Mac16,12), Apple M4, 10 cores, 32 GB, macOS 27.0.1, on AC power, with the browser closed |
| Inputs | the same `.cnf` files, byte for byte |
| Threads | 1 for each solver |
| Limit | 60 s of wall time for each run. An unsolved run counts as 120 s (PAR-2) |
| Runs | 3 for each file and solver. Each run takes the solvers in another order |
| Load | each run started only when the 1-minute load average was at most 2. For SATLIB, the load at the start of a run was at most 2.08, and 1.85 on average. For the competition files, it was at most 2.00, and 1.83 on average |
| Time | the wall time of the process, from its start to its exit. This includes reading the file |

What differs:

| | Vx | CaDiCaL | Kissat |
|---|---|---|---|
| Version | vxc of commit c5ffc7e54, and `sat.vx` of this change | 3.1.0 | 4.0.4 |
| Compiler | vxc -O2 (LLVM 22), linked with clang 22.1.4 | Apple clang 21.0.0, `-O3 -DNDEBUG` | Apple clang 21.0.0, `-O3 -DNDEBUG` |
| Command | `VX_SAT_CNF=<file> solve` | `cadical -q <file>` | `kissat -q <file>` |
| Reading the file | `mmap`, then one pass over the bytes | its own reader | its own reader |
| Simplification | none: no preprocessing, no inprocessing | the default: many kinds | the default: many kinds |
| Settings | Luby restarts with a unit of 100, VSIDS decay 0.95, clause reduction every 2000 + 300·k conflicts, keep clauses with LBD ≤ 2 | the defaults | the defaults |

The settings of the Vx solver are the usual ones of MiniSat and Glucose. They were not tuned on
these files. `run.sh` compiled `solve.vx` once for each folder. After the runs, vxc compiled it
again from this change, and the object file was the same, byte for byte.

## Random 3-SAT from SATLIB

`uf` files have a solution, and `uuf` files have none. `uf200-860` has 200 variables and 860
clauses. PAR-2 is the mean over the files of the median time of each file. The median, fastest
and slowest columns are over all runs of all files of the family.

| family | solver | solved | PAR-2 (s) | median (s) | fastest (s) | slowest (s) |
|---|---|---|---|---|---|---|
| uf200-860 | vx | 100/100 | 0.098 | 0.080 | 0.027 | 0.366 |
| uf200-860 | cadical | 100/100 | 0.086 | 0.073 | 0.006 | 0.264 |
| uf200-860 | kissat | 100/100 | 0.056 | 0.032 | 0.019 | 0.251 |
| uf250-1065 | vx | 100/100 | 0.866 | 0.538 | 0.028 | 4.157 |
| uf250-1065 | cadical | 100/100 | 0.203 | 0.203 | 0.005 | 0.762 |
| uf250-1065 | kissat | 100/100 | 0.230 | 0.041 | 0.029 | 2.095 |
| uuf200-860 | vx | 99/99 | 0.173 | 0.156 | 0.077 | 0.479 |
| uuf200-860 | cadical | 99/99 | 0.231 | 0.198 | 0.088 | 0.612 |
| uuf200-860 | kissat | 99/99 | 0.211 | 0.200 | 0.078 | 0.521 |
| uuf250-1065 | vx | 100/100 | 2.330 | 2.138 | 0.344 | 8.104 |
| uuf250-1065 | cadical | 100/100 | 2.607 | 2.189 | 0.395 | 10.565 |
| uuf250-1065 | kissat | 100/100 | 1.767 | 1.730 | 0.353 | 4.580 |

The time of Vx divided by the time of the other solver, for each file. The time of a file is the
median of its 3 runs.

| family | against | geometric mean | Vx faster | smallest | largest |
|---|---|---|---|---|---|
| uf200-860 | CaDiCaL | 1.35 | 38/100 | 0.26 | 14.18 |
| uf250-1065 | CaDiCaL | 2.67 | 24/100 | 0.14 | 97.89 |
| uuf200-860 | CaDiCaL | 0.76 | 92/99 | 0.49 | 1.26 |
| uuf250-1065 | CaDiCaL | 0.88 | 66/100 | 0.52 | 1.52 |
| all | CaDiCaL | 1.25 | 220/399 | 0.14 | 97.89 |
| uf200-860 | Kissat | 1.81 | 19/100 | 0.34 | 9.59 |
| uf250-1065 | Kissat | 4.50 | 12/100 | 0.16 | 95.06 |
| uuf200-860 | Kissat | 0.80 | 86/99 | 0.46 | 1.20 |
| uuf250-1065 | Kissat | 1.22 | 23/100 | 0.76 | 2.30 |
| all | Kissat | 1.69 | 140/399 | 0.16 | 95.06 |

The runs were steady. For each file, the slowest of its 3 runs took at most 1.01× its fastest
run in the median file of each family and solver. The largest spread was 3.05×, on the first
file of the whole benchmark (`uf200-01`), and it belongs to Vx. That run is in the data and in the
tables.

## SAT Competition 2025

The main track of 2025 has 399 files. These are every 20th file of the list, sorted by name. The
file names are hashes from <https://benchmark-database.de>. Each cell gives the median of the 3
runs and, in parentheses, the fastest and the slowest run. A dash means that no run finished
within 60 s. Each solver either solved a file in all 3 runs or in none.

| file | variables | clauses | MB | answer | Vx (s) | CaDiCaL (s) | Kissat (s) |
|---|---|---|---|---|---|---|---|
| 00d5a43a | 2670 | 79728 | 1.3 | ? | — | — | — |
| 0c0430a6 | 57176 | 20380344 | 450.2 | ? | — | — | — |
| 18d41243 | 507004 | 2603816 | 69.5 | unsat | 24.25 (23.80–24.26) | 25.87 (25.79–25.87) | — |
| 22df1827 | 500 | 4496 | 0.1 | sat | — | 31.90 (31.88–31.97) | 14.03 (14.02–14.04) |
| 3197b65e | 21782 | 60747 | 1.0 | unsat | — | 2.10 (2.09–2.10) | 3.22 (3.21–3.22) |
| 3ef7fa06 | 87738 | 256580 | 4.9 | unsat | — | 35.27 (35.26–35.28) | 45.31 (45.28–45.34) |
| 482295be | 2550 | 9915 | 0.1 | ? | — | — | — |
| 557d7d4d | 57935 | 229320 | 4.5 | sat | — | 6.79 (6.79–6.81) | 5.45 (5.44–5.46) |
| 6147e666 | 1908 | 6232 | 0.1 | unsat | — | 37.06 (37.01–37.07) | 27.34 (27.33–27.34) |
| 6f354fbe | 48032 | 448719 | 9.4 | ? | — | — | — |
| 7a44efe7 | 12845 | 51682 | 0.8 | sat | — | 11.85 (11.84–11.86) | 2.66 (2.65–2.66) |
| 88849daa | 1048686 | 4718581 | 266.5 | ? | — | — | — |
| 95931bb0 | 260336 | 835965 | 17.0 | ? | — | — | — |
| 9d7caee5 | 1694511 | 5959122 | 154.2 | ? | — | — | — |
| ab02c7ef | 1019088 | 5830665 | 148.1 | sat | — | — | 8.03 (7.98–8.06) |
| bc5a0687 | 207919 | 691067 | 12.5 | sat | — | 37.91 (37.84–37.93) | 34.75 (34.74–34.76) |
| ccc66f69 | 253 | 34014 | 0.7 | sat | — | 47.54 (47.53–47.59) | — |
| d89fc3e9 | 216497 | 680069 | 13.7 | sat | 19.20 (19.17–19.31) | 8.36 (8.35–8.38) | 7.92 (7.92–7.95) |
| e4ac15cf | 5029 | 19934 | 0.4 | sat | — | 4.43 (4.43–4.43) | 4.18 (4.17–4.18) |
| f371fb73 | 1000 | 13501 | 0.2 | sat | 25.17 (25.15–25.22) | 10.70 (10.69–10.71) | 20.54 (20.53–20.55) |

| solver | solved | PAR-2 (s) |
|---|---|---|
| Vx | 3/20 | 105.4 |
| CaDiCaL | 12/20 | 61.0 |
| Kissat | 11/20 | 62.7 |

On the 3 files that Vx solved, the time of Vx divided by the time of CaDiCaL was 0.94, 2.30 and
2.35, with a geometric mean of 1.72. Kissat solved 2 of them, and there the ratios were 2.42 and
1.23, with a geometric mean of 1.73. Vx was faster than Kissat on `18d41243`, which Kissat did
not solve in 60 s. CaDiCaL and Kissat each solved 9 files that Vx did not solve.

## Limits

- A MacBook Air has no fan, so a long run can slow down when the chip gets hot. The 3 runs of
  each file took almost the same time, so this did not change much here.
- One machine, and one limit of 60 s. A solver that needs more time on a file counts as
  unsolved there. The SAT Competition gives 5000 s.
- The SATLIB files are small and random. They do not have the structure of most real problems.
  The 20 competition files are a small sample of the 399 of the main track.
- The time includes the start of the process and the reading of the file. On a large file, the
  reading counts.
- The proof of `unsat` is off in all three solvers. With `enable_proof`, the Vx solver does more
  work for each conflict.
- `run.sh` kept the answer and the time of each run, but not the rest of the output of the
  solvers.
- We did not measure why Vx is slower on the SATLIB files with a solution, or why it solves
  fewer competition files. Vx has no simplification, and CaDiCaL and Kissat have many kinds.
  That may be one reason.

## Commands

```bash
source config.local
cargo build --release
caffeinate -dims benchmarks/sat_solver/run.sh $PWD/target/release/vxc <cadical> <kissat> <satlib folder> 3 60 <output>
caffeinate -dims benchmarks/sat_solver/run.sh $PWD/target/release/vxc <cadical> <kissat> <competition folder> 3 60 <output>
```

`benchmarks/sat_solver/README.md` says how to get the files and the solvers. `env.txt` is the
setup that `run.sh` recorded for each folder, and `runs-satlib.csv` and `runs-main2025.csv` have
one row for each run.
