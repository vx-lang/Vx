# `std::algo::sat` against CaDiCaL, Kissat and treengeling, on an Apple M4, 2026-12-12

These runs time two Vx programs and three C solvers on the 20 SAT Competition 2025 files. Three programs use one core: one solver of `std::algo::sat` (vx-one), CaDiCaL 3.1.0 and Kissat 4.0.4. Two programs use 8 cores: the cube solver of `std::algo::sat_cubes` (vx-cubes, depth 5, 8 tasks) and treengeling with 8 workers. treengeling is the cube and conquer solver of lingeling 1.0.0, so it uses the same method as vx-cubes.

- **Answers:** when two programs solved a file, they gave the same answer. Each of the 30 `sat` answers of Vx had values that make each clause true. The C solvers printed no values (`-n`), so no script checked their `sat` answers.
- **One core:** vx-one solved 7 files in each round, with a PAR-2 score of 89.3 s. CaDiCaL solved 12 files (61.0 s), and Kissat 11 (62.7 s).
- **8 cores:** vx-cubes solved 7 files in each round (87.0 s), and treengeling 7 (85.0 s). Both solved 3 of the same files. On these 3 files, vx-cubes took 2.74× to 4.92× the time of treengeling.
- **One core against 8:** CaDiCaL and Kissat on one core solved more files than vx-cubes and treengeling on 8 cores.
- **vx-one against CaDiCaL:** both solved 6 of the same files. vx-one was faster on 3 of them, at 0.17× to 0.67× the time of CaDiCaL. It was slower on the other 3, at 1.25× to 25.04×. vx-one also solved `88849daa`, which no other program solved.
- **Not a fresh set of files:** I chose the lookahead split of vx-cubes on these 20 files ([2026-12-10-m4-cubes](../2026-12-10-m4-cubes/README.md)). I did not tune the depth 5 or the 8 tasks. The C solvers used their default options.

## Setup

| | |
|---|---|
| Machine | Apple M4 (Mac16,12), 4 performance and 6 efficiency cores, 32 GB, macOS 27.0.1, under `caffeinate -dims` |
| vxc | one release build of vxc 0.0.7 at 1079a6d6e, with the stdlib of 1079a6d6e beside it |
| Program | `benchmarks/sat_solver/solve.vx`, compiled with `-O2 --action emit-obj` and linked by clang 22.1.4, as `run.sh` does. vx-one and vx-cubes are the same binary |
| vx-one | `VX_SAT_CNF=<file> solve` |
| vx-cubes | `VX_SAT_CNF=<file> VX_SAT_CUBES=5 VX_SAT_TASKS=8 solve` |
| CaDiCaL | `cadical -q -n <file>`, release 3.1.0 |
| Kissat | `kissat -q -n <file>`, release 4.0.4 |
| treengeling | `treengeling -n -t 8 <file>`, lingeling release 1.0.0 |
| C builds | the GitHub archive of each release, with the default options of its `configure` and Apple clang 21.0.0 |
| Time | the wall time of each run: the start of the process, the reading of the file and the search |
| Limit | 60 s for each run. An unsolved run counts as 120 s (PAR-2) |
| Files | `files.txt`: the 20 SAT Competition 2025 files of [2026-11-29-m4](../2026-11-29-m4/README.md) |
| Runs | 3 rounds, from 2026-12-12 20:33 to 2026-12-13 00:21 UTC. Each round and file takes the programs in another order |
| Load | each run started when the CPU was at least 90% idle over 1 s |

## One core

These are the files that vx-one, CaDiCaL or Kissat solved. The times are the median of 3 runs in seconds, with the fastest and the slowest run. On each file, a program solved all 3 runs or none.

| File | Answer | vx-one | CaDiCaL | Kissat |
|---|---|---|---|---|
| `18d41243` | unsat | 17.36 (17.36–17.53) | 25.91 (25.85–26.25) | no run ended |
| `22df1827` | sat | no run ended | 31.99 (31.99–32.00) | 14.05 (14.04–14.06) |
| `3197b65e` | unsat | 52.49 (52.41–52.49) | 2.10 (2.09–2.10) | 3.22 (3.22–3.23) |
| `3ef7fa06` | unsat | no run ended | 35.27 (35.25–35.37) | 45.32 (45.30–45.32) |
| `557d7d4d` | sat | no run ended | 6.79 (6.79–6.80) | 5.45 (5.44–5.45) |
| `6147e666` | unsat | no run ended | 37.07 (37.03–37.08) | 27.45 (27.43–27.45) |
| `7a44efe7` | sat | 1.96 (1.96–1.96) | 11.83 (11.83–11.83) | 2.66 (2.66–2.67) |
| `88849daa` | sat | 59.47 (59.38–59.56) | no run ended | no run ended |
| `ab02c7ef` | sat | no run ended | no run ended | 7.88 (7.87–7.93) |
| `bc5a0687` | sat | no run ended | 37.80 (37.77–37.85) | 34.65 (34.65–34.77) |
| `ccc66f69` | sat | 59.61 (59.53–59.61) | 47.66 (47.58–47.81) | no run ended |
| `d89fc3e9` | sat | 3.18 (3.17–3.18) | 8.34 (8.34–8.35) | 7.88 (7.88–7.97) |
| `e4ac15cf` | sat | no run ended | 4.43 (4.43–4.44) | 4.18 (4.18–4.18) |
| `f371fb73` | sat | 32.82 (32.80–32.83) | 10.71 (10.70–10.72) | 20.56 (20.55–20.58) |

vx-one and Kissat both solved 4 of the same files. vx-one took 0.40× and 0.74× the time of Kissat on `d89fc3e9` and `7a44efe7`, and 1.60× and 16.28× on `f371fb73` and `3197b65e`.

## 8 cores

These are the files that vx-cubes or treengeling solved, in the same form.

| File | Answer | vx-cubes | treengeling |
|---|---|---|---|
| `18d41243` | unsat | 37.15 (35.63–38.98) | no run ended |
| `22df1827` | sat | no run ended | 4.23 (4.11–4.30) |
| `3197b65e` | unsat | 24.82 (23.82–26.61) | 6.24 (5.57–8.62) |
| `482295be` | unsat | no run ended | 28.13 (27.31–30.86) |
| `6147e666` | unsat | no run ended | 54.33 (54.16–59.38) |
| `6f354fbe` | unsat | no run ended | 27.47 (25.71–29.16) |
| `7a44efe7` | sat | 3.04 (2.81–3.05) | no run ended |
| `bc5a0687` | sat | 45.13 (44.47–45.69) | no run ended |
| `d89fc3e9` | sat | 4.78 (4.44–4.78) | no run ended |
| `e4ac15cf` | sat | 17.91 (17.87–19.71) | 6.53 (6.31–9.59) |
| `f371fb73` | sat | 44.75 (44.25–45.80) | 9.09 (8.92–9.95) |

Each program solved 4 files that the other did not. treengeling solved `482295be` and `6f354fbe`, which no other program solved.

vx-cubes against vx-one: each solved 7 files in each round. vx-cubes solved `bc5a0687` and `e4ac15cf`, and vx-one did not. vx-one solved `88849daa` and `ccc66f69`, and vx-cubes did not. On the 5 files that both solved, vx-cubes was faster only on `3197b65e` (0.47× the time of vx-one). On the other 4, it took 1.36× to 2.14× the time of vx-one.

## All programs

| | Cores | Files solved in each round | PAR-2 in each round (s) | Median PAR-2 (s) |
|---|---|---|---|---|
| vx-one | 1 | 7, 7, 7 | 89.3, 89.3, 89.4 | 89.3 |
| CaDiCaL | 1 | 12, 12, 12 | 61.0, 61.0, 61.0 | 61.0 |
| Kissat | 1 | 11, 11, 11 | 62.7, 62.7, 62.7 | 62.7 |
| vx-cubes | 8 | 7, 7, 7 | 86.7, 87.0, 87.1 | 87.0 |
| treengeling | 8 | 7, 7, 7 | 84.9, 85.1, 85.0 | 85.0 |

No program solved `00d5a43a`, `0c0430a6`, `95931bb0` or `9d7caee5` in a run.

## Against the earlier runs

- CaDiCaL solved 12 files with a PAR-2 score of 61.0 s, and Kissat 11 files with 62.7 s. These are the same counts and scores as in [2026-11-29-m4](../2026-11-29-m4/README.md). Those runs used `-q` without `-n`.
- vx-cubes solved 7 files with a PAR-2 score of 87.0 s. On 2026-12-10, at 73e0fa5a6, it solved 7 files with 87.2 s.
- vx-one solved 7 files with 89.3 s. On 2026-12-10, it solved 5 files with 95.4 s. The 2 more files are `88849daa` and `ccc66f69`. Each run on them ended 0.39 s to 0.62 s before the limit. So a small change of speed can move these files under or over the limit.

## Limits

- Most of the 20 files end in no program within 60 s. On them, these runs show nothing.
- The answers of `482295be`, `6f354fbe` and `ab02c7ef` come from one C solver each, and no script checked them.
- treengeling reads the memory size from `/proc/meminfo`, which macOS does not have. So it took its built-in size of 12 GB. The machine has 32 GB. These runs do not show if this limit slowed treengeling.
- The M4 has 4 performance cores. So with 8 tasks or workers, some of them run on efficiency cores. This is the same for vx-cubes and treengeling.
- These runs time one parallel C solver, treengeling. They do not time other parallel solvers.
- The runs wrote no proof.

## Files

- `env.txt`: the machine, the builds, the times of the rounds and the commands.
- `files.txt`: the file list of the runs.
- `runs.csv`: one line for each run of the 3 rounds. `wall_s` is the wall time of the run. `idle` is the idle CPU (%) when the run started. `load` is the 1-minute load average when the run ended. `line` is the last line that `solve.vx` printed. For a C solver, it is the `s` line and the exit code.
- `time_solvers.py`: the script that ran the programs.
