# The users of each function from one walk of the module, on an Apple M4, 2026-12-07

`ConvertVxToLLVMPass` finds the functions that only GPU kernels call. It called `SymbolTable::getSymbolUses(f, module)` for each function in each round, and each call walked the whole module (#4629). Now one walk makes a map from each function to its users.

- **The 7 fixtures that import `std::algo::smt`, release build:** 43.93 s against 269.0 s (sums of the medians). The ratio had a geometric mean of 0.164 (from 0.150 to 0.176), so these compiles were 6.1 times as fast. The change was faster on all 7.
- **3 small fixtures, release build:** the ratio had a geometric mean of 1.005 (from 0.985 to 1.022). The change was faster on 1 of 3. The differences are within the range of the runs of each build.
- **`std_algo_smt_integers.vx`, debug build:** 18.73 s against 50.05 s (0.374). The pre-commit hook uses a debug build.
- **The same work:** both builds gave the same exit code, stdout and stderr with `--action emit-llvm`. This held for each of the 3,010 `.vx` files under `tests/`, and for each of the 249 RUN lines with `--machine` flags.

## Setup

What both builds share:

| | |
|---|---|
| Machine | Apple M4, 10 cores, 24 GB, macOS 27.2.1, under `caffeinate -dims` |
| vxc | vxc 0.0.6 of commit 59791f94, built with Homebrew LLVM 22.1.8. Release builds: `cargo build --release -j 8`. Debug build: `cargo build -j 8` |
| Command | `vxc <file> --action emit-llvm -o /dev/null`, with stdout sent to `/dev/null` |
| Time | the wall time of the whole `vxc` process |
| Runs | release: 5 rounds. Debug: 3 rounds. Each round takes the builds in the other order |
| Load | each run started when the 1-minute load average was below 2.5. Release: mean 2.22, highest 2.49, over 100 runs. Debug: mean 2.28, highest 2.46, over 6 runs |

What differs:

| A (main) | B (this change) |
|---|---|
| `getSymbolUses(f, module)` for each function in each round of both loops | one `getSymbolUses(&module.getBodyRegion())` before the loops, and a map from each function name to its users |

## Each file

Median wall time, with the fastest and the slowest run.

### Release build, 5 runs of each

| file | A (s) | B (s) | B / A |
|---|---|---|---|
| book_smt_bit_vectors.vx | 41.199 (38.956–42.620) | 6.180 (6.154–6.217) | 0.150 |
| std_algo_smt_bit_vector_operators.vx | 41.097 (35.605–53.110) | 6.468 (6.448–6.498) | 0.157 |
| std_algo_smt_defined_names.vx | 35.057 (26.380–42.045) | 6.180 (6.144–6.201) | 0.176 |
| std_algo_smt_fixed_names.vx | 39.507 (37.372–41.863) | 6.188 (6.152–6.195) | 0.157 |
| std_algo_smt_integers.vx | 35.578 (29.741–39.329) | 6.232 (6.176–6.246) | 0.175 |
| std_algo_smt_nonlinear.vx | 38.763 (35.459–47.260) | 6.195 (6.179–6.230) | 0.160 |
| std_algo_smt_scopes_and_errors.vx | 37.800 (30.836–42.726) | 6.486 (6.469–6.505) | 0.172 |
| facts_after_a_loop.vx | 0.137 (0.131–0.138) | 0.135 (0.132–0.141) | 0.985 |
| unwind.vx | 0.093 (0.090–0.096) | 0.095 (0.089–0.096) | 1.022 |
| ane_matmul_f16.vx | 0.102 (0.100–0.103) | 0.103 (0.101–0.105) | 1.010 |

The runs of A on the SMT fixtures spread by up to 50% on one file. The runs of B spread by less than 1%. I did not find the cause of the spread of A.

### Debug build, 3 runs

| file | A (s) | B (s) | B / A |
|---|---|---|---|
| std_algo_smt_integers.vx | 50.048 (48.669–51.685) | 18.730 (18.724–18.868) | 0.374 |

## Where the time went

A `sample` profile of one release compile of `std_algo_smt_bit_vector_operators.vx` with each build, every 1 ms, on the main thread:

| | A | B |
|---|---|---|
| samples on the main thread | 38,430 | 5,518 |
| samples in `SymbolTable::getSymbolUses` | 33,154 (86%) | 11 (0.2%) |

## Limits

- One machine, and one build of each.
- The load average was about 2.2, not 0, during the runs.
- The time is the time of the whole `vxc` process, with parsing, checking and code generation. It does not include running the program.
- The fixtures that import `std::algo::smt` are the large programs in `tests/`. The gain depends on the number of functions in a program, so a small program gains nothing.

## Commands

From the root of a Vx checkout, after `source config.local`, with `vxc-before` a copy of the release `vxc` of main beside the `vxc` of this change:

```sh
LOAD_MAX=2.5 caffeinate -dims benchmarks/compile_time/run.sh target/release/vxc-before target/release/vxc \
  benchmarks/compile_time/results/2026-12-07-m4/files.txt 5 benchmarks/compile_time/results/2026-12-07-m4
ulimit -s 65520
LOAD_MAX=2.5 caffeinate -dims benchmarks/compile_time/run.sh target/debug/vxc-before target/debug/vxc \
  benchmarks/compile_time/results/2026-12-07-m4/debug/files.txt 3 benchmarks/compile_time/results/2026-12-07-m4/debug
benchmarks/compile_time/summary.py benchmarks/compile_time/results/2026-12-07-m4/runs.csv
```

`env.txt` gives the setup at the time of the runs, and `runs.csv` gives each run. `run.sh` also kept the stderr of each run. All 106 of them were empty, so this folder has no `logs/`.
