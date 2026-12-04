# The runtime before and after the coarse clock of a drop, on an Apple M4

The runtime `libvx_std_core` at 951e5ebbd (main, "before") against the same commit with the
coarse clock for the deadline of a drop (#4349, "after"). Each program is the same object file,
compiled once at `-O2`, and linked with each runtime. Only the runtime differs.

## Claim

- **A drop of a `Vec`:** 19.82 against 36.60 ns for a round that makes a `Vec`, pushes one
  element and drops it (0.54×), on an Apple M4 with 32 GB, against the runtime at 951e5ebbd.
- **The integer queries of `tests/solver/queries/`:** 312.3 against 521.1 ms for the 59 queries
  together (0.60×). Each of the 59 queries is faster, and each gives the same answer.

The times are the medians of 3 runs. The after side is not slower in any row.

## Setup

What both sides share:

| | |
|---|---|
| Machine | Apple M4, 10 cores, 32 GB, macOS 27.0.1 |
| Programs | `drops.vx` and `queries.vx`, each one object file from `vxc -O2` |
| Compiler | vxc 0.0.6, a debug build at 951e5ebbd with this change, and Homebrew clang 22.1.4 |
| Inputs | 10 million rounds, and the 59 files of `tests/solver/queries/` and `slow/` |
| Runs | 3 rounds. Round 2 runs the after side first. |

What differs:

| | Before | After |
|---|---|---|
| Runtime | release build at 951e5ebbd | release build at 951e5ebbd with this change |
| Clock of a drop | `clock_gettime(CLOCK_UPTIME_RAW)` through `Instant` | `CLOCK_UPTIME_RAW_APPROX`, plus 10 ms |

## Results

| Input | Before: median (fastest, slowest) | After: median (fastest, slowest) | After/before |
|---|---|---|---|
| `drops`, ns per round | 36.60 (36.37, 38.59) | 19.82 (19.46, 19.90) | 0.54 |
| 59 queries together, ms | 521.1 (519.0, 528.5) | 312.3 (311.1, 314.2) | 0.60 |
| 45 sample queries, ms | 54.7 | 33.7 | geomean 0.68, from 0.60 to 0.86 |
| 14 slow queries, ms | 466.4 | 278.6 | geomean 0.61, from 0.59 to 0.62 |

The rows of the queries add the median of each query over the 3 runs. Over all 59 queries, the
geometric mean of the ratio of each query is 0.66, from 0.59 to 0.86. `runs.csv` has each run of
each query.

The gain comes from one change, the clock of a drop. Each drop of a value with a `Drop` impl reads
the clock once. The time limit of a drop is seconds, so 10 ms of slack does not change when a
program gives up. The 10 ms came from a measurement of the clock itself: the coarse clock was at
most 2.2 ms behind the precise one in a busy loop. It does not come from these inputs.

## Limits

- One machine and one OS. On Linux, the change reads `CLOCK_MONOTONIC_COARSE`. These runs do not
  measure that.
- The machine was not idle: another job held the 1-minute load at 2.94 to 3.02. The 3 runs of each
  row differ by at most 6%.
- The queries run one after another in one process. A program that drops values on several
  threads at once is not measured.
- vxc was a debug build. It compiles the programs, and it takes no part in the runs.

## Commands

```bash
source config.local
cargo build --release -p vx_std_core   # at 951e5ebbd, and again with the change
LOAD_MAX=4 caffeinate -dims benchmarks/drop_cost/run.sh target/debug/vxc <runtime before> \
  <runtime after> 3 benchmarks/drop_cost/results/2026-12-02-m4
```

`setup.txt` has the setup of the runs, `runs.csv` each run, and `logs/` the output of each run.
