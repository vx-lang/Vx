# Loops that call a function with a `panic`, before and after #3842

Before #3842, each `panic` was nine runtime calls in its function, and LLVM counted them when it
chose whether to inline the function. After it, a `panic` is one call to `$vx_panic_at`. This
measures five loops over a `Vec<i64>` of 50 million values, compiled by `main` and by the PR, at
`-O2` and `-O3`.

## Result

Milliseconds for one pass over 50 million values. Median of 5 runs, with the fastest and the slowest
run in brackets. Lower is better.

`-O2`:

| Loop | `main` (59274f26c) | PR (afe898ecd) | `main` / PR |
|---|---|---|---|
| `no_check`: no panic, the control | 12.6 (12.3–12.9) | 13.0 (12.4–21.4) | 0.97× |
| `one_check`: a function with 1 panic | 46.1 (45.2–46.3) | 33.1 (33.0–33.7) | 1.39× |
| `two_checks`: a function with 2 panics | 46.0 (45.3–46.1) | 33.9 (33.7–35.6) | 1.36× |
| `unwrap`: `Option::unwrap` | 45.6 (45.3–47.7) | 33.4 (33.1–33.9) | 1.37× |
| `expect`: `Option::expect` | 46.0 (45.2–49.8) | 33.1 (32.9–33.6) | 1.39× |

`-O3`:

| Loop | `main` (59274f26c) | PR (afe898ecd) | `main` / PR |
|---|---|---|---|
| `no_check`: no panic, the control | 12.9 (12.4–14.3) | 12.7 (12.6–13.0) | 1.02× |
| `one_check`: a function with 1 panic | 33.5 (32.9–36.4) | 33.0 (32.8–33.5) | 1.01× |
| `two_checks`: a function with 2 panics | 46.5 (45.9–51.0) | 33.6 (33.3–36.9) | 1.38× |
| `unwrap`: `Option::unwrap` | 33.6 (33.0–35.6) | 33.3 (32.9–33.5) | 1.01× |
| `expect`: `Option::expect` | 33.3 (32.8–36.2) | 33.5 (32.8–37.7) | 0.99× |

- At `-O2`, the PR made the four loops with a panic 1.36× to 1.39× faster. The geometric mean over
  all five loops, with the control, is 1.28×.
- At `-O3`, only `two_checks` changed: 1.38× faster. The other loops changed by 2% or less, in
  both directions. The geometric mean over all five loops is 1.07×.
- The control `no_check` did not change beyond the noise. Its slowest PR run at `-O2`, 21.4 ms, is
  one run. It stays in the data.
- With the PR, a loop with a panic still takes about 2.6× the time of the control. A loop that can
  stop on a panic is not vectorized. This PR does not change that.
- All 20 runs printed the same sum for each loop: 74975000000.

## Where the gain comes from

LLVM's inline remarks for `panic_loops.vx`, with `vxc -O2 --emit-llvm`, `mlir-translate` and
`opt -passes='default<O2>' -pass-remarks=inline -pass-remarks-missed=inline`:

| Function | Cost with `main` | Cost with the PR | Threshold at `-O2` |
|---|---|---|---|
| `one_check` | 330, not inlined | 30, inlined | 225 |
| `two_checks` | 685, not inlined | 85, inlined | 225 |
| `Option::unwrap` | 315, not inlined | 15, inlined | 225 |
| `Option::expect` | 310, not inlined | 10, inlined | 225 |

At `-O3` the threshold is 525. So with `main`, only `two_checks` was too costly to inline there.

## Setup

What both sides share:

| | |
|---|---|
| Machine | Apple M2 Pro (Mac14,9), 6 performance and 4 efficiency cores, 16 GB, on AC power, under `caffeinate -dims` |
| OS | macOS 27.2.1 (26B131) |
| LLVM | 22.1.8 |
| Program | `panic_loops.vx`, compiled with `-O2` or `-O3` and the default code generator, run as a native program |
| Data | `Vec<i64>` of 50 million values from 0 to 999, written once before the timed loops |
| Timer | `std::time::Instant` inside the program, so compile time is not counted |

What differs:

| | `main` | PR |
|---|---|---|
| vxc commit | 59274f26c | afe898ecd |
| Build | `cargo build --release` | `cargo build --release` |

## How it ran

- 5 rounds. Each round runs both compilers at `-O2` and then at `-O3`. The first compiler
  alternates between rounds.
- Each run compiles the program and runs it once. Each loop runs once in each run.
- The script waits until the 1-minute load average is below 6 before each run. A virtual machine
  used about 2 cores during all runs, so the load was between 5.52 and 5.88 at each start.
- The tables use every run. This change has no setting to tune, so I tuned nothing on these inputs.

## Limits

- One machine, one size (50 million values) and one element type (`i64`).
- The machine was not idle: a virtual machine used about 2 of its 10 cores.
- Only small loops. These runs do not time a large program, such as the SAT solver of
  `benchmarks/sat_solver`, and they do not measure the size of the code or the compile time.
- Every value passes its checks, so no loop panics.

## Files

- `runs.csv`: one row for each loop of each run. `load_1min` is the load at the start of the run.
- `logs/`: the output of each run.
- `env.txt`: the machine, the builds and the command. `times.txt`: the start and the end of the runs.
- `../../run.sh` ran the rounds. `../../summarize.py runs.csv` prints the tables above.
