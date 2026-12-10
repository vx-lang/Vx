# Propagation of several queued literals at once in `std::algo::sat`, on an Apple M4, 2026-12-06

These runs test an idea: propagation is faster when it visits the watch lists of several queued literals at the same time. Then more cache misses are in flight at once. Main at 5cb18ac7b already prefetches the watch list of the next literal and the clause of the next watch ([2026-12-06-m4-prefetch](../2026-12-06-m4-prefetch/README.md)).

- **The queue:** on the 20 SAT Competition 2025 files, 81% of the watch visits start with 4 or more literals in the queue. On the SATLIB files, 64% to 70% do.
- **Lanes in one thread:** on the competition files, each propagated literal took 30% more time with 2 lanes. It took 39% more with 4 lanes and 52% more with 8. No competition file and no uuf250 file was faster.
- **Prefetch of the clauses of the next K literals:** this form keeps the search of main. By family, it was 8% to 24% slower. It was slower on each of the 40 files.
- **Control:** the scan of the watch lists without the prefetches was slower than main by 9% to 13%. With the prefetches, it was slower again by 8% to 11%. So on the M4, the search does not wait for the clauses of the literals later in the queue.

## Setup

| | |
|---|---|
| Machine | Apple M4, 10 cores, 32 GB, macOS 27.0.1, under `caffeinate -dims` |
| vxc | one release build of vxc 0.0.6 at 5cb18ac7b. Each build is a copy of it with its own stdlib beside it |
| Program | `benchmarks/sat_solver/solve.vx`, compiled with `-O2 --action emit-obj` and linked by clang 22.1.4, as `run.sh` does |
| Time | `solve_s`: the search only, without the reading of the file |
| Steps | on a competition file, a limit (`VX_SAT_STEPS`) that makes the search of main take about 3 s. No limit on a SATLIB file |
| Files | the 40 tuning files of 2026-12-06-m4-prefetch: the 20 competition files and the first 10 files of uf250-1065 and of uuf250-1065 |
| Runs | 5 or 3 rounds. Each round takes the builds in another order, and each build runs once on each file |
| Load | each run started when the 1-minute load average was below 2. The mean load at the start was 1.80 to 1.84 |

No variant was faster than main, so there was no run on held-out files.

## The queue

A copy of main counted the literals in the queue at the start of each pass of `propagate`, with the literal of the pass. It also counted the watches that each pass visits. Its search was the same as the search of main on all 80 files of 2026-12-06-m4-prefetch.

| Family | Files | Watch visits with 4 or more literals in the queue | Literals in each step of 4 lanes |
|---|---|---|---|
| SAT Competition 2025 | 20 | 81% | 3.23 |
| uf200-860 | 10 | 64% | 2.66 |
| uuf200-860 | 10 | 64% | 2.67 |
| uf250-1065 | 20 | 70% | 2.81 |
| uuf250-1065 | 20 | 69% | 2.82 |

Two competition files are different. On `88849daa`, 95% of the watch visits start with one literal in the queue. On `9d7caee5`, 77% do.

## Lanes in one thread

`propagate` takes up to K literals of the trail, one for each lane. It visits their watch lists in turns: one watch of lane 0, then one of lane 1, and so on. One thread runs all lanes, so each visit sees the values that the earlier visits set. Thus the solver needs no record of the changes, and it gives the same answer in each run. The search is different from the search of main. On 4 SATLIB files, each model was correct and `vx-lrat-check` accepted each proof.

The times are the sums of the medians of 3 runs. A different search can find a model sooner, so the last column compares the time for each propagated literal. It is the geometric mean over the files.

| Family | Files | main (s) | 2 lanes (s) | 4 lanes (s) | 8 lanes (s) | Time for each literal, 2 / 4 / 8 lanes against main |
|---|---|---|---|---|---|---|
| SAT Competition 2025 | 20 | 61.83 | 81.07 | 83.09 | 95.16 | 1.30 / 1.39 / 1.52 |
| uf250-1065 (sat) | 10 | 7.94 | 4.63 | 10.08 | 12.58 | 1.24 / 1.31 / 1.54 |
| uuf250-1065 (unsat) | 10 | 19.88 | 28.50 | 31.26 | 38.29 | 1.39 / 1.50 / 1.67 |

For each literal, no competition file and no uuf250 file was faster with lanes. On uf250, 2 lanes found models sooner on some files, so the total time was lower.

## Prefetch of the clauses of the next K literals

This form keeps the search of main. At each pass, it reads the watch lists of the next K literals in the queue. For each watch whose blocker is not true, it prefetches the clause. The times are the sums of the medians of 5 runs, and the ratios are the geometric means over the files.

| Family | Files | main (s) | K = 2 | K = 4 | K = 8 | K = 4, the first 16 watches only |
|---|---|---|---|---|---|---|
| SAT Competition 2025 | 20 | 61.70 | 75.38 s, 1.213 | 75.94 s, 1.220 | 76.53 s, 1.229 | 73.74 s, 1.185 |
| uf250-1065 | 10 | 7.93 | 9.51 s, 1.205 | 9.62 s, 1.218 | 9.80 s, 1.241 | 8.68 s, 1.134 |
| uuf250-1065 | 10 | 19.84 | 23.81 s, 1.200 | 24.09 s, 1.214 | 24.53 s, 1.236 | 21.46 s, 1.084 |

The lowest ratio on a file was 1.004, so each build was slower than main on each file.

A control build does the same scan as K = 2, with no prefetch. A separate run of 3 rounds compared it with main and with K = 2:

| Family | Files | main (s) | Scan only | K = 2 | K = 2 against the scan only |
|---|---|---|---|---|---|
| SAT Competition 2025 | 20 | 61.82 | 69.67 s, 1.125 | 75.49 s, 1.212 | 1.077, faster on 2 files |
| uf250-1065 | 10 | 7.93 | 8.60 s, 1.085 | 9.53 s, 1.203 | 1.108 |
| uuf250-1065 | 10 | 19.87 | 21.57 s, 1.086 | 23.85 s, 1.201 | 1.105 |

## What the results say

The prefetches of the clauses of later literals add time of their own, after the cost of the scan. So on the M4, the search does not wait for these clauses. The prefetches of main probably hide most of the cache misses that lanes could overlap. Thus lanes add work and give no gain here. The M4 has no gather instruction, so a vector form of the lanes also runs as scalar code. A CPU with a fast gather can give a different result.

## Files

- `env.txt`: the machine, the builds, the times of the rounds and the command.
- `queue-counts.csv`: the counts of the queue for each of the 80 files.
- `runs-lanes.csv`, `runs-lookahead.csv`, `runs-control.csv`: one line for each run.
- `queue_counts.diff`: the copy of main that counts the queue.
- `lanes.diff`: the lanes, with `LANES = 4`.
- `lookahead.diff`: the prefetch of the clauses of the next K literals, with `LANE_PF = 2`.
- `scan_only.diff`: the control. Apply it after `lookahead.diff`.

Each patch applies to 5cb18ac7b with `git apply`. To time a variant, build it as the section "Compare two builds of the solver" of [the README of the benchmark](../../README.md) says.
