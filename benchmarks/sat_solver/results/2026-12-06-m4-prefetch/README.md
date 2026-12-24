# Prefetch in the propagation of `std::algo::sat`, on an Apple M4, 2026-12-06

`propagate` asks the CPU to load two things before it reads them. They are the watch list of the next literal on the trail, and the clause of the next watch. `core::hint::prefetch_read` gives an `llvm.intr.prefetch` for a read, which is `prfm pldl1keep` on the M4.

- **20 SAT Competition 2025 files, with a step limit:** the search took 61.45 s against 65.67 s on main (sums of the medians). The ratio had a geometric mean of 0.936 (from 0.868 to 1.026). The change was faster on 19 of the 20 files.
- **40 SATLIB files that the tuning did not use:** 31.56 s against 32.68 s. The ratio was 0.974 (from 0.961 to 0.990), and the change was faster on all 40.
- **The same work:** on each of the 80 files, both builds gave the same answer and the same counts of conflicts, decisions and propagations.
- **Slower on one file:** `0c0430a6`, with 2.979 s against 2.903 s (1.026).

## Setup

What both builds share:

| | |
|---|---|
| Machine | Apple M4, 10 cores, 32 GB, macOS 27.0.1, under `caffeinate -dims` |
| vxc | one release build of vxc 0.0.6 at f0927ea18. Each build is a copy of it with its own stdlib beside it |
| Program | `benchmarks/sat_solver/solve.vx` of this change, compiled with `-O2 --action emit-obj` and linked by clang 22.1.4, as `run.sh` does |
| Time | `solve_s`: the search only, without the reading of the file |
| Steps | on a competition file, a limit (`VX_SAT_STEPS`) that makes the search of main take about 3 s. No limit on a SATLIB file |
| Runs | 5 rounds. Each round takes the builds in another order, and each build runs once on each file |
| Load | each run started when the 1-minute load average was below 2. Over the 800 runs, the load at the start had a mean of 1.81 and a highest value of 2.00 |

What differs:

| main | prefetch |
|---|---|
| the stdlib of f0927ea18 | the stdlib of this change: `core::hint::prefetch_read`, and two prefetches in `Solver::propagate` |

## Results by set

| Set | Files | Tuned on them | main (s) | prefetch (s) | Geometric mean of prefetch / main | Lowest | Highest | Faster on |
|---|---|---|---|---|---|---|---|---|
| SAT Competition 2025 | 20 | yes | 65.67 | 61.45 | 0.936 | 0.868 | 1.026 | 19 |
| uf250-1065, first 10 | 10 | yes | 8.20 | 7.92 | 0.968 | 0.960 | 0.975 | 10 |
| uuf250-1065, first 10 | 10 | yes | 20.47 | 19.82 | 0.968 | 0.964 | 0.973 | 10 |
| uf200-860 | 10 | no | 0.52 | 0.51 | 0.981 | 0.968 | 0.990 | 10 |
| uuf200-860 | 10 | no | 1.33 | 1.30 | 0.979 | 0.974 | 0.984 | 10 |
| uf250-1065, next 10 | 10 | no | 9.51 | 9.19 | 0.970 | 0.962 | 0.982 | 10 |
| uuf250-1065, next 10 | 10 | no | 21.32 | 20.56 | 0.965 | 0.961 | 0.971 | 10 |

The times are the sums of the medians. The "first 10" and "next 10" files are in the order of their names, as `files-tuning.txt` and `files-final.txt` list them.

The SATLIB files are small, with at most 250 variables and 1,065 clauses, and the gain is 2 to 4%. The competition files are large, and the gain is 6% on average and up to 13%.

## Each file

Median search time of 5 runs, with the fastest and the slowest run.

| file | main (s) | prefetch (s) |
|---|---|---|
| 00d5a43a | 3.279 (3.135–3.284) | 2.927 (2.854–2.931) |
| 0c0430a6 | 2.903 (2.874–2.914) | 2.979 (2.943–2.988) |
| 18d41243 | 3.225 (3.195–3.236) | 2.799 (2.791–2.801) |
| 22df1827 | 3.174 (3.149–3.184) | 2.993 (2.970–3.005) |
| 3197b65e | 3.288 (3.280–3.299) | 3.004 (3.000–3.008) |
| 3ef7fa06 | 3.333 (3.312–3.385) | 3.115 (3.104–3.230) |
| 482295be | 3.818 (3.815–3.826) | 3.695 (3.687–3.702) |
| 557d7d4d | 3.310 (3.305–3.335) | 3.110 (3.109–3.125) |
| 6147e666 | 3.860 (3.856–3.865) | 3.658 (3.652–3.673) |
| 6f354fbe | 3.698 (3.685–3.700) | 3.319 (3.318–3.323) |
| 7a44efe7 | 3.865 (3.855–3.880) | 3.572 (3.568–3.580) |
| 88849daa | 2.748 (2.739–2.765) | 2.566 (2.564–2.574) |
| 95931bb0 | 3.425 (3.421–3.452) | 3.182 (3.170–3.187) |
| 9d7caee5 | 3.206 (3.202–3.232) | 3.185 (3.180–3.262) |
| ab02c7ef | 2.107 (2.095–2.108) | 2.014 (2.005–2.024) |
| bc5a0687 | 2.972 (2.967–2.975) | 2.755 (2.726–2.770) |
| ccc66f69 | 3.116 (3.113–3.127) | 2.999 (2.997–3.004) |
| d89fc3e9 | 3.654 (3.651–3.670) | 3.472 (3.466–3.474) |
| e4ac15cf | 3.150 (3.142–3.154) | 2.859 (2.852–2.863) |
| f371fb73 | 3.536 (3.529–3.544) | 3.246 (3.242–3.254) |
| uf200-01 | 0.058 (0.058–0.059) | 0.057 (0.057–0.058) |
| uf200-010 | 0.015 (0.015–0.015) | 0.015 (0.015–0.015) |
| uf200-0100 | 0.102 (0.102–0.104) | 0.100 (0.100–0.101) |
| uf200-011 | 0.024 (0.024–0.025) | 0.024 (0.024–0.024) |
| uf200-012 | 0.025 (0.025–0.026) | 0.025 (0.025–0.025) |
| uf200-013 | 0.021 (0.021–0.022) | 0.021 (0.021–0.021) |
| uf200-014 | 0.105 (0.104–0.105) | 0.102 (0.102–0.102) |
| uf200-015 | 0.113 (0.113–0.115) | 0.112 (0.111–0.112) |
| uf200-016 | 0.019 (0.019–0.019) | 0.019 (0.019–0.019) |
| uf200-017 | 0.039 (0.039–0.039) | 0.038 (0.038–0.038) |
| uf250-01 | 0.115 (0.115–0.115) | 0.110 (0.110–0.111) |
| uf250-010 | 1.121 (1.121–1.128) | 1.088 (1.085–1.091) |
| uf250-0100 | 0.630 (0.624–0.632) | 0.614 (0.612–0.615) |
| uf250-011 | 3.891 (3.879–3.894) | 3.736 (3.729–3.740) |
| uf250-012 | 0.347 (0.344–0.348) | 0.333 (0.333–0.338) |
| uf250-013 | 0.757 (0.755–0.761) | 0.733 (0.732–0.738) |
| uf250-014 | 0.437 (0.435–0.445) | 0.422 (0.421–0.422) |
| uf250-015 | 0.013 (0.013–0.013) | 0.013 (0.013–0.013) |
| uf250-016 | 0.306 (0.304–0.307) | 0.297 (0.294–0.299) |
| uf250-017 | 0.587 (0.583–0.591) | 0.571 (0.570–0.575) |
| uf250-018 | 0.169 (0.168–0.169) | 0.164 (0.164–0.166) |
| uf250-019 | 0.013 (0.013–0.013) | 0.013 (0.013–0.013) |
| uf250-02 | 3.359 (3.357–3.362) | 3.246 (3.241–3.250) |
| uf250-020 | 1.813 (1.808–1.824) | 1.750 (1.747–1.754) |
| uf250-021 | 0.067 (0.067–0.068) | 0.066 (0.065–0.066) |
| uf250-022 | 1.063 (1.060–1.066) | 1.024 (1.023–1.028) |
| uf250-023 | 0.073 (0.072–0.073) | 0.070 (0.070–0.071) |
| uf250-024 | 2.328 (2.321–2.334) | 2.252 (2.250–2.257) |
| uf250-025 | 0.300 (0.296–0.300) | 0.288 (0.286–0.291) |
| uf250-026 | 0.323 (0.322–0.327) | 0.316 (0.313–0.316) |
| uuf200-01 | 0.098 (0.096–0.098) | 0.095 (0.094–0.095) |
| uuf200-010 | 0.196 (0.195–0.199) | 0.193 (0.191–0.194) |
| uuf200-011 | 0.146 (0.144–0.147) | 0.142 (0.141–0.143) |
| uuf200-012 | 0.206 (0.206–0.210) | 0.202 (0.202–0.204) |
| uuf200-013 | 0.100 (0.099–0.100) | 0.097 (0.097–0.098) |
| uuf200-014 | 0.150 (0.148–0.150) | 0.146 (0.145–0.146) |
| uuf200-015 | 0.105 (0.105–0.105) | 0.103 (0.103–0.103) |
| uuf200-016 | 0.097 (0.096–0.098) | 0.095 (0.094–0.095) |
| uuf200-017 | 0.105 (0.105–0.106) | 0.103 (0.103–0.104) |
| uuf200-018 | 0.126 (0.126–0.127) | 0.123 (0.122–0.123) |
| uuf250-01 | 1.986 (1.985–1.991) | 1.930 (1.928–1.932) |
| uuf250-010 | 1.349 (1.341–1.356) | 1.309 (1.306–1.311) |
| uuf250-0100 | 2.849 (2.846–2.856) | 2.755 (2.754–2.767) |
| uuf250-011 | 2.796 (2.786–2.801) | 2.695 (2.632–2.699) |
| uuf250-012 | 1.585 (1.567–1.587) | 1.541 (1.523–1.546) |
| uuf250-013 | 1.530 (1.520–1.536) | 1.480 (1.468–1.482) |
| uuf250-014 | 2.397 (2.382–2.406) | 2.332 (2.328–2.336) |
| uuf250-015 | 2.174 (2.169–2.183) | 2.100 (2.092–2.107) |
| uuf250-016 | 1.328 (1.325–1.329) | 1.284 (1.282–1.293) |
| uuf250-017 | 2.476 (2.472–2.486) | 2.391 (2.387–2.394) |
| uuf250-018 | 2.084 (2.005–2.090) | 2.011 (1.970–2.013) |
| uuf250-019 | 2.114 (2.071–2.121) | 2.039 (2.006–2.042) |
| uuf250-02 | 2.192 (2.166–2.195) | 2.117 (2.092–2.117) |
| uuf250-020 | 3.299 (3.262–3.304) | 3.176 (3.147–3.184) |
| uuf250-021 | 3.130 (3.107–3.134) | 3.022 (3.007–3.028) |
| uuf250-022 | 3.542 (3.527–3.542) | 3.403 (3.397–3.410) |
| uuf250-023 | 1.003 (0.995–1.006) | 0.968 (0.964–0.972) |
| uuf250-024 | 0.991 (0.986–0.993) | 0.962 (0.959–0.966) |
| uuf250-025 | 2.030 (2.022–2.031) | 1.959 (1.954–1.973) |
| uuf250-026 | 0.932 (0.925–0.934) | 0.902 (0.896–0.905) |

## Where the gain comes from

These runs used vxc at c4bf45687 and the flags of `prefetch_variants.diff`, on the 40 files of `files-tuning.txt` (`runs-parts.csv` and `runs-modes.csv`). The times are the sums of the medians.

| Build | Prefetches | Competition (s) | Ratio | SATLIB (s) | Ratio |
|---|---|---|---|---|---|
| main | none | 66.09 | 1 | 28.71 | 1 |
| a2 | the clause of the next watch | 64.63 | 0.979 | 27.82 | 0.970 |
| a3, this change | the clause of the next watch, and the watch list of the next literal | 61.69 | 0.934 | 27.79 | 0.969 |
| f3 | a3, and the `Vec` of the watch list in `enqueue` | 61.37 | 0.928 | 27.83 | 0.970 |
| a34 | the clause of the next watch, and the `Vec` in `enqueue` | 63.25 | 0.957 | 27.83 | 0.970 |

The ratios are geometric means over the files. In an earlier run (`runs-modes.csv`), m1 had no clause prefetch. It had the watch list of the next literal and the `Vec` in `enqueue`. It took 62.51 s against 65.95 s on the competition files, with a ratio of 0.996 on SATLIB.

- On SATLIB, the clause prefetch gives all of the gain.
- On the competition files, the watch list of the next literal gives most of it.
- The prefetch in `enqueue` gave 0.6% more on the competition files, faster on 13 of 20, and nothing on SATLIB. This change leaves it out.

## Variants that lost

Same setup as above (`runs-refinements.csv`). The ratios are geometric means of the time divided by the time of main.

| Build | Difference from f3 | Competition | uf250 | uuf250 |
|---|---|---|---|---|
| f3 | none | 0.928 | 0.968 | 0.969 |
| f5 | prefetches the clause only when the blocker of the watch is not true | 0.957 | 1.014 | 1.021 |
| f13 | f5, and the watch list two literals ahead on the trail | 0.953 | 1.017 | 1.022 |
| f21 | f5, but the clause two watches ahead | 0.960 | 1.031 | 1.041 |

The test of the blocker reads the value of the blocker first, and it costs more than it saves.

## Tuning

The choice of the prefetches used the 40 files of `files-tuning.txt`. The final run added 40 SATLIB files that the tuning did not use. They gave 0.974, against 0.968 on the SATLIB files of the tuning. There are only 20 competition files, so the tuning and the final run both used all of them.

## Limits

- One machine. The gain depends on the sizes of the caches and on the latency of memory. I did not measure an x86 machine.
- On a competition file, the runs cover the first 3 s or so of the search. A longer search has more learned clauses, and was not timed.
- The time leaves out the reading of the file, which this change does not touch.
- On `0c0430a6` (57,176 variables, 20,380,344 clauses), the change was slower in each run of this page. f5 was slower there too (1.042), so the cause is not only the clauses that the loop fetches and does not read. I did not find the cause.
- The load average at the start of a run was up to 2.00, so other programs ran on the machine during the runs. The two builds ran in turns, so they shared that load.

## Commands

From the root of a Vx checkout, after `source config.local`, with `<inputs>` the folder that holds `main2025/` and `satlib_clean/` (the inputs of `results/2026-11-29-m4`):

```bash
CARGO_PROFILE_RELEASE_STRIP=none cargo build --release -j 8
for b in main prefetch; do
  mkdir -p /tmp/$b/bin && cp target/release/vxc target/release/libvx_std_core.dylib /tmp/$b/bin/
done
git archive f0927ea18 stdlib | tar -x -C /tmp/main
cp -R stdlib /tmp/prefetch/stdlib
python3 benchmarks/sat_solver/compare_builds.py build /tmp/main/bin/vxc /tmp/main/solve
python3 benchmarks/sat_solver/compare_builds.py build /tmp/prefetch/bin/vxc /tmp/prefetch/solve
R=benchmarks/sat_solver/results/2026-12-06-m4-prefetch
caffeinate -dims python3 benchmarks/sat_solver/compare_builds.py time runs-final.csv 5 $R/files-final.txt <inputs> \
  main=/tmp/main/solve prefetch=/tmp/prefetch/solve
python3 benchmarks/sat_solver/compare_builds.py summary runs-final.csv main
```

For the tuning runs, apply `prefetch_variants.diff` to the stdlib of c4bf45687 and set `PREFETCH_MODE` to the flags of each build in `env.txt`.

## Files

- `runs-final.csv`: the final run, one line for each run.
- `runs-modes.csv`, `runs-refinements.csv` and `runs-parts.csv`: the tuning runs.
- `files-tuning.txt` and `files-final.txt`: the files and their step limits.
- `prefetch_variants.diff`: the stdlib change with the `PREFETCH_MODE` flags, for the tuning builds.
- `env.txt`: the machine, the versions, the commits and the times of the runs.
