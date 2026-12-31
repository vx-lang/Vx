# ML-KEM in Vx on an Intel Xeon 6975P-C, before and after #5860, 2026-12-26

On an Intel Xeon 6975P-C, the `ml_kem` program of `benchmarks/pqc` took 57.62 µs for ML-KEM-768
decapsulation with the vxc of fe67f5456 (`old`). With the vxc of 4aa4cff88 (`new`), it took
34.08 µs. `new` was faster in all 9 cases, by 1.67 to 1.82 times, and by 1.74 times in the geometric
mean. Each number is the median of 5 runs.

#5860 gives each function the LLVM attribute `"min-legal-vector-width"`, as clang does. Without it,
LLVM used 512-bit vectors in every function on this CPU, although its LLVM tuning prefers 256-bit
vectors. The SLP vectorizer then turned the scalar `keccak_f1600` into AVX-512 code
([2026-12-25-xeon-slp](../2026-12-25-xeon-slp/)).

The same A/B timed 11 other programs. Over their 120 quantities, the geometric mean of the time with
`old` over the time with `new` is 0.994. One quantity got slower: `blocked4_axpy_1m` of
`benchmarks/benchmark_simd.vx` went from 14.24 µs to 30.22 µs.

The Claude session of the earlier Xeon runs made the builds and ran them on the same machine. It
posted [the results][ab] and `runs.csv` on #5812.

[ab]: https://github.com/vx-lang/Vx/issues/5812#issuecomment-8091999557

## Setup

What both builds share:

| | |
| --- | --- |
| Machine | the machine of [2026-12-25-xeon-slp](../2026-12-25-xeon-slp/): AWS m8id.4xlarge, Intel Xeon 6975P-C, 16 vCPUs, 61 GB, Ubuntu 26.04 LTS |
| Code | the benchmarks, the stdlib and `vx_pqc` of fe67f5456. 4aa4cff88 does not change them |
| Compiler | a release vxc, `-O2 --action emit-exe`, for the host CPU, with `VX_NO_AST_FALLBACK=1`. LLVM 22.1.8 names the host CPU `graniterapids` |
| Rounds | 5. Odd rounds ran `old` first, and even rounds ran `new` first |
| Load | a run started when the 1-minute load average was below 1.0 and no build process ran. The highest load before a run was 0.99 |
| Threads | one, pinned to vCPU 3 with `taskset` |

What differs:

| Build | vxc | `keccak_f1600` |
| --- | --- | --- |
| `old` | main at fe67f5456 | 185 of its 304 instructions use vector registers, and 86 of them use zmm |
| `new` | 4aa4cff88, the head of #5860 on fe67f5456 | none of its 283 instructions use a vector register |

## Results for ML-KEM

Median time in µs, from `total_ns` over `runs`, with the fastest and the slowest of 5 runs. Both
builds printed the same check line for each set.

| Set | Operation | old | new | old / new |
|---|---|---:|---:|---:|
| ML-KEM-512 | keygen | 27.31 (27.27–27.39) | 15.03 (15.02–15.07) | 1.82 |
| ML-KEM-512 | encaps | 27.65 (27.64–29.39) | 16.10 (16.09–16.13) | 1.72 |
| ML-KEM-512 | decaps | 35.27 (35.23–35.33) | 21.14 (21.12–21.19) | 1.67 |
| ML-KEM-768 | keygen | 44.70 (44.60–44.73) | 25.22 (25.21–25.31) | 1.77 |
| ML-KEM-768 | encaps | 46.75 (46.66–47.02) | 27.10 (27.09–27.16) | 1.73 |
| ML-KEM-768 | decaps | 57.62 (57.42–57.65) | 34.08 (34.08–34.17) | 1.69 |
| ML-KEM-1024 | keygen | 73.17 (72.95–73.45) | 40.46 (40.44–40.58) | 1.81 |
| ML-KEM-1024 | encaps | 74.38 (74.17–74.71) | 42.45 (42.40–42.56) | 1.75 |
| ML-KEM-1024 | decaps | 88.74 (88.54–88.98) | 51.59 (51.55–51.71) | 1.72 |
| all | geometric mean | | | 1.74 (9 of 9 above 1, 1.67–1.82) |

The 5 runs of `old` and the 5 runs of `new` do not overlap in any set. With `-vectorize-slp=false`,
ML-KEM-768 decapsulation took 33.60 µs in [2026-12-25-xeon-slp](../2026-12-25-xeon-slp/).

## The 11 other programs

| Programs | Quantities | Geometric mean of old / new | `new` faster | Smallest | Largest |
| --- | ---: | ---: | ---: | ---: | ---: |
| all 11 | 120 | 0.994 | 54 | 0.471 | 1.055 |
| the 8 with the same code in both builds | 111 | 1.001 | 50 | 0.981 | 1.055 |
| the 3 whose code changed | 9 | 0.920 | 4 | 0.471 | 1.002 |

The 8 programs with the same code are math, matmul, powi, rank2, reduce, statistics,
benchmark_scalar and spawn_dispatch. Their ratios show the noise. `sin_f64` and `cos_f64` of math
lost 2.2 times with SLP off on this machine, and both keep their speed here (1.000).

The 3 programs whose code changed, with the median and the range of 5 runs:

| Program | Quantity | old | new | old / new |
|---|---|---:|---:|---:|
| benchmark_simd | blocked4_axpy_1m | 14.24 (14.13–15.30) µs | 30.22 (30.14–30.36) µs | 0.471 |
| cpu_fusion | cpu_fusion_128_unfused | 11.95 (11.85–12.45) ms | 11.94 (11.90–11.99) ms | 1.001 |
| cpu_fusion | cpu_fusion_128_fused | 12.20 (12.09–12.21) ms | 12.18 (12.15–12.20) ms | 1.001 |
| sat_solver | r3-250-1 | 2.00 (2.00–2.00) s | 2.00 (2.00–2.02) s | 0.999 |
| sat_solver | r3-250-2 | 1.68 (1.68–1.69) s | 1.68 (1.68–1.69) s | 0.998 |
| sat_solver | r3-250-3 | 1.18 (1.18–1.19) s | 1.18 (1.18–1.19) s | 0.998 |
| sat_solver | r3-250-4 | 6.88 (6.86–6.93) s | 6.87 (6.86–7.06) s | 1.002 |
| sat_solver | r3-250-5 | 3.15 (3.14–3.16) s | 3.15 (3.14–3.15) s | 1.000 |
| sat_solver | r3-250-6 | 1.96 (1.95–1.97) s | 1.96 (1.96–1.97) s | 0.998 |

All 129 quantities printed the same result lines with both builds.

### Why `blocked4_axpy_1m` got slower

In both builds, LLVM removed the loads, adds and stores of floats from the loop of `main` (#5852).
Only a check of the indices remains. `main` has no vector type, so `new` gives it the width 0. On
this CPU, the loop vectorizer then uses 4 lanes in ymm registers, where `old` used 8 lanes in zmm
registers. clang does the same for a function without vector types.

This loop measures nothing useful. But a loop that gains from zmm registers can also get slower
with `new`. #5901 tracks an option that asks for 512-bit vectors.

## Limits

- One virtual machine, not bare metal, and one thread.
- Round 1 ran from 10:39:44Z to 10:42:00Z. Then the machine was busy, and rounds 2 to 5 ran from
  11:31:03Z to 11:34:53Z. In round 1, another checkout started a cargo build during sat_solver file
  5. vCPU 11, the other thread of vCPU 3, was up to 9% busy during files 4 and 5. The highest load
  after a run was 1.42. In rounds 2 to 5, vCPU 11 was at most 1% busy.
- The times come from the clock, not from cycle counters.
- The measurement does not cover memory use, stack use or code size.
- The output of each run is not in this folder. `runs.csv` has every timing and result line.
- An earlier A/B of the first commit of #5860 ([results][first]) gave the same binaries, apart from
  the build ID, and also 1.74 times for ML-KEM.

[first]: https://github.com/vx-lang/Vx/issues/5812#issuecomment-8080564118

## Commands

The scripts ran on the machine in this order. They name its folders under `/mnt/scratch`.

1. `gen_cnf.py` wrote the 6 inputs of sat_solver:
   `for s in 1 2 3 4 5 6; do python -I gen_cnf.py 250 4.26 $s cnf/r3-250-$s.cnf; done`.
2. `build_vxc.sh` builds a release vxc at each commit, each into its own target folder.
3. `build_progs.sh` builds the 12 programs with each vxc. It ran from the root of the checkout of
   4aa4cff88, after `source config.local`.
4. `run_ab.sh` runs the builds in turn and writes the output of each run to `logs/`.

`runs.csv` has one row for each quantity of each run: the round, the program, the build, the
quantity, the time in seconds, the result line and the load before and after the run. For ML-KEM,
the time is `total_ns` over `runs` of the output line. sat_solver runs once for each of the 6 CNF
files.
