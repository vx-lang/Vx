# ML-KEM in Vx on an Intel Xeon 6975P-C, with and without LLVM's SLP vectorizer, 2026-12-25

On an Intel Xeon 6975P-C, the `vx` program of `benchmarks/pqc` took 57.74 µs for ML-KEM-768
decapsulation. Built without LLVM's SLP vectorizer, it took 33.60 µs. The build without SLP was
faster in all 9 cases, by 1.68 to 1.81 times, and by 1.76 times in the geometric mean. Each number
is the median of 5 runs.

The [2026-12-24 Xeon run](../2026-12-24-xeon/) found Keccak at 72% of the time of Vx. For the host
CPU of this Xeon, the SLP vectorizer turns the scalar `keccak_f1600` into AVX-512 code. #5812 tracks
the fix. The Claude session of the 2026-12-24 run made these builds on the same machine. It posted
[the results][ab] and [the data and a profile][data] on #5812.

[ab]: https://github.com/vx-lang/Vx/issues/5812#issuecomment-8052254097
[data]: https://github.com/vx-lang/Vx/issues/5812#issuecomment-8057276171

## Setup

What both builds share:

| | |
| --- | --- |
| Machine | the machine of the 2026-12-24 run: AWS m8id.4xlarge, Intel Xeon 6975P-C, 16 vCPUs, 61 GB, Ubuntu 26.04 LTS |
| Code | `benchmarks/pqc/ml_kem.vx` and `vx_pqc::ml_kem` at 00664f54d |
| Compiler | the release vxc 0.0.7 of the 2026-12-24 run, `-O2`, for the host CPU, bounds checks on. LLVM 22.1.8 names the host CPU `graniterapids` |
| Inputs and timing | the same as in `run.sh`. Both programs printed the same check lines |
| Rounds | 5. Odd rounds ran `vx` first, and even rounds ran `vx-noslp` first |
| Load | a run started when the 1-minute load average was below 1.0 and no build process ran. It was 0.87 to 0.95. The highest load after a run was 1.03 |
| Threads | one, pinned to vCPU 3 with `taskset`. vCPU 11, the other thread of the same core, was at most 1% busy |

What differs:

| Program | Build | `keccak_f1600` |
| --- | --- | --- |
| `vx` | the build command of `run.sh` | 185 of its 305 instructions use vector registers |
| `vx-noslp` | the same command, with `OPT_PATH` naming a script that runs `opt -vectorize-slp=false "$@"` | none of its 285 instructions use vector registers |

## Results

Median time in µs, from `total_ns` over `runs`, with the fastest and the slowest of 5 runs:

| Set | Operation | vx | vx-noslp | time with SLP over time without |
|---|---|---:|---:|---:|
| ML-KEM-512 | keygen | 27.35 (27.28–27.44) | 15.41 (15.34–15.47) | 1.77 |
| ML-KEM-512 | encaps | 27.68 (27.59–27.73) | 16.05 (15.90–16.09) | 1.72 |
| ML-KEM-512 | decaps | 35.30 (35.21–35.51) | 20.95 (20.82–21.61) | 1.68 |
| ML-KEM-768 | keygen | 44.75 (44.72–45.49) | 25.16 (25.12–25.65) | 1.78 |
| ML-KEM-768 | encaps | 46.97 (46.77–47.28) | 26.51 (26.36–26.65) | 1.77 |
| ML-KEM-768 | decaps | 57.74 (57.66–57.89) | 33.60 (33.43–33.68) | 1.72 |
| ML-KEM-1024 | keygen | 72.49 (72.15–73.03) | 40.07 (39.98–40.59) | 1.81 |
| ML-KEM-1024 | encaps | 74.29 (74.21–74.41) | 41.27 (41.22–41.36) | 1.80 |
| ML-KEM-1024 | decaps | 88.87 (88.56–88.95) | 50.39 (50.28–50.57) | 1.76 |
| all | geometric mean | | | 1.76 (9 of 9 above 1, 1.68–1.81) |

The `vx` medians agree with the 2026-12-24 run within 1%. For example, ML-KEM-768 decapsulation
took 57.74 µs here and 57.56 µs there. On the M4, the same switch made the program 1.9% slower
([2026-12-25-m4-slp](../2026-12-25-m4-slp/)). vxc still runs the SLP vectorizer.

## Where the gain comes from

The switch applies to the whole program. `sample_poly_cbd` also lost all of its vector
instructions, 42 of 137. Fourteen other functions lost a part of theirs, because the loop
vectorizer still runs. For example, `kpke_encrypt` went from 956 instructions to 753.

A profile of `vx-noslp` gives a rough split. `perf record` sampled one run on vCPU 3 at a load of
0.68. The `vx` column comes from [the profile of the 2026-12-24 run][profile], which sampled the
same binary at a load of 18 to 19. Neither program has frame pointers, so each share is self time:

[profile]: ../2026-12-24-xeon/README.md#where-the-time-of-vx-goes

| Function | vx (%) | vx-noslp (%) | time per operation without SLP over time with it (estimate) |
| --- | ---: | ---: | ---: |
| `keccak_f1600` | 57.58 | 40.03 | 0.40 |
| `Keccak$squeeze` | 11.57 | 13.77 | 0.68 |
| `MlKem$matrix_row_times` | 9.30 | 13.72 | 0.84 |
| `sample_poly_cbd` | 3.20 | 5.15 | 0.91 |
| `ntt` | 1.80 | 4.77 | 1.51 |
| `Keccak$absorb` | 2.56 | 3.28 | 0.73 |
| `inv_ntt_to_montgomery` | 1.68 | 2.77 | 0.94 |
| `MlKem$append_compressed` | 1.72 | 2.06 | 0.68 |
| `__libc_calloc` | 1.37 | 1.97 | 0.82 |
| `MlKem$kpke_keygen` | 1.34 | 1.93 | 0.82 |
| `dot` | 0.91 | 1.59 | 0.99 |
| `MlKem$decaps_internal` | 0.90 | 1.38 | 0.87 |
| `MlKem$kpke_encrypt` | 0.71 | 1.22 | 0.98 |
| `MlKem$keygen_internal` | 0.83 | 1.05 | 0.72 |
| all of `libc.so.6` | 2.96 | 3.96 | 0.76 |

Each operation runs for about 0.5 s in both programs, so both profiles count about 16.1 billion
cycles. So the estimate in the last column is the share without SLP over the share with SLP,
divided by 1.76.

- `keccak_f1600` gave most of the gain. Without SLP, an operation took 0.57 of its time with SLP.
  Of the 0.43 that the switch saved, `keccak_f1600` gave about 0.35.
- The estimate may be off by about 25%. The code of libc is the same in both programs, but its row
  gives 0.76, not 1.00. The `vx` profile run took 1.27 to 1.34 times as long as the idle runs, and
  the `vx-noslp` profile run 1.07 to 1.09 times. Even with that error, `keccak_f1600` gave more than
  half of the gain.
- `ntt` may be slower without SLP (estimate 1.51). Its share is small in both profiles, so this
  estimate is the least certain.

## Limits

- One virtual machine, not bare metal, and one thread.
- The `-vectorize-slp=false` switch applies to the whole program, not to one function.
- The `vx` profile ran at a load of 18 to 19, and the `vx-noslp` profile at a load of 0.68. Both
  have self time only.
- The times come from the clock, not from cycle counters.
- The measurement does not cover memory use, stack use or code size.
- The output of each run is not in this folder. `runs.csv` has every timing.

## Commands

From the root of the repository, at 00664f54d, with the release vxc of the
[2026-12-24 run](../2026-12-24-xeon/README.md#commands). `<ab>` is an empty folder:

```sh
source config.local
cp benchmarks/pqc/results/2026-12-25-xeon-slp/run_ab.sh <ab>/
printf '#!/bin/sh\nexec /usr/lib/llvm-22/bin/opt -vectorize-slp=false "$@"\n' > <ab>/opt-noslp
chmod +x <ab>/opt-noslp
VX_NO_AST_FALLBACK=1 <target>/release/vxc -O2 --action emit-exe \
    --package vx_pqc=packages/vx_pqc benchmarks/pqc/ml_kem.vx -o <ab>/vx
VX_NO_AST_FALLBACK=1 OPT_PATH=<ab>/opt-noslp <target>/release/vxc -O2 --action emit-exe \
    --package vx_pqc=packages/vx_pqc benchmarks/pqc/ml_kem.vx -o <ab>/vx-noslp
<ab>/run_ab.sh
sudo taskset -c 3 perf record -g -o noslp.perf <ab>/vx-noslp
perf report -i noslp.perf --no-children --percent-limit 1 --stdio -g none
```

`run_ab.sh` writes the output of each run to `<ab>/logs/`, and prints the load before and after it.
`runs.csv` has the columns of the `runs.csv` of `run.sh`, with those loads.
