# ML-KEM in Vx on an Apple M4, with and without LLVM's SLP vectorizer, 2026-12-25

On an Apple M4, the `vx` program of `benchmarks/pqc` took 20.97 µs for ML-KEM-768 decapsulation.
Built without LLVM's SLP vectorizer, it took 21.41 µs. The build without SLP was slower in all 9
cases, by 1.1% to 2.9%, and by 1.9% in the geometric mean. Each number is the median of 5 runs.

On the Xeon 6975P-C, the same switch made the program 1.76 times as fast (#5812). This run checks
what the switch costs on the M4.

## Setup

What both builds share:

| | |
| --- | --- |
| Machine | Apple M4, 10 cores, 32 GB, macOS 27.0.1 |
| Code | `benchmarks/pqc/ml_kem.vx` and `vx_pqc::ml_kem` at 480094e8f. The compiler, the standard library and `vx_pqc` are the same as at 00664f54d, the commit of the Xeon runs |
| Compiler | a release vxc 0.0.7 at 480094e8f, `-O2`, for the host CPU (`apple-m4`), bounds checks on. LLVM 22.1.4 |
| Inputs and timing | the same as in `run.sh`. All 10 runs printed the same check lines as the 2026-12-24 runs |
| Rounds | 5. Odd rounds ran `vx` first, and even rounds ran `vx-noslp` first |
| Load | a run started when the 1-minute load average was below 2.5. It was 1.49 to 1.66. Other work ran on the Mac |
| Threads | one, not pinned. `caffeinate` kept the Mac awake |

What differs:

| Program | Build |
| --- | --- |
| `vx` | the build command of `run.sh` |
| `vx-noslp` | the same command, with `OPT_PATH` naming a script that runs `opt -vectorize-slp=false "$@"` |

## Results

Median time in µs, with the fastest and the slowest of 5 runs:

| Set | Operation | vx | vx-noslp | time with SLP over time without |
|---|---|---:|---:|---:|
| ML-KEM-512 | keygen | 9.42 (9.40–9.55) | 9.66 (9.57–9.70) | 0.975 |
| ML-KEM-512 | encaps | 10.10 (10.07–10.28) | 10.29 (10.19–10.34) | 0.982 |
| ML-KEM-512 | decaps | 13.00 (12.93–13.15) | 13.27 (13.22–13.38) | 0.980 |
| ML-KEM-768 | keygen | 15.76 (15.72–15.98) | 16.22 (16.05–16.36) | 0.971 |
| ML-KEM-768 | encaps | 17.05 (16.97–17.21) | 17.24 (17.04–17.34) | 0.989 |
| ML-KEM-768 | decaps | 20.97 (20.86–21.05) | 21.41 (21.32–22.37) | 0.980 |
| ML-KEM-1024 | keygen | 25.32 (25.06–25.48) | 25.83 (25.75–26.18) | 0.980 |
| ML-KEM-1024 | encaps | 26.78 (26.67–26.91) | 27.20 (26.95–27.41) | 0.984 |
| ML-KEM-1024 | decaps | 31.99 (31.73–32.23) | 32.46 (32.24–32.67) | 0.986 |
| all | geometric mean | | | 0.981 (9 of 9 below 1, 0.971–0.989) |

So a vxc that turns off the SLP vectorizer for every target would make this program about 2% slower
on the M4. On the M4, `keccak_f1600` is the same scalar code in both builds, 218 instructions. So
the 1.9% comes from other functions.

## Limits

- One machine and one thread. Other work kept the load near 1.5.
- The `-vectorize-slp=false` switch applies to the whole program, not to one function.
- The measurement does not cover memory use, stack use or code size.

## Commands

From the root of the repository, at 480094e8f:

```sh
source config.local
cargo build --release
scripts/build_solver_library.sh target/release/vxc
printf '#!/bin/sh\nexec %s -vectorize-slp=false "$@"\n' "$(command -v opt)" > opt-noslp
chmod +x opt-noslp
VX_NO_AST_FALLBACK=1 target/release/vxc -O2 --action emit-exe \
    --package vx_pqc=packages/vx_pqc benchmarks/pqc/ml_kem.vx -o vx
VX_NO_AST_FALLBACK=1 OPT_PATH=$PWD/opt-noslp target/release/vxc -O2 --action emit-exe \
    --package vx_pqc=packages/vx_pqc benchmarks/pqc/ml_kem.vx -o vx-noslp
```

Then each round ran `caffeinate -dims ./vx` and `caffeinate -dims ./vx-noslp`, in the order above.
The `awk` line of `run.sh` turned each log into the rows of `runs.csv`.
