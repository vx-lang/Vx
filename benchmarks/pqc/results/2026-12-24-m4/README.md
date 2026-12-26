# ML-KEM on an Apple M4, 2026-12-24

On an Apple M4, ML-KEM-768 decapsulation took 21.11 µs in Vx, against 11.72 µs in libcrux-ml-kem
0.0.13 with Neon (0.56×) and 6.94 µs in mlkem-native v2.1.0 with its AArch64 assembly (0.33×). Vx
was slower in all 9 operations against these two. Against code with no hand-written vector code,
Vx ran at 0.97× the speed of libcrux's portable code and at 0.65× the speed of mlkem-native's C
code. Each number is the median of 5 runs on one thread.

## Setup

What all programs share:

| | |
| --- | --- |
| Machine | Apple M4, 4 performance and 6 efficiency cores, 32 GB, macOS 27.0.1 (26A434) |
| Work | `keygen`: ML-KEM.KeyGen_internal. `encaps`: the check of the encapsulation key, then ML-KEM.Encaps_internal. `decaps`: the check of the decapsulation key, then ML-KEM.Decaps_internal |
| Inputs | d, z and m are the first 96 bytes of SHAKE128 of no bytes, in every run. All six programs gave the same shared secret and the same first 16 bytes of the ciphertext |
| Timing | for each operation, 200 runs to warm up, then batches of 50 runs until 0.5 s passed. The time is the total over the number of runs, from the monotonic clock |
| Rounds | 5. Each round starts one program later in the list, and odd rounds go backwards |
| Load | a run started when the 1-minute load average was below 2.5. It was 1.96 to 2.41, from other sessions on the Mac |
| Power | `caffeinate -dims` kept the Mac awake |
| Threads | one. macOS cannot pin a thread to a core |

What differs:

| Program | Code | Build |
| --- | --- | --- |
| `vx` | `vx_pqc::ml_kem` at 98fd42b6b, scalar Vx code. LLVM vectorizes some loops | vxc 0.0.7, a debug build of the compiler, `-O2`, for the host CPU (the default), bounds checks on (the default) |
| `vx-no-bounds-checks` | the same | the same, with `-fno-bounds-checks` |
| `libcrux` | libcrux-ml-kem 0.0.13, Neon code that it picks at run time. Its Keccak runs two states at once with the SHA-3 instructions | rustc 1.95.0, `--release`, for the Apple M1 (rustc's default) |
| `libcrux-portable` | the same crate, its `portable` module, with scalar Keccak | the same |
| `mlkem-native` | mlkem-native v2.1.0 (4d69d6b0), AArch64 assembly for the arithmetic, the SHA-3 instructions for Keccak | Apple clang 21.0.0, `make lib OPT=1 AUTO=1`: `-O3 -march=armv8.4-a+sha3` |
| `mlkem-native-c` | the same, C only, with scalar Keccak | `make lib OPT=0 AUTO=1`: the same flags |

`run.sh` builds the harness of mlkem-native with `cc -O3 -std=c99`. `env.txt` lists the versions.

## Results

Median time in µs, with the fastest and the slowest of 5 runs:

| Set | Operation | vx | vx-no-bounds-checks | libcrux | libcrux-portable | mlkem-native | mlkem-native-c |
|---|---|---:|---:|---:|---:|---:|---:|
| ML-KEM-512 | keygen | 9.45 (9.40–9.49) | 9.34 (9.33–9.46) | 4.66 (4.64–4.71) | 9.28 (9.27–9.44) | 3.00 (2.97–3.02) | 6.08 (6.07–6.17) |
| ML-KEM-512 | encaps | 10.22 (10.17–10.26) | 10.27 (10.24–10.29) | 5.51 (5.48–5.52) | 10.13 (10.09–10.19) | 3.41 (3.41–3.42) | 7.24 (7.22–7.25) |
| ML-KEM-512 | decaps | 13.09 (13.05–13.13) | 13.18 (13.14–13.29) | 6.78 (6.77–6.79) | 13.14 (13.12–13.15) | 4.47 (4.46–4.47) | 8.67 (8.66–8.69) |
| ML-KEM-768 | keygen | 15.83 (15.78–15.91) | 15.36 (15.20–15.53) | 8.64 (8.63–8.69) | 15.35 (15.33–15.76) | 5.09 (5.07–5.10) | 10.22 (10.19–10.23) |
| ML-KEM-768 | encaps | 17.15 (17.09–17.28) | 17.04 (17.01–17.30) | 9.87 (9.84–9.89) | 16.41 (16.35–16.51) | 5.43 (5.42–5.44) | 11.44 (11.42–11.47) |
| ML-KEM-768 | decaps | 21.11 (20.98–21.18) | 20.97 (20.88–21.06) | 11.72 (11.70–11.75) | 20.72 (20.67–20.74) | 6.94 (6.93–6.96) | 13.36 (13.32–13.37) |
| ML-KEM-1024 | keygen | 25.37 (25.25–25.60) | 24.64 (24.48–24.87) | 12.78 (12.77–12.84) | 24.37 (24.29–24.43) | 7.54 (7.51–7.65) | 16.16 (16.11–16.25) |
| ML-KEM-1024 | encaps | 26.86 (26.75–27.00) | 26.88 (26.83–26.97) | 14.44 (14.43–14.53) | 25.67 (25.64–25.96) | 8.22 (8.22–8.25) | 17.85 (17.79–17.87) |
| ML-KEM-1024 | decaps | 32.21 (32.01–32.27) | 31.79 (31.68–32.00) | 16.78 (16.76–16.83) | 31.33 (31.31–31.39) | 10.09 (10.05–10.13) | 20.20 (20.10–20.26) |

The speed of Vx against each program, as the median time of the program over the median time of
Vx. Below 1, Vx was slower:

| Set | Operation | libcrux | libcrux-portable | mlkem-native | mlkem-native-c |
|---|---|---:|---:|---:|---:|
| ML-KEM-512 | keygen | 0.49× | 0.98× | 0.32× | 0.64× |
| ML-KEM-512 | encaps | 0.54× | 0.99× | 0.33× | 0.71× |
| ML-KEM-512 | decaps | 0.52× | 1.00× | 0.34× | 0.66× |
| ML-KEM-768 | keygen | 0.55× | 0.97× | 0.32× | 0.65× |
| ML-KEM-768 | encaps | 0.58× | 0.96× | 0.32× | 0.67× |
| ML-KEM-768 | decaps | 0.56× | 0.98× | 0.33× | 0.63× |
| ML-KEM-1024 | keygen | 0.50× | 0.96× | 0.30× | 0.64× |
| ML-KEM-1024 | encaps | 0.54× | 0.96× | 0.31× | 0.66× |
| ML-KEM-1024 | decaps | 0.52× | 0.97× | 0.31× | 0.63× |
| all | geometric mean | 0.53× (0 of 9 faster, 0.49–0.58) | 0.97× (1 of 9 faster, 0.96–1.00) | 0.32× (0 of 9 faster, 0.30–0.34) | 0.65× (0 of 9 faster, 0.63–0.71) |

Vx was faster than libcrux's portable code in one operation, ML-KEM-512 decapsulation, by 0.4%.
The bounds checks of Vx cost at most 3.1%, in ML-KEM-768 key generation. In three operations, the
program with bounds checks was faster.

## Where the time of Vx goes

`sample` profiled one run of the `vx` program, in about 2,600 samples. It started about one second
after the program, so it missed ML-KEM-512 key generation and encapsulation. The shares of the samples:

| Part | Share |
| --- | ---: |
| Keccak: the permutation 33%, squeeze 13%, absorb 3% | 49% |
| `matrix_row_times`: SampleNTT and the products of the matrix | 16% |
| `malloc` and `free` of the `Vec` buffers (`free` reads the clock on macOS) | 11% |
| NTT and inverse NTT | 7% |
| compression and decompression | 4% |
| SamplePolyCBD | 3% |
| the rest | 10% |

Keccak takes half the time. libcrux's Neon code and mlkem-native's assembly run it with the SHA-3
instructions of the M4, on up to two states at once. Vx, libcrux-portable and mlkem-native-c run
scalar Keccak. mlkem-native-c was still about 1.5× faster than Vx. An NTT whose first four layers work on
`<16 x i16>` vectors, with proved contracts, was only 1.06× faster than the scalar NTT, which LLVM vectorizes (#5726). So
`ml_kem.vx` uses the scalar one.

## Limits

- One machine and one thread. The runs do not measure several threads, or the efficiency cores.
- Every run uses the same inputs, so SampleNTT reads the same number of SHAKE128 blocks each time.
- The times come from the clock, not from cycle counters.
- The measurement does not cover memory use, stack use or code size.
- It does not check constant time.
- vxc is a debug build of the compiler. Later, a release build from the same source gave the same
  machine code (`otool -t`). The program calls `libvx_std_core`, also a debug build, only to print
  and to read the clock once every 50 runs.
- Other sessions kept the load near 2 during the runs.

## Commands

```sh
git clone --branch v2.1.0 https://github.com/pq-code-package/mlkem-native.git ~/go/mlkem-native-2.1.0
source config.local
VXC=target/debug/vxc MLKEM_NATIVE=$HOME/go/mlkem-native-2.1.0 IDLE_LOAD=2.5 \
    benchmarks/pqc/run.sh benchmarks/pqc/results/2026-12-24-m4 5
python3 benchmarks/pqc/summarize.py benchmarks/pqc/results/2026-12-24-m4
```

For the profile, the same `vx` program ran alone, and `sample <pid> 10` sampled it until it ended.
