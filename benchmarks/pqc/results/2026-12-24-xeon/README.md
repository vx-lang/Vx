# ML-KEM on an Intel Xeon 6975P-C, 2026-12-24

On an Intel Xeon 6975P-C, ML-KEM-768 decapsulation took 57.56 µs in Vx, against 22.67 µs in
libcrux-ml-kem 0.0.13 with AVX2 (0.39×) and 10.11 µs in mlkem-native v2.1.0 with its x86-64
assembly (0.18×). Against code with no hand-written vector code, Vx ran at 0.69× the speed of
libcrux's portable code and at 0.45× the speed of mlkem-native's C code, as the geometric mean
over the 9 cases. Vx was slower than every other program in every case. Each number is the median
of 5 runs on one thread.

The machine is a virtual machine on AWS, not a bare-metal one. Another Claude session ran the
benchmark there and posted the data in [a comment on #4711][comment]. This folder has its
`env.txt` and `runs.csv`. The output of each run stayed on that machine.

[comment]: https://github.com/vx-lang/Vx/issues/4711#issuecomment-8046412884

## Setup

What all programs share:

| | |
| --- | --- |
| Machine | AWS m8id.4xlarge, Intel Xeon 6975P-C, 8 cores with 2 threads each (16 vCPUs), 61 GB, Ubuntu 26.04 LTS, Linux 7.0.0-1014-aws |
| Work | `keygen`: ML-KEM.KeyGen_internal. `encaps`: the check of the encapsulation key, then ML-KEM.Encaps_internal. `decaps`: the check of the decapsulation key, then ML-KEM.Decaps_internal |
| Inputs | d, z and m are the first 96 bytes of SHAKE128 of no bytes, in every run. All six programs gave the same shared secret and the same first 16 bytes of the ciphertext in all 5 rounds. The M4 run gave the same values |
| Timing | for each operation, 200 runs to warm up, then batches of 50 runs until 0.5 s passed. The time is the total over the number of runs, from the monotonic clock |
| Rounds | 5. Each round starts one program later in the list, and odd rounds go backwards |
| Load | a run started when the 1-minute load average was below 1.0. It was 0.93 to 0.99. While a program ran, the load was at most 1.07, and the program itself adds about 1.0 |
| Threads | one, pinned to vCPU 3 with `taskset`. vCPU 11, the other thread of the same core, was at most 3% busy |
| Other work | a logger read `/proc` every 5 s. No build or test process ran during the runs, from 21:04:14 to 21:06:52 UTC |

What differs:

| Program | Code | Build |
| --- | --- | --- |
| `vx` | `vx_pqc::ml_kem` at 00664f54d, scalar Vx code, the same as in the M4 run. Keccak on one state at a time | vxc 0.0.7, a release build, `-O2`, for the host CPU (the default), bounds checks on (the default) |
| `vx-no-bounds-checks` | the same | the same, with `-fno-bounds-checks` |
| `libcrux` | libcrux-ml-kem 0.0.13, AVX2 code that it picks at run time. Its SHAKE128 runs four states at once in AVX2 registers | rustc 1.98.1, `--release`, for the baseline x86-64 CPU (rustc's default) |
| `libcrux-portable` | the same crate, its `portable` module, with scalar Keccak | the same |
| `mlkem-native` | mlkem-native v2.1.0 (4d69d6b0), x86-64 assembly for the arithmetic, and AVX-512 code for Keccak on one or four states | gcc 15.2.0, `make lib OPT=1 AUTO=1`: `-O3 -mavx2 -mbmi2 -mavx512f -mavx512vl -mavx512dq -mprefer-vector-width=256 -mmove-max=256 -mstore-max=256`, and two defines that turn on the assembly |
| `mlkem-native-c` | the same, C only, with scalar Keccak | `make lib OPT=0 AUTO=1`: the same flags, without the two defines |

`run.sh` builds the harness of mlkem-native with `cc -O3 -std=c99`. `env.txt` lists the versions.
The other session printed the flags of mlkem-native with `make -n -B lib`. They come from its
`test/mk/auto.mk`, which adds each one when the compiler and the CPU support it. So gcc could use
AVX2 and AVX-512 in the C-only build too.

## Results

Median time in µs, with the fastest and the slowest of 5 runs:

| Set | Operation | vx | vx-no-bounds-checks | libcrux | libcrux-portable | mlkem-native | mlkem-native-c |
|---|---|---:|---:|---:|---:|---:|---:|
| ML-KEM-512 | keygen | 27.22 (27.19–28.86) | 27.19 (27.15–28.77) | 17.49 (17.46–17.51) | 16.85 (16.82–16.92) | 4.21 (4.19–4.21) | 11.79 (11.77–11.82) |
| ML-KEM-512 | encaps | 27.59 (27.56–27.63) | 27.33 (27.26–27.52) | 14.90 (14.88–14.94) | 20.32 (20.22–20.34) | 4.91 (4.89–4.94) | 14.20 (14.15–14.22) |
| ML-KEM-512 | decaps | 35.13 (35.10–35.17) | 34.93 (34.86–34.96) | 16.71 (16.64–17.07) | 26.51 (26.48–26.66) | 6.57 (6.56–6.63) | 17.97 (17.91–17.98) |
| ML-KEM-768 | keygen | 44.70 (44.67–44.77) | 43.54 (43.48–43.66) | 20.84 (20.76–20.93) | 28.12 (28.08–28.24) | 7.01 (6.97–7.02) | 18.90 (18.84–18.91) |
| ML-KEM-768 | encaps | 46.68 (46.64–46.74) | 45.65 (45.57–45.75) | 20.17 (20.05–20.25) | 32.88 (32.78–33.09) | 7.57 (7.56–7.64) | 21.74 (21.68–21.81) |
| ML-KEM-768 | decaps | 57.56 (57.48–57.66) | 56.50 (56.49–56.63) | 22.67 (22.54–24.37) | 41.61 (41.44–41.62) | 10.11 (10.10–10.13) | 26.70 (26.62–29.51) |
| ML-KEM-1024 | keygen | 72.66 (72.24–72.85) | 70.82 (70.58–70.97) | 28.41 (28.25–29.61) | 45.16 (44.97–45.29) | 9.73 (9.73–9.77) | 28.82 (28.81–28.86) |
| ML-KEM-1024 | encaps | 74.17 (74.05–74.37) | 73.17 (73.04–73.49) | 27.70 (27.63–28.19) | 51.25 (51.22–51.43) | 10.68 (10.67–10.78) | 32.58 (32.57–32.61) |
| ML-KEM-1024 | decaps | 88.48 (88.16–88.56) | 87.58 (87.53–88.77) | 31.50 (31.37–31.85) | 62.72 (62.50–62.98) | 13.94 (13.93–13.97) | 38.87 (38.73–38.94) |

The speed of Vx against each program, as the median time of the program over the median time of
Vx. Below 1, Vx was slower:

| Set | Operation | libcrux | libcrux-portable | mlkem-native | mlkem-native-c |
|---|---|---:|---:|---:|---:|
| ML-KEM-512 | keygen | 0.64× | 0.62× | 0.15× | 0.43× |
| ML-KEM-512 | encaps | 0.54× | 0.74× | 0.18× | 0.51× |
| ML-KEM-512 | decaps | 0.48× | 0.75× | 0.19× | 0.51× |
| ML-KEM-768 | keygen | 0.47× | 0.63× | 0.16× | 0.42× |
| ML-KEM-768 | encaps | 0.43× | 0.70× | 0.16× | 0.47× |
| ML-KEM-768 | decaps | 0.39× | 0.72× | 0.18× | 0.46× |
| ML-KEM-1024 | keygen | 0.39× | 0.62× | 0.13× | 0.40× |
| ML-KEM-1024 | encaps | 0.37× | 0.69× | 0.14× | 0.44× |
| ML-KEM-1024 | decaps | 0.36× | 0.71× | 0.16× | 0.44× |
| all | geometric mean | 0.44× (0 of 9 faster, 0.36–0.64) | 0.69× (0 of 9 faster, 0.62–0.75) | 0.16× (0 of 9 faster, 0.13–0.19) | 0.45× (0 of 9 faster, 0.40–0.51) |

The bounds checks of Vx cost at most 2.7%, in ML-KEM-768 key generation. In every case, the
program without them was faster.

In seven cases, one of the 5 runs was more than 2% slower than the others, by up to 10.8%. Without
that run, each of these cases spread by at most 1.2%. The medians keep every run. One of the slow
runs was the first operation of the first run, ML-KEM-512 key generation in `vx`.

In ML-KEM-512 key generation, libcrux's AVX2 code was slower than its portable code.

## Vx lost more on the Xeon than the other scalar code

The geometric mean of each program's time on the Xeon over its time on the M4:

| Program | Xeon time over M4 time |
| --- | ---: |
| `vx` | 2.77 (2.68–2.88) |
| `libcrux` | 2.31 (1.88–3.75) |
| `libcrux-portable` | 1.95 (1.81–2.02) |
| `mlkem-native` | 1.39 (1.29–1.47) |
| `mlkem-native-c` | 1.92 (1.78–2.07) |
| `vx` [without the SLP vectorizer](#without-the-slp-vectorizer) | 1.58 (1.54–1.63) |

The two programs with scalar code took about twice as long on the Xeon, and Vx took 2.8 times as
long. So something in the code of Vx costs more on x86-64 than on AArch64. The profile in the next
section points at Keccak, and the section after it at the SLP vectorizer of LLVM.

## Where the time of Vx goes

The other session built the `vx` program at 00664f54d with the command in `run.sh`. Then
`perf record` sampled one run on vCPU 3, in 18,700 samples. The program has no frame pointers, so
each share is self time only. Another session kept the 1-minute load at 18 to 19 during the
profile, so an idle run can give other shares. The M4 shares come from `sample`, also as self time:

| Part | Xeon | M4 |
| --- | ---: | ---: |
| Keccak: the permutation, squeeze and absorb | 71.7% (57.6, 11.6, 2.6) | 49% (33, 13, 3) |
| `matrix_row_times`: SampleNTT and the products of the matrix | 9.3% | 16% |
| `malloc`, `calloc` and `free` | 3.0% | 11% |
| NTT and inverse NTT | 3.5% | 7% |
| SamplePolyCBD | 3.2% | 3% |
| the rest, with compression and decompression | 9.4% | 14% |

If these shares hold for every case, Keccak took about 4 times as long on the Xeon as on the M4
(2.77 × 71.7 / 49). The rest of Vx took about 1.5 times as long (2.77 × 28.3 / 51). The two
profiles cover different cases, because `sample` missed ML-KEM-512 key generation and encapsulation
on the M4.

vxc builds for the host CPU, so `opt` and `llc` get `-mcpu=native`. For `graniterapids`, the SLP
vectorizer of LLVM turns the scalar `keccak_f1600` into AVX-512 code. Built that way on a Mac, 185
of its 303 instructions use vector registers, and most of them move lanes between registers. For
`x86-64-v4` and for the M4, the code stays scalar. A build without the SLP vectorizer ran 1.76
times as fast, as the next section shows. #5812 tracks the fix.

## Without the SLP vectorizer

On 2026-12-25, the other session built the `vx` program again with the SLP vectorizer of LLVM
turned off. It posted the results in [a comment on #5812][slp].
[2026-12-25-xeon-slp](../2026-12-25-xeon-slp/) has every run and the commands. `llc --version`
names the host CPU `graniterapids`. In the build with SLP, 185 of the 305 instructions of
`keccak_f1600` use vector registers. In the build without it, none of its 285 instructions do.
Each build ran 5 times, in turn, on vCPU 3. Each run started at a load below 1.0, and the highest
load was 1.03. Both builds printed the same check lines.

[slp]: https://github.com/vx-lang/Vx/issues/5812#issuecomment-8052254097

Median time in µs, with the fastest and the slowest of 5 runs:

| Set | Operation | vx, SLP on | vx-noslp | time with SLP over time without |
|---|---|---:|---:|---:|
| ML-KEM-512 | keygen | 27.35 (27.28–27.44) | 15.41 (15.34–15.47) | 1.77 |
| ML-KEM-512 | encaps | 27.68 (27.59–27.73) | 16.05 (15.90–16.09) | 1.72 |
| ML-KEM-512 | decaps | 35.30 (35.21–35.51) | 20.95 (20.82–21.61) | 1.68 |
| ML-KEM-768 | keygen | 44.75 (44.72–45.49) | 25.16 (25.12–25.65) | 1.78 |
| ML-KEM-768 | encaps | 46.97 (46.77–47.28) | 26.51 (26.36–26.65) | 1.77 |
| ML-KEM-768 | decaps | 57.74 (57.66–57.89) | 33.60 (33.43–33.68) | 1.72 |
| ML-KEM-1024 | keygen | 72.49 (72.15–73.03) | 40.07 (39.98–40.59) | 1.81 |
| ML-KEM-1024 | encaps | 74.29 (74.21–74.42) | 41.27 (41.22–41.36) | 1.80 |
| ML-KEM-1024 | decaps | 88.87 (88.56–88.95) | 50.39 (50.28–50.57) | 1.76 |
| all | geometric mean | | | 1.76 (9 of 9 above 1, 1.68–1.81) |

The `vx` medians agree with the run above within 1%. The switch applies to the whole program.
`sample_poly_cbd` and 14 other functions also lost vector instructions. A profile of the build
without SLP gives a rough split: `keccak_f1600` gave more than half of the gain
([details](../2026-12-25-xeon-slp/README.md#where-the-gain-comes-from)). On the M4, the same
switch made the program 1.9% slower ([2026-12-25-m4-slp](../2026-12-25-m4-slp/)). vxc still runs
the SLP vectorizer.

## Limits

- One virtual machine, not bare metal, and one thread. Other sessions used the machine before the
  runs. The logger saw no build or test process during them.
- Every run uses the same inputs, so SampleNTT reads the same number of SHAKE128 blocks each time.
- The times come from the clock, not from cycle counters.
- The measurement does not cover memory use, stack use or code size.
- It does not check constant time.
- The profile ran at a load of 18 to 19, and it has self time only.
- vxc compiled for the host CPU, with AVX-512. rustc compiled for the baseline x86-64 CPU. libcrux
  turns on AVX2 with `#[target_feature]` on its AVX2 functions.
- The output of each run is not in this folder. `runs.csv` has every timing, and `run.sh` checked
  that all programs gave the same results.

## Commands

The other session built a release vxc at 00664f54d, then rebuilt its two libraries, which were
older (#5793). It ran these commands from the root of the repository:

```sh
git clone --branch v2.1.0 https://github.com/pq-code-package/mlkem-native.git <mlkem-native>
source config.local
cargo build --release --bin vxc
cargo build --release -p vx_std_core
scripts/build_solver_library.sh <target>/release/vxc
VXC=<target>/release/vxc MLKEM_NATIVE=<mlkem-native> IDLE_LOAD=1.0 PIN_CPU=3 \
    benchmarks/pqc/run.sh <results> 5
python3 benchmarks/pqc/summarize.py <results>
```
