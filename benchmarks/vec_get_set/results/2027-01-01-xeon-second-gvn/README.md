# A second GVN after the LLVM pipeline, on a Xeon 6975P-C

vxc now runs `opt -passes='default<O2>,function(gvn)'` (and the same at `-O3`). This A/B
measures that change on the programs whose code it changes.

## Result

`index_check_loop.vx` is the loop of #4576: 10^8 steps over a `Vec` of 3 points, with an index
check on each access. With the second GVN, it took 0.602 s instead of 0.875 s, so it was 1.45
times as fast. Its `step` reads the length of the `Vec` once, before the loop, and the data
pointer once in each step, not three times.

The other programs did not change much. The ratio is (time of old) / (time of new), so a ratio
above 1 means that new is faster. Each quantity has 5 runs of each build.

| Program | Level | Quantities | Geometric mean of old / new | Smallest | Largest | Runs apart |
|---|---|---:|---:|---:|---:|---:|
| index_check_loop | -O2 | 1 | 1.454 | 1.454 | 1.454 | 1 |
| math | -O3 | 90 | 1.000 | 0.989 | 1.016 | 4 |
| powi | -O3 | 1 | 1.005 | 1.005 | 1.005 | 0 |
| ml_kem | -O2 | 9 | 0.995 | 0.993 | 0.999 | 3 |
| sat_solver (6 CNF files) | -O2 | 6 | 0.999 | 0.995 | 1.004 | 0 |
| benchlang (SpeedTest) | -O3 | 7 | 1.002 | 0.989 | 1.016 | 0 |
| binarytrees 21 | -O3 | 1 | 1.000 | | | 0 |
| fannkuchredux 12 | -O3 | 1 | 0.997 | | | 0 |
| fasta 25000000 | -O3 | 1 | 1.004 | | | 0 |
| knucleotide | -O3 | 1 | 1.003 | | | 0 |
| revcomp | -O3 | 1 | 1.029 | | | 0 |
| spectralnorm 5500 | -O3 | 1 | 1.001 | | | 0 |
| all | | 120 | 1.003 | 0.989 | 1.454 | 8 |

"Runs apart" counts the quantities whose 5 old runs and 5 new runs do not overlap.

- Faster, with the runs apart: `index_check_loop`, and `next_up` and `next_down` in math at f32
  and f64 (0.6% to 1.6%).
- Slower, with the runs apart: 3 of the 9 ML-KEM quantities. All 9 were slower, by 0.1% to 0.7%.
  The second GVN removes loads in `keccak_f1600` and keeps their values in registers for longer.
  The function then has 296 instructions instead of 283, with 3 more loads from the stack.
- old and new printed the same results in all 120 quantities. The benchmarksgame outputs match
  the SHA-256 values in SpeedTest's `expected.json`.

## Setup

What both sides share:

- one vxc binary, a release build of main 11949bc92. `new` is that vxc with `OPT_PATH=opt-gvn`,
  a script that adds `function(gvn)` after `default<O2>` or `default<O3>`, as the PR does.
- LLVM 22.1.8, the machine, and the level of each program (in the table)
- vCPU 4 for every run (`taskset -c 4`). Its other thread, vCPU 12, ran nothing of this A/B.
- 5 rounds. The order of old and new changed in each round.

The 1-minute load before a run was 0.41 to 1.86. `env.txt` has the versions.

`build.sh` built 25 programs with both sides. 9 gave the same file after the build ID was
removed: matmul, rank2, reduce, statistics, benchmark_scalar, benchmark_simd, spawn_dispatch,
cpu_fusion and nbody. pidigits gave the same object file (its program needs `-lgmp` to link).
Three did not build with either side: hash_table needs a `--machine` file, and SpeedTest's
mandelbrot and regexredux no longer compile on main (E4006 and E3003). The other 12 changed, and
the table has all 12. For #4576, it times `index_check_loop.vx` instead of the test program, which
runs only 1000 steps. `logs/same_file.txt` has the list.

The compile time of the 25 programs, one build each, was 43.4 s for old and 43.5 s for new
(`logs/compile_times.tsv`). That is one build per side, so it shows no more than that the cost
is small.

## Files

- `build.sh`: builds both sides. Run it from a Vx checkout, with `VXC` and `SPEEDTEST` set.
- `run.sh`: the 5 rounds. `index_check_loop.vx` is the loop of #4576.
- `opt-gvn`: the `OPT_PATH` script. `REAL_OPT` names the `opt` that it runs.
- `runs.csv`: one row for each quantity of each run, made by `make_csv.py`.
- `summarize.py`: the table of all 120 quantities, with medians and ranges.
- `logs/index.csv`: the exit code, wall time and load of each run. The SAT solver exits with 10
  for a satisfiable file and 20 for an unsatisfiable one.
