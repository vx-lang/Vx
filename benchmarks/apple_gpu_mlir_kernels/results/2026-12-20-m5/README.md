# Pure Vx kernels against `mlir!` blocks on an Apple M5

Two kernels of a mixture-of-experts model, timed on 2026-12-20. The base version of each kernel is
a hand-written `mlir!` block. The new version is pure Vx, with its sums in `Memory::REG`.

## Result

Milliseconds for one call. Each cell has the median, with the fastest and the slowest sample in
brackets. Lower is better.

| Kernel | `mlir!` block (base) | Pure Vx (new) | Pure Vx / `mlir!` |
|---|---|---|---|
| Expert product, 4096 tokens | 7.784 (7.321..8.049) | 7.827 (7.479..8.472) | 1.006x |
| Flash attention, chunk at 0 | 0.886 (0.882..0.886) | 1.033 (1.023..1.069) | 1.166x |
| Flash attention, chunk at 1536 | 5.447 (5.419..5.454) | 6.048 (5.974..6.719) | 1.110x |
| Flash attention, chunk at 7680 | 27.217 (26.755..27.921) | 30.554 (30.360..34.338) | 1.123x |

- **The pure Vx flash attention is slower** in all 3 chunks and in all 3 rounds. The geometric mean
  of the 3 ratios is 1.133x.
- The two expert products take about the same time: their ranges overlap.
- The base program also times an older expert product in pure Vx: 9.935 ms (8.910..10.484). The new
  one takes 0.788x of that time.
- Both versions of a kernel print the same largest difference from the CPU. It is 0 for the expert
  product. For the 3 chunks it is 0.00013124198, 0.00008626282 and 0.00008648634.

## Setup

What both sides share:

| | |
|---|---|
| Machine | Apple M5, 10 CPU cores, 10 GPU cores, Metal 4 |
| OS | macOS 27.3 (26C62) |
| Build | `cargo build --release`, with `-j 8` |
| Vx flags | `--host default --machine fleet/m4-uma.vx --run -O2` |
| Expert product | 4096 tokens in tiles of 32, 128 experts of 1536 x 2048, Q4_0 weights, `f16` inputs, `f32` sums |
| Flash attention | 512 tokens, 32 query heads, 4 heads of K and V, 128 elements a head, `f16` inputs, `f32` sums |
| Time | The wall time of 10 calls, divided by 10, after a warm pass. The expert product includes one transfer of its result to the CPU |

What differs:

| | Base | New |
|---|---|---|
| Compiler | commit 937567f31 | commit 937567f31 with the patch of the pure Vx kernels |
| Kernels | `mlir!` blocks | pure Vx, no `mlir!` block |

The patch was not a commit of this repository. The SHA-256 of its file is
`d00d675c9b99353a60b076d517fe7d0b84225f3892e933af958fd1171a997182`. The patch has the same
`expert_product_q4.vx`, `flash_attention.vx` and `fleet/m4-uma.vx` as the commit that adds this
folder. Its compiler is older.

## What changed after the runs

Later fixes to the compiler changed the Metal code of the flash attention. Each of its 6
`lanes::scale_rows` calls now ends with a barrier (`simdgroup_barrier`). Without it, the lanes could
read a scale after another lane wrote a new one. **The times above do not include these 6
barriers**, so the flash attention may be slower now. The Metal code of the expert product did not
change.

This comes from a comparison of the `--emit-msl` output of the measured compiler and of the compiler
in the commit that adds this folder.

## How it ran

- 3 rounds for each benchmark. Each round runs the base, and then the new version.
- A run of the expert product prints 2 times, so each side has 6 samples. A run of the flash
  attention prints 1 time for each chunk, so each side has 3 samples.
- The table uses every sample.
- The base also used the `fleet/m4-uma.vx` of the patch, which adds `Memory::REG`. A check run of the
  base with its own file gave 7.27 and 7.12 ms for the `mlir!` expert product.
- A trial before the rounds gave 1.028, 5.95 and 29.56 ms for the new flash attention. The base took
  0.876, 5.31 and 25.68 ms.

## Limits

- One machine, and one size of each kernel.
- The base always ran first in a round, so an effect of the order would not show.
- The base expert product times 2 kernels in one program, and the new one times 1.
- The record of the runs has no load of the machine, so it is not known whether the machine was idle.
- The record has the lines that each program printed with its times. It does not have the rest of the
  output (stderr), the command line of each run, or the time of each run.

## Files

- `runs.csv`: one row for each time that a program printed.
- `logs/`: the lines with the times, one file for each run.
- `env.txt`: the machine, the builds and the flags.
- `run.sh`: runs the same 3 rounds again. This script is newer than the runs, and follows their
  record. The script that ran on the M5 no longer exists.
