# Pure Vx kernels against `mlir!` blocks on an Apple M5

Two kernels of a mixture-of-experts model, timed on 2026-12-22. The base version of each kernel is
a hand-written `mlir!` block at commit `3725ad512`. The new version is pure Vx at commit
`8a5741288`, with its sums in `Memory::REG` and no `mlir!` blocks.

## Result

Milliseconds for one call at `-O2`. Each cell has the median, with the fastest and the slowest
sample in brackets. All samples stay in the table. Lower is better.

| Kernel | `mlir!` block (base) | Pure Vx (new) | Pure Vx / `mlir!` |
|---|---|---|---|
| Expert product, 4096 tokens (n=8) | 7.118 (7.098..7.258) | 7.407 (7.393..7.469) | 1.041x |
| Flash attention, chunk at 0 (n=4) | 0.887 (0.885..0.888) | 1.033 (1.030..1.039) | 1.165x |
| Flash attention, chunk at 1536 (n=4) | 5.275 (5.273..5.279) | 5.945 (5.943..6.005) | 1.127x |
| Flash attention, chunk at 7680 (n=4) | 25.447 (25.430..25.509) | 29.640 (29.504..29.940) | 1.165x |

- **Pure Vx is slower than the `mlir!` blocks on both kernels** (0 of 4 faster, slower in every
  round).
- Expert product in pure Vx takes `1.041x` of the `mlir!` block (per-round ratios `1.033x` to
  `1.042x`). The base program also times an older expert product in pure Vx: `8.746 ms`
  (`8.688..8.777`). The new pure Vx kernel takes `0.847x` of that time.
- Flash attention in pure Vx has a geometric mean of `1.152x` across the 3 chunks (0 of 3 faster,
  ratios `1.127x` to `1.165x`). The gap comes from staging `K` and `V` through `Memory::SMEM`,
  while the `mlir!` block loads transposed `K` and `V` straight from device memory into
  `simdgroup_half8x8` (issue #3552).
- For the expert product, the base program compares its earlier Vx output against its `mlir!`
  output (largest difference `0`), and the new program compares pure Vx against a CPU reference
  (largest difference `0`). Both sides print `y[4095][1535] = 0.040700734`. For flash attention,
  both versions compare 16 sampled rows against the CPU and print the same largest differences:
  `0.00013124198`, `0.00008626282` and `0.00008648634`.

## Setup

What both sides share:

| Setting | Value |
|---|---|
| Machine | Apple M5, 10 CPU cores, 10 GPU cores, 16 GB RAM, Metal 4, on AC power |
| OS | macOS 27.3 (`26C62`) |
| Toolchain | `rustc 1.100.0`, Homebrew `clang 22.1.8`, Xcode 27.3 (`27C47`), LLVM `22.1.8` |
| Build | `cargo build --release --bin vxc -j 8` and `cargo build --release -p vx_std_core -j 8` |
| Vx flags | `--host default --machine fleet/m4-uma.vx --run -O2` |
| Expert product | 4096 tokens in tiles of 32, 128 experts of 1536 x 2048, Q4_0 weights, `f16` inputs, `f32` sums |
| Flash attention | 512 tokens, 32 query heads, 4 heads of K and V, 128 elements a head, `f16` inputs, `f32` sums |
| Time | The wall time of 10 calls, divided by 10, after a warm pass. The expert product includes one transfer of its result to the CPU |

What differs:

| Setting | Base | New |
|---|---|---|
| Commit | `3725ad512` | `8a5741288` |
| Machine file | `fleet/m4-uma.vx` of `3725ad512` | `fleet/m4-uma.vx` of `8a5741288` (adds `Memory::REG`) |
| Kernels | Hand-written `mlir!` blocks (plus earlier pure Vx expert product) | Pure Vx (`Memory::REG` tiles, `lanes::schedule_barrier()`, no `mlir!` blocks) |

The runs measured commit `8a5741288`. Later review-fix commits on PR #5625 refactored checker and
lowering helpers, updated a comment in `fleet/m4-uma.vx`, restored the `mlir!` baselines, and
added tests. The emitted Metal code of `expert_product_q4.vx` and `flash_attention.vx` did not
change.

## How it ran

- 4 alternating rounds for each benchmark, with a 2-second pause between runs:
  - Rounds 1 and 3 ran `base`, then `new`.
  - Rounds 2 and 4 ran `new`, then `base`.
- A run of the expert product prints 2 times, so each side has 8 samples. A run of the flash
  attention prints 1 time for each chunk, so each side has 4 samples per chunk.
- Load averages (1 minute) before the 16 runs were `1.17` to `1.54`. `pmset -g therm` recorded no
  thermal or performance warnings before or after the runs.
- Exact commands:
  - Base: `VX_RUNTIME_LIB_DIR=/tmp/m5_verify/base /tmp/m5_verify/base/vxc /tmp/m5_verify/base/<bench>.vx --host default --machine /tmp/m5_verify/base/m4-uma.vx --run -O2`
  - New: `VX_RUNTIME_LIB_DIR=/tmp/m5_verify/new /tmp/m5_verify/new/vxc benchmarks/apple_gpu_mlir_kernels/<bench>.vx --host default --machine fleet/m4-uma.vx --run -O2`

## Limits

- One Apple M5 host and the fixed shapes above.
- Background processes (Zen at ~27% of a core at the start, T3 Code, Activity Monitor, and the test
  agent) were running during the measurements.
- Both `vxc` binaries loaded `libvx_npu_dispatch.dylib` and `libvx_mlir_shims.dylib` from the same
  build output directory. `runtime/`, `include/`, and `stdlib/` did not change between `3725ad512`
  and `8a5741288`.
- The base expert product program times 2 kernels in one process, while the new one times 1. Each
  process prints 2 timed samples after its warm pass, so the 2 samples in one process are not
  independent.

## Files

- `runs.csv`: one row for each timed sample, with UTC timestamp, load averages, and command.
- `logs/`: verbatim stdout (`.txt`) and stderr (`.stderr.txt`) for all 16 runs.
- `env.txt`: machine, OS, toolchain, commit SHAs, file checksums, and commands.
- `run.sh`: runs the same 4 alternating rounds again.
