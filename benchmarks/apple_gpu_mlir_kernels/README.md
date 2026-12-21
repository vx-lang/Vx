# llama.cpp's Metal kernels in pure Vx on the Apple GPU

Two kernels of the prompt phase of a mixture-of-experts model, written in pure Vx with no `mlir!`
blocks. Each kernel declares its subgroup accumulators in `Memory::REG`, keeps loop-invariant and
softmax state in lane-owned registers, and uses `lanes::schedule_barrier()` where a scheduling hint
separates subgroup multiplies. The accumulators stay in `simdgroup_matrix` registers through loops
with barriers in them. The designs are those of llama.cpp's Metal kernels (MIT License, Copyright
(c) 2023-2026 The ggml authors). The vx-lang/qwen-vx session first wrote them as `mlir!` blocks for
its Qwen3-Coder-30B-A3B app.

| File | What it times |
|---|---|
| `expert_product_q4.vx` | The expert product with 4-bit weights (Q4_0): 4096 tokens in tiles of 32, 128 experts of 1536 x 2048. It keeps `acc` in `Memory::REG` across the group loop and compares 16 sampled elements and the last corner with a CPU reference. |
| `flash_attention.vx` | Flash attention for a chunk of 512 tokens at positions 0, 1536 and 7680. It has 32 query heads, 4 heads of K and V, and 128 elements a head. It keeps `o` and `qk` in `Memory::REG`, copies `qk` out to shared memory, and compares 16 sampled rows with attention computed on the CPU. |

## Running

On a Mac with Apple silicon, from the repository root:

```
cargo build --release --bin vxc && cargo build --release -p vx_std_core
. ./config.local
target/release/vxc benchmarks/apple_gpu_mlir_kernels/expert_product_q4.vx --host default --machine fleet/m4-uma.vx --run -O2
target/release/vxc benchmarks/apple_gpu_mlir_kernels/flash_attention.vx --host default --machine fleet/m4-uma.vx --run -O2
```

Each time is the wall time of 10 calls, divided by 10, after a warm pass. The test that compiles
every benchmark compiles these files too, but does not run them.

## Apple M5 A/B results (pure Vx against earlier `mlir!` blocks)

Measured on 2026-12-20 on an Apple M5 (10 CPU cores, 10 GPU cores, Metal 4, macOS 27.3 build
`26C62`), release builds (`cargo build --release`), compiled at `-O2`, 3 alternating rounds per
benchmark (6 timed samples for expert product, 3 per chunk for flash attention), all samples kept:

### Shared setup

| Setting | Value |
|---|---|
| Machine | Apple M5, 10 CPU cores, 10 GPU cores, Metal 4, macOS 27.3 (`26C62`) |
| Compiler build | `cargo build --release --bin vxc`, `cargo build --release -p vx_std_core` |
| Run flags | `--host default --machine fleet/m4-uma.vx --run -O2` |
| Precision | Q4_0 weights, f16 inputs/staging, f32 accumulators (expert product), and f16 Q/K/V/P, f32 softmax/O (flash attention) |

### What differs

| Side | Compiler | Implementation |
|---|---|---|
| Base (`mlir!`) | 937567f31 | Hand-written `mlir!` blocks (plus earlier pure-Vx expert product) |
| New (pure Vx) | 937567f31 with the patch of the pure Vx kernels, before review | Pure Vx (`Memory::REG` tiles, `lanes::schedule_barrier()`, zero `mlir!` blocks) |

The two kernels are the ones in this folder. After the runs, a fix to the compiler added 6
`simdgroup_barrier` calls to the Metal code of the flash attention, one after each
`lanes::scale_rows`. The times below do not include them, so the flash attention may be slower now.
The Metal code of the expert product did not change.

[`results/2026-12-20-m5/`](results/2026-12-20-m5/) has every sample, the logs and the limits.

### Results (ms per call, median and min..max range)

| Kernel | Base `mlir!` (ms) | Pure Vx (ms) | Pure Vx / Base `mlir!` | Accuracy (both sides) |
|---|---|---|---|---|
| Expert product Q4_0 (4096 x 1536 x 2048) | 7.784 (7.321..8.049) | 7.827 (7.479..8.472) | 1.006x | largest diff 0 (`y[4095][1535] = 0.040700734`) |
| Flash attention, chunk at 0 | 0.886 (0.882..0.886) | 1.033 (1.023..1.069) | 1.166x | largest diff 0.00013124198 |
| Flash attention, chunk at 1536 | 5.447 (5.419..5.454) | 6.048 (5.974..6.719) | 1.110x | largest diff 0.00008626282 |
| Flash attention, chunk at 7680 | 27.217 (26.755..27.921) | 30.554 (30.360..34.338) | 1.123x | largest diff 0.00008648634 |

- Against the base pure-Vx expert product (`9.935 ms`, range `8.910..10.484 ms`), the new pure-Vx
  kernel runs in `0.788x` the time while matching the `mlir!` block (`1.006x`).
- Across the three flash attention chunks, pure Vx is slower (0/3 faster, geometric mean `1.133x`,
  range `1.110x..1.166x`). The remaining gap comes from staging `K` and `V` through `Memory::SMEM`,
  while the `mlir!` block loads transposed `K` and `V` straight from device memory into
  `simdgroup_half8x8`. Issue #3552 covers direct and transposed device-memory inputs for lane
  matmuls.
- **Limits:** one Apple M5 host and the fixed shapes above. Base ran with the updated
  `fleet/m4-uma.vx` (which only adds `Memory::REG`, spot-checked against the unpatched file).

## Earlier M4 baseline results

On an M4 MacBook Air (10 cores), `main` of 2026-11-16 (earlier `mlir!` block baseline before the
pure-Vx rewrite):

| Kernel | Earlier Vx kernel | Earlier `mlir!` block |
|---|---|---|
| Expert product | 11.8 ms | 9.8 ms, the same bits as the Vx kernel |
| Flash attention, chunk at 0 | | 1.26 ms |
| Flash attention, chunk at 1536 | | 7.6 ms |
| Flash attention, chunk at 7680 | | 33.6 ms |

The sampled rows of the flash attention were within 0.00014 of the CPU. Both round the query to
f16, and only the GPU rounds the probabilities to f16.

The qwen-vx session measured the earlier kernels in its harness:

- The expert product took 9.2 ms when written by hand in Metal, and llama.cpp's own kernel took 8.2
  to 8.5 ms.
- The flash attention was 2.5 to 2.7 times faster than qwen-vx's attention in Vx at the same
  three positions.
- In the whole app, a prompt of 8,000 tokens started at 4.67 ms a token with both `mlir!` blocks
  and dropped to 4.07 to 4.11 ms a token after commit `6a1d8f47d` (#3571), ahead of llama.cpp at
  4.23 ms and earlier Vx kernels at 6.98 ms (vx-lang/qwen-vx#48).

`lanes::schedule_barrier()` (#3557) provides llama.cpp's scheduling hint, a SIMD-group barrier with
no memory order between loads and multiplies. In a hand-written version of the expert product, it
saved 0.13 ms of 9.0.
