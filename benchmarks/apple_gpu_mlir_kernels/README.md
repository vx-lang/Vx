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
| `expert_product_q4_mlir.vx` | Earlier `mlir!` baseline for the expert product (plus the older shared-memory Vx kernel), kept here to re-measure the gap until #3552 lands. |
| `flash_attention_mlir.vx` | Earlier `mlir!` baseline for flash attention, kept here to re-measure the gap until #3552 lands. |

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

Measured on 2026-12-22 on an Apple M5 (10 CPU cores, 10 GPU cores, 16 GB RAM, Metal 4, macOS 27.3
build `26C62`, AC power), release builds (`cargo build --release`), compiled at `-O2`, 4
alternating rounds per benchmark (8 timed samples for expert product, 4 per chunk for flash
attention), all samples kept:

### Shared setup

| Setting | Value |
|---|---|
| Machine | Apple M5, 10 CPU cores, 10 GPU cores, 16 GB RAM, Metal 4, macOS 27.3 (`26C62`), AC power |
| Compiler build | `cargo build --release --bin vxc -j 8`, `cargo build --release -p vx_std_core -j 8` |
| Run flags | `--host default --machine fleet/m4-uma.vx --run -O2` |
| Precision | Q4_0 weights, f16 inputs/staging, f32 accumulators (expert product), and f16 Q/K/V/P, f32 softmax/O (flash attention) |

### What differs

| Side | Commit | Implementation |
|---|---|---|
| Base (`mlir!`) | `3725ad512` | Hand-written `mlir!` blocks (plus earlier pure-Vx expert product) and base `fleet/m4-uma.vx` |
| New (pure Vx) | `8a5741288` | Pure Vx (`Memory::REG` tiles, `lanes::schedule_barrier()`, zero `mlir!` blocks) and updated `fleet/m4-uma.vx` |

[`results/2026-12-22-m5/`](results/2026-12-22-m5/) has every sample, verbatim stdout and stderr
logs, machine load, checksums, and limits.

### Results (ms per call, median and min..max range)

| Kernel | Base `mlir!` (ms) | Pure Vx (ms) | Pure Vx / Base `mlir!` | Accuracy (both sides) |
|---|---|---|---|---|
| Expert product Q4_0 (4096 x 1536 x 2048) | 7.118 (7.098..7.258) | 7.407 (7.393..7.469) | 1.041x | largest diff 0 (base: Vx vs `mlir!`, new: pure Vx vs CPU, `y[4095][1535] = 0.040700734`) |
| Flash attention, chunk at 0 | 0.887 (0.885..0.888) | 1.033 (1.030..1.039) | 1.165x | largest diff 0.00013124198 |
| Flash attention, chunk at 1536 | 5.275 (5.273..5.279) | 5.945 (5.943..6.005) | 1.127x | largest diff 0.00008626282 |
| Flash attention, chunk at 7680 | 25.447 (25.430..25.509) | 29.640 (29.504..29.940) | 1.165x | largest diff 0.00008648634 |

- Against the base pure-Vx expert product (`8.746 ms`, range `8.688..8.777 ms`), the new pure-Vx
  kernel runs in `0.847x` the time (`1.041x` against the `mlir!` block).
- Across the three flash attention chunks, pure Vx is slower (0/3 faster, geometric mean `1.152x`,
  range `1.127x..1.165x`). The remaining gap comes from staging `K` and `V` through `Memory::SMEM`,
  while the `mlir!` block loads transposed `K` and `V` straight from device memory into
  `simdgroup_half8x8`. Issue #3552 covers direct and transposed device-memory inputs for lane
  matmuls.
- **Limits:** one Apple M5 host and the fixed shapes above, with desktop background processes
  present (1-minute load `1.17..1.54`). The base expert product times 2 kernels in one process
  while the new one times 1.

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
