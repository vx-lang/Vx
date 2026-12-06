# LLVM Social Bangalore — Live Demo Guide

Every demo in this folder runs on an Apple silicon Mac, without network access or a remote GPU.
Step 1 of Demo 1 runs on the GPU of the Mac through Metal.

## Before the talk

Build `vxc` and run the full check once from the repository root:

```bash
source config.local
NO_PAUSE=1 ./docs/presentations/llvm-social-bangalore-demos/run_demo.sh all
```

## Demo 1 (after Slide 11): One kernel, two errors, three GPU targets

Run the interactive Demo 1 script:

```bash
./docs/presentations/llvm-social-bangalore-demos/run_demo.sh 1
```

What each step shows:

1. **`demo1_tile_matmul.vx` on `fleet/m4-uma.vx`:** Runs on the Apple M4 GPU in 0.01 ms. The `shared` transfer edge reads host DRAM in place with zero copy.
1. **Metal codegen (`--emit-msl`):** The `@` operator lowers to `simdgroup_half8x8` and `simdgroup_multiply_accumulate`. The accumulator stays in GPU registers.
1. **Ampere codegen (`fleet/a100-80.vx --emit-ptx`):** The same source file lowers to XOR-swizzled shared memory, `ldmatrix.sync`, and `mma.sync.aligned.m16n8k16`.
1. **Hopper codegen (`fleet/h100-sxm.vx` with `VX_WGMMA=1`):** `demo1_hopper_wgmma.vx` lowers a block matmul to warpgroup `wgmma.mma_async.sync.aligned.m64n8k16`.
1. **Placement check (`demo1_forgot_transfer.vx`):** Reading a device tensor from the host fails at compile time with `E6003` and names the missing transfer.
1. **Capacity check (`demo1_smem_tile_fit.vx`):** A 64 KiB shared-memory tile compiles for H100 (228 KiB SMEM) and fails with `E6009` on M4 (32 KiB SMEM).

## Demo 2 (after Slide 22): Host proofs drive LLVM GPU optimizations

Run the interactive Demo 2 script:

```bash
./docs/presentations/llvm-social-bangalore-demos/run_demo.sh 2
```

What each step shows:

1. **Caller check (`demo2_pitch_bad_caller.vx`):** Passing a `[8, 6]` tensor to a kernel with `requires n % 4 == 0` fails at compile time with `E8006`.
1. **PTX store coalescing (`demo2_pitch_vectorize.vx`):** Without `requires n % 4 == 0`, LLVM NVPTX emits four `cvt.rn.bf16.f32` ops and four `st.global.b16` stores. With `requires n % 4 == 0`, `vxc` emits `llvm.intr.assume` at kernel entry. LLVM packs the conversions into `cvt.rn.bf16x2.f32` and merges the four stores into one `st.global.v2.b32`.
1. **Seam certificates (`demo2_seam_cert.vx`):** With `--emit-seam-certs`, `vxc` carries a host-proven `assert(kblk_start > qblk_end)` into `vx.spawn` as `llvm.intr.assume`. Without it, the kernel PTX compares the two arguments with `setp.gt.s32`. With it, LLVM removes the compare, and the kernel stores the constant 0. Only the AST code generator writes seam certificates today, so this step passes `--legacy-codegen`.
