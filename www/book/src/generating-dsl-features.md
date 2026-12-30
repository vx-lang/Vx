# Targeting GPUs, contracts, and autodiff

If you build a tensor, numerical, or verification DSL, plain CPU code is only the starting point.
Generating Vx lets your DSL emit GPU kernels, hardware capacity checks, compile-time contracts,
and automatic differentiation without writing an MLIR or CUDA backend.

## Heterogeneous tensors and GPU kernels

In Vx, a GPU kernel is a regular loop inside `spawn on(Topology::Device)` annotated with
`across blocks` and `across lanes(N)`. Your DSL generator emits four pieces:

1. Move inputs into device memory with `transfer(t, Memory::HBM)`.
1. Open `spawn on(Topology::Device) { ... }`.
1. Emit `for y in 0..rows across blocks` and `for x in 0..cols across lanes(256)`.
1. Move results back with `transfer(out, Memory::CPU_DRAM)`.

When your DSL emits this Vx source:

```rust
fn main() -> i32 {
    let mut grid = transfer(Tensor<f32, [64, 300]>::fill(1.0), Memory::HBM);
    spawn on(Topology::Device) {
        for y in 0..64 across blocks {
            for x in 0..300 across lanes(256) {
                grid[y][x] = grid[y][x] * 2.0 + (y as f32);
            }
        }
    }
    let back = transfer(grid, Memory::CPU_DRAM);
    println!("corner {}, last row {}", back[0][0], back[63][299]);
    return 0;
}
```

Compile it against a hardware description from `fleet/`:

```bash
vxc --action emit-exe -O2 --host default --machine fleet/h100-sxm.vx kernel.vx -o kernel
```

The same generated file compiles to PTX for NVIDIA GPUs, Metal Shading Language for Apple GPUs,
and multi-threaded CPU loops on machines with no GPU. `vxc` also proves that no two passes of an
`across` loop write the same element (`E6032`). See [Parallel code on a GPU](gpu.md) for tiling,
shared memory, and `Distinct` index tensors.

## Checking capacity against machine files

A DSL compiler can check whether a generated kernel fits a target chip before producing a binary.
Pass `--machine <FILE> --host default --diagnostics-json <JSON_PATH>` to `vxc`.

When a kernel exceeds a memory space (for example, placing three 64 KiB tiles into a 150 KiB
shared memory space), `vxc` exits non-zero and writes a versioned JSON record (`vx-diagnostics-v1`)
with exact byte counts instead of prose:

```json
{
  "schema": "vx-diagnostics-v1",
  "verdict": "rejected",
  "error_count": 1,
  "diagnostics": [
    {
      "code": "E6010",
      "space": "SMEM",
      "required_bytes": 196608,
      "available_bytes": 153600,
      "margin_bytes": -43008,
      "tiles": 3
    }
  ]
}
```

Your Python DSL compiler can read that record and either pick a smaller tile size automatically
or print a clear DSL-level error:

```python
import json, subprocess

def check_fit(vx_file: str, machine_file: str, report_file: str) -> dict:
    subprocess.run(
        [
            "vxc", "--host", "default", "--machine", machine_file,
            "--action", "emit-mlir", "-o", "/dev/null",
            "--diagnostics-json", report_file, vx_file,
        ],
        capture_output=True,
        text=True,
    )
    return json.loads(open(report_file).read())
```

Always pass a file path to `--diagnostics-json` when your action may print to stdout. On an
admitted program, the same JSON record also reports `routes` and `resident_sets`, which an
autotuner can use to compare tile schedules across hardware SKUs. See
[Machine files](machine-files.md).

## Emitting contracts and loop invariants

If your DSL knows preconditions about shapes, indices, or numeric ranges, emit them as `requires`,
`ensures`, and `invariant` clauses on the generated Vx functions. `vxc` sends them to its SMT
prover on every build and fails compilation if a caller or loop breaks a bound.

```rust
fn kv_offset(layer : i64, pos : i64, head : i64, d : i64) -> i64
    requires 0i64 <= layer && layer < 80i64
    requires 0i64 <= pos && pos < 32768i64
    requires 0i64 <= head && head < 8i64
    requires 0i64 <= d && d < 128i64
    ensures 0i64 <= return && return < 2684354560i64
{
    let row : i64 = (layer * 32768i64 + pos) * 8i64 + head;
    return row * 128i64 + d;
}

fn main() -> i32 {
    println!("last offset = {}", kv_offset(79i64, 32767i64, 7i64, 127i64));
    return 0i32;
}
```

It prints:

```text
last offset = 2684354559
```

Because `vxc` models integer wraparound accurately, changing the types above from `i64` to `i32`
causes a compile-time error (`E8001`) instead of silent overflow. See
[Contracts and verification](contracts.md) for what the prover handles and its limits.

## Emitting automatic differentiation

Numerical and ML DSLs do not need a reverse-mode tape runtime when targeting Vx. Emit plain scalar
or math functions and let `vxc` differentiate them at compile time with `grad`, `vjp`, or `jvp`:

```rust
import core::num;

fn softplus(x : f64) -> f64 {
    return (x.exp()).ln_1p();
}

fn main() -> i32 {
    let x : f64 = 0.5;
    let d : f64 = grad(softplus, x);
    let rev : f64 = vjp(softplus, x, 1.0);
    let fwd : f64 = jvp(softplus, x, 1.0);
    println!("grad = {}, vjp = {}, jvp = {}", d, rev, fwd);
    return 0i32;
}
```

It prints:

```text
grad = 0.6224593312018545, vjp = 0.6224593312018545, jvp = 0.6224593312018545
```

See [Automatic differentiation](autodiff.md) for current limits on differentiated signatures.

## Calling generated Vx from Python or C

Many Python DSLs (like Triton or JAX kernels) compile kernels into a shared library and call them
from Python instead of building a standalone executable.

1. Mark each entry point `extern fn` (remember that `pub fn` does not export a C symbol).
1. Compile to an object file with `vxc -c -O2 kernel.vx -o kernel.o`.
1. Link a shared library (`.so` on Linux, `.dylib` on macOS) and load it with Python's `ctypes`.

```rust
extern fn add_scaled(a : f64, b : f64, scale : f64) -> f64 {
    return a + b * scale;
}
```

```bash
vxc -c -O2 kernel.vx -o kernel.o
cc -shared -o libkernel.so kernel.o
```

If the exported function calls `print!` or another Vx runtime helper, link `-lvx_std_core` with
`-rpath` as shown in [Linking an object file into an executable](linking.md#a-shared-library).
See [Unsafe and FFI](unsafe-and-ffi.md) for C ABI details and raw pointer contracts.
