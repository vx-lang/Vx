<div align="center">
  <h1>Vx</h1>
  <p><b>One language, every chip.</b></p>
  <p>A heterogeneous-systems programming language that puts hardware topology, memory placement, and reachability directly in the type system.</p>

<p>
    <a href="https://github.com/vx-lang/Vx/actions"><img src="https://img.shields.io/badge/CI-passing-success?style=flat-square" alt="CI Status" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0%20with%20LLVM%20Exceptions-blue?style=flat-square" alt="License" /></a>
    <img src="https://img.shields.io/badge/version-v0.0.7-orange?style=flat-square" alt="Version" />
    <img src="https://img.shields.io/badge/rust-2021-blueviolet?style=flat-square" alt="Rust 2021" />
    <img src="https://img.shields.io/badge/LLVM%2FMLIR-22-red?style=flat-square" alt="LLVM/MLIR 22" />
    <img src="https://img.shields.io/badge/targets-x86__64%20%7C%20AArch64%20%7C%20CUDA%20%7C%20Apple%20GPU%20%7C%20Apple%20ANE-brightgreen?style=flat-square" alt="Targets" />
  </p>

<p>
    <a href="#why-vx">Why Vx</a> •
    <a href="#demo-program">30-Second Demo</a> •
    <a href="#quickstart">Quickstart</a> •
    <a href="#four-core-pillars">Core Pillars</a> •
    <a href="#how-it-compiles">Architecture</a> •
    <a href="#current-status--known-limitations">Status & Limitations</a> •
    <a href="https://vxlang.org/docs/">Documentation</a> •
    <a href="https://discord.gg/et5GJCKj9p">Discord</a>
  </p>
</div>

______________________________________________________________________

## Why Vx?

Modern high-performance programs are rarely confined to a single CPU. They orchestrate work across host DRAM, PCIe buses, GPU high-bandwidth memory (HBM), and specialized accelerators like NPUs or the Apple Neural Engine (ANE).

In conventional languages (CUDA, C++, Python), **hardware topology and memory spaces are invisible to the compiler**. If host code reads a device pointer, or if an asynchronous transfer is not awaited, your program fails at runtime: with a silent corruption, a fatal segmentation fault, or an out-of-memory (OOM) crash hours into a distributed training job.

**Vx eliminates this class of bugs at compile time.**

Where a value lives (`Memory::CPU_DRAM`, `Memory::GPU_HBM`, `Memory::NPU_HBM`) and where code executes (`Topology::GPU[0]`, `Topology::NPU[0]`, `Topology::ANE`) are first-class types. The compiler checks memory capacity, bus bandwidth, and address visibility *before* code ever touches silicon:

| Challenge | Today (CUDA / C++ / PyTorch) | The Vx Way |
| :--- | :--- | :--- |
| **Invalid device memory access** | Host reads GPU pointer $\\rightarrow$ runtime segfault (`cudaErrorIllegalAddress`) | **Compile Error `E6003`**: Compiler proves host cannot address device space and suggests the missing transfer |
| **Memory capacity exhaustion** | Runtime OOM crash when a tensor working set exceeds VRAM | **Compile Error `E6009` / `E6010`**: Compiler checks memory capacity ahead of time against declared hardware limits |
| **Targeting multi-accelerator nodes** | Fragmented across CUDA, Metal, OpenCL, and proprietary vendor runtimes | **Unified syntax**: `spawn on(Topology::...)` with declarative hardware definitions in `fleet/` |
| **Asynchronous data hazards** | Race conditions and manual stream synchronization bugs | **Formally verified seam contracts**: Transfer bounds and visibility are proven by a Z3 solver |

______________________________________________________________________

## Demo Program

Here is a complete matrix multiplication that prepares data on the host, stages it into an accelerator's HBM, executes on the device, and brings the result back:

```rust
fn main() -> i32 {
  // 1. Allocate and initialize host matrices
  let a = Tensor<f32, [4, 4]>::fill(2.0);
  let b = Tensor<f32, [4, 4]>::fill(3.0);
  let mut c = Tensor<f32, [4, 4], Memory::NPU_HBM>::new();

  // 2. Explicitly stage data across the interconnect into accelerator HBM
  let a_npu = transfer(a, Memory::NPU_HBM);
  let b_npu = transfer(b, Memory::NPU_HBM);

  // 3. Dispatch execution onto the declared topology
  spawn on(Topology::NPU[0]) {
    c = a_npu @ b_npu;
  }

  // 4. Retrieve result back to host DRAM
  let c_host = transfer(c, Memory::CPU_DRAM);
  print(c_host[0][0]); // 24
  return 0;
}
```

You can run it with the built-in JIT:

```bash
$ vxc matmul.vx
24
```

### Compiler tracks provenance of each reference

If you forget to transfer the input `a` and attempt to read it inside the `spawn on(Topology::NPU[0])` block, the compiler refuses the program immediately:

```text
Error[E6003] at matmul.vx:12:9: 'a' lives in CPU_DRAM but NPU[0] sees only [NPU_HBM];
insert an explicit transfer to NPU_HBM (cost 50 on the declared path)
```

The compiler proves that `NPU[0]` cannot address `CPU_DRAM`, finds the cheapest legal route across the declared bus edges, calculates the transfer cost, and provides the fix.

______________________________________________________________________

## Quickstart

### Install a release

```bash
curl -fsSL https://vxlang.org/install.sh | sh
```

The Linux toolchains include LLVM. On macOS, install LLVM 22 first with `brew install llvm@22`. [Getting started](https://vxlang.org/docs/getting-started.html) lists the other tools that a program can need, such as `z3`.

### Prerequisites to build from source

- **macOS**: `brew install llvm@22 z3 cmake ninja pkg-config`. The `llvm` formula of Homebrew is LLVM 23 now, and Vx needs LLVM 22.
- **Linux (Ubuntu 24.04)**: `./scripts/provision/setup_linux.sh` installs LLVM 22 from [apt.llvm.org](https://apt.llvm.org) and the other packages.
- **Rust**: Stable toolchain (Rust 2021)

### 1. Build the Compiler

```bash
# Clone the repository
git clone https://github.com/vx-lang/Vx.git
cd Vx

# Locate LLVM and write local configuration
./setup.sh

# Source environment variables (required before running cargo)
source config.local

# Build the release compiler
cargo build --release
```

### 2. Run Programs

```bash
# Run a smoke test with the JIT compiler (default action)
./target/release/vxc examples/docker_smoke.vx

# Build and run against a declared NVIDIA H100 machine. This works on any host.
# run-jit writes no file, so do not pass -o. To write the program, use --action emit-exe.
./target/release/vxc --host default --machine fleet/h100-sxm.vx examples/docker_smoke.vx

# Inspect capacity admission and routing costs as JSON
./target/release/vxc --host default --machine fleet/h100-sxm.vx examples/docker_smoke.vx --diagnostics-json out.json

# Inspect the generated MLIR
./target/release/vxc examples/docker_smoke.vx --action emit-mlir
```

### 3. Run the Test Suite

```bash
source config.local
cargo test
```

Over 1,200 Rust tests and 2,200 test programs in `tests/` check the placement rules, the generated code, the runtimes, and the differential CUDA checks.

______________________________________________________________________

## Four Core Pillars

### 1. Placement and Capacity in the Type System

A tensor's type in Vx carries its element type, dimensions, and its residency domain: `Tensor<f32, [4, 4], Memory::GPU_HBM>`.

The compiler enforces strict invariants before codegen:

| Check | Diagnostic | Rules Out |
| :--- | :--- | :--- |
| **Address-space visibility** | `E6003` | Host code reading device memory, or an accelerator accessing inaccessible address spaces |
| **Pointer memory mismatch** | `E6029` | A pointer into one memory passed where a pointer into another is declared |
| **Capacity admission** | `E6009`, `E6010` | Single tensors or multi-tensor working sets that exceed available memory |
| **Transfer reachability** | `E6002` | Copying between memory domains with no declared hardware edge |
| **Optimal transfer routing** | Cost Model | Sub-optimal routes; automatically prices containment hops across memory hierarchies |
| **Seam contracts** | Prover (SMT solver) | Reading an asynchronous transfer buffer before it has been synchronized |
| **Linear buffers** | Borrow Checker | Use-after-move of consumed device memory buffers |

A differential test suite pairs each check against CUDA on an NVIDIA A100: errors that CUDA detects as runtime aborts, failed `cudaMalloc` allocations, or segfaults are caught by Vx at compile time.

### 2. Declarative Hardware Topologies (`fleet/`)

Instead of hardcoding memory sizes and bus links, machines are declared as clean specification files:

```rust
Memory HBM  { capacity: 80 GiB, bandwidth: 3.35 TB/s, managed: explicit, scope: device }
Memory L2   { within: Memory::HBM, capacity: 50 MiB, bandwidth: 12 TB/s, managed: cached }
Memory SMEM { within: Memory::L2, capacity: 228 KiB, bandwidth: 128 B/cyc,
              clock: 1.98 GHz, replicas: 132, granule: 1 KiB, scope: sm }

Topology Device {
    arch: nvptx64,
    memory: Memory::HBM,
    transfer Memory::CPU_DRAM -> Memory::HBM : 63 GB/s,
}
```

The [`fleet/`](fleet/) directory has 16 machine files:

- **Accelerators**: NVIDIA A100 (40GB & 80GB), H100 SXM, H100 PCIe, H200, B200, AMD Instinct MI300X, Intel Arc A770, Apple M4 UMA, ARM Cortex-M7.
- **Nodes & Systems**: 2-GPU and 8-GPU interconnected systems, Intel Xeon compute targets, and x86 host profiles.

Because `vxc` cross-compiles against declared machines (`--machine fleet/<sku>.vx`), you can verify and compile binaries for an 8-GPU H100 cluster directly from an M4 MacBook Air without renting cloud GPUs.

### 3. Zero-Lock Parallel Compiler Frontend

Traditional compiler frontends frequently bottleneck on single-threaded symbol resolution or lock contention (`Mutex`/`RwLock`). Vx introduces an 8-phase parallel architecture:

- **256-bit Global Identifiers (GIDs)**: Every symbol, nominal type, and monomorphized instantiation is a flat `[u64; 4]` content hash. Symbol lookup involves zero pointer chasing or string hashing.
- **Lock-Free Phases**: Rayon worker threads parse and type-check modules in complete isolation. An immutable frozen epoch (`GlobalSession`) guarantees that worker threads never contend.
- **SIMD Type Patching**: Vectorized sweeps patch local deferred type parameters to absolute global indices in microseconds.
- **Deterministic Output**: Generated MLIR is byte-identical whether compiled on 1 thread, 16 threads, or with multi-threading disabled.

For a deep dive into the design, see the [Parallel Compiler Architecture](docs/architecture_executive_summary.md).

### 4. Native ML Primitives & Automatic Differentiation

Vx includes native tensor abstractions with rank and extent tracking, dynamic dimensions (`Tensor<f32, [?, ?]>`), matrix multiplication (`@`), and built-in automatic differentiation (`grad`, `vjp`, `jvp`) lowering through an optional Enzyme MLIR plugin:

```rust
fn loss(x: f32) -> f32 {
    return x * x;
}

fn main() -> i32 {
    let dx: f32 = grad(loss, 3.0); // 6.0
    print(dx);
    return 0;
}
```

For a full real-world demonstration, explore [`examples/llama.vx`](examples/llama.vx), which implements a complete, clean Llama 2 forward pass with tensor abstractions. [qwen-vx](https://github.com/vx-lang/qwen-vx) runs Qwen2.5 and Qwen3 coder models on the GPU of an Apple Silicon Mac, with the GPU kernels of `std::nn`.

______________________________________________________________________

## How it Compiles

```mermaid
flowchart TD
    SRC["Source Program (*.vx)"] --> PARSER["Parallel Frontend\n(256-bit GID content hashes)"]
    FLEET["Machine Declaration (fleet/*.vx)"] --> CHECKER["Topology & Memory Algebra Engine\n(Capacity E6009, Visibility E6003, SMT Seams)"]
    PARSER --> CHECKER
    CHECKER --> HIR["Flat HIR Instruction Stream"]
    HIR --> MLIR["MLIR (Custom vx Dialect)"]

    MLIR --> CPU["Host CPU (LLVM IR -> JIT or Object File)"]
    MLIR --> GPU["NVIDIA GPU (NVVM -> PTX -> cuBLAS)"]
    MLIR --> METAL["Apple GPU (Metal Shading Language -> Metal)"]
    MLIR --> ANE["Apple Silicon (CoreML Plugin -> Neural Engine)"]
    MLIR --> REMOTE["Remote Nodes (Wire Protocol over SSH / TCP)"]
```

### Supported Execution Backends

| Target | Lowering Pipeline | Tested & Verified Workloads |
| :--- | :--- | :--- |
| **CPU (x86_64, ARM64)** | MLIR $\\rightarrow$ LLVM IR $\\rightarrow$ Native (JIT or `.o`) | Full test suite and standard library |
| **NVIDIA GPU** | MLIR $\\rightarrow$ NVVM $\\rightarrow$ PTX payload via CUDA driver | Disaggregated prefill/decode split, cuBLAS GEMMs on A100 & H100 |
| **Apple GPU** | MLIR $\\rightarrow$ Metal Shading Language, compiled and run by Metal | The transformer decoder kernels of `std::nn`, and the Qwen app on an M4 |
| **Apple Silicon (ANE)** | CoreML dispatch from native plugin | FP16 512×512 matmul on Neural Engine, FP32 dispatched to CPU |
| **Remote Node** | Wire protocol carrying memref descriptors | ARM64 laptop orchestrating an x86_64 remote worker over SSH |

______________________________________________________________________

## Current Status & Known Limitations

> **Release Version**: Vx is currently in **v0.0.7**.
> The syntax and core type-system checks are stable. The placement, routing, and memory algebra systems are verified by active test suites. However, as an early research systems compiler, several language features are actively being built.

### What is working vs. in progress

| Category | Status in v0.0.7 | Tracking Issue / Reference |
| :--- | :--- | :--- |
| **Memory Algebra & Topology** | ✅ Implemented, tested, diagnostic codes active | [`docs/memory_algebra.md`](docs/memory_algebra.md) |
| **JIT & AOT Cross-Compilation** | ✅ Fully supported via LLVM and declared machines | [ROADMAP.md](ROADMAP.md) |
| **Control Flow** | ✅ `if`, `match`, `for` over ranges and iterators, `while`, `break`/`continue` and recursion | [`tests/backend/pass/`](tests/backend/pass/) |
| **Tasks and Channels** | ✅ `tasks` and `spawn` blocks, channels, `Mutex`, `select` and `Arc`. The borrow checker checks what each task reads and writes, and a deadlock stops the program with a report | [Tasks and channels](www/book/src/tasks.md) |
| **GPU Kernels** | ✅ `for .. across blocks`, `subgroups` and `lanes` loops run on NVIDIA and Apple GPUs, and on the CPU. The compiler proves that no two passes write the same element | [Parallel code on a GPU](www/book/src/gpu.md) |
| **Programs Across Machines** | ✅ A topology with `offload: true` runs on a worker of another machine | [`docs/adding_a_topology.md`](docs/adding_a_topology.md) |
| **Overlapped `spawn on`** | ⚠️ A program sees `spawn on(...) { ... }` finish before the next statement. On NVIDIA and Apple GPUs, a launch returns once the runtime queues it. The other runtimes wait for each launch | [`docs/spawn_on.md`](docs/spawn_on.md) |
| **Standard Library** | ✅ `core` (`option`, `result`, `iter`, `libm`, `cmp`, `fmt`, `sync::atomic`) and `std` (`io`, `fs`, `net`, `time`, `vec`, `string`, `hash_map`, `tensor`, `sync`, `collective`, `nn`, `bulk_hash`) | [`docs/std_library_design.md`](docs/std_library_design.md) |
| **Automatic Memory Cleanup** | ✅ The compiler frees a value when its owner goes out of scope | [Ownership](www/book/src/ownership.md) |
| **Autodiff (`grad`)** | ✅ Enzyme computes the derivatives, and the checker rejects a function with a discrete input or result | [Autodiff](www/book/src/autodiff.md) |
| **Package Manager** | ⚠️ Not built yet. The design is under discussion | [#1275](https://github.com/vx-lang/Vx/issues/1275) |

Full tracking is available on our [GitHub Issue Tracker](https://github.com/vx-lang/Vx/issues).

______________________________________________________________________

## Developer Tooling & Ecosystem

- **`vx-analyzer`**: Language Server Protocol (LSP) providing diagnostics, hover tooltips, and go-to-definition.
- **`vscode-vx`**: Official VS Code extension providing syntax highlighting and LSP integration.
- **`emacs-vx`**: Emacs major mode (`vx-mode`) providing syntax highlighting and `vx-format`-style indentation.
- **`vx-format`**: Official AST-aware code formatter for `.vx` files.
- **`vx-opt`**: Specialized driver for testing and inspecting passes on the custom `vx` MLIR dialect.
- **`vx-api`**: Compares the interfaces of two versions of a library, and prints the smallest safe version bump.

______________________________________________________________________

## Repository Layout

```
src/                  Compiler implementation in Rust
  lexer, parser/      Source parsing and interface extraction
  syntax/             AST, type system, and topology declarations
  hir/                Parallel type checking, borrow checking, memory algebra
  codegen/            MLIR generation
  dialect/            Custom vx MLIR dialect and lowering passes (C++)
  gid.rs              256-bit content-hashed Global Identifiers
  pipeline.rs         Zero-lock 8-phase parallel frontend
runtime/              Dispatch runtimes (Host CPU, NVIDIA CUDA, Apple Metal, Apple CoreML, Remote Worker)
fleet/                Declarative machine descriptions (A100, H100, B200, MI300X, M4, etc.)
stdlib/               Standard library modules (tensor, simd, vec, io, math, fs, etc.)
examples/             Example programs (including Llama 2 forward pass in llama.vx)
docs/                 Language specification, tutorials, and architecture designs
vx-analyzer/          Language server (LSP)
vscode-vx/            VS Code extension
emacs-vx/             Emacs major mode
tests/                Unit, integration, middle-end, and differential CUDA test suites
```

______________________________________________________________________

## Documentation & Learning More

- [The Vx Book (vxlang.org/docs)](https://vxlang.org/docs/): The official comprehensive guide covering installation, a language tour, ownership, topologies, the standard library, and compiler error diagnostics.
- [Vx for Rust Programmers](https://vxlang.org/docs/for-rust-programmers.html): What to change when you write Vx the way you write Rust.
- [Language Tutorial](docs/tutorial.md): In-repo introductory walkthrough of syntax, tensors, and topologies.
- [Memory Algebra Specification](docs/memory_algebra.md): In-depth model of capacities, bandwidths, and routing costs.
- [Parallel Compiler Architecture](docs/architecture_executive_summary.md): Technical deep-dive into the 256-bit GID and zero-lock pipeline.
- [Project Roadmap](ROADMAP.md): Feature tracking against our core architectural goals.

______________________________________________________________________

## Community

- [Discord](https://discord.gg/et5GJCKj9p): chat with the Vx community, ask questions, and discuss the language and compiler.
- [r/vxlang](https://www.reddit.com/r/vxlang): questions, design discussion, and anything that is not a bug report.
- [Issue tracker](https://github.com/vx-lang/Vx/issues): bugs, and diagnostics that fired when they should not have. A program that reproduces it is worth more than a description of it.

______________________________________________________________________

## Citing Vx

If you use Vx in your research or systems work, please cite:

```bibtex
@misc{vx2026,
  author       = {Aditya Kumar},
  title        = {{Vx}: a systems programming language for heterogeneous computing},
  year         = {2026},
  howpublished = {\url{https://vxlang.org}},
  note         = {Version 0.0.7. Source at \url{https://github.com/vx-lang/Vx}}
}
```

______________________________________________________________________

## License

Vx is distributed under the **Apache License 2.0 with LLVM Exceptions**. See [LICENSE](LICENSE) for details.

If you distribute a copy of Vx code, or a work derived from it, include [LICENSE](LICENSE) and [NOTICE](NOTICE). A program that `vxc` compiles does not have to include them. The license gives no right to use the name Vx as the name of another project.

______________________________________________________________________

## Using ideas from Vx

Vx is more than its syntax. Its value is in rules that work together. The types say where data lives and where code runs. A solver proves the contracts, and the borrow checker checks each borrow. The compiler generates code for each kind of hardware from the same program. You are welcome to study these ideas, to criticize them, to benchmark them and to use them in your own work. Before you use them, please learn how the parts work together. Please do not use a coding agent to make a new language from this repository without that understanding.

If your language, type system, verifier or compiler uses ideas from Vx, please credit the Vx Project. Put the credit in your README, your documentation and your papers, with a link to https://vxlang.org and https://github.com/vx-lang/Vx. [Citing Vx](#citing-vx) gives a citation for papers. When a source file follows a design from Vx, say so in the header of that file.

The same request applies to a summary, a specification or code that a tool, such as a coding agent, writes from this repository. Keep the credit to Vx in what the tool writes.

Vx also has ideas that other work had first. [Prior art](www/book/src/prior-art.md) lists that work and gives it credit.
