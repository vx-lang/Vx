# Prior art

Many ideas in Vx were in other languages, libraries and papers first. This page lists that earlier
work, so that its authors get credit and so that you can read it. An entry does not say that Vx took
the idea from that work. It says that the work had the idea before Vx did.

Rust, C and C++ are different. Vx follows them on purpose.
[Vx for Rust programmers](for-rust-programmers.md) lists where Vx and Rust differ.

## Rust

These parts of Vx follow [Rust](https://www.rust-lang.org):

- The syntax: `fn`, `let`, `match`, `impl`, `trait`, blocks as expressions.
- Ownership, moves and borrows: `&T`, `&mut T` and the borrow checker.
- Traits and generics, with code generated for each type.
- `Option`, `Result` and the `?` operator. `-> !` for a function that never returns.
- `Send` and `Sync`, which say what can go to a task.
- `unsafe` blocks, `unsafe fn` and raw pointers.
- `macro_rules`.
- `Drop`, which runs when a value goes out of scope.
- `Mutex<T>`, which holds the data that it guards, `Arc`, and atomics with memory orders.
- Error codes, each with an entry in an index, as `rustc --explain` gives them.
- A cast from a float to an integer that saturates.
- `Caller`, which gives the place of a call, as `#[track_caller]` does.

## C and C++

These parts of Vx follow [C](https://www.open-std.org/jtc1/sc22/wg14/) and
[C++](https://isocpp.org). Rust took many of them from C and C++ too.

- The syntax of statements and expressions: braces and semicolons, `if`, `else`, `while`, `for`,
  `break`, `continue` and `return`, most operators, `//` comments, `&x`, `*p` and `a[i]`.
- `struct`, `enum` and `const`, and `void` as the return type of a function that gives no value.
- `main` returns the exit status of the program.
- `sizeof<T>()`, the size of a type in bytes.
- From C++: `::` in a path, `<T>` for type parameters, and code generated for each type of a
  generic function, as for a template.
- `extern "C"`, the linkage specification of C++.
- The C ABI. An `extern` function uses the C calling convention of the target, so Vx and C call
  each other with no marshalling layer. A struct goes to and from C as the C ABI of x86-64 and
  AArch64 says.
- Object files that a C linker links (`vxc -c`), and internal linkage for a private function, as
  for a `static` function in C.
- Volatile loads and stores in `core::ptr`, as `volatile` gives them in C.

## Tasks and concurrency

| Vx | Earlier work |
| --- | --- |
| A function that waits is a normal function, with no `async` ([Tasks](tasks.md#why-vx-has-no-async)) | Erlang processes (1986), Go goroutines (2009), Java virtual threads ([JEP 444](https://openjdk.org/jeps/444), 2023). Bob Nystrom named the problem in [What Color is Your Function?](https://journal.stuffwithstuff.com/2015/02/01/what-color-is-your-function/) (2015). |
| A `tasks` block ends only after each of its tasks ends | Structured concurrency: the nurseries of Trio ([Nathaniel J. Smith, 2018](https://vorpus.org/blog/notes-on-structured-concurrency-or-go-statement-considered-harmful/)), `coroutineScope` in Kotlin, `std::thread::scope` in Rust (2022), [JEP 428](https://openjdk.org/jeps/428) in Java (2022) |
| A cancel follows the blocks of the program | The cancel scopes of Trio |
| Many tasks on a few threads, and an idle worker steals ready tasks | Work stealing in Cilk (Blumofe and Leiserson, J. ACM 1999), the Go scheduler, [tokio](https://tokio.rs) |
| Channels and `select` | Communicating Sequential Processes (Hoare, 1978), occam, Go channels and `select`, Concurrent ML (Reppy, 1991) |
| Oneshot, broadcast, watch and work-queue channels, and `Semaphore` | `tokio::sync` |
| `run_jobs` | [rayon](https://github.com/rayon-rs/rayon) and `std::thread::scope` |
| A program with no data race runs as if its tasks took turns ([Guarantees](guarantees.md)) | Sequential consistency for data-race-free programs (Adve and Hill, 1990), the C++11 memory model (Boehm and Adve, 2008) |
| The runtime reports a deadlock | The Go runtime: "all goroutines are asleep - deadlock!" |
| `VX_TASK_SEED` picks the order of the tasks | CHESS (Musuvathi and others, OSDI 2008), PCT (Burckhardt and others, ASPLOS 2010) |
| `vxc --sanitize=thread` | [ThreadSanitizer](https://clang.llvm.org/docs/ThreadSanitizer.html) (Serebryany and Iskhodzhanov, 2009) |

## Memory, borrows and rights

| Vx | Earlier work |
| --- | --- |
| Borrow checking with no lifetime annotations ([Borrow checking](borrow-checking.md)) | Lifetime elision in Rust, mutable value semantics in [Hylo](https://www.hylo-lang.org), origins in [Mojo](https://www.modular.com/mojo) |
| Linear values, which must be used once ([Ownership](ownership.md#linear-values)) | Linear types (Wadler, 1990), uniqueness types in Clean, Linear Haskell (POPL 2018), [Austral](https://austral-lang.org) |
| Vx drops a value at the end of its scope | RAII in C++ |
| `main` gets the rights of the program in its `Root`, and passes them on | Object capabilities (Dennis and Van Horn, 1966), the E language and the thesis of Mark S. Miller (2006), the root capability of Austral, [WASI](https://wasi.dev) |

## Contracts and proofs

| Vx | Earlier work |
| --- | --- |
| `requires`, `ensures` and `invariant` ([Contracts](contracts.md)) | Hoare logic (1969), design by contract in Eiffel (Bertrand Meyer, 1986), [Dafny](https://dafny.org), [SPARK](https://www.adacore.com/about-spark) |
| An SMT solver checks the contracts, or z3 with `VX_SOLVER=z3` | [Z3](https://github.com/Z3Prover/z3) (de Moura and Bjørner, 2008), the [SMT-LIB](https://smt-lib.org) format |
| Two passes of a loop cannot write the same element ([GPU](gpu.md)) | Dependence analysis of array indices in the polyhedral model (Feautrier, 1991). The `INDEPENDENT` directive of High Performance Fortran (1993), where the programmer states it |

## Types and compile time

| Vx | Earlier work |
| --- | --- |
| `comptime` blocks and functions that run while compiling ([Compile-time evaluation](comptime.md)) | `comptime` in [Zig](https://ziglang.org), `constexpr` in C++11, compile-time function execution in D |
| Traits | Type classes in Haskell (Wadler and Blott, 1989) |
| `match`, `Option` and `Result` | ML, Haskell |
| Const generics | Non-type template parameters in C++, const generics in Rust |

## Tensors, numbers and math

| Vx | Earlier work |
| --- | --- |
| The shape of a tensor in its type, and `?n` for a size known only at run time | Size types in [Futhark](https://futhark-lang.org), index sets in [Dex](https://github.com/google-research/dex-lang) |
| A broadcast repeats elements ([Tensor operations](tensor-ops.md)) | APL (Iverson, 1962), broadcasting in NumPy |
| `grad`, `vjp` and `jvp` ([Automatic differentiation](autodiff.md)) | The same names in [JAX](https://github.com/jax-ml/jax). [Enzyme](https://enzyme.mit.edu) (Moses and Churavy, NeurIPS 2020) does the work |
| Float methods that are correctly rounded ([Exact and fast math](exact-and-fast-math.md)) | Ported from [LLVM libc](https://libc.llvm.org) |
| `fast_exp` and `fast_tanh` | The fast math functions of CUDA (`--use_fast_math`) |
| `fp8` types ([Low-precision numbers](low-precision-numbers.md)) | "FP8 Formats for Deep Learning" (Micikevicius and others, 2022) |
| MXFP4 and NVFP4 | The OCP Microscaling Formats (MX) Specification 1.0 (2023), NVIDIA Blackwell |

## Heterogeneous computing and GPUs

| Vx | Earlier work |
| --- | --- |
| Topologies, and `spawn on` to run code on one ([Topologies and memory](heterogeneous.md)) | Places in X10 (Charles and others, OOPSLA 2005), locales in Chapel, Legion (Bauer and others, SC 2012), OpenMP `target` (4.0, 2013), SYCL |
| The memory that data lives in is part of its type | Address spaces in OpenCL and CUDA, partitioned global address spaces in UPC |
| Blocks and lanes ([GPU](gpu.md)) | Thread blocks and warps in CUDA (2007), program instances in ISPC (Pharr and Mark, 2012) |
| Lane reductions, tiles in shared memory, copies in the background | Warp shuffles and `cp.async` in CUDA, the [CUB](https://github.com/NVIDIA/cccl) library |
| Starting a kernel early | Programmatic Dependent Launch in CUDA |
| Machine files, and the cost of a transfer ([Machine files](machine-files.md)) | The roofline model (Williams, Waterman and Patterson, 2009) |
| NUMA nodes, and a probe that checks the model against the machine ([NUMA](numa.md)) | `libnuma` and `numactl`, [hwloc](https://www.open-mpi.org/projects/hwloc/) (2010) |
| Inline MLIR ([Unsafe and FFI](unsafe-and-ffi.md#inline-mlir)) | Inline assembly in C compilers, direct MLIR access in Mojo |

## SAT solving

| Vx | Earlier work |
| --- | --- |
| A CDCL solver ([Solving constraints with SAT](sat-solving.md)) | GRASP (Marques-Silva and Sakallah, 1996), Chaff (2001), MiniSat (Eén and Sörensson, 2003) |
| Subsumption and variable elimination | SatELite (Eén and Biere, 2005) |
| Probing and hyper-binary resolution | Lookahead solvers, Bacchus (2002) |
| LRAT proofs of `Unsat` | DRAT and [drat-trim](https://github.com/marijnheule/drat-trim) (Wetzler, Heule and Hunt, 2014), LRAT (Cruz-Filipe and others, CADE 2017) |
| `CubeSolver` | Cube-and-conquer (Heule, Kullmann, Wieringa and Biere, 2011) |
| Local search on the GPU | WalkSAT (Selman, Kautz and Cohen, 1994), ProbSAT (Balint and Schöning, 2012) |
| DIMACS files | The DIMACS CNF format |

## Tools

| Vx | Earlier work |
| --- | --- |
| `vx-format` | `gofmt`, `rustfmt` |
| Packages | Cargo |
| `.vxlib` interface files for separate compilation | Definition modules in Modula-2, `.cmi` files in OCaml |
| Profile-guided optimization | Pettis and Hansen (PLDI 1990), and the profile options of GCC and Clang |
| `std::googletest` | [GoogleTest](https://github.com/google/googletest) |

## Tools that Vx uses

Vx generates code with [MLIR](https://mlir.llvm.org) (Lattner and others, CGO 2021) and
[LLVM](https://llvm.org) (Lattner and Adve, CGO 2004), and links with Clang. Automatic
differentiation uses Enzyme. Vx ports its float methods from LLVM libc.

If you know earlier work that this page leaves out, or a date that is wrong, please open an issue.
