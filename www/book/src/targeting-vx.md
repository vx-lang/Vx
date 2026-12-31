# Why generate Vx

Many languages and domain-specific languages (DSLs) compile to C, LLVM IR, or MLIR. Generating
Vx source is another option. Your compiler emits readable Vx files, and `vxc` checks, optimizes,
and compiles them to native machine code or GPU kernels.

The Vx repository already uses this pattern for `vxlc`, the Lean 4 frontend in `frontends/lean/`.
This section collects the rules, lowering patterns, and test habits from `vxlc` and extends them
to array and kernel DSLs.

## What targeting Vx gives your language

Generating Vx gives your compiler six capabilities without building them yourself:

- **Checked output.** `vxc` type-checks and borrow-checks your generated code. A codegen bug that
  uses a freed buffer or creates a data race fails at compile time, not in production.
- **An auditable trust boundary.** `--no-trusted-code` rejects `unsafe`, `mlir!`, `extern`, and
  `assume` inside a named package. `vxc --audit` lists every unchecked assumption in the build.
  Your generated code can stay 100% safe Vx.
- **Native code through MLIR and LLVM.** `vxc` lowers Vx to MLIR, runs optimizations, and
  produces native executables, object files, or shared libraries.
- **Deterministic parallel builds.** `vxc -j N` checks function bodies across `N` threads and
  produces the same MLIR regardless of thread count.
- **Heterogeneous and GPU execution.** A DSL can emit `Tensor`, `transfer()`, `spawn on`, and
  `across` loops. One generated file runs on NVIDIA GPUs (PTX), Apple GPUs (Metal), and CPU
  threads.
- **Compile-time verification and autodiff.** A DSL can emit `requires`, `ensures`, and
  `invariant` clauses, machine-file capacity checks (`--machine`), and `grad`, `vjp`, or `jvp`.

## What Vx does not give you

Vx is a strict, ahead-of-time systems language. Plan for five gaps before you start:

- **No garbage collector or built-in reference counting.** You choose how your runtime manages
  heap objects, using `Box<T>`, `Arc<T>`, or a small custom smart pointer.
- **No `goto`, no labelled loops, and no guaranteed tail calls.** Your compiler must lower tail
  calls and arbitrary control-flow graphs into `loop` and `match`.
- **No `static` items.** A `const` holds only a number, a `bool`, or a table of number literals.
  Pass module state through a context struct.
- **No escaping closures and no trait objects.** A Vx closure that captures variables cannot leave
  its function. Lower first-class functions into generated enums.
- **No separate compilation for whole-program enums.** If your generated closure enums depend on
  every function in the program, emit Vx at one link step.

## Architecture of a Vx-targeting compiler

Three design choices keep a code generator simple and bug-free.

### 1. Print a small target AST, never join strings

Define a small, closed syntax tree (`VxAST`) inside your compiler for the exact Vx subset that you
emit. Put every syntax rule in one printer module.

This gives you two guarantees:

1. Your compiler cannot emit forbidden constructs such as `static`, `goto`, or `#[...]` attributes,
   because the tree has no nodes for them.
1. Three value types can still fail to parse: identifiers, integer literals, and format text.
   Build each through a checked constructor that rejects reserved words, out-of-range integers,
   and unsupported control characters.

Parenthesize every compound expression in the printer so operator precedence never changes meaning.
Then run `vx-format` on the file. `vx-format` lays the source out in one canonical style and
catches any syntax bug immediately.

### 2. Split your runtime into two packages

Keep `unsafe` code out of generated files and out of most of your runtime. Split the build into
three parts:

| Part | Contains | Compiled with |
| --- | --- | --- |
| `<lang>_trusted` | Tiny `unsafe` primitives (for example, a custom ref-counted cell) | Audited by hand and by `vxc --audit` |
| `<lang>_core` | Safe arithmetic helpers, strings, arrays, IO wrappers | `--package <lang>_core=... --no-trusted-code <lang>_core` |
| Generated code | Your lowered user program | Zero `unsafe`, zero `assume`, checked by `vxc --audit` |

In `vxlc`, `lean_trusted` is two small files of about 400 lines. All arithmetic helpers,
copy-on-write buffers, and generated user functions live in safe Vx.

### 3. Wrap `vxc` in a single compiler command

Your users should not have to run `vxc`, pass `--package` flags, or link object files by hand.
Give your compiler a driver that performs four steps:

1. Write the generated Vx files into a temporary directory.
1. Run `vx-format` on each file. A formatter failure is always a bug in your printer.
1. Call `vxc --action emit-exe -O2` with your `--package` and `--no-trusted-code` flags.
1. Delete the temporary directory on success. Keep it and print its path on failure so you can
   inspect the exact `.vx` file that `vxc` rejected.

Also add an `--emit-vx DIR` flag that stops after step 2. Reading the formatted Vx is the fastest
way to debug both your frontend and generated performance.

Pass `-O2` in your driver. `vxc` defaults to `-O0`, where deep recursion can overflow the stack.
See [The compiler](tooling.md) for all `vxc` flags and [Linking an object file into an executable](linking.md)
if your compiler produces a shared library instead of an executable.
