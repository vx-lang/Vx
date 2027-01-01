# Lean 4 $\\to$ Safe Runtime-Free CPU Vx (`vxlc`): Complete Discussion, Technical Specification & AI Execution Plan

This document archives the complete architectural discussion, lines-of-code (LoC) estimation, compiler lowering specification, and milestone-by-milestone AI execution plan for building a full idiomatic Lean 4 to safe, zero-C-dependency CPU Vx transpiler (`vxlc`).

The tracking issue is #4505. It splits this plan into steps.

**How to read this document.** Part 4 is the specification of `vxlc`. Parts 1 to 3 record the
discussion that led to it, and some of their facts are wrong. An agent that works on `vxlc` reads
Part 4 and the issue of its step. If the issue disagrees with Part 4, Part 4 is correct. The
Corrections section below records what changed since the first version, and why.

______________________________________________________________________

## Corrections

The first version of this plan had some wrong facts. Issue #4506 lists them, and two reviews
found more. Part 4 uses the corrected facts and the decisions below. Parts 1 to 3 keep their
first text, apart from small fixes.

### Decisions since the first version

1. The code lives in this repository, in `frontends/lean/`, as a second frontend of Vx (#4505).
   Section 6.1 shows the layout. The first version showed a repository of its own.
1. The compiler is `vxlc`, the Vx Lean compiler. The first version called it `lean2vx`, and its
   Lean module directory `Lean2Vx/`. The directory is now `Vxlc/`.
1. `vxlc Main.lean -o main` builds a program in one command: Lean, then Vx, MLIR, LLVM and a
   binary. `vxlc` calls `vxc` for the steps after Vx. `vxlc --emit-vx Main.lean -o DIR` stops
   after the Vx source. The first version ran `vxc` as a separate step.

### Facts about Vx

The source of each fact is `main` at 88fd94cf6.

1. `vxc --machine host_cpu` and `runtime/fleet/host_cpu.vx` do not exist. `--machine` takes a file
   that describes an accelerator. A program for the CPU needs no `--machine`. Use plain `vxc`, or
   `--host default` (`src/driver.rs`).
1. `IoRight`, `IoCap` and `TaskRight` do not exist. `main` takes `root: Root`. Its fields are the
   rights `files`, `network`, `env`, `processes`, `stdin`, `stdout` and `stderr`. `File::open`
   takes `&Files` (`stdlib/std/root.vx`, `stdlib/std/fs.vx`).
1. Vx has no `goto`, no labelled loops or blocks, no `break` with a value and no guaranteed tail
   calls (`src/parser/stmt.rs`). Section 4.3 and Pass 6 must not use labelled blocks.
1. `u128` multiplication works (`tests/backend/pass/print_128_bit_integers.vx`). So the rule "No
   `u128` Emission" may not be needed. #4514 checks the product of two large `u64` values.
   `core::num` has no methods for `u128` yet.
1. Vx has no `Rc` and no `Shared` type. `std` has `Box<T>` and `Arc<T>`, and `Arc<T>` always
   counts with atomic operations. `lean_core` must write `Shared<T>` itself.
1. The trust audit has two flags. `vxc --audit` lists what the compiler trusts without a proof.
   `--no-trusted-code NAME` refuses `unsafe` code in a package that `--package NAME=DIR` gives.
   So `lean_trusted`, the rest of `lean_core` and the generated code must be separate packages.
1. Vx has scoped tasks (#1860): each task ends before its `tasks` block ends. A Lean `Task` can
   outlive the function that made it. This correction first gave section 5 a pool of worker
   tasks that `main` starts. Section 5.4 replaces the pool: each Lean task is its own Vx task,
   which a spawner in `main` starts.
1. A Vx closure that captures a variable cannot leave the function that made it (#847). Vx has no
   trait objects. So section 4.2 needs its closure enums.
1. The first version named vxc v0.0.2. `Cargo.toml` says v0.0.6. The rules do not name a version,
   because it changes.

### Facts about Lean

The source of each fact is Lean v4.35.0, `src/Lean/Compiler/LCNF/`.

1. `getMonoDecl?` gives a function before `extractClosed` runs. In `Passes.lean`, `extractClosed`
   runs after `saveMono`. So the closed terms are still inside the functions that `vxlc` reads.
1. The mono phase has no `LetValue.pap`, `fap`, `reset` or `reuse`, and no `Code.inc` or
   `Code.dec`. They exist only in the impure phase (`Basic.lean`). At the mono phase, a partial
   application is a `LetValue.const` with fewer arguments than the function takes. A call of a
   closure is a `LetValue.fvar`.
1. `InferBorrow`, `ResetReuse` and `ExplicitRC` work on `.impure` code. `vxlc` cannot run them on
   typed mono-phase code. It must port them.
1. `vxlc` pins Lean v4.35.0, the version that `formal/memory_model/lean` uses. The first version
   said v4.29.0 or later.

### Facts the first version left out

1. Lean's `Nat` subtraction stops at zero: `3 - 5 == 0`.
1. Lean's `panic!`, and so `a[i]!` out of range, prints a message and returns the default value.
   The program goes on. A Vx `panic` stops the program.

### Findings of the review of #4302

The review of PR #4302 checked the plan against Vx `main` and Lean 4.36. A second check in the
Lean v4.35.0 sources confirmed the points about `IO`, `Int` division, shifts, `Float.toUInt64`,
`List.map` and the pass order.

#### Design

1. Lean runs `ResetReuse` before `InferBorrow` (`Passes.lean`). Section 2.2 now has this order.
1. A `@[cpass]` installer never runs on `Init` or `Std`, because the toolchain compiled them
   already. `vxlc` reads them with `getMonoDecl?` from a file that is not a `module`. A `module`
   importer gets opaque bodies. An `@[extern]` function has no code body.
1. At the mono phase, `@&` holds only what the user wrote. Borrow inference did not run yet.
1. At the mono phase, a polymorphic value has the type `lcAny`. Only types and proofs are `◾`.
1. A generic `enum Closure1<A, R>` does not compile in Vx, and its name clashes with
   `core::ops::Closure1`. `vxlc` makes the whole program monomorphic first. Then it generates one
   concrete enum for each function type (section 4.2).
1. Recovering type parameters is type inference over an erased program, not a lookup. After
   specialization, lambda lifting and `reduceArity`, a mono declaration has no map to its base
   form. Each generic `T` that the code clones also needs a `T : Clone` bound.
1. A safe `get_verified` is unsound, because any safe caller can pass a bad index. A Lean proof
   does not protect it: `sorry`, a false axiom or `implemented_by` with an `unsafe def` reach
   Lean's unchecked read with a false bound. See decision 2 in the section "Decisions" below.
1. An `impl` of a trait on a `core` or `std` type must be `extern impl` (E3066). `--audit` lists
   it as trusted code.
1. Vx has no `Any` and no `TypeId`. So a `DynVal` that is an opaque heap handle needs an unsafe
   cast and a tag that `vxlc` assigns. The third review replaced this design. `DynVal` is now a
   generated enum, and it needs no `unsafe` code (section 3.4).
1. Lean turns only self tail calls into loops. Compiled Lean overflowed the stack for mutual
   `isEven`/`isOdd` at 10^8, and `lean --run` overflowed at 10^7. So the test runner cannot
   compare that case. `vxlc` merges each group of functions that tail-call each other into one
   function (#4509). A test of the Vx program alone checks the stack.
1. Compiled `List.map` is `List.mapTR` (`@[csimp]`), and Lean allocates a box for each `UInt64`.
   So "zero allocations in `List.map`" asks more than Lean does.
1. Lean resets a cell after the last use of `xs`, before the recursive call. If `vxlc` takes the
   unique cell only at the reuse point, each tail stays shared during the recursion. Then `vxlc`
   reuses only the first cell. (The review marks this as reasoning that no test supports yet.)
1. Lean's `ResetReuse` needs cells of the same size, not the same constructor. Same-constructor
   reuse still covers red-black trees, because their rebalancing reuses node cells as node cells.
1. A Vx `spawn` must be inside a `tasks` block (E3056). A task handle cannot be stored, returned
   or passed (E3057). Vx has an M:N runtime (`VX_TASK_RUNTIME=shared`), channels and
   `std::sync::oneshot`. See decision 5 in the section "Decisions" below.
1. A `Shared<T>` with a count that is not atomic must not be `Send`. `mark_mt` makes the count
   atomic at run time, and a static check cannot see that change. See decision 3 in the section
   "Decisions" below.
1. Neither side is free of C. Every Vx program links libc (`malloc` and `free`) and the Vx
   runtime library. Every Lean program links libuv and GMP. In this document,
   "zero-C-dependency" means only that the generated code does not link Lean's C runtime.
1. Lean's library uses `@[implemented_by]` with `unsafe` definitions that rely on one memory
   layout for all objects. Examples are `unsafeCast` between `Array` and `Vector`, `ptrEq`,
   `ptrAddrUnsafe` and `ShareCommon`. Typed Vx needs a typed replacement for each one (#4518).
1. Most of Mathlib is `noncomputable` or proofs. The target is the computable parts of `Init`,
   `Std` and `Batteries`, and a small chosen set of Mathlib programs.

#### Lean semantics

1. `UInt*` shifts take the amount modulo the width: `1 <<< 65 == 2`. A Vx shift by the width or
   more is LLVM poison (#4335). So `prim.vx` masks the amount itself.
1. `Float.toUInt64` and the other float-to-integer conversions saturate. NaN and negative values
   give 0, and a value that is too large gives the maximum. A Vx cast out of range is poison
   (#4336).
1. Lean has `Int8` to `Int64` and `ISize`. Their `/` rounds toward zero, `x / 0 == 0`,
   `MIN / -1 == MIN` and `MIN % -1 == 0`. In Vx, `MIN / -1` and `MIN % -1` stop the program.
1. `Int` `/` and `%` are `Int.ediv` and `Int.emod`, which round the Euclidean way. `Int` division
   by zero gives 0, and `a % 0 == a`.
1. `IO α` is `EIO IO.Error α`, which is `EST IO.Error IO.RealWorld α`. At the mono phase, the
   world is an `lcVoid` parameter. The plan called the result `EStateM.Result`.
1. Lean builds a closed term on its first use (`lean_obj_once`) and marks it persistent. It does
   not build it at module start. Simple ground terms are static data. `SimpleGroundExpr` is an
   impure pass, so mono code does not show it.

#### Vx

1. The index and the length of a `Vec`, a `String` and a slice are `i32`. A collection holds at
   most 2^31 - 1 elements. So `vxlc` converts a `u64` index to `i32` with a range check.
1. A `const` holds only a number, a `bool` or a table of number literals. Vx has no lifetimes,
   so it has no `'static`. A string constant goes in `LeanGlobals`.
1. A pattern has no `mut`, and Vx has no `::<`. Write `Some(b) => { let mut x = b; ... }` and
   `ListCons<A> { ... }`.
1. `Vec`, `String`, `Box` and `HashMap` have no `Clone`, and Vx has no derive. `vxlc` generates
   each clone.
1. Heap memory is libc `malloc` and `free`. Vx has no size-class allocator.
1. vxc checks function bodies in parallel only with `-j N`. The MLIR is the same for `-j 1`,
   `-j 4` and `-j 16`. So sorted declarations make diffs easier, but determinism does not need
   them.
1. `std` already has `Box`, `Arc`, `Vec`, a UTF-8 `String`, `HashMap`, `HashSet`, `std::bigint`
   (`BigInt` with 32-bit limbs), atomics, `Mutex`, channels, `oneshot`, `std::fs`, `std::io`,
   `std::env` and `std::time`. Build `lean_core` on them.
1. The clock, `spawn` and `println!` need no right from `Root`.

#### The test runner

1. `lean --run` runs Lean's interpreter, not its C backend. Compile with `lean -c` and
   `leanc -O3 -DNDEBUG`, or build a Lake executable. Without `-DNDEBUG`, a failed C assert waits
   for input. Set `LEAN_BACKTRACE=0`, because a backtrace holds addresses.
1. `vxc --run` gives the exit status 1 for any result that is not 0. Build a program with `-c` to
   compare exit codes.
1. vxc compiles with `-O0` by default, and deep recursion then overflows the stack. Pass `-O2`.

#### Facts about Lean's compiler

1. `Init` has 658 `@[extern]` uses (618 distinct names), and `Std` has 101 more. The plan said
   about 180.
1. `reduceArity` removes unused parameters (`f._redArg`). It has nothing to do with currying.
1. In the base and mono phases, `pullInstances` comes before `simp`, `eagerLambdaLifting` before
   `specialize`, and `reduceArity` before `lambdaLifting`.
1. At the mono phase, use `hasTrivialStructure?`. `hasTrivialImpureStructure?` is for impure code.
1. Lean cites "Counting Immutable Beans" (Ullrich and de Moura, 2019), not Perceus. There is no
   `LCNF.RC` module. This document keeps "Perceus" as a short name for the passes.
1. The libuv bindings are in `Std` (78 `lean_uv_*` symbols), not in `Init` or Lake.

#### Numbers that disagree

The milestone table adds up to 10,200 lines, but the text says about 9,500. The prelude is 2,000
to 3,100 lines, depending on the paragraph. Part 1 says full Lean is a project of more than 6
months, and Part 2 says 3 to 4 months. The percentages (95%+, 80%, ~90%, 85%+, 98%, 25-40%, ~2%)
have no source. Do not use them as acceptance criteria. #4505 gives the estimate to use.

### Findings of the second review

A second, independent review checked the corrected plan. It found that the corrections and the
milestone tasks still disagreed, and that some designs were not complete. Each point is now part
of Part 4.

1. Section 3.3 emitted Vx generics, and section 4.2 needed a monomorphic program. Section 3.3 now
   specifies the specialization pass, and the generated code has no generics.
1. A closure can capture a closure of its own type, for example in `compose f g`. Then its enum
   contains itself, and has no finite size. Section 4.2 now puts such captures behind `Shared`.
1. Taking the cell earlier is not enough for reuse. The fields must move out of the cell, or the
   tail stays shared. Section 3.2 now specifies an allocation token, as Lean's `ExpandResetReuse`
   does.
1. A Vx `assume` must be inside an `unsafe` block (E5002, `src/hir/check/pointer_facts.rs`). So it
   cannot go in the generated code, which `--no-trusted-code` checks.
1. Lean builds a closed term on its first use. Building every closed term at the start can loop
   forever on a term that the program never uses. Section 5.1 now makes them lazy.
1. With one worker, a job that waits for its child job stops the pool. A `oneshot` gives its value
   once, but Lean's `Task.get` can run many times. Section 5.4 now handles both.
1. The table of section 5.3 sent `%` through the helper for `/`. Lean has two helpers
   (`lean_uint64_div` and `lean_uint64_mod` in `lean.h`): `7 % 0 == 7`.

### Decisions

The owner of #4505 made these decisions on 2026-12-02.

1. **`vxlc` makes the whole program monomorphic (#4511).** The generated Vx has no type
   parameters. A type that `vxlc` cannot infer becomes `DynVal` (section 3.3).
1. **Every index is checked (#4510).** A read that Lean proved in range keeps its bounds check.
   The generated code holds no `unsafe` code and no `assume` (section 5.2).
1. **Every count of `Shared<T>` is atomic, first (#4510, #4517).** Then `Shared<T>` is truly
   `Send`, and vxc's race check means what it says. Measure the cost before you change it. Biased
   reference counting (Choi, Shull and Torrellas, PACT 2018) is the next step if the cost is too
   high. Lean's switch of a count at run time (`mark_mt`) would need an `unsafe impl Send` that
   states a false fact.
1. **One link step builds the program (#4519).** A closure enum depends on the whole program. So
   the Lake facet of each module only writes its mono code, and one link step generates all the
   Vx. `vxlc` gives up separate compilation, as MLton and Roc do (section 6.4, M6).

One more design follows from the reviews, not from a decision of the owner:

5. **Each Lean task is its own Vx task (#4517).** A spawner in `main` starts them. A fixed pool,
   and a waiting worker that runs other jobs on its own stack, both deadlock (section 5.4). The
   result stays in a cell, so `Task.get` can run many times.

### Findings of the third review

A third review checked Part 4. Each point is now part of it.

1. Not every mono function has a base-phase signature. `reduceArity` makes `f._redArg`, and the
   mono phase lifts lambdas, after `saveBase`. Section 3.3 now says where each signature comes
   from, and the M2 study checks it.
1. `DynVal` was an opaque box, so erased code could not build, read or match the values in it.
   Section 3.4 now gives each such type an erased form, and conversions at the boundary. `DynVal`
   is a generated enum, so it needs no `unsafe` cast.
1. A waiting worker that runs other jobs on its own stack can deadlock, even when the jobs depend
   on each other without a cycle. The review showed this in a small model. Section 5.4 now gives
   each Lean task its own Vx task.
1. A join point can read values of the function around it. Section 4.3 now passes those values to
   the helper, by `&` or by value.

______________________________________________________________________

## Part 1: Initial Feasibility & Architectural Trade-Offs

> **History.** Parts 1 to 3 record the first discussion. Part 4 is the specification. Where they
> disagree, Part 4 is correct.

> **Prompt:** *How difficult is it to write a transpiler from Lean to Vx? Only to run on CPU to begin with.*

Targeting **CPU-only** removes the hardest Vx-specific problem—mapping Lean definitions onto multi-device memory hierarchies and cross-device data movement. A program for the CPU needs no `--machine` file: plain `vxc` compiles it. Even on a single CPU memory space, however, the engineering difficulty spans an order of magnitude depending on **where you tap into Lean 4's compiler pipeline** and **whether you allow linking against Lean's C runtime (`libleanrt`) or require safe, zero-dependency Vx**.

| Transpiler Architecture | Difficulty | Estimated Effort | Supported Lean Surface | Core Bottleneck |
|---|---|---|---|---|
| **1. Post-LCNF $\\to$ `unsafe` Vx + `libleanrt` FFI** | **Low–Moderate** | ~1.5k–3k LoC in Lean (2–4 weeks) | ~95%+ of executable Lean 4 | Lowering join points (`jp`/`jmp`) without `goto`; wrapping `static inline` helpers from `lean.h` |
| **2. "Systems Lean" Subset $\\to$ Safe Native Vx** | **Moderate–High** | ~5k–10k LoC (2–3 months) | First-order specs, fixed-width scalars/arrays, non-aliasing ADTs | Enforcing linear ownership (rejecting shared heap `inc`); threading `IO` capabilities |
| **3. Full Idiomatic Lean $\\to$ Safe Runtime-Free Vx** | **Very High** | Research-scale project (6+ months) | Arbitrary currying, persistent ADTs, unbounded `Nat`, higher-order `IO` | Reconciling dynamic reference counting and curried closures with static ownership and strict signatures |

### Why Hooking Into Lean's Compiler IR Is Non-Negotiable

Writing a standalone parser and typechecker for Lean 4 surface syntax—or attempting to transpile raw kernel `Expr` terms—is prohibitively hard because Lean relies heavily on hygienic macros, user tactics, universe polymorphism, and typeclass synthesis.

Instead, you write the transpiler **inside Lean 4 itself** as an alternate backend pass over LCNF (`Lean.Compiler.LCNF`). By the end of the `mono` and `impure` compiler phases, Lean has already solved the hardest front-end problems:

- **Complete proof and dependent-type erasure:** Every `Prop` proof term, universe level, and dependent type index is erased to a zero-size marker (`lcErased`).
- **Lambda lifting and specialization:** Typeclasses are specialized where statically known, and local closures are lifted into top-level functions with explicit partial-application (`pap`) records.
- **Scalar unboxing:** Known `UInt8`, `UInt32`, `UInt64`, `USize`, and `Float` values are unboxed, while polymorphic values use a uniform pointer representation.
- **Borrow inference and explicit memory ops:** Lean infers borrowed parameters (`@&`) and runs Perceus to emit explicit `inc`, `dec`, `reset`, and `reuse` instructions.

Lean's own production C backend (`src/Lean/Compiler/LCNF/EmitC.lean`) is roughly **1,200 lines of Lean**. Because Vx has a clean, unambiguous target grammar with no overloading or implicit conversions, emitting `unsafe` CPU Vx that calls `libleanrt` via `extern` C declarations is comparable in size—provided you add a small C shim file to expose the `static inline` functions in `lean.h` as linkable symbols.

### Five Impedance Mismatches When Targeting Safe, Idiomatic Vx

If your goal is not merely linking `libleanrt`, but emitting **safe, zero-runtime Vx** checked by `vxc`'s ownership, borrow, and capability rules, five concrete mismatches drive the complexity:

- **Dynamic Reference Counting vs. Static Affine Ownership:** Lean permits unrestricted functional aliasing (`let y := x; f x y`) and checks reference counts *at runtime* (`lean_is_exclusive`) to decide whether `reset`/`reuse` mutates a constructor in place or allocates fresh heap memory. Safe Vx enforces ownership and borrow exclusivity *at compile time*. Lean's inferred `@&` parameters map cleanly to immutable Vx borrows, and linear `reset`/`reuse` pairs map to mutable ownership—but any remaining `inc` on a heap object forces either an $O(N)$ deep clone or an `unsafe`-backed reference-counted smart pointer in Vx.
- **Curried `pap` Closures vs. Signature-as-Contract:** Lean curries functions by default, representing partial applications uniformly as heap-allocated `lean_closure_object` nodes dispatched dynamically via `lean_apply_n`. In Vx, a function signature is the whole contract visible to callers so function bodies can typecheck in parallel. Supporting higher-order Lean without `libleanrt` requires generating explicit environment structs and defunctionalized dispatch tables, or restricting input programs to fully saturated first-order calls.
- **Ambient `IO` Monad vs. Explicit Root Capabilities:** Safe Vx adopts the Pony/Austral capability model where `File::open` and network calls require explicit capability tokens passed down from `main`. Fortunately, Lean represents `IO` $\\alpha$ internally as a state function over a phantom `IO.RealWorld` token. Rather than erasing `RealWorld` like `EmitC` does, a transpiler can replace `RealWorld` with a concrete Vx capability carrier struct threaded explicitly through every translated `IO` function signature.
- **Join Points (`jp`/`jmp`) and Tail Calls:** `LCNF` lowers pattern-match merges and tail-recursive loops into parameterized join points and jumps, which `EmitC` translates directly into C labels and `goto`. Emitting structured Vx requires a small control-flow structuring pass: self-tail-recursion becomes a `while` loop updating mutable loop variables, non-recursive join points become local blocks or helper functions, and mutual tail recursion requires either guaranteed tail-call elimination in the backend or a trampoline loop.
- **Arbitrary-Precision `Nat` and Proof-Erased Indexing:** Idiomatic Lean defaults to unbounded `Nat` (tagged pointer promoting to GMP bignums) and erases bounds proofs on `Array.uget` into raw pointer reads. Vx uses fixed-width integers with defined overflow. Supporting `Nat` requires shipping a bignum library, whereas restricting specs to `UInt32`/`UInt64`/`USize`/`ByteArray`/`Array` lowers directly to native Vx types. For verified indexing (`a[i]'h`), Lean's kernel proof justifies emitting an isolated `unsafe` unchecked read in Vx—letting Vx's trust-audit flag catalog every Lean-verified assumption explicitly.

### Practical Roadmap for a First CPU Prototype

1. **Target a "Systems Lean" subset first (`EmitVx.lean`):** Hook into `LCNF` right after `mono` and borrow inference. Support fixed-width scalars, structs, non-recursive enums, and `ByteArray`/`Array` for the CPU (plain `vxc`, no `--machine`). Have the transpiler emit a hard diagnostic whenever `LCNF` introduces a heap `inc` (forcing the Lean author to use linear ownership or explicit `.clone()`) or an unsaturated `pap` closure.
1. **Map Lean's `@&` and `reset`/`reuse` directly to Vx ownership:** Translate `@&` parameters to Vx borrows, owned parameters to moves, and uniquely owned `Array.set` / constructor updates into in-place Vx mutation. This yields formally verified Lean algorithms that compile to zero-allocation, `libleanrt`-free safe Vx.
1. **Add an optional `libleanrt` fallback lane later:** If you eventually need general inductive trees (`List`, `RBNode`) or higher-order combinators for control-plane logic, isolate `lean_object` pointers behind an opaque wrapper module using `extern` C bindings so verified hot loops stay in pure safe Vx.

### 5-Stage Lowering Pipeline Comparison (FFI vs. Zero-Runtime Subset)

| Pipeline Stage | Compiler Module | Path A: Runtime-Backed FFI (`libleanrt`) | Path B: Safe Zero-Runtime Subset ("Systems Lean") |
|---|---|---|---|
| **1. Kernel Elaborated `Expr`** | `Lean.Elab` / Kernel | Handled 100% by Lean 4; zero custom parser or dependent typechecker needed | Handled 100% by Lean 4; zero custom parser or dependent typechecker needed |
| **2. LCNF `Mono` Phase** | `Lean.Compiler.LCNF.Mono` | Erases `Prop` proofs to `lcErased`; unboxes `UInt64`, `USize`, `Float`; keeps polymorphic types as `obj` pointers | Same erasure/unboxing; enforces fixed-width scalars, structs, and flat arrays; rejects unbounded `Nat` and `pap` |
| **3. LCNF `Impure` & Perceus** | `Lean.Compiler.LCNF.Simp` / `RC` | Maps `inc` and `dec` directly to runtime `libleanrt` RC calls (Low effort) | Maps `@&` to Vx immutable borrows, linear `reset`/`reuse` to in-place mutation, and rejects implicit heap aliasing (High effort) |
| **4. CFG & Effect Lowering** | Custom Pass in `EmitVx.lean` | Eliminates `jp`/`jmp` via structured loops; delegates `IO` to `extern` C wrappers | Eliminates `jp`/`jmp` via structured loops; threads explicit Vx capability struct in place of `IO.RealWorld` |
| **5. CPU Vx Emission** | `EmitVx.lean` $\\to$ `vxc` | ~1.5k–3k LoC; emits `unsafe` Vx calling C shims over `lean.h` (~95% coverage) | ~5k–10k LoC; emits safe, ownership-checked, zero-dependency Vx with isolated `unsafe` only for kernel-proved array reads |

> **Key insight:** Lean 4's `@&` borrow inference and in-place `reset`/`reuse` analysis do 80% of the static uniqueness work needed for safe Vx—meaning a "Systems Lean" subset that forbids implicit `inc` heap sharing lets you compile formally proved Lean functions directly into zero-allocation, runtime-free Vx.

______________________________________________________________________

## Part 2: Scaling to Full Idiomatic Lean $\\to$ Safe Runtime-Free Vx

> **Prompt:** *I'd do a full Full Idiomatic Lean $\\to$ Safe Runtime-Free Vx. As this is more scalable.*

Going straight for full idiomatic Lean to safe, runtime-free Vx is the right architectural call if you want the entire Lean ecosystem—standard library data structures, Mathlib algorithms, higher-order combinators, and verified tactics—to compile natively rather than fracturing Lean into a restricted DSL.

The crucial insight that makes this tractable instead of a multi-year moonshot is distinguishing between **"no external C runtime (`libleanrt`)"** and **"trying to prove every persistent functional graph is statically single-owner."** You do not need to force persistent functional sharing through a static borrow-checker error; instead, you compile Lean's erased object model and Perceus reference counting into a **self-contained, ~2,500-line Vx prelude (`lean_core.vx`)** where every safe construct stays 100% safe Vx, and the three irreducible runtime primitives (`Shared<T>` refcount, COW `Array<T>`, and tagged `Nat`) encapsulate minimal, audited `unsafe` blocks behind safe value/borrow APIs.

### 1. Where You Must Tap Into Lean's LCNF Pipeline

In Lean 4's modernized `LCNF` backend, hooking in at the very end (`ToImpure` / `EmitC`) is **too late** for safe Vx: by `impure`, Lean has erased all heap types into untyped `lean_object*` (`obj` / `tagged`), flattened ADTs into raw byte-offset projections (`proj_i` / `set x[i]`), and committed to raw untyped memory reuse. `vxc` cannot typecheck raw untyped slot mutation as safe code.

Instead, you fork the pipeline right after **`LCNF.Mono`** (monomorphization + lambda lifting) and port Lean's **`InferBorrow`** and **`ExplicitRC`** analyses to the **typed** level before object erasure. Lean runs them only on `.impure` code, so they cannot run unchanged on typed mono-phase code:

1. **Preserve Algebraic Types + Polymorphism:** Where Lean's `Mono` pass leaves unresolved polymorphic parameters as erased `lcErased` ($\\blacksquare$) pointers (uniformly boxed), you have two scalable choices:
   - **Whole-program monomorphization in `vxc`:** Emit generic Vx functions `fn map<A, B>(...)` wherever Lean erased a `Type` parameter to $\\blacksquare$, letting `vxc`'s parallel generic instantiation specialize concrete layouts and eliminate boxing entirely.
   - **Fallback `AnyBox` enum (Vx has no trait objects):** Only for genuinely existential types or recursive polymorphic containers where monomorphization does not terminate, wrap values in a safe heap-allocated `Shared<Erased>` handle.
1. **Keep Constructor Types Intact for Reuse:** Instead of untyped `reset`/`reuse` across arbitrary constructors of matching byte size (which requires `unsafe` pointer casts), restrict safe in-place reuse to **same-constructor updates** (which covers ~90% of `List.map`, `RBNode` rebalancing, and state updates) and emit safe mutable field reassignment when uniqueness holds.

### 2. Solving the Six Core Subsystems Without `libleanrt`

To compile 100% of pure and `IO` Lean without linking a single line of C, your transpiler + pure-Vx prelude (`lean_core.vx`) needs six concrete mechanisms:

| Idiomatic Lean Feature | Why `EmitC` Needs `libleanrt` | Safe, Runtime-Free Vx Lowering |
|---|---|---|
| **Persistent ADTs & Aliasing** (`List`, `Tree`, shared bindings) | Intrusive `m_rc` header on `lean_object*` with `lean_inc`/`lean_dec` and `Task`-aware atomic promotion | **`Shared<T>` / `Unique<T>` dual representation:** Unaliased values stay value/unique-owned; any LCNF `inc` transitions to `Shared<T>` with `clone_or_unwrap(x) -> Unique<T> \| T` replacing runtime `lean_is_exclusive` |
| **Higher-Order Currying & partial applications** (`pap` in the impure phase) | Heap-allocated `lean_closure_object` with dynamic arity counter and C varargs dispatch (`lean_apply_n`) | **Typed Closure Defunctionalization** (a Vx closure that captures a variable cannot leave its function, #847): Per function signature `(A, B) -> C`, generate a safe `enum Fn_AB_C` carrying captured environments as typed struct variants; saturated calls remain direct static calls (`LCNF.ReduceArity` already eliminates ~85%+ of currying) |
| **Join Points (`jp`/`jmp`) & Mutual Tail Calls** | C labels + `goto` inside functions; C compiler `musttail` / stack growth | **Structured CFG Reconstruction:** Self-recursive `jp` lowers to `loop` with mutable state bindings; forward DAG join points become hoisted local helpers or a state `enum` (Vx has no labelled blocks and no `break` with a value); mutual tail recursion lowers to a local state-machine `enum` loop |
| **Copy-on-Write `Array` $\\alpha$ & `ByteArray`** | `lean_array_uget` / `lean_ensure_exclusive_array` | **Pure-Vx `CowArray<T>`:** Backed by `Shared<Buffer<T>>`. `Array.set` calls `.into_mut()`, mutating in place in $O(1)$ when `refcount == 1` or cloning the backing slice when aliased. Kernel bounds proofs (`h : i < a.size`) map to a single audited `unsafe_get_verified` intrinsic |
| **Unbounded `Nat` & `Int`** | Tagged 63-bit pointer (`lean_box`) spilling to C GMP `mpz_t` on overflow | **63-bit Small-Nat + Pure-Vx Limb Vec:** `struct Nat(u64)` using LSB tag for $0 \\le n < 2^{63}$ (branch-predicted fast path in 2 CPU instructions) and an index/handle or `Shared<Slice<u64>>` fallback for multi-limb arithmetic written in pure Vx |
| **Ambient `IO`, `ST`, & `Task` Concurrency** | Ambient C syscalls + `lean_io_mk_world()` + C++ `lean::task_manager` threadpool | **Capability Threading + Vx Scheduler:** Replace Lean's erased `IO.RealWorld` token with the rights of `root: Root`, threaded from `main`; `ST` $s\\ \\alpha$ lowers to region-local mutable Vx references (`&mut Region`); `Task` $\\alpha$ lowers to a ~400-line pure-Vx pool of worker tasks that `main` starts (Vx tasks are scoped, #1860) |

### 3. Two Subtle Semantic Traps in "Full Lean"

When scaling from toy programs to all of `Init`, `Std`, and `Mathlib`, two non-obvious Lean runtime behaviors will bite unless designed in on day one:

#### A. Single-Threaded vs. Atomic Reference Counts ($m\_{\\text{rc}} > 0$ vs $m\_{\\text{rc}} < 0$)

One reason Lean 4 is faster than Swift or Rust's `Arc<T>` on AST traversals is that **Lean heap objects start with non-atomic reference counts**. Only when an object crosses into `Task.spawn` / `IO.asTask` does Lean walk its reachable subgraph (`lean_mark_mt`) and flip its RC header negative so subsequent `inc`/`dec` use atomic `fetch_add`.

- **In Safe Vx:** If you naively lower every `inc` to an atomic `Arc<T>`, compiler/symbolic workloads (like Lean's own elaborator or SAT/SMT proof checkers) will pay a **25–40% L1 atomic RMW penalty**. Your `lean_core.vx` `Shared<T>` should preserve Lean's split. Vx has no `Rc<T>`, and the `Arc<T>` of `std` always counts with atomic operations. So `lean_core` writes `Shared<T>` itself, with the same signed RC header inside its tiny audited kernel.

#### B. Module Initialization & Closed Term Extraction (`ExtractClosed`)

Lean's `LCNF.ExtractClosed` pass hoists constant heap allocations (lookup tables, static strings, precomputed `Nat` constants, ground arrays) into module-level `initialize` functions or static data marked *persistent* (immortal RC = 0, never freed).

- **In Safe Vx:** Safe Vx forbids mutable global state without capability synchronization. Scalar ground terms should compile straight into Vx `const` items (zero RC traffic). A Vx `const` holds only a number, a `bool` or a table of number literals, and Vx has no `'static`. So strings and heap ground terms go in the globals struct. Lean's `SimpleGroundExpr` is an impure pass, so mono code does not show it. Meanwhile, dynamic `builtin_initialize` expressions must be collected into a deterministic `init_world(&mut InitCap) -> StaticGlobals` struct constructed at startup in `main` and passed by immutable borrow (`&StaticGlobals`) alongside the rights of `root: Root`. Note: `getMonoDecl?` gives each function before `extractClosed` runs. So the closed terms are still inside the functions that `vxlc` reads, and `vxlc` must extract them itself.

### 4. What You Still Cannot Compile (and Shouldn't Try)

Even in a "Full Idiomatic Lean" transpiler, ~2% of the Lean ecosystem consists of `@[extern "c_symbol"]` bindings in `Init`/`Lake` that point directly to C functions expecting `lean_object*` ABI layouts (e.g., libuv bindings or C FFI wrappers).

- For `Init` primitives (`UInt64.*`, `Float.*`, `String.utf8*`, `Array.*`, `IO.FS.*`), you **intercept `@[extern]` table entries by name** in the transpiler and wire them directly to your pure-Vx `lean_core.vx` intrinsics.
- Third-party Lean packages that link external C libraries via `@[extern]` will naturally require matching Vx `extern` FFI adapters.

### 5. Realistic Scope & Architecture Breakdown

Building the full-language, runtime-free CPU compiler cleanly separates into four bounded engineering deliverables:

1. **`lean_core.vx` Prelude (~2,000–3,000 LoC of Vx):** `Shared<T>`, `CowArray<T>`, UTF-8 `String` + `Substring`, tagged `Nat`/`Int` with multi-limb arithmetic, filesystem/stdio wrappers that take the rights of `Root`, and a basic `Task` pool. Only `Shared<T>`'s refcount cell and `CowArray<T>`'s verified unchecked indexing touch `unsafe` (~150 LoC total, formally auditable).
1. **Typed LCNF Fork + Monomorphization Bridge (~2,500 LoC in Lean 4):** Tapping `LCNF` post-`Mono`, recovering generic type parameters where $\\blacksquare$ erasure occurred so `vxc` can monomorphize unboxed layouts, and porting `InferBorrow` + `ExplicitRC` to run over typed constructors.
1. **Structured Control Flow + Closure Defunctionalizer (~1,500 LoC in Lean 4):** Reconstructing `loop`s, local helpers and state enums from `jp`/`jmp` (Vx has no `goto` and no labelled blocks) and emitting typed closure dispatch enums for partial applications.
1. **Intrinsic Intercept Table (~1,500 LoC in Lean 4):** Mapping the ~180 `@[extern]` primitives in `Init` (`Nat`, `String`, `Array`, `ByteArray`, `Float`, `ST`, `IO`) onto `lean_core.vx` functions and threading the rights of `Root` + `&StaticGlobals` through impure call graphs.

Total footprint is roughly **7.5k–8.5k lines of compiler + prelude code**—about 3–4 months of focused systems work—and the payoff is huge: Lean's `InferBorrow` (`@&`) turns read-only traversals into zero-cost Vx borrows, `vxc` monomorphization unboxes polymorphic containers that even Lean's own C backend boxes, and same-constructor `reset`/`reuse` mutates uniquely owned structures in place without a single C runtime dependency.

______________________________________________________________________

## Part 3: Detailed Lines-of-Code (LoC) Breakdown

> **Prompt:** *so approximately how many LoC it'll be in total?*

Expect roughly **9,000 to 11,500 LoC** for a production-ready toolchain covering all of pure Lean, `Init`/`Std` data structures, `Task` concurrency, synchronous `IO`, Lake build integration, and differential tests—or **11,000 to 15,000 LoC** if you also implement async networking (`Std.Async`) and self-hosting compiler serialization.

Within that budget, the **core transpiler and runtime prelude** account for **7,600 to 9,300 LoC** (with **less than 200 LoC** of audited `unsafe` Vx), because you reuse 100% of Lean's front-end elaborator and `LCNF.Mono`, and port its borrow inference and Perceus RC analysis, on one side, and `vxc`'s generic instantiation and CPU codegen on the other.

### 1. Lean-Side Compiler Backend (`EmitVx` in Lean 4): ~5,200 – 6,200 LoC

| Component | Est. LoC | What Lives Here |
|---|---|---|
| **Typed LCNF Bridge & Perceus Lowering** | 1,700 – 2,000 | Forking post-`Mono` before untyped `obj` erasure; recovering generic type parameters for `vxc`; mapping `@&` borrows, `inc`/`dec`, and same-constructor `reset`/`reuse` |
| **CFG Structurer (`jp`/`jmp` & Tail Calls)** | 750 – 950 | Lowering forward DAG join points to local helpers or state enums, self-tail jumps to `while` loops, and mutual tail recursion to local state-machine `enum` loops |
| **Closure Defunctionalizer (partial applications)** | 650 – 850 | Collecting higher-order function signatures and emitting typed `Fn_*` capture enums + partial-application dispatchers |
| **Module Init & Capability Threading** | 600 – 750 | Lowering ground constants to static read-only Vx data, collecting dynamic `initialize` blocks into `StaticGlobals`, and threading the rights of `Root` |
| **`@[extern]` Intercepts & Vx Emitter** | 1,500 – 1,650 | Intercepting ~180 `Init` `@[extern]` symbols and pretty-printing valid Vx source (for comparison, Lean's flat `EmitC.lean` alone is ~1,200 LoC) |

### 2. Pure-Vx Runtime Prelude (`lean_core.vx` in Vx): ~2,400 – 3,100 LoC

This replaces Lean's C++ `libleanrt` (`object.cpp`, `thread.cpp`, `io.cpp`, and bignums) with zero C dependencies:

| Component | Est. LoC | What Lives Here |
|---|---|---|
| **`Shared<T>`, `Unique<T>`, & `Thunk<T>`** | 350 – 450 | Non-atomic single-threaded RC fast path + `mark_mt` atomic promotion on thread escape; `unwrap_or_clone` for in-place reuse (~100 LoC `unsafe`) |
| **`CowArray<T>`, `ByteArray`, & `String`** | 550 – 700 | Copy-on-write buffers, UTF-8 codepoint/substring views, and proof-erased unchecked indexing (~50 LoC `unsafe`) |
| **Tagged `Nat` & `Int` Bignums** | 650 – 850 | 63-bit LSB-tagged immediate fast path + pure-Vx multi-limb `u64` arithmetic (Karatsuba/schoolbook multiply, Knuth Algorithm D division, radix formatting) |
| **Capability-Scoped Sync `IO` & `ST`** | 450 – 550 | File streams (`IO.FS.Stream`) that take the rights of `Root`, stdio, env/process args, clocks, and scoped `ST.Ref` mutable cells |
| **`Task` & `Promise` Scheduler** | 400 – 550 | Pure-Vx work-stealing threadpool, task dependency graphs, and `Promise` synchronization tokens |

### 3. Build Tooling & Optional Ecosystem Extensions: ~1,500 – 5,700 LoC

- **Lake Build Facet & Differential Test Harness (1,500 – 2,200 LoC — Required):** A custom Lake facet (`lake build :vx`) that walks module dependency graphs, invokes plain `vxc` (a CPU program needs no `--machine`), and runs Lean's compiler test suite side-by-side against `EmitC` to verify bit-identical outputs.
- **`Std.Async` I/O Reactor (1,200 – 2,300 LoC — Optional):** Lean wires `Std.Async` timers, DNS, and TCP/UDP sockets to C++ `libuv` bindings under `src/runtime/uv/*`. Pure Lean, Mathlib, and CLI tools never link this, so you only need a pure-Vx `kqueue`/`epoll` layer here if compiling async network services.
- **Self-Hosting `.olean` Region Compactor (700 – 1,200 LoC — Optional):** Replaces `src/runtime/compact.cpp`. Only needed if you want to compile **the `lean` compiler binary itself** into Vx and mmap precompiled `.olean` module headers at startup.

| Target Milestone | Total LoC | `unsafe` Vx Surface |
|---|---|---|
| **Core Compiler + `lean_core.vx` Prelude** | **7,600 – 9,300** | Less than 200 LoC |
| **Shippable Toolchain (+ Lake Driver & Test Suite)** | **9,100 – 11,500** | Less than 200 LoC |
| **100% Self-Hosting Lean (+ `Std.Async` & `.olean` Loader)** | **11,000 – 15,000** | ~300 – 450 LoC (OS syscalls + mmap) |

______________________________________________________________________

## Part 4: Specification and Implementation Plan

> **Prompt:** *ok make a detailed report on this plus make a plan at the end. as detailed as possible such that I can use AI to do this full project*

This part is the specification of `vxlc`. Parts 1 to 3 record the discussion that led to it, and
some of their facts are wrong. If Parts 1 to 3 disagree with Part 4, Part 4 is correct. The
Corrections section at the start of the document says what changed, and why. An agent that works
on `vxlc` reads Part 4 and the issue of its step (#4505). It does not read Parts 1 to 3.

The issues of the steps were written before the reviews of this plan, and some of them still
describe an older design. If an issue disagrees with Part 4, Part 4 is correct. A comment on each
such issue lists the differences.

`vxlc` is a Lean 4 program in `frontends/lean/`. It reads each function of a Lean program at the
end of Lean's mono phase. It writes safe Vx source for the whole program, and `vxc` compiles that
source for the CPU. `vxlc` calls `vxc` itself, so `vxlc Main.lean -o main` builds the program in
one command. `vxlc --emit-vx` stops after the Vx source. The program does not link Lean's C runtime. It still links libc and the Vx
runtime library, as every Vx program does. A Vx runtime, `lean_core`, replaces Lean's C runtime.
Only its small package `lean_trusted` holds `unsafe` code.

______________________________________________________________________

### Section 1: Rules for Generated Vx

Every agent that generates Vx obeys these rules. They are where Vx differs from Rust and C.

1. **Forbidden constructs.** Vx has no `static` items, no `union`, no inline assembly, and no
   `#[...]` attributes. A `const` holds only a number, a `bool` or a table of number literals
   (E3044). Vx has no lifetimes, so it has no `'static`.
1. **Signatures are complete contracts.** Every function writes the types of all its parameters
   and its return type (`-> void`, or `-> !` for code that does not return). vxc checks each body
   against the signatures of the functions it calls.
1. **No implicit conversions.** Integer and float widths never change implicitly. Every
   conversion uses `as`, or a helper of `prim.vx` where `as` would give poison.
1. **`USize` is `u64`.** Vx `usize` arithmetic stops the program on overflow. Lean's `USize`
   wraps. So Lean `USize` becomes Vx `u64`. The index and the length of a `Vec`, a `String` and a
   slice are `i32`. So an index converts from `u64` to `i32` with a range check, only where the
   code indexes.
1. **`u128`.** `u128` multiplication works (`tests/backend/pass/print_128_bit_integers.vx`), but
   `core::num` has no methods for `u128` yet. #4514 checks the product of two large `u64` values
   before `nat.vx` uses it.
1. **Rights for I/O.** `main` takes `root: Root`. Its fields are the rights `files`, `network`,
   `env`, `processes`, `stdin`, `stdout` and `stderr` (`stdlib/std/root.vx`). `File::open` takes
   `&Files`. The clock, `spawn` and `println!` need no right.
1. **Structured control flow only.** Vx has no `goto`, no labelled loops or blocks, no `break`
   with a value and no guaranteed tail calls. A plain `break` or `continue` acts on the innermost
   loop only. Generated code uses `loop`, `while`, `break`, `continue`, `match` and helper
   functions.
1. **Closures and tasks stay in their scope.** A Vx closure that captures a variable cannot leave
   the function that made it (#847), and Vx has no trait objects. So Lean closures become enums
   (section 4.2). A Vx `spawn` must be inside a `tasks` block (E3056), and a task handle cannot be
   stored, returned or passed (E3057). So each Lean task runs as a Vx task that a spawner in
   `main` starts (section 5.4).
1. **No generics in generated code.** `vxlc` makes the whole program monomorphic (section 3.3).
   The generated Vx has no type parameters. The runtime `lean_core` can have them.
1. **No `Clone` to rely on.** `Vec`, `String`, `Box` and `HashMap` have no `Clone`, and Vx has no
   derive. `vxlc` generates each clone that a copy needs.

______________________________________________________________________

### Section 2: The Pipeline

#### 2.1 Where `vxlc` Reads Lean's Code

Lean's LCNF compiler has three phases: `base`, `mono` and `impure`. `vxlc` reads each function at
the end of the mono phase.

- **The impure phase is too late.** `ToImpure` erases every heap type to untyped `obj`, `tobj`,
  `tagged` and `lcVoid`. A field read becomes a raw slot read. vxc cannot check such code as safe.
- **The mono phase has what `vxlc` needs.** Lean erased proofs and types to `◾` (`lcErased`),
  and specialized the type classes. `lambdaLifting` made each lambda a top-level function, so no
  `Code.fun` is left. `reduceArity` removed unused parameters (`f._redArg`). The types of
  constructors are still there.
- **How to read it.** Call `getMonoDecl?` from a Lean file that is not a `module`. A `module`
  importer gets opaque bodies. A `@[cpass]` installer does not work: it never runs on `Init` or
  `Std`, because the toolchain compiled them already. An `@[extern]` function has no code body.
  Section 5.3 replaces it.
- **What the mono phase does not have.** `extractClosed` runs after `saveMono`, so the closed
  terms are still inside the functions. The mono phase has no `LetValue.pap`, `fap`, `reset` or
  `reuse`, and no `Code.inc` or `Code.dec`. They exist only in the impure phase. A partial
  application is a `LetValue.const` with fewer arguments than the function takes. A call of a
  closure is a `LetValue.fvar`. At the mono phase, `@&` holds only what the user wrote.
- **What `vxlc` must port.** Lean's `ResetReuse`, `InferBorrow` and `ExplicitRC` work on
  `.impure` code only. `vxlc` cannot run them on typed mono code. It ports them.

#### 2.2 The Passes, in Order

`vxlc` works on the whole program at once. A program that has several modules goes through one
link step (section 6.4, M6).

```text
Lean 4 frontend + kernel
        |
        v
LCNF base phase  (pullInstances, simp, eagerLambdaLifting, specialize, ...)
        |
        v
LCNF mono phase  (toMono, reduceArity, lambdaLifting, cse, saveMono)
        |
        +--> Lean: extractClosed -> ToImpure -> ... -> EmitC   (the reference for the test runner)
        |
        v  vxlc reads every reachable function with getMonoDecl?
  [1  Load:          collect the functions that main and each initialize reach, Init and Std included]
  [2  Specialize:    infer concrete types; one copy of each function per type; DynVal fallback]
  [3  Closures:      one concrete enum per function type; break layout cycles with Shared]
  [4  Closed terms:  extract them; each becomes a lazy field of LeanGlobals]
  [5  ResetReuse:    same-constructor reuse, with an allocation token]
  [6  InferBorrow:   borrowed parameters (with PropagateBorrow)]
  [7  ExplicitRC:    clone_ref and core::mem::drop at Lean's inc and dec points]
  [8  Control flow:  join points and tail calls become loops]
  [9  Effects:       pass globals, io and the task spawner to the functions that need them]
  [10 Print:         VxAST -> Vx source -> vx-format -> vxc]
```

Passes 5, 6 and 7 run in Lean's order (`Passes.lean`). Pass 3 runs before them, so that a
closure value gets reference counts like a constructor value.

______________________________________________________________________

### Section 3: Types, Layout and Specialization

#### 3.1 How Each Lean Type Becomes a Vx Type

| Lean type at the mono phase | Vx type | Rule |
|---|---|---|
| `UInt8`, `UInt16`, `UInt32`, `UInt64` | `u8`, `u16`, `u32`, `u64` | `+`, `-` and `*` wrap. Division and shifts go through `prim.vx`. |
| `USize` | `u64` | Wraps. Convert to `i32` with a range check only at an index. |
| `Int8`, `Int16`, `Int32`, `Int64`, `ISize` | `i8`, `i16`, `i32`, `i64`, `i64` | `/` rounds toward zero. `x / 0 == 0`, `MIN / -1 == MIN` and `MIN % -1 == 0` go through helpers. |
| `Float`, `Float32` | `f64`, `f32` | Float-to-integer conversions go through helpers that saturate. |
| `Bool`, `Char` | `bool`, `u32` | |
| `Unit`, `PUnit`, proofs, types (`◾`) | no parameter, or a `void` return | |
| A trivial structure | the type of its one field | `toMonoType` already unwraps it (`hasTrivialStructure?`). |
| An enum with no fields in any constructor | a Vx `enum` | No reference count. |
| A structure or inductive with no recursion | a Vx `struct` or `enum` | A value, not on the heap. |
| A recursive inductive (`List`, `RBNode`) | an `enum` whose recursive variants hold `Shared<...>` | A constructor with no fields allocates nothing. |
| `Nat`, `Int` | `enum Nat`, `enum Int` | Section 5.3 and #4514. |
| `Array α`, `ByteArray`, `String` | `CowArray<T>`, `ByteBuf`, `LeanStr` | Copy on write, through `Shared`. |
| A closure | a generated closure enum | Section 4.2. |
| `lcAny` that pass 2 cannot resolve | `DynVal` | Sections 3.3 and 3.4. |

To find the recursive types, `vxlc` builds a graph of the types after passes 2 and 3. It includes
the generated closure enums. It finds the cycles with Tarjan's algorithm. Each type in a cycle
holds its recursive fields through `Shared`, so that each Vx type has a finite size.

#### 3.2 In-Place Reuse with an Allocation Token

A recursive Lean value is a Vx `enum` whose variants hold a `Shared` cell:

<!-- vx-doctest: skip (a sketch of generated code: Shared comes from lean_trusted) -->

```vx
struct ListCons_u64 {
    head: u64,
    tail: List_u64,
}

enum List_u64 {
    Nil,
    Cons(Shared<ListCons_u64>),
}
```

Lean's `reset` and `reuse` let a function change a cell in place when no other reference to it
exists. Lean's `ExpandResetReuse` shows the exact rules. `vxlc` follows them with two types from
`lean_trusted`:

- `Shared::take_unique(s: Shared<T>) -> Result<(T, Token<T>), Shared<T>>`. When the count is 1,
  it moves the value out of the cell. It returns the value and a `Token<T>`, which owns the empty
  cell. When the count is more than 1, it gives `s` back unchanged.
- `Token<T>` owns memory for one `T`, and holds no value. `Token::fill(t, v) -> Shared<T>` puts a
  new value in it with a count of 1. When the code drops a `Token`, the drop frees its memory and
  drops no value.

`vxlc` generates reuse in three steps:

1. **At Lean's `reset`**, right after the last use of the old value `xs`: call `take_unique(xs)`.
   - `Ok((v, t))`: move every field out of `v`. The fields that the code uses become local
     values, with no clone. Drop the fields that the code does not use, with `core::mem::drop`.
     Keep `t`.
   - `Err(s)`: clone each field that the code uses from `s` with `clone_ref`. Then drop `s`, which
     lowers its count by one. No token exists on this path.
1. **Between `reset` and `reuse`**, the fields are owned values. So the tail of a list is unique
   during the recursive call, if the list was unique.
1. **At Lean's `reuse`**: if a token exists, `Token::fill` it with the new value. If not, allocate
   with `Shared::new`. If a path leaves the function before it reaches `reuse`, drop the token on
   that path.

The token exists only on the path where the count was 1. So the generated code carries it as an
`Option<Token<T>>`, or `vxlc` duplicates the code after `reset` into two paths, as Lean does with
its join points `resetjp` and `reusejp`.

Lean reuses any cell of the same size. `vxlc` reuses a cell only for the same constructor, because
`Token<T>` is typed. This still covers red-black trees, whose rebalancing reuses node cells as
node cells. In the other cases, `vxlc` drops the old cell and allocates a new one.

#### 3.3 Specialization: Making the Whole Program Monomorphic

Pass 2 gives every value a concrete type. Then it makes one copy of each function for each list
of concrete types that the program uses. The generated Vx has no type parameters.

**What the mono phase keeps.** `toMonoType` (`LCNF/MonoTypes.lean`) keeps the type arguments of a
concrete type: a `List UInt64` in a caller stays `List UInt64`. Inside a polymorphic function, it
replaces each type variable with `lcAny`. So `List.map` at the mono phase takes a `List lcAny`, and
its body does not say which `lcAny` is which type variable.

**Where a signature with type variables comes from.** Not every mono function has one. The mono
phase makes new functions after `saveBase`, so they have no base-phase declaration. `vxlc` gets a
signature for each function in one of three ways:

1. **A function with a base-phase declaration** (`getBaseDecl?`), or a constant with a kernel
   type: that type has the type variables.
1. **`f._redArg`**, which `reduceArity` makes during the mono phase (`LCNF/ReduceArity.lean`).
   `reduceArity` saves `f` as a wrapper whose body is `let r := f._redArg <kept params>; return r`.
   `vxlc` reads the mask of kept parameters from that body. The signature of `f._redArg` is the
   signature of `f` without the removed parameters. When `f` used no parameter, `f._redArg` takes
   one `void` parameter instead.
1. **A function with no base-phase declaration**, such as a lambda that the mono phase lifted
   (`f._lam_N`). `vxlc` infers its signature from its body, as step 3 below does for a body. It
   gives each `lcAny` in its mono signature a new type variable, and generalizes the variables
   that stay free. A lifted lambda is used only in the body of its parent. So `vxlc` infers the
   parent and its lifted lambdas together. Functions without a base declaration that call each
   other are inferred together, one strongly connected group at a time.

**Inference.** `vxlc` infers the types in a body by first-order unification.

1. Start from the roots: `main`, each `initialize` block and each closed term. Their types are
   concrete.
1. To specialize a function `f` at a call, unify the signature of `f` with the concrete types of
   the arguments and of the result at the call. This gives each type variable of `f` a concrete
   type.
1. In the body of `f`, give each local value a type variable for its unknown type. Each call, each
   constructor, each projection and each `cases` gives an equation, from the signature of the
   callee, or the base-phase type of the constructor or the inductive type. Solve the equations
   by unification.
1. Each call in the solved body asks for a specialization of its callee. Put the request on a
   work list. Each pair of a function and a list of concrete types is made once.
1. Name each copy from the Lean name and its types, the same way every time. Sort the output by
   that name.

**When inference fails.** A value whose type has no solution, or whose type depends on a value,
gets the type `DynVal` (section 3.4). Examples are a dependent `n`-tuple whose type erases to
`Nat → ◾`, and an interpreter over a universe of types.

**Termination.** Polymorphic recursion can ask for an unlimited number of copies. For example,
`f` at `List α` can call `f` at `List (List α)`. `vxlc` stops at a fixed nesting depth of types,
and at a fixed number of copies of one function. Past either limit, the type argument becomes
`DynVal`, and `f` gets one more copy at `DynVal`. Inside that copy, a deeper call again asks for
`f` at `DynVal`, so the work list ends. #4511 sets the limits and tests them.

**A check before M2 starts.** The inference rules above are the plan. #4511 starts with a short
study on `Init` and `Std`, written in the issue before the code. The study reports two things.

- **Correctness.** For each `f._redArg`, the signature from the mask must agree with the signature
  that inference gives from its body. For each lifted lambda, inference must give one consistent
  type at every use. A disagreement is a bug in `vxlc`, not a case for `DynVal`, so `vxlc` stops
  with an error there.
- **Coverage.** How many functions get a concrete type by these rules, and how many need `DynVal`.

If the count of `DynVal` is high, #4511 also tries the other input: specialize the base-phase code
(`getBaseDecl?`), where the type variables are explicit, and then lower it as the mono phase does.

**What M3 gets.** After pass 2, every value has a concrete Vx type or `DynVal`. No `lcAny` is
left. Passes 3 to 10 work on this typed form (`IR/TypedLCNF.lean`).

#### 3.4 The Erased Form: `DynVal`

Some code works on values whose type `vxlc` does not know (section 3.3). That code must still
build values, read their fields and match on them. So `DynVal` is not an opaque box. It holds each
value in an **erased form** that such code can use.

**The erased form of a type.** `vxlc` builds the whole program at once, so it knows every type
that reaches a `DynVal`. For each such inductive type `I`, it generates an erased instance `I_dyn`.
`I_dyn` has the constructors of `I`. A field whose type uses a type variable, or an erased type, has
the type `DynVal`. A closure in erased code is a `ClosureDyn`, whose arguments and result are
`DynVal`. Then `DynVal` is a closed, generated enum:

<!-- vx-doctest: skip (a sketch of generated code: the _dyn types are generated per program) -->

```vx
enum DynVal {
    Erased,
    U64(u64),
    F64(f64),
    List(Shared<List_dyn>),
    Prod(Shared<Prod_dyn>),
    Nat(Nat),
    Str(LeanStr),
    Array(CowArray<DynVal>),
    Fn(ClosureDyn),
}
```

This needs no `unsafe` code and no type numbers: the variant names the type.

**Erased code.** A function copy at `DynVal` (section 3.3) works on erased forms.

- A constructor of `I` builds an `I_dyn` and wraps it in its `DynVal` variant.
- A projection or a `cases` on a `DynVal` whose Lean type is `I` matches the variant of `I`, and
  works on the `I_dyn` inside. LCNF names the type in each projection (`proj I i x`) and each
  `cases`, so `vxlc` always knows which variant to expect. Any other variant is a bug in `vxlc`,
  and the generated code stops the program there.
- A call of a closure in erased code calls `apply_dyn`.

**Conversions at the boundary.** Where concrete code passes a value to erased code, or takes one
back, `vxlc` generates a conversion for that concrete type.

- `to_dyn_T` turns a `T` into a `DynVal`. A scalar goes into its variant. An inductive value is
  converted field by field into its `I_dyn` form. For example, a `List_u64` becomes a `List_dyn`
  whose elements are `DynVal::U64`. A concrete closure `Closure1_A_R` goes into a `ClosureDyn`
  variant `FromConcrete_A_R`, whose `apply_dyn` converts the argument from `DynVal`, calls the
  closure, and converts the result to `DynVal`.
- `from_dyn_T` does the reverse, and checks each variant on the way. A `ClosureDyn` that goes back
  to `A -> R` goes into a variant `FromDyn` of `Closure1_A_R`, which converts in the other
  direction.
- Inside erased code, a value that is already an erased form only gets wrapped in its variant. So
  the conversions of the termination rule above cost nothing extra past the first one.

**The cost.** A conversion of a container copies the whole value: O(n). The copy shares nothing
with the original, so `ptrEq` on it and in-place reuse of it see a new value. Lean's results do
not depend on sharing, except through `ptrEq` and `ptrAddrUnsafe` (section 5.3). So the limits of
section 3.3 must be high enough that conversions are rare. #4511 counts the conversions on the
corpus.

______________________________________________________________________

### Section 4: Ownership, Closures and Control Flow

#### 4.1 Borrowed Parameters and Reference Counts

Pass 6 ports Lean's `InferBorrow` and `PropagateBorrow`. Pass 7 ports `ExplicitRC`.

- **Scalars** (`u8` to `u64`, `i8` to `i64`, `f32`, `f64`, `bool`, enums with no fields) go by
  value. `inc` and `dec` do nothing for them.
- **A borrowed parameter** (`@& x : T`) becomes `x: &T`. A projection gives a borrow of the field.
  If a call needs an owned `T`, pass 7 inserts `x.clone_ref()`.
- **An owned parameter** (`x : T`) becomes `x: T`, and Vx moves it.
  - A value used k times gets k - 1 calls of `clone_ref()` and one move.
  - When no later code uses an owned value, pass 7 drops it with `core::mem::drop`, before the
    branch or the tail call. No `drop` comes after a tail call.
- **Tail calls stay tail calls.** When a tail call passes an owned value, the parameter must be
  owned too.

**`vxlc` does not rely on the drop points that Vx chooses.** Vx drops a value whose type
implements `Drop` at the end of its block (`docs/lang/semantics.md` section 2.6). That is too late
for reuse: the count of a dead value stays above 1 until the block ends. So pass 7 writes
`core::mem::drop(x)` at each place where Lean has `dec x`, and `x.clone_ref()` at each `inc x`.
Then the counts of `Shared<T>` match the counts in Lean.

#### 4.2 Closures Become Enums

A Lean closure becomes a value of a generated enum. Pass 3 runs after pass 2, so every closure
type is concrete. This is lambda set specialization (Brandon et al., PLDI 2023), as Roc does it.

- For each concrete function type `A -> R` that the program uses, pass 3 generates an enum
  `clo_A_to_R`, such as `clo_UInt64_to_UInt64`. Each variant names one top-level function and
  holds the arguments that the partial application captured. Do not name a generated enum
  `Closure1`, because `core::ops::Closure1` exists.
- `apply_<enum>(f, a)` matches on the variant. When one argument is missing, it calls the
  function. When more are missing, it returns the next variant, which holds one more captured
  argument. `make_<enum>_<variant>` builds a variant.
- A call with k arguments chains k calls of `apply`.
- A closure over a `DynVal` type is a value of `clo_DynVal_to_DynVal`. The caller converts the
  argument to `DynVal`, and the result back.
- A partial application of an operation that Lean writes in C, such as `UInt64.add 5`, names a
  generated function that calls the operation with all its arguments. Lean turns a constructor
  with too few arguments into a lambda, so `vxlc` never sees one.
- `vxlc` cannot translate a call with more arguments than its function takes, such as `f a b`
  where `f` takes `a` and returns a closure. It stops with an error that says so. Lean
  eta-expands such an `f` to take `b` too, so no test program has such a call yet.
- The variants of each enum depend on the whole program. So pass 3 runs once per program, at the
  link step. It sorts the variants by Lean name.

A generic `enum Closure1<A, R>` does not work. Its variants capture values whose types use other
type variables, which needs existential types (Pottier and Gauthier, POPL 2004). Vx has none. A
test of such an enum compiled for `<u64, u64>` and failed with E3003 and E3002 for `<i64, i64>`.

**A closure can hold a closure of its own type.** Example: `compose f g` of type
`UInt64 → UInt64` captures `f` and `g`, which have the same type. Then a variant of
`clo_UInt64_to_UInt64` holds a `clo_UInt64_to_UInt64`. A program that composes functions in a loop
makes such chains as long as it likes. So a variant whose captured values can hold its own enum,
directly or through other types and closure enums, holds them in a `Shared` struct. A test builds
a chain of 100,000 composed functions, and calls it.

#### 4.3 Join Points and Tail Calls Become Loops

At the mono phase after `lambdaLifting`, `LCNF.Code` has seven constructs: `let`, `jp`, `jmp`,
`cases`, `return`, `unreach` and `fun`. No `fun` is left. A `jmp j args` always ends a block:
control never comes back after it. Pass 8 removes every `jp` and `jmp` with four rules.

1. **A function that calls itself in tail position.** Copy the parameters into `let mut`
   variables, and wrap the body in a `loop`. A tail call computes all the new arguments first,
   then assigns them, then continues the loop. A parameter that every tail call passes back
   unchanged stays a plain parameter.
1. **A join point that does not lead to a tail call.** Make it a helper function. Lean's
   simplifier already copies a join point that one place jumps to into that place
   (`shouldInlineLocal`), so `vxlc` never sees one. A join point can read the parameters
   and the locals of the function around it, not only its own arguments. For example, `jp j y`
   can return `x + y`, where `x` is a parameter of the function. Lean's
   `extendJoinPointContext` does not make every join point closed. So the helper takes the join
   point's arguments and also each free variable of its body:
   - A free variable that the body consumes (moves, or drops at Lean's `dec`) goes by value. Each
     place that jumps still owns it at that point, because passes 6 and 7 ran before this pass.
   - Every other free variable goes by `&`.
1. **Join points that lead to a tail call.** A Lean join point never jumps to itself or to a later
   join point, so a cycle always goes through a tail call. Turn the function into a `loop` over a
   `match` on a state enum. Each join point that leads to a tail call gets a variant, which holds
   its arguments and the variables of the function that it reads.
1. **Top-level functions that tail-call each other**, such as `isEven` and `isOdd`. Lean turns
   only self tail calls into loops, and compiled Lean overflowed the stack at 10^8. Vx does not
   guarantee tail calls either. So merge each strongly connected group into one function with a
   `loop` over a state enum. The old functions stay as short wrappers that call the merged one.

A `continue` inside an inner loop acts on that inner loop. So a tail call inside an inner loop
sets a state or a flag instead.

<!-- vx-doctest: skip (a sketch of generated code: its statements are not in a function) -->

```vx
enum JpState_f {
    Entry,
    JpA(u64, u64),
    JpB(u64),
    Done(u64),
}

let mut state: JpState_f = JpState_f::Entry;
loop {
    match state {
        JpState_f::Entry => { /* sets state to JpA(...) or Done(r) */ },
        JpState_f::JpA(x, y) => { /* body of join point A */ },
        JpState_f::JpB(x) => { /* body of join point B */ },
        JpState_f::Done(res) => { return res; },
    }
}
```

______________________________________________________________________

### Section 5: The Runtime and the Program's Context

#### 5.1 Module Constants and IO

Vx has no `static` items. So pass 9 passes two context values to the functions that need them,
directly or through a call. It finds those functions by reachability over the call graph.

**`globals: &LeanGlobals`.** Pass 4 extracts the closed terms, as Lean's `extractClosed` does.

- A closed term that is a number or a `bool` becomes a typed Vx `const`.
- Every other closed term becomes a **lazy** field of `struct LeanGlobals`. Lean builds a closed
  term on its first use (`lean_obj_once`), not at the start. A closed term in a branch that never
  runs can loop forever or use all the memory, so `vxlc` must not build it early.
  - The field is a `Lazy<T>` from `lean_core`, built on `std::sync::Mutex<Option<T>>`. The first
    read computes the value and stores it. Every later read gives a `clone_ref` of the stored
    value. Tasks can share `LeanGlobals`, so each read takes the lock, and only one task computes
    the value.
  - The value has `rc == 0`, so it is never freed.
- The result of an `initialize` block is a field that `main` fills at the start, in the order of
  the modules, as Lean does.

**`io: &LeanIo`.** `IO α` is `EIO IO.Error α`, which is `EST IO.Error IO.RealWorld α`
(`Init/System/IO.lean`). At the mono phase, the world is an `lcVoid` parameter. Pass 9 replaces it
with `io: &LeanIo`, which holds the rights from `Root` that the program uses.

- It is `&`, not `&mut`, because a `&mut` could not go to two tasks at once. `File::open` takes
  `&Files`. But `Stdin::read*`, `Stdout::write_all` and `Stderr::write_all` take `&mut`
  (`stdlib/std/io.vx`). So `LeanIo` holds each of the three streams in a `std::sync::Mutex`, and
  `lean_core/io.vx` locks the stream for each read or write.
- The type `IO α` does not say which right a function uses. So `LeanIo` holds all of them.
- The result of an `EST` step, a value or an `IO.Error`, becomes
  `enum IoResult<T> { Ok(T), Err(IoError) }`.

**`main`.** Lean's `main` can take `List String` or not, and can return `IO Unit` or
`IO UInt32`. Each form becomes `fn main(root: Root, args: Vec<String>) -> i32`.

#### 5.2 The Trusted Package `lean_trusted`

Vx's trust audit has two flags. `vxc --audit` lists what the compiler trusts without a proof.
`--no-trusted-code NAME` refuses `unsafe` code in a package that `--package NAME=DIR` gives. So
`lean_trusted`, the rest of `lean_core` and the generated code are three packages. CI compiles
the generated code and `lean_core` with `--no-trusted-code`. **The generated code holds no
`unsafe` code.** The budget for `lean_trusted` is less than 200 lines.

- **`Shared<T>` and `Token<T>`.** A heap cell `{ rc: i64, val: T }` on `std::alloc` and
  `core::ptr`. Vx has no `Rc`. `std`'s `Arc<T>` has `try_unwrap`, but it frees the cell, so it
  cannot keep a `Token`.
  - **Every count is atomic.** Then `Shared<T>` is truly `Send` and `Sync` when `T` is, and
    vxc's race check means what it says. This costs atomic operations in code that uses one task.
    Measure the cost on the corpus before you change it. Biased reference counting (Choi, Shull
    and Torrellas, PACT 2018) is the next step, if the cost is too high.
  - `rc == 0` marks a value that is never freed: `clone_ref` and drop do nothing.
  - Operations: `new`, `clone_ref`, drop, `take_unique`, `Token::fill`, and drop of a `Token`
    (section 3.2).
- **`SliceBuf<T>`.** A buffer with `get(i: u64) -> &T` and `into_mut`.
  - **Every index is checked.** A read that Lean proved in range (`Array.uget`, `a[i]'h`) still
    checks the bound. A Lean proof does not make an unchecked read safe: `sorry`, a false axiom or
    `implemented_by` with an `unsafe def` reach Lean's unchecked read with a false bound. A Vx
    `assume` or a call of an `unsafe fn` would put `unsafe` code in the generated package.
  - `into_mut` copies the buffer when other references to it exist.
- **An allocation counter**, for the tests of #4512 and #4515.

An `impl` of a trait on a `core` or `std` type must be `extern impl` (E3066), and `--audit` lists
it as trusted code. So the conversions such as `u64` to `DynVal` are free functions. `vxlc`
generates them with `DynVal` for each program (section 3.4), so `lean_core` has none.

#### 5.3 Lean's `@[extern]` Functions

Lean writes many functions of `Init` in C, and marks them `@[extern "lean_..."]`. The table
`Extern/InitTable.lean` maps each one to a `lean_core` function by its C name. A name with no row
stops `vxlc` with an error that names the symbol and its caller.

The review of #4302 counted 658 `@[extern]` uses in `Init` (618 distinct names) and 101 in `Std`,
on Lean 4.36. The large families are `uint`/`usize` (125), `int8` to `int64`/`isize` (125),
`string`/`char`/`substring` (76), `float` (66), libm (52) and `io` (46). #4518 counts them again
on v4.35.0. The 78 `lean_uv_*` symbols in `Std` are libuv, and they are out of scope (#4505).

`@[extern]` is not the only escape. Lean's library also uses `@[implemented_by]` with `unsafe`
definitions that rely on one memory layout for all objects. Examples: `Array.modifyM` is
`implemented_by Array.modifyMUnsafe`, code casts `Array` to `Vector` with `unsafeCast`, and
`ptrEq`, `ptrAddrUnsafe` and `ShareCommon` use pointer identity. In typed Vx these do not
type-check. So the table also gives each such target a typed Vx version.

| Family | Module | Lean's rule |
|---|---|---|
| `lean_nat_*` | `lean_core/nat.vx` | `a - b == 0` when `b > a`. `a / 0 == 0` and `a % 0 == a`. Build on `std::bigint` where it fits. |
| `lean_int_*` | `lean_core/int.vx` | `/` and `%` are `Int.ediv` and `Int.emod` (Euclidean). `a / 0 == 0` and `a % 0 == a`. `Int.tdiv`, `Int.fdiv` and the others each round their own way. |
| `lean_uint*`, `lean_usize_*` | `lean_core/prim.vx` | `a / 0 == 0` and `a % 0 == a` (`lean.h`: `lean_uint64_div`, `lean_uint64_mod`). A shift takes the amount modulo the width: `1 <<< 65 == 2`. |
| `lean_int8_*` to `lean_int64_*`, `lean_isize_*` | `lean_core/prim.vx` | `/` rounds toward zero. `a / 0 == 0`, `MIN / -1 == MIN` and `MIN % -1 == 0`. |
| `lean_float_*`, libm | `lean_core/prim.vx` | A conversion to an integer saturates. For an unsigned type, NaN and negative values give 0. A value that is too large gives the maximum. |
| `lean_array_*`, `lean_mk_empty_array*`, `lean_copy_expand_array` | `lean_core/array.vx` | Copy on write. `a[i]!` out of range prints Lean's message and returns the default value. |
| `lean_sarray_*`, `lean_float_array_*` | `lean_core/sarray.vx` | Packed `u8` and `f64` buffers, copy on write. |
| `lean_string_*`, `lean_char_*` | `lean_core/string.vx` | UTF-8. `String.Pos` counts bytes. |
| `lean_st_ref_*` | `lean_core/st.vx` | A mutable cell. An `IO.Ref` that tasks share needs a lock. |
| `lean_io_prim_*` | `lean_core/io.vx` | Takes `io: &LeanIo`. |
| `lean_task_*`, `lean_io_promise_*` | `lean_core/task.vx` | Section 5.4. |

**Division and remainder are two helpers.** `x / 0 == 0` and `x % 0 == x`. For example,
`7 / 0 == 0`, `7 % 0 == 7` and `7 % 3 == 1`. A Vx `/` or `%` by zero stops the program, and a Vx
shift by the width or more is LLVM poison (#4335). A Vx float-to-integer cast out of range is
poison too (#4336). So every one of these operations goes through a helper.

**`panic!` does not stop the program.** Lean's `panic!` prints a message to stderr and returns
the default value, and the program goes on. Never lower it to a Vx `panic`.

#### 5.4 Tasks

A Lean `Task` can outlive the function that made it, and a program can keep, return or store it.
A Vx task cannot do these things (E3056, E3057). So `lean_core` gives each Lean task its own Vx
task, which a spawner in `main` starts.

- **The spawner.** `main` opens one `tasks` block. In it, the Lean program runs as one task, and
  the spawner runs a loop. The loop receives requests from a channel, and spawns one Vx task for
  each request. `std::sync::jobs` already spawns inside a loop in a `tasks` block
  (`stdlib/std/sync/jobs.vx`). A request is a closure enum value (section 4.2).
- **A Lean task is a Vx task.** `Task.spawn f` sends `f` to the spawner and returns a `Task<T>`. So
  each Lean task has its own stack. A task that waits blocks only itself. No job ever runs on
  the stack of another job, so a wait cannot hide the task that would end it.
- **Why not a pool of workers.** A fixed pool deadlocks when every worker waits for a job that no
  worker is free to run. A waiting worker that runs other jobs on its own stack also deadlocks.
  For example, a parent queues a job that waits for a promise, then queues a child, and waits for
  the child. The waiting parent runs the promise job, which runs the child. The child ends, but the
  parent cannot go on to resolve the promise, because the promise job is above it on the stack.
  Lean avoids this by adding workers while a task waits (`src/runtime/object.cpp`). A Vx task for
  each Lean task gives the same result.
- **The result.** A `Task<T>` holds a shared cell for the result. The task writes it once and
  wakes every task that waits on it. **`Task.get` gives a `clone_ref` of the result, as many times
  as the program calls it**, as Lean does. A `oneshot` does not fit, because its `recv` takes the
  value out.
- **Threads.** With `VX_TASK_RUNTIME=shared`, Vx runs many tasks on a few threads. #4517 checks
  that a task that waits on the result cell does not hold a thread there, and decides how a
  generated program selects this runtime.
- **The end of the program.** When the Lean program's task ends, it closes the request channel,
  and the spawner's loop ends. Then the `tasks` block waits for the tasks that still run. #4517
  checks what Lean does with such tasks when `main` returns, and matches it.
- `Task.map`, `Task.bind`, `IO.asTask` and `IO.Promise` use the same spawner and the same cell.
- Pass 9 passes the spawner's channel to the functions that start tasks, as it passes `io`.
- Every count is atomic (section 5.2), so no count changes when a value goes to another task.
- **The cost.** A Vx task for each Lean task costs more than a job in a pool. Measure it on the
  corpus.

______________________________________________________________________

### Section 6: Implementation Plan

The plan has nine milestones, M0 to M6 with M1 and M4 in two parts. The estimates in the table add
up to about 10,200 lines. #4505 gives the estimate for the whole project: 9,000 to 11,500 lines.
Each milestone has its own files, and the test runner checks it against Lean's C backend.

#### 6.1 Layout in This Repository

The code lives in this repository, in `frontends/lean/`, as a second frontend of Vx (#4505). The
Vx frontend in `src/` reads Vx source. The Lean frontend reads a Lean program and writes Vx
source, and `vxc` compiles that source. #4507 sets up this layout:

```text
frontends/lean/
|-- AGENTS.md                        # Rules for this frontend (section 6.2); agents/AGENTS.md still applies
|-- lakefile.toml                    # The Lake package vxlc (M6 may change it to lakefile.lean)
|-- lean-toolchain                   # leanprover/lean4:v4.35.0, the pin of formal/memory_model/lean
|-- Main.lean                        # The command `vxlc`
|-- FixtureMain.lean                 # `vxlc-fixture`: builds a syntax tree written by hand, until M1A'
|-- SyntaxSamplesMain.lean           # Prints a sample of each syntax tree node, for syntax_check.py
|-- Vxlc/
|   |-- Cli.lean                     # The command line
|   |-- Build.lean                   # Writes the Vx, runs vx-format and vxc, and links the program
|   |-- Fixtures.lean                # The syntax trees written by hand
|   |-- SyntaxSamples.lean           # The samples for syntax_check.py
|   |-- IR/
|   |   |-- TypedLCNF.lean           # Mono code with concrete types, borrows, counts and reuse
|   |   +-- VxAST.lean               # A syntax tree for the Vx that vxlc generates
|   |-- Passes/
|   |   |-- Specialize.lean          # Pass 2: type inference, one copy per type, DynVal fallback
|   |   |-- Closures.lean            # Pass 3: closure enums, layout cycles
|   |   |-- ClosedTerms.lean         # Pass 4: closed terms as lazy fields of LeanGlobals
|   |   |-- TypedResetReuse.lean     # Pass 5: same-constructor reuse with a Token
|   |   |-- TypedBorrow.lean         # Pass 6: InferBorrow and PropagateBorrow
|   |   |-- TypedRC.lean             # Pass 7: clone_ref and core::mem::drop
|   |   |-- StructureCFG.lean        # Pass 8: join points and tail calls become loops
|   |   +-- Effects.lean             # Pass 9: globals, io and the task spawner
|   |-- Extern/
|   |   +-- InitTable.lean           # Section 5.3: @[extern] and implemented_by targets
|   +-- Emit/
|       +-- PrintVx.lean             # Pass 10: prints VxAST as Vx source
|-- runtime/
|   |-- lean_trusted/                # The ONLY Vx package with unsafe code: Shared, Token, SliceBuf
|   +-- lean_core/                   # The rest of the runtime, in safe Vx
|       |-- prim.vx                  # Division, remainder, shifts and float conversions with Lean's rules
|       |-- nat.vx                   # enum Nat
|       |-- int.vx                   # enum Int
|       |-- array.vx                 # CowArray<T>
|       |-- sarray.vx                # ByteBuf, FloatBuf
|       |-- string.vx                # LeanStr, Substring, Char
|       |-- st.vx                    # ST.Ref and IO.Ref
|       |-- globals.vx               # Lazy<T>
|       |-- io.vx                    # LeanIo: stdio, files, environment, command line, clock
|       +-- task.vx                  # Task<T>, Promise<T> and the spawner
+-- tests/
    |-- diff_runner.py               # Compares each program built by Lean's C backend and by vxlc
    |-- syntax_check.py              # Checks that vxc parses each sample of the syntax tree
    +-- corpus/
        |-- m0_runner/
        |-- m1_scalars/
        |-- m2_adts_generics/
        |-- m3_perceus_closures/
        |-- m4_nat_strings/
        +-- m5_io_tasks/
```

#### 6.2 Rules for `frontends/lean/AGENTS.md`

Put these rules in `frontends/lean/AGENTS.md` before an agent starts. Do not repeat the rules of
`agents/AGENTS.md` there. Section 1 has the rules for generated Vx.

1. **Build Vx only through the syntax tree.** `PrintVx.lean` prints `VxAST.lean`. Never join
   strings to make Vx. Then `vxlc` cannot generate syntax that Vx does not have.
1. **Trusted code only in `lean_trusted`.** CI compiles the generated code and `lean_core` with
   `--no-trusted-code NAME`. It checks with `vxc --audit` that trusted code is only in
   `lean_trusted`. The generated code never holds `unsafe` code, `assume` or a call of an
   `unsafe fn`.
1. **Lean's answers, not Vx traps.** `USize` is `u64`, and an index converts to `i32` with a range
   check. `x / 0 == 0` and `x % 0 == x`, through two separate helpers. A `UInt*` shift takes the
   amount modulo the width (`1 <<< 65 == 2`). Signed division gives `MIN / -1 == MIN` and
   `MIN % -1 == 0`. `Int` `/` and `%` are Euclidean. Float-to-integer conversions saturate, and
   NaN gives 0. `Nat` subtraction stops at zero (`3 - 5 == 0`). `panic!` prints a message and
   returns the default value, and the program goes on. Never lower it to a Vx `panic`.
1. **Check `u128` before you use it.** #4514 checks the product of two large `u64` values against
   Lean before `nat.vx` uses `u128`.
1. **The test runner decides.** No task is complete until `frontends/lean/tests/diff_runner.py`,
   run with the Python of `venv`, passes on the corpus of the milestone.
   - It builds each test with Lean's C backend: `lean -c` and `leanc -O3 -DNDEBUG`, or a Lake
     executable, with `LEAN_BACKTRACE=0`. `lean --run` is Lean's interpreter, so it is not the
     reference.
   - It builds each test with `vxlc -O2`, which calls `vxc`, and runs the program. It does not
     use `vxc --run`, which gives the exit status 1 for any result that is not 0.
   - It compares stdout, stderr and the exit code.
   - A test with no Lean reference runs only the Vx program, and compares with a file. M1A' adds
     this mode to the runner, for the `isEven` and `isOdd` test.
1. **The same input gives the same output.** Sort the generated declarations, closure variants
   and `LeanGlobals` fields by the mangled Lean name. vxc already gives the same MLIR for `-j 1`,
   `-j 4` and `-j 16`. Sorting keeps the generated Vx the same, so that diffs stay small.

#### 6.3 Milestones

| Milestone | Scope | Issue | Files | Est. lines | Order |
|---|---|---|---|---|---|
| **M0** | Package, `VxAST`, printer, test runner, CI | #4507 | `lakefile.toml`, `VxAST.lean`, `PrintVx.lean`, `diff_runner.py` | ~900 | First |
| **M1A** | Load mono code, scalars, plain structures and enums | #4508 | `Main.lean`, `TypedLCNF.lean` | ~900 | After M0 |
| **M1A'** | Join points and tail calls | #4509 | `StructureCFG.lean` | ~500 | After M1A |
| **M1B** | `lean_trusted` and `prim.vx` | #4510 | `runtime/lean_trusted/`, `prim.vx` | ~550 | After M0 |
| **M2** | Specialization, recursive types, `DynVal` | #4511 | `Specialize.lean`, layout in `PrintVx.lean` | ~1,100 | After M1A, M1A' and M1B |
| **M3A** | Reuse, borrows and reference counts | #4512 | `TypedResetReuse.lean`, `TypedBorrow.lean`, `TypedRC.lean` | ~1,300 | After M2 |
| **M3B** | Closures | #4513 | `Closures.lean` | ~800 | After M2, beside M3A |
| **M4A** | `Nat` and `Int` | #4514 | `nat.vx`, `int.vx` | ~850 | After M0 |
| **M4B** | `Array`, `ByteArray`, `String`, `ST.Ref` | #4515 | `array.vx`, `sarray.vx`, `string.vx`, `st.vx` | ~850 | After M1B |
| **M5A** | Closed terms, `initialize`, IO | #4516 | `ClosedTerms.lean`, `Effects.lean`, `globals.vx`, `io.vx` | ~1,000 | After M3A, M3B, M4A and M4B |
| **M5B** | Tasks | #4517 | `task.vx` | ~750 | After M5A |
| **M5C** | The `@[extern]` table | #4518 | `InitTable.lean` | grows | Rows with each runtime step |
| **M6** | Lake build and Lean's compiler tests | #4519 | Lake facet, tests | ~700 | Last |

#### 6.4 Tasks and Gates per Milestone

##### M0: Package, Syntax Tree and Test Runner (#4507)

- **Task:** Make the Lake package `vxlc` in `frontends/lean/`. Write `IR/VxAST.lean`, a syntax tree
  for the Vx that `vxlc` generates, and `Emit/PrintVx.lean`, which prints it. `Build.lean` runs
  `vx-format` and `vxc`. Write `tests/diff_runner.py` as rule 5 of section 6.2 says. Add the CI workflow.
- **Gate:** A hand-built syntax tree for an iterative Fibonacci on `u64` prints as Vx, compiles,
  and gives the same output as the Lean program in the runner. A Vx program that prints a
  different number makes the runner fail.

##### M1A: Scalars, Structures and Enums (#4508)

- **Task:** Load every function that the program reaches with `getMonoDecl?` (section 2.1).
  Translate scalars, plain structures and enums by section 3.1. `cases` becomes `match`, and a
  projection becomes a field read. Stop with an error that names the Lean function for anything
  not covered yet.
- **Gate:** About 30 tests in `m1_scalars/` pass the runner. They cover `UInt*` arithmetic that
  wraps, division and remainder by zero, `MIN / -1`, shifts by the width or more, float
  conversions of NaN, negative and large values, `USize` hashes that overflow, `Bool`, `Float`,
  structures and enums.

##### M1A': Join Points and Tail Calls (#4509)

- **Task:** Section 4.3.
- **Gate:** `isEven` and `isOdd` run 10^7 times with a fixed stack, at `-O0` and at `-O2`. This
  test runs only the Vx program, because Lean itself overflows the stack. Each other rule has a
  test that passes the runner. A test checks the parallel assignment with a loop that swaps two
  parameters (`f b a`). A test has a join point that two places jump to, and whose body reads a
  heap value of the function around it. It runs once where the body consumes that value and once
  where it only reads it.

##### M1B: `lean_trusted` and `prim.vx` (#4510)

- **Task:** Section 5.2: `Shared<T>` with atomic counts, `Token<T>`, `SliceBuf<T>` with checked
  reads, and the allocation counter. Section 5.3: the helpers of `prim.vx`. `DynVal` is generated
  per program (section 3.4), so it is not in the runtime.
- **Gate:** Vx tests cover each operation of `Shared<T>` and `Token<T>`, including `take_unique`
  with one reference and with two, and a `Token` that is dropped. Tests cover each helper with a
  divisor of zero, `MIN / -1`, shifts of the width and more, and NaN, negative and large floats.
  `vxc --audit` lists trusted code only in `lean_trusted`.

##### M2: Specialization and Recursive Types (#4511)

- **Task:** First, the study of section 3.3, with its correctness check and its counts, written in
  the issue. Then pass 2 (section 3.3), the erased form (section 3.4) and the layout of recursive
  types (section 3.1). Until M3A, clone a heap value at each use after the first.
- **Gate:** About 40 tests in `m2_adts_generics/` pass the runner. They include:
  - `List.reverse` at two element types, insertion into a red-black tree, and an evaluator over
    two inductive types that refer to each other.
  - A polymorphic function from `Init` that `reduceArity` changed to `_redArg`, and a polymorphic
    function with a lambda that the mono phase lifted.
  - A dependent `n`-tuple that uses `DynVal`.
  - Polymorphic recursion that reaches the limit of section 3.3.
  - A `List UInt64` and a closure that go from concrete code into erased code, which builds,
    projects and matches on them, and back into concrete code.

##### M3A: Reuse, Borrows and Reference Counts (#4512)

- **Task:** Passes 5, 6 and 7 (sections 3.2 and 4.1), in Lean's order.
- **Gate:** The tests in `m3_perceus_closures/` for borrows, `map` and `reverse` in place, and a
  value used many times pass the runner. And:
  - `List.map (fun x => x + 1)` on a `List UInt64` of 100,000 elements with one reference
    allocates no new list cell. The allocation counter shows it. Compiled Lean runs `List.mapTR`
    and allocates a box for each `UInt64`, so this asks more than Lean does. It holds because the
    Vx list holds `u64` values, and because pass 5 moves the fields out at `reset`.
  - The same test fails when pass 5 takes the cell at `reuse` instead. Check this once by hand.
  - A test has the dead value and the new value in the same block, where a late drop shows.
  - A path that leaves the function between `reset` and `reuse` drops its token. The allocation
    counter shows no leak.

##### M3B: Closures (#4513)

- **Task:** Pass 3 (section 4.2).
- **Gate:** The closure tests in `m3_perceus_closures/` pass the runner: a chain of partial
  applications, a closure stored in a structure, a closure that captures a heap value, `List.map`
  and `List.foldl` with closures, one closure used at two types, and a chain of 100,000 composed
  functions.

##### M4A: `Nat` and `Int` (#4514)

- **Task:** `enum Nat { Small(u64), Big(...) }` and `Int` as a sign and a `Nat`, with Lean's rules
  (section 5.3). Look at `stdlib/std/bigint.vx` (`BigInt` and `Rational`, `u32` limbs) first, and
  build on it where it fits.
- **Gate:** Vx property tests compare small values with `u64` and `u128`. The `Nat` and `Int`
  tests in `m4_nat_strings/` pass the runner: `1000!`, a modular power with RSA-size numbers, each
  `Int` division, and the decimal text of large values.

##### M4B: Arrays, Strings and References (#4515)

- **Task:** `CowArray<T>`, `ByteBuf`, `FloatBuf`, `LeanStr` and `ST.Ref` (section 5.3). Build on
  `std::vec::Vec` and `std::string::String` where they fit.
- **Gate:** The array and string tests in `m4_nat_strings/` pass the runner. `Array.qsort` on an
  array with one reference allocates no new buffer. Slices of strings with emoji and CJK
  characters work. `a[i]!` out of range prints Lean's message and goes on.

##### M5A: Closed Terms, `initialize` and IO (#4516)

- **Task:** Passes 4 and 9 for `globals` and `io` (section 5.1). `Lazy<T>` and `io.vx`.
- **Gate:** The tests in `m5_io_tasks/` for files, the environment, the command line, module
  constants, `initialize` blocks and `IO.Ref` pass the runner. A closed term in a branch that never
  runs, and that loops forever, does not stop the program.

##### M5B: Tasks (#4517)

- **Task:** Section 5.4.

- **Gate:** The task tests in `m5_io_tasks/` pass the runner, including `Task.map` over a shared
  tree. These programs end, with one thread and with several:

  - A task waits for its child task.
  - A parent starts a task that waits for a promise, then starts a child, waits for the child,
    and then resolves the promise.
  - A chain of 10,000 tasks, each of which waits for the next.
  - A task waits for a result that a task started later produces.

  A program that calls `Task.get` twice on one task gets the same value twice. vxc's race and
  borrow checks pass on the generated code.

##### M5C: The `@[extern]` Table (#4518)

- **Task:** Section 5.3. Rows come with each runtime step.
- **Gate:** Each symbol and each `implemented_by` target that the corpora of M1 to M5 reach has a
  row and a test. A test checks the error for a symbol with no row.

##### M6: Lake Build and Lean's Compiler Tests (#4519)

- **Task:** Build a project with several modules through one link step. `module_facet vx` writes
  the mono code of one module. `package_facet vxExe` runs passes 1 to 10 on all the modules at
  once and calls `vxc`. A closure enum depends on the whole program, so the link step is the only
  place that can generate it. `vxlc` gives up separate compilation for this, as MLton and Roc do.
  A Lake facet is written in Lean, so this step may change `lakefile.toml` to `lakefile.lean`.
- Collect more than 200 tests that compute and print a result: from Lean's `tests/compiler/`,
  from `Std` (`HashMap`, `TreeMap`, `BitVec`) and `Batteries`, and a small chosen set of Mathlib
  programs. Most of Mathlib is `noncomputable` or proofs, so it is not a target.
- **Gate:** `lake build :vxExe` builds a Lean project with several modules. More than 200 tests
  give the same output and exit code as Lean's C backend. `vxlc` gives the same Vx with `-j 1` and
  `-j 16`. `vxc --audit` finds trusted code only in `lean_trusted`.
