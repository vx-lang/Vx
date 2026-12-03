# Lean 4 $\\to$ Safe Runtime-Free CPU Vx (`vxlc`): Complete Discussion, Technical Specification & AI Execution Plan

This document archives the complete architectural discussion, lines-of-code (LoC) estimation, compiler lowering specification, and milestone-by-milestone AI execution plan for building a full idiomatic Lean 4 to safe, zero-C-dependency CPU Vx transpiler (`vxlc`).

The tracking issue is #4505. It splits this plan into steps.

______________________________________________________________________

## Corrections

The first version of this plan had some wrong facts. Issue #4506 lists them. The rest of the
document uses the corrected facts. If older text disagrees with this section, this section is
correct.

### Decisions since the first version

1. The code lives in this repository, in `frontends/lean/`, as a second frontend of Vx (#4505).
   Section 6.1 shows the layout. The first version showed a repository of its own.
1. The compiler is `vxlc`, the Vx Lean compiler. The first version called it `lean2vx`, and its
   Lean module directory `Lean2Vx/`. The directory is now `Vxlc/`.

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
   outlive the function that made it. So section 5 needs a pool of worker tasks that `main`
   starts.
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
   Lean's unchecked read with a false bound. See open decision 4.
1. An `impl` of a trait on a `core` or `std` type must be `extern impl` (E3066). `--audit` lists
   it as trusted code.
1. Vx has no `Any` and no `TypeId`. A `DynVal` heap handle needs an unsafe cast and a tag that
   `vxlc` assigns. That code goes in `lean_trusted`.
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
   `std::sync::oneshot`. See open decision 3.
1. A `Shared<T>` with a count that is not atomic must not be `Send`. `mark_mt` makes the count
   atomic at run time, and a static check cannot see that change. See open decision 1.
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

### Open decisions

1. **Counts of `Shared<T>` across tasks (#4517).** There are three options.
   - Make every count atomic, and pay the cost.
   - Write `unsafe impl Send` and rely on `mark_mt`. This gives the checker a false fact, so the
     gate "vxc's race checks pass" then proves nothing.
   - Use biased reference counting (Choi, Shull and Torrellas, PACT 2018). The task that owns an
     object changes its count without atomics, and other tasks use a second, atomic count. The
     count is correct in every task, so `unsafe impl Send` then states a true fact. Each change of
     the count costs one check of the task id.
1. **Separate compilation (#4519).** A closure enum depends on the whole program, and
   `module_facet vx` builds one module at a time. Either the facet only collects the modules and
   one link step generates all the Vx (as MLton and Roc do), or the closure representation stays
   open so that each module compiles alone.
1. **The task pool (#4517).** #4505 decided on a pool of worker tasks that `main` starts. The
   review asks to reuse the Vx task runtime and `oneshot`, and not to write a new scheduler. A
   pool whose workers take jobs from a channel and send results on a `oneshot` does both.
1. **Indexes with a Lean proof (#4510).** `get_verified` becomes an `unsafe fn`, or it keeps the
   bounds check, or the proof becomes a Vx `assume`. With `assume`, `--audit` lists each fact
   that Vx takes on Lean's word, at the place that uses it.

______________________________________________________________________

## Part 1: Initial Feasibility & Architectural Trade-Offs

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

## Part 4: Detailed Architecture Report & Master AI Execution Plan

> **Prompt:** *ok make a detailed report on this plus make a plan at the end. as detailed as possible such that I can use AI to do this full project*

Compiling full idiomatic Lean 4 into safe, zero-C-dependency CPU Vx (`vxlc`) is best architected as an **out-of-tree Lean 4 compiler backend plugin** paired with a **~2,800-line pure-Vx runtime prelude (`lean_core`)**. Rather than forking Lean's C++ bootstrap (`stage0`), the transpiler hooks directly into `Lean.Compiler.LCNF.PassManager` and Lake's custom facet system, ingesting Lean declarations at the end of `Phase.mono` before untyped `lean_object*` erasure occurs and emitting deterministic, ownership-checked Vx modules compiled by `vxc`.

______________________________________________________________________

### Section 1: Non-Negotiable Vx Target Constraints (Anti-Hallucination Rules)

Any engineer or AI coding agent generating Vx code must obey eight hard invariants of the Vx language specification that differ sharply from Rust and C:

1. **Forbidden Constructs:** Vx has **no `static` items, no `union`, no inline assembly, and no `#[...]` attribute syntax**. Module-level `const` declarations require an explicit type and hold compile-time constants only.
1. **Explicit Signatures as Complete Contracts:** Every function writes explicit types for all parameters and its return type (`-> void` for unit return, `-> !` for diverging code). Because `vxc` parses and typechecks function bodies in parallel across lock-free Rayon worker threads using 256-bit Global Identifiers (GIDs), a function's signature is the entire contract visible to callers.
1. **Zero Implicit Conversions:** Integer and float widths never coerce implicitly; every cast uses explicit `as`.
1. **The `usize` vs. Lean `USize` Trap:** In Vx, fixed-width integers (`i8`..`i64`, `u8`..`u64`) wrap two's-complement on `+`, `-`, and `*`, whereas **`usize` holds `0` to `i64::MAX` and halts the program on arithmetic overflow or out-of-range `as usize` casts**. Lean's `USize` specifies modular wrapping arithmetic (`USize.add`, bit-mixing hashes). Therefore, **Lean `USize` must lower to Vx `u64`**. The index and length of a `Vec`, `String` or slice are `i32`, so an index converts from `u64` to `i32` with a range check, only at the indexing site.
1. **`u128` / `i128` in Generated Code:** `u128` multiplication works (`tests/backend/pass/print_128_bit_integers.vx`), but `core::num` has no methods for `u128` yet. #4514 checks the product of two large `u64` values. Until then, wide 64-bit multiplication (`Nat` limb arithmetic) may use pure `u64` 32-bit half-word splitting.
1. **Explicit Capability Rights for I/O:** Safe Vx requires an explicit right passed by the caller to open files or sockets. `main` takes `root: Root`, whose fields are the rights `files`, `network`, `env`, `processes`, `stdin`, `stdout` and `stderr`. `File::open` takes `&Files`. There is no `IoRight` type. Struct fields support independent borrows (`&T`, `&mut T`) and reborrows.
1. **Structured Control Flow Only:** Vx has no `goto`, no labelled loops or blocks, no `break` with a value and no guaranteed tail calls. Generated code uses `loop`, `while`, plain `break`, `continue`, `match` and helper functions.
1. **Closures and Tasks Stay in Their Scope:** A Vx closure that captures a variable cannot leave the function that made it (#847), and Vx has no trait objects. Vx tasks are scoped (#1860): each task ends before its `tasks` block ends. So Lean closures become enums (section 4.2), and Lean tasks run on a pool of worker tasks that `main` starts (section 5).

______________________________________________________________________

### Section 2: Compiler Pipeline Architecture & Tap Point

#### 2.1 Why `Phase.impure` Is Too Late and Raw `Phase.mono` Is Too Early

Lean 4's modern `LCNF` pipeline executes across three ordered phases indexed by purity: `Phase.base` (`toNat = 0`), `Phase.mono` (`toNat = 1`), and `Phase.impure` (`toNat = 2`):

- **What `Phase.base` and `Phase.mono` Give Us for Free:** Proof terms (`Prop`) and dependent indices erase to $\\blacksquare$ (`lcErased`); typeclasses specialize; nested closures hoist to top-level declarations via `lambdaLifting` (`monoPassesNoLambda` guarantees zero nested `Code.fun` closures remain); and unused parameters vanish via `reduceArity`. `extractClosed`, which hoists closed constant subterms into `._closed_*` definitions, runs after `saveMono`. So the code that `getMonoDecl?` gives still has its closed terms inside the function.
- **Why `ToImpure` Cannot Be Used Directly:** Transitioning from `Phase.mono` to `Phase.impure` (`Lean.Compiler.LCNF.ToImpure`) erases all heap inductive types into untyped `obj`, `tobj` (`tobject`), `tagged`, and `lcVoid`, turning constructor field reads and destructive updates into raw untyped slot projections that safe `vxc` must reject.
- **Why `vxlc` Must Port Perceus:** Lean's borrow propagation (`PropagateBorrow`), destructive memory reuse (`ResetReuse`), borrow inference (`InferBorrow`), and explicit reference counting (`ExplicitRC`) work on `.impure` code only. `vxlc` cannot run them on typed mono-phase code. It must port them. The mono phase also has no `LetValue.pap`, `fap`, `reset` or `reuse`, and no `Code.inc` or `Code.dec`.

#### 2.2 The Solution: Typed Perceus Over `Phase.mono`

`vxlc` reads stored declarations via `getMonoDecl?` at the end of `Phase.mono`, from a file that is not a `module` (a `module` importer gets opaque bodies). A `PassInstaller` via `@[cpass]` does not work: it never runs on `Init` or `Std`, and a `.mono` installer cannot run after `saveMono`. `vxlc` then runs its own port of Lean's Perceus passes, a **Typed Perceus Pass Suite**, over `Decl Purity.pure` while preserving `LCNFType` inductive definitions:

```text
Lean 4 Frontend + Kernel Typechecker
        |
        v
LCNF Phase.base  (simp, pullInstances, specialize, eagerLambdaLifting)
        |
        v
LCNF Phase.mono  (toMono, reduceArity, lambdaLifting, cse, saveMono)
        |
        +------------------> [Upstream Lean extractClosed -> ToImpure -> EmitC] (Used as Differential Test Oracle)
        |
        v  <-- vxlc Hooks Here (Typed LCNF: inductive types & ctors intact, zero local lambdas, closed terms not extracted)
  [Pass 1: Polymorphic Signature Recovery & DynVal Boundary Insertion]
  [Pass 2: Typed Same-Ctor ResetReuse (R / D / S algorithm), before borrow inference as in Lean]
  [Pass 3: Typed PropagateBorrow + Typed InferBorrow (SCC fixpoint)]
  [Pass 4: Typed ExplicitRC (liveness-guided clone_ref / drop insertion)]
  [Pass 5: Link-Unit Closure Defunctionalizer & Global/Root-Rights Reachability]
  [Pass 6: Structured CFG Reconstruction (eliminating jp / jmp, with no labelled blocks)]
  [Pass 7: Vx AST Pretty-Printer + vx-format + vxc --host default]
```

______________________________________________________________________

### Section 3: Type System, Polymorphism & Memory Layout Lowering

#### 3.1 Primitive & Algebraic Type Mapping

| Lean 4 `LCNFType` | Lowered Vx Representation | Semantic & Layout Invariant |
|---|---|---|
| `UInt8`, `UInt16`, `UInt32`, `UInt64` | `u8`, `u16`, `u32`, `u64` | Exact modular two's-complement wrapping on `+`, `-`, `*` |
| `USize` | `u64` | Preserves Lean's 64-bit modular wrapping; convert to `i32` with a range check only at an index |
| `Int8`, `Int16`, `Int32`, `Int64`, `ISize` | `i8`, `i16`, `i32`, `i64`, `i64` | `/` rounds toward zero; `x / 0 == 0`, `MIN / -1 == MIN` and `MIN % -1 == 0` go through helpers, because Vx stops the program |
| `Float`, `Float32`, `Bool`, `Char` | `f64`, `f32`, `bool`, `u32` | Unboxed register scalars |
| `Unit`, `PUnit`, proof/type $\\blacksquare$ | Elided arg / `void` return / `struct Erased {}` | Zero runtime memory traffic |
| Trivial wrapper (`hasTrivialStructure?`; `toMonoType` already unwraps it) | Inner field's lowered Vx type | Zero-cost newtype unboxing matching Lean ABI |
| C-like `inductive` (all 0-field ctors) | Scalar-tag `enum` | Stack scalar, Copy semantics, zero RC |
| Non-recursive `structure` / `inductive` | Value `struct` / `enum` | Unboxed by default; boxed in `Shared` only if recursive or `DynVal`-erased |
| Recursive `inductive` (`List`, `RBNode`) | Outer `enum` + `Shared` payload structs | Nullary ctors (`nil`, `leaf`) are zero-alloc tags; recursive ctors own `Shared` node |
| `Nat` / `Int` | Safe `enum Nat` / `enum Int` | Unboxed `u64` fast path for small integers; `Shared` `u64`-limb buffer on overflow |
| `Array` $\\alpha$ / `ByteArray` / `String` | `CowArray`, `ByteBuf`, `LeanStr` | `Shared` backing slice with $O(1)$ unique in-place mutation (`into_mut`) |

#### 3.2 Concrete Lowering of Recursive ADTs + Safe Perceus Reuse

Representing recursive inductives as a stack `enum` whose payload variants hold a `Shared` struct gives zero-allocation nullary constructors (matching Lean's `tagged` pointer optimization) AND 100% safe same-constructor destructive reuse without `union` or raw pointer casts in generated code:

```vx
// Generated safe Vx for Lean `inductive List (T : Type u)`
struct ListCons<T> {
    head: T,
    tail: List<T>,
}

enum List<T> {
    Nil,
    Cons(Shared<ListCons<T>>),
}

// Lowering of `List.map` with Typed ResetReuse + InferBorrow, after vxlc made the
// program monomorphic. The closure type is a concrete enum (section 4.2):
fn lean_List_map_u64(f: &Closure1_u64_u64, xs: List<u64>) -> List<u64> {
    // ResetReuse pairs `reset xs` with `reuse List.cons`:
    // Shared::take_unique returns Option::Some(ListCons<u64>) iff refcount == 1
    ...
}
```

When `ResetReuse` matches a dead constructor `xs` of type `ListCons<A>` with a fresh allocation of `ListCons<A>`, the emitter outputs (a pattern has no `mut` in Vx, and Vx has no `::<`):

```vx
let reused_node: Shared<ListCons<A>> = match Shared::take_unique(old_cons_shared) {
    Option::Some(b) => {
        let mut raw_box = b;
        raw_box.val.head = new_head;
        raw_box.val.tail = new_tail;
        Shared::from_unique(raw_box)
    },
    Option::None => {
        Shared::new(ListCons<A> { head: new_head, tail: new_tail })
    }
};
```

**When to take the cell.** Lean resets the cell of `xs` right after the last use of `xs`, before the recursive call. Then the tail is unique during the call. If `vxlc` takes the cell only at the reuse point, as the sketch above does, each tail stays shared during the recursion, and only the first cell is reused. So `vxlc` takes the unique cell at the place where Lean puts `reset`, and keeps it until the `reuse`. (The review of #4302 marks this as reasoning that no test supports yet. #4512 adds the test.)

Cross-type or cross-constructor reuse opportunities (where Lean's C backend casts raw `lean_object*` slots of equal byte size) safely degrade to dropping `old_node` followed by `Shared::new(...)`. Heap memory in Vx is libc `malloc` and `free`, so the cost of the new cell is one `malloc`.

#### 3.3 Handling `lcErased` ($\\blacksquare$): Generics First, `DynVal` Fallback

In `LCNFType`, $\\blacksquare$ (`lcErased`) represents either standard parametric polymorphism (`Array lcErased`) or genuinely stuck dependent type computations (`tupleN Nat n -> lcErased`):

1. **Recoverable Parametric Generics (the common case; the first version's "~98%" has no source):** At the mono phase, a polymorphic value has the type `lcAny`, and only types and proofs are $\\blacksquare$. After specialization, lambda lifting and `reduceArity`, a mono declaration has no map to its `Phase.base` signature. So this step is type inference over an erased program, not a cross-reference. It is the hardest part of the design. Where a value stands for a `Type u` parameter that never participates in dependent type-level branching, emit a Vx generic parameter `<T0, T1>`. Each generic `T` that the generated code clones needs a `T : Clone` bound, because a Vx generic is checked at its definition.
1. **Irreducible Dependent / Higher-Rank $\\blacksquare$ (rare; the first version's "~2%" has no source):** Lower $\\blacksquare$ to `DynVal` in `lean_core`. Vx has no `Any` and no `TypeId`. So the `Heap` handle needs an unsafe cast and a type tag that `vxlc` assigns, and that code goes in `lean_trusted`:

```vx
enum DynVal {
    Erased,
    Scalar64(u64),
    Float64(f64),
    Heap(SharedAny), // type-erased refcounted handle; a tag from vxlc, checked before each cast
}
```

At every boundary where a concrete type `T` passes into or out of an irreducible $\\blacksquare$ slot, Pass 1 inserts explicit `ToDyn::into_dyn(v)` and `FromDyn::from_dyn(d)` calls. This guarantees that even arbitrary dependently typed programs (e.g., `Fin`-indexed heterogeneous vectors or universe-polymorphic interpreters) compile without failure.

______________________________________________________________________

### Section 4: Ownership, Borrow (`@&`), Closures & Control-Flow Lowering

#### 4.1 Typed Borrow & Reference Counting Rules

Lean's `InferBorrow` marks function and join-point parameters as either **borrowed (`@&`)** or **owned**. At the mono phase, `@&` holds only what the user wrote, because borrow inference runs later. So `vxlc` uses its own port of `InferBorrow` for these marks. Vx has no derive, and `Vec`, `String`, `Box` and `HashMap` have no `Clone`, so `vxlc` generates each clone that a copy needs:

- **Copy Scalars (`u8`..`u64`, `f32`, `f64`, `bool`, C-like `enum`):** Always passed by value in Vx; `inc` and `dec` are no-ops.
- **Borrowed Heap/Compound Parameter (`@& x : T`):** Lowers to `x: &T` in the Vx function signature. Field projection `proj_i x` yields a field borrow `&x.field_i`. If an owned call site requires `T`, Pass 4 inserts `x.clone_ref()` (`Shared` $O(1)$ RC bump).
- **Owned Heap/Compound Parameter (`x : T`):** Lowers to `x: T` (move semantics in Vx).
  - Zero remaining uses $\\to$ `drop_val(x)` immediately before diverging/branching or before tail calls (preserving Lean's tail-call memory invariant that no `dec` ever trails a tail call).
  - Single final use $\\to$ direct Vx move `x`.
  - $k \\ge 2$ uses $\\to$ $k - 1$ calls to `x.clone_ref()`, plus 1 final move `x`.

**The generated code does not rely on the drop points that Vx chooses.** In Vx, a value whose type implements `Drop` waits for the end of its block (`docs/lang/semantics.md` section 2.6). `Shared<T>` implements `Drop`, so this rule covers it. If the emitter left the drops to Vx, the count of a dead value would stay above 1 until the block ends. Then `Shared::take_unique` would return `None` where Lean reuses the cell. So Pass 4 writes an explicit `drop_val(x)`, which is `core::mem::drop(x)`, at each point where Lean has `dec x`. It writes `x.clone_ref()` at each `inc x`. Then the counts of `Shared<T>` match the counts in Lean. Vx keeps its drop rule, so this needs no change to the language.

#### 4.2 Defunctionalizing Curried Closures (Partial Applications)

A Vx closure that captures a variable cannot leave the function that made it (#847), and Vx has no trait objects. So a Lean closure cannot become a Vx closure. It becomes a value of a generated enum.

After `lambdaLifting` and `reduceArity`, direct saturated calls emit normal static Vx calls. The mono phase has no `LetValue.pap`: it exists only in the impure phase. At the mono phase, a partial application is a `LetValue.const` with fewer arguments than the function takes, and a call of a closure is a `LetValue.fvar`. Partial applications lower via **Link-Unit Arity-1 Curried Defunctionalization**:

- `vxlc` makes the whole program monomorphic first, and then defunctionalizes, as Roc does (lambda set specialization, Brandon et al., PLDI 2023). A generic `enum Closure1<A, R>` does not work. Its variants capture values whose types use other type variables, which needs existential types (Pottier and Gauthier, POPL 2004), and Vx has none. A test of such an enum compiled for `<u64, u64>` and failed for `<i64, i64>`. The name `Closure1` also clashes with `core::ops::Closure1`.
- Every partially applied function of remaining arity $n \\ge 1$ transitions through a generated concrete enum, such as `Closure1_u64_u64`, for each reachable function type in the build graph (or `ClosureDyn` over `DynVal` for closures over a type that stays unknown). A generic Vx function cannot name a concrete closure enum, so a function that takes a closure is monomorphic too.
- Applying 1 argument dispatches via `match` on the variant:
  - If remaining arity == 1: invokes the target top-level Vx function directly.
  - If remaining arity $\\ge 2$: constructs the next curried variant capturing the appended argument.
- Multi-argument application (`apply_k(f, a1, ..., ak)`) chains static `apply_1` calls, which LLVM/MLIR inlines when the variant is visible.

#### 4.3 Structured Control-Flow Reconstruction (`jp` / `jmp` Elimination)

In `Phase.mono` post-`lambdaLifting`, `LCNF.Code` contains only seven constructs: `let`, `jp`, `jmp`, `cases`, `return`, `unreach`, and `fun` (asserted unreachable post-lifting). Crucially, **`jmp j args` is always a block terminator**—control never resumes after a `jmp`.

Vx has no `goto`, no labelled loops or blocks, no `break` with a value and no guaranteed tail calls. A plain `break` or `continue` acts on the innermost loop only. Pass 6 must not use labelled blocks.

Pass 6 eliminates all `jp`/`jmp` nodes and mutual tail calls in four deterministic rules:

1. **Direct Self-Tail Recursion:** A top-level function `fn foo(p0: T0, p1: T1) -> R` containing tail-position self-calls binds `let mut cur_p0: T0 = p0; let mut cur_p1: T1 = p1;` and wraps its body in `loop { ... }`, replacing each tail self-call with temporary parallel evaluation + reassignment + `continue`.
1. **Acyclic Single-Exit Forward Join Points:** For `jp j (q0: Q0) := J; M` where `j` does not jump back to itself, emit a local state enum or single-iteration `loop { ... break; }` block that sets `jp_args` on `jmp j` and runs `J` afterward. Inside such a block, a `continue` for rule 1 would act on the inner loop. So a self-tail call inside it must set a flag or a state instead.
1. **Cyclic / Mutually Recursive Join Points:** Partition local join points into Tarjan Strongly Connected Components (SCCs). Any SCC with cycles lowers to a flat state-machine `loop`:

<!-- vx-doctest: skip (a sketch of generated code: its statements are not in a function) -->

```vx
enum JpState<T0, T1, R> {
    Entry,
    JpA(T0, T1),
    JpB(T0),
    Done(R),
}

let mut state: JpState<T0, T1, R> = JpState::Entry;
loop {
    match state {
        JpState::Entry => { /* sets state = JpState::JpA(...) or JpState::Done(r) */ },
        JpState::JpA(x, y) => { /* body of jp A */ },
        JpState::JpB(x) => { /* body of jp B */ },
        JpState::Done(res) => { return res; },
    }
}
```

A fourth rule covers calls between top-level functions. Lean turns only self tail calls into loops. A mutual tail call, such as `isEven` calling `isOdd`, is a normal C call, and compiled Lean overflowed the stack at $10^8$. Vx does not guarantee tail calls either.

4. **Mutual Tail Calls Between Top-Level Functions:** Merge each strongly connected group of top-level functions that tail-call each other into one function with a state-machine `loop`, as in rule 3. Each variant holds the arguments of one function. The old functions stay as short wrappers that call the merged one (#4509).

______________________________________________________________________

### Section 5: Pure-Vx Runtime Prelude (`lean_core`) & Capability Threading

#### 5.1 Module Globals & `Root` Rights Threading Without `static`

Because Vx forbids `static` mutable globals and requires explicit caller rights for I/O, `vxlc` lowers Lean's closed constants and `IO.RealWorld` state token into two explicit context parameters computed by call-graph reachability. `getMonoDecl?` gives each function before Lean's `extractClosed` runs, so `vxlc` extracts the closed terms itself.

1. **`&LeanGlobals`:** Scalar literals emit as typed Vx `const` items. A Vx `const` holds only a number, a `bool` or a table of number literals, so string literals go in `LeanGlobals`. Lean builds a closed term on its first use (`lean_obj_once`), not at module start, so a `LeanGlobals` field that Lean would never build must not fail when `main` builds it. Heap-allocated closed constants (e.g., preallocated `Array` or `RBMap` tables) and `initialize` refs live as fields inside a generated `struct LeanGlobals` constructed once at program start (`init_globals(&root)`) with immortal reference counts (`rc == 0`) and passed as `globals: &LeanGlobals` *only* to functions whose transitive call graph reads a heap global.
1. **The rights of `Root`:** `IO` $\\alpha$ is `EIO IO.Error` $\\alpha$, which is `EST IO.Error IO.RealWorld` $\\alpha$ (`Init/System/IO.lean`). At the mono phase, the world is an `lcVoid` parameter. Instead of erasing `RealWorld`, `vxlc` replaces `RealWorld` with the rights that `main` gets in `root: Root`. Its fields are the rights `files`, `network`, `env`, `processes`, `stdin`, `stdout` and `stderr` (`stdlib/std/root.vx`). For example, `File::open` takes `&Files`. #4516 decides whether a function gets all of `Root` or only the rights it uses. `vxlc` lowers the result of an `EST` step (a value or an `IO.Error`) to a clean value `enum IoResult<T> { Ok(T), Err(IoError) }`. The clock, `spawn` and `println!` need no right from `Root`.

#### 5.2 The Minimal Trusted Kernel (`lean_trusted` — Less Than 200 LoC)

The trust audit of Vx has two flags. `vxc --audit` lists what the compiler trusts without a proof. `--no-trusted-code NAME` refuses `unsafe` code in a package that `--package NAME=DIR` gives. So `lean_trusted`, the rest of `lean_core` and the generated code are three separate packages. All low-level operations are quarantined inside the package `frontends/lean/runtime/lean_trusted/` (~180 LoC total); **every transpiled Lean module (`*.vx`) and all higher-level `lean_core` modules contain zero `unsafe` blocks**, and CI compiles them with `--no-trusted-code`:

- **`Shared<T>` & `UniqueBox<T>` (~95 LoC):** Vx has no `Rc` and no `Shared` type. `std` has `Box<T>` and `Arc<T>`, and `Arc<T>` always counts with atomic operations. So `lean_trusted` writes `Shared<T>` itself. Heap allocation header `{ rc: i64, val: T }` implementing Lean's two-tier reference counting:
  - `rc > 0`: Non-atomic single-threaded RC (`rc = rc + 1` / `rc = rc - 1`) — zero atomic bus-lock overhead during functional AST/proof workloads.
  - `rc < 0`: Atomic multi-threaded RC (`atomic_fetch_add` / `atomic_fetch_sub`). Calling `Task::spawn` invokes `mark_mt` on captured `Shared` handles, flipping positive headers negative before thread handoff. A static check cannot see this change, so a `Shared<T>` with a non-atomic count must not be `Send`. Open decision 1 in the Corrections lists the options.
  - `rc == 0`: Immortal global allocation inside `LeanGlobals` (`clone_ref` and `drop` are instant no-ops).
- **`SliceBuf<T>` Verified Indexing (~45 LoC):** Exposes `get_verified(&self, idx: u64) -> &T` for `Array.uget` / `ByteArray.uget` calls carrying an erased Lean kernel proof of bounds validity. A safe `get_verified` is unsound, because any safe caller can pass a bad index. A Lean proof does not protect it either: `sorry`, a false axiom or `implemented_by` with an `unsafe def` reach Lean's unchecked read with a false bound. So `get_verified` is an `unsafe fn`, keeps the bounds check, or uses a Vx `assume` (open decision 4 in the Corrections). `SliceBuf<T>` also exposes `into_mut` for $O(1)$ copy-on-write mutation when `rc == 1`.
- **OS Syscall / Thread Primitives (~40 LoC):** Thin wrappers around clock and environment variables, gated behind the rights of `Root`.
- **Worker tasks:** Vx tasks are scoped (#1860): each task ends before its `tasks` block ends. A Lean `Task` can outlive the function that made it. So `main` starts a pool of worker tasks, and Lean tasks run on that pool (#4517).

#### 5.3 `@[extern]` Intrinsic Intercept Matrix (658 Uses in `Init`, 101 in `Std`)

The first version estimated ~180 symbols. `Init` has 658 `@[extern]` uses (618 distinct names), and `Std` has 101 more. The large families are `uint`/`usize` (125), `int8` to `int64`/`isize` (125), `string`/`char`/`substring` (76), `float` (66), libm (52) and `io` (46). The counts in the table below are from the first version. The libuv bindings (78 `lean_uv_*`) are in `Std` and are out of scope (#4505).

`@[extern]` is not the only escape. Lean's library also uses `@[implemented_by]` with `unsafe` definitions that rely on one memory layout for all objects: `Array.modifyM` is `implemented_by Array.modifyMUnsafe`, code casts `Array` to `Vector` with `unsafeCast`, and `ptrEq`, `ptrAddrUnsafe` and `ShareCommon` use pointer identity. In typed Vx these do not type-check, so the table also lists each such target with a typed Vx version.

The extern table (`Extern/InitTable.lean`) intercepts Lean `@[extern "lean_*"]` declarations by symbol name and routes them to pure-Vx `lean_core` functions:

| `@[extern]` Symbol Family | Count | Pure-Vx Target Module | Key Implementation Detail |
|---|---|---|---|
| `lean_nat_*` (`add`, `sub`, `mul`, `div`, `mod`, `pow`, `gcd`, `land`, `lor`, `shiftl`) | ~38 | `lean_core/nat.vx` | `sub` stops at zero (`3 - 5 == 0`); `Nat::Small(u64)` overflow-checks via high-bit / half-word test; spills to normalized `CowArray` of `u64` limbs (Knuth Algorithm D for `div`/`mod`) |
| `lean_int_*` (`neg`, `add`, `mul`, `tdiv`, `ediv`, `fdiv`) | ~24 | `lean_core/int.vx` | Sign bit + `Nat` magnitude; `/` and `%` are `Int.ediv` and `Int.emod` (Euclidean), `x / 0 == 0` and `x % 0 == x` |
| `lean_uint{8..64}_*`, `lean_usize_*`, `lean_float_*` | ~45 | Inline Vx ops + `lean_core/prim.vx` | Direct hardware ops; division/modulo by zero returns `0` in Lean (`if b == 0 { 0 } else { a / b }`) to prevent Vx divide-by-zero trap! Shifts take the amount modulo the width (a Vx shift by the width or more is poison, #4335). Float-to-integer conversions saturate, and NaN gives 0 (a Vx cast out of range is poison, #4336). The signed `lean_int8`..`lean_int64`/`lean_isize` families need `MIN / -1 == MIN` and `MIN % -1 == 0`. |
| `lean_array_*`, `lean_mk_empty_array*`, `lean_copy_expand_array` | ~26 | `lean_core/array.vx` | `CowArray` backed by `Shared` capacity/length buffer |
| `lean_sarray_*` (`ByteArray`), `lean_float_array_*` | ~18 | `lean_core/sarray.vx` | Packed `u8` and `f64` COW buffers |
| `lean_string_*`, `lean_char_*` (`utf8_get`, `utf8_next`, `push`, `append`) | ~22 | `lean_core/string.vx` | Validated UTF-8 `ByteBuf` + cached byte/char length matching Lean `lean_string_object` |
| `lean_st_mk_ref`, `lean_st_ref_get`, `lean_st_ref_take`, `lean_st_ref_set` | ~8 | `lean_core/st.vx` | Scoped single-threaded cell for `ST` $s\\ \\alpha$ (`MutexCell` variant for `IO.Ref`) |
| `lean_io_prim_*` (stdio, `FS.Handle`, `mono_ms_now`, `get_env`) | ~22 | `lean_core/io.vx` | Requires the rights of `Root` (for example `&Files`) |
| `lean_task_spawn`, `lean_task_get`, `lean_task_bind`, `lean_io_promise_*` | ~12 | `lean_core/task.vx` | Pool of worker tasks that `main` starts; triggers `mark_mt` on captured closures |

> **Critical Semantic Edge Case — Total Division by Zero:** In Lean 4, $a / 0 = 0$ and $a \\bmod 0 = a$ for all `Nat`, `Int`, and `UInt*` types, whereas in Vx hardware `/` and `%` by zero halt the program. Every lowered Lean integer division/modulo without an in-scope non-zero proof **must** emit `lean_div_u64(a, b)` (`if b == 0 { 0 } else { a / b }`).

______________________________________________________________________

### Section 6: Master AI-Driven Implementation Plan

This plan decomposes the ~9,500-LoC project into **8 self-verifying milestones (M0–M6, with parallel sub-milestones)** designed for autonomous execution by AI coding agents (Claude Code, Gemini CLI, Codex, or parallel git worktree agents). Each milestone has isolated file ownership, zero circular dependencies, and an automated **Differential Oracle Gate** against Lean's upstream C compiler (`lean --run` / `EmitC`).

#### 6.1 Layout in This Repository

The code lives in this repository, in `frontends/lean/`, as a second frontend of Vx (#4505). The Vx frontend in `src/` reads Vx source. The Lean frontend reads a Lean program and writes Vx source, and `vxc` compiles that source. #4507 sets up this layout:

```text
frontends/lean/
|-- AGENTS.md                        # Rules for this frontend (section 6.2); agents/AGENTS.md still applies
|-- lakefile.toml                    # The Lake package vxlc
|-- lean-toolchain                   # leanprover/lean4:v4.35.0, the pin of formal/memory_model/lean
|-- Vxlc/
|   |-- Driver.lean                  # CLI entrypoint (`vxlc <Module> -o out_dir`)
|   |-- Config.lean                  # Target flags, symbol mangling, diagnostic codes
|   |-- IR/
|   |   |-- TypedLCNF.lean           # Post-Mono AST annotated with Borrow, RC, Reuse, & Generic params
|   |   +-- VxAST.lean               # Structured AST of valid Vx items, stmts, exprs, and types
|   |-- Passes/
|   |   |-- RecoverGenerics.lean     # Cross-checks Phase.base vs Phase.mono; inserts DynVal casts
|   |   |-- TypedBorrow.lean         # PropagateBorrow + SCC fixpoint InferBorrow over TypedLCNF
|   |   |-- TypedResetReuse.lean     # Same-constructor R/D/S destructive reuse insertion
|   |   |-- TypedRC.lean             # Backward liveness pass inserting clone_ref and drop_val
|   |   |-- Defunctionalize.lean     # Link-unit closure enum synthesis + apply_1..n generation
|   |   |-- ThreadEffects.lean       # Reachability for &LeanGlobals and the rights of Root
|   |   +-- StructureCFG.lean        # Eliminates jp/jmp and tail recursion into structured Vx loops
|   |-- Extern/
|   |   +-- InitTable.lean           # Intercept map for the @[extern] and implemented_by targets in Init/Std
|   +-- Emit/
|       +-- PrintVx.lean             # Deterministic Vx pretty-printer enforcing zero forbidden syntax
|-- runtime/
|   |-- lean_trusted/                # The ONLY Vx package with unsafe code (<200 LoC): Shared<T>, SliceBuf<T>
|   +-- lean_core/                   # The rest of the runtime, in safe Vx
|       |-- prim.vx                  # Total div/mod/shift wrappers, USize-as-u64 helpers, DynVal
|       |-- nat.vx                   # Safe enum Nat + multi-limb u64 arithmetic
|       |-- int.vx                   # Safe enum Int
|       |-- array.vx                 # CowArray<T>, ByteBuf, FloatBuf
|       |-- string.vx                # UTF-8 LeanStr, Substring, Char ops
|       |-- st.vx                    # STRef and IORef cells
|       |-- io.vx                    # Stdio, filesystem, clock, process args, gated by the rights of Root
|       +-- task.vx                  # Thunk<T>, Task<T>, Promise<T>, pool of worker tasks that main starts
+-- tests/
    |-- diff_runner.py               # Runs each .lean test compiled by Lean's C backend AND by `vxlc -> vxc`, diffs stdout/stderr/exit
    +-- corpus/
        |-- m1_scalars/              # 30 tests: wrapping UInt*, total div-by-0, shifts, Bool, Float
        |-- m2_adts_generics/        # 40 tests: List, Tree, Option, mutual inductives, DynVal dependent types
        |-- m3_perceus_closures/     # 40 tests: @& borrows, in-place map/reverse reuse, curried partial applications
        |-- m4_nat_strings/          # 35 tests: >64-bit Nat factorial/fib/div, Unicode UTF-8 slicing
        +-- m5_io_tasks/             # 30 tests: closed-term globals, ST refs, file IO, parallel Task.map
```

#### 6.2 Copy-Paste `AGENTS.md` Guardrail Prompt (Create First in M0)

Place these six rules in `frontends/lean/AGENTS.md` before launching any AI agent. Do not repeat the rules of `agents/AGENTS.md` there:

1. **Zero Forbidden Vx Syntax:** Never emit `static`, `union`, inline `asm`, `#[...]` attributes, labelled loops or blocks, or `break` with a value in `.vx` files. `PrintVx.lean` must structurally represent Vx via `VxAST.lean` (never ad-hoc string interpolation) so invalid syntax is unrepresentable.
1. **Quarantined Trust Surface:** The package `frontends/lean/runtime/lean_trusted/` is the **only** package allowed to contain `unsafe` blocks. `lean_trusted`, the rest of `lean_core` and the generated code are separate packages (`--package NAME=DIR`). CI compiles every package except `lean_trusted` with `--no-trusted-code NAME`, and checks with `vxc --audit` that trusted code is only in `lean_trusted`.
1. **Critical Semantic Mappings:** Lean `USize` always lowers to Vx `u64` (convert to `i32` with a range check only at an index, because Vx indexes are `i32`); Lean integer `/`, `%`, and bit-shifts always route through total helpers in `prim.vx` so Vx traps and poison never happen on valid Lean code. `x / 0 == 0` and `x % 0 == x`. A `UInt*` shift takes the amount modulo the width (`1 <<< 65 == 2`), because a Vx shift by the width or more is poison. Signed `IntN` division gives `MIN / -1 == MIN` and `MIN % -1 == 0`. `Int` `/` and `%` are Euclidean. Float-to-integer conversions saturate, and NaN gives 0. Lean `Nat` subtraction stops at zero (`3 - 5 == 0`), so it also routes through a helper. Lean `panic!` (and so `a[i]!` out of range) prints a message and returns the default value, and the program goes on. Never lower it to a Vx `panic`, which stops the program.
1. **`u128` Only After a Check:** `u128` multiplication works in Vx, so this rule may not be needed. Until #4514 checks the product of two large `u64` values, use 32-bit half-word `u64` splitting (`mul_u64_wide(a: u64, b: u64) -> (u64, u64)`) in `nat.vx`. `core::num` has no methods for `u128` yet.
1. **Differential Oracle Rule:** No task is complete until `frontends/lean/tests/diff_runner.py`, run with the Python of `venv`, compiles every test in the milestone corpus through both Lean's C backend and `vxlc` + `vxc`, confirming identical stdout, stderr, and exit codes. `lean --run` is Lean's interpreter, so it is not the reference. Compile Lean with `lean -c` and `leanc -O3 -DNDEBUG` (or a Lake executable), with `LEAN_BACKTRACE=0`. Build the Vx program with `-c -O2` and run the binary, because `vxc --run` gives the exit status 1 for any result that is not 0.
1. **Deterministic Output:** Sort all generated struct/enum declarations, closure variants, and `LeanGlobals` fields lexicographically by mangled Lean `Name` so parallel `vxc` builds produce byte-identical binaries.

#### 6.3 Milestone-by-Milestone Execution Schedule & Worktree Split

| Milestone | Scope | Files Owned | Est. LoC | Parallelizable? |
|---|---|---|---|---|
| **M0** | Repo Scaffold, `VxAST` Emitter, `vxc` Smoke Harness & Differential Runner | `lakefile.toml`, `VxAST.lean`, `PrintVx.lean`, `diff_runner.py` | ~900 | Sequential Foundation |
| **M1A** | Post-`Mono` Ingestion, Scalars, Non-Recursive Structs/Enums & Structured CFG | `Driver.lean`, `TypedLCNF.lean`, `StructureCFG.lean` | ~1,400 | Parallel with **M1B** & **M4A** |
| **M1B** | `lean_trusted` (`Shared`, `SliceBuf`) & `prim.vx` (Total Ops, `DynVal`) | `runtime/lean_trusted/`, `prim.vx` | ~550 | Parallel with **M1A** & **M4A** |
| **M2** | Recursive ADTs, Polymorphic Generics Recovery & `DynVal` Dependent Erasure | `RecoverGenerics.lean` + ADT layout in `PrintVx.lean` | ~1,100 | Depends on **M1A + M1B** |
| **M3** | Typed Perceus (`TypedBorrow`, `TypedResetReuse`, `TypedRC`) & `pap` Defunctionalizer | `TypedBorrow.lean`, `TypedResetReuse.lean`, `TypedRC.lean`, `Defunctionalize.lean` | ~2,100 | Depends on **M2**; parallel with **M4B** |
| **M4A** | Pure-Vx `Nat` & `Int` Arbitrary-Precision Arithmetic | `nat.vx`, `int.vx` + standalone Vx unit tests | ~850 | Parallel from Day 1 (after **M0**) |
| **M4B** | Pure-Vx `CowArray`, `ByteBuf`, `LeanStr` & `ST` Refs | `array.vx`, `string.vx`, `st.vx` | ~850 | Depends on **M1B**; parallel with **M2/M3** |
| **M5** | `LeanGlobals` Init, `Root` Rights Threading, `Task` Pool & Full `@[extern]` Table | `ThreadEffects.lean`, `InitTable.lean`, `io.vx`, `task.vx` | ~1,750 | Depends on **M3 + M4A + M4B** |
| **M6** | Lake `module_facet :vx` Integration & `Std` / `Mathlib` Corpus Torture Suite | Lake facet plugin + 200+ differential tests | ~700 | Final Integration Gate |

#### 6.4 Detailed Agent Task Prompts & Acceptance Gates per Milestone

##### Milestone 0: Skeleton, `VxAST`, and Differential Test Harness (~900 LoC)

- **AI Agent Task:** Initialize Lake package `vxlc` in `frontends/lean/`. Implement `Vxlc/IR/VxAST.lean` modeling Vx modules (`FnDecl`, `StructDecl`, `EnumDecl`, `ConstDecl`, `Stmt`, `Expr`, `Ty`) and `Vxlc/Emit/PrintVx.lean`. Write `frontends/lean/tests/diff_runner.py` which runs `lean` to extract `.vx`, formats with `vx-format`, compiles with `vxc -c -O2`, executes the binary, and diffs output against the same program compiled by Lean's C backend (rule 5 of section 6.2). #4507 has the details.
- **Gate:** Synthesize a hardcoded `VxAST` computing iterative Fibonacci on `u64`, print `.vx`, compile with `vxc`, and verify `diff_runner.py` passes green.

##### Milestone 1 (Split Across 2 Parallel Agent Worktrees — ~1,950 LoC)

- **Worktree 1A (`M1A` — Compiler Core):** Use `Lean.Elab.runFrontend` + `Lean.Compiler.LCNF.getMonoDecl?` to load all reachable `Phase.mono` declarations of a target Lean module. Implement `StructureCFG.lean` (Tarjan SCC over `Code.jp` + self-tail-call loop lowering) and lower scalar expressions (`UInt8..64`, `USize` $\\to$ `u64`, `Bool`, `Float`), non-recursive `structure`s, and C-like `enum`s.
- **Worktree 1B (`M1B` — Trusted Kernel & Primitives):** Implement the package `runtime/lean_trusted/` (`Shared<T>` with signed `rc: i64` single-threaded/atomic split and `take_unique` reuse API; `SliceBuf<T>`) and `prim.vx` (total division/modulo/shift functions, `DynVal`).
- **Gate:** Pass all 30 tests in `tests/corpus/m1_scalars/`, `UInt64` division by zero returning `0`, and `USize` hash overflow wrapping cleanly without triggering Vx's `usize` trap. A separate test runs only the Vx program: mutual tail-recursive `isEven`/`isOdd` to $10^7$ iterations with $O(1)$ stack usage. Lean itself overflows the stack in this case, so the test runner cannot compare it.

##### Milestone 2: Recursive ADTs, Generic Recovery, and `DynVal` (~1,100 LoC)

- **AI Agent Task:** Implement `RecoverGenerics.lean` comparing `Phase.base` binders against `Phase.mono` `LCNFType` to distinguish monomorphizable type parameters (`<T0, T1>`) from irreducible dependent $\\blacksquare$ (`DynVal`). Implement recursive inductive cycle detection (Tarjan SCC over type definitions) to wrap recursive constructor payloads in `Shared<CtorPayload<...>>`. Initially clone all heap values conservatively on multi-use before Perceus lands in M3.
- **Gate:** Pass all 40 tests in `tests/corpus/m2_adts_generics/`, including polymorphic `List.reverse`, red-black tree insertion (`RBNode`), mutually recursive AST evaluators, and a dependently typed $n$-ary tuple function whose `LCNFType` erases to `Nat` $\\to \\blacksquare$.

##### Milestone 3: Typed Perceus (`Borrow` + `ResetReuse` + `RC`) & Closures (~2,100 LoC)

- **AI Agent Task:**
  1. Implement `TypedBorrow.lean` porting Lean's SCC fixpoint rules from `Lean.Compiler.LCNF.InferBorrow` (preserving tail calls by forcing owned parameters where tail-call arguments are owned; marking reset-reuse targets owned).
  1. Implement `TypedResetReuse.lean` porting the `R`, `D`, `S` functions from `Lean.Compiler.LCNF.ResetReuse`, constrained to same-constructor reuse (`Shared::take_unique`).
  1. Implement `TypedRC.lean` backward liveness analysis inserting minimal `clone_ref()` and deterministic `drop_val()` calls.
  1. Implement `Defunctionalize.lean` lowering partial applications (a `LetValue.const` with fewer arguments than the function takes) and higher-order indirect calls (`LetValue.fvar`) to `Closure1` dispatch enums.
- **Gate:** Pass all 40 tests in `tests/corpus/m3_perceus_closures/` **plus an allocation-count assertion test**: running `List.map (fun x => x + 1)` on a uniquely owned `List UInt64` of length $100,000$ must allocate **no new list cell** inside `List.map`: it reuses every cell (verified via an allocation counter in `lean_trusted`). Compiled Lean runs `List.mapTR` here and allocates a box for each `UInt64`, so this asks more than Lean does. It holds only because `vxlc` makes the list monomorphic and takes each cell where Lean puts `reset` (section 3.2). The allocation tests include a case where the dead value and the new value are in the same block. A drop that comes too late shows only in that case.

##### Milestone 4 (Parallel Pure-Vx Runtime Worktrees — ~1,700 LoC)

- **Worktree 4A (`M4A` — `nat.vx` & `int.vx`):** `stdlib/std/bigint.vx` already has `BigInt` and `Rational` with `u32` limbs. Extend or wrap it before you write limb arithmetic from zero, and add Lean's rules on top. Implement `enum Nat { Small(u64), Big(Shared<SliceBuf<u64>>) }` with pure-`u64` 32-bit split wide multiplication, schoolbook/Karatsuba multiply, Knuth Algorithm D multi-limb division, bitwise ops, GCD, and radix-10 string conversion.
- **Worktree 4B (`M4B` — `array.vx`, `string.vx`, `st.vx`):** Implement `CowArray<T>`, `ByteBuf`, UTF-8 `LeanStr` (`utf8ByteSize`, `Iterator`, `Substring`), and `STRef<T>`.
- **Gate:** Pass 100% of standalone Vx property tests plus `tests/corpus/m4_nat_strings/` ($1000!$, RSA-sized modular exponentiation, `Array.qsort` mutating uniquely owned buffers in place, and multi-byte emoji/CJK string slicing).

##### Milestone 5: `LeanGlobals`, `Root` Rights Threading, `Task`, & `@[extern]` Wiring (~1,750 LoC)

- **AI Agent Task:** Implement `ThreadEffects.lean` computing call-graph reachability for `globals: &LeanGlobals` (extracting closed terms and lowering them with `rc = 0`) and the rights of `root: Root` (replacing `IO.RealWorld`). Implement `io.vx`, `task.vx` (a pool of worker tasks that `main` starts, including `mark_mt` recursive atomic RC promotion on `Task.spawn`), and complete `Extern/InitTable.lean` covering all ~180 `Init` `@[extern]` symbols.
- **Gate:** Pass `tests/corpus/m5_io_tasks/`, compiling real multi-file CLI programs that read files, mutate `IO.Ref` state, spawn parallel `Task.map` jobs over shared persistent trees without data races, and pass `vxc`'s race and borrow checks. The race check proves something only if `Shared<T>` states a true `Send` fact (open decision 1 in the Corrections).

##### Milestone 6: Lake Facet Packaging & Ecosystem Verification (~700 LoC)

- **AI Agent Task:** Add `module_facet vx` and `package_facet vxExe` to the Lake package. A custom facet is written in Lean, so this step may change `lakefile.toml` to `lakefile.lean`. Then any Lean 4 project can add `vxlc` as a Lake dependency and run `lake build :vxExe` end-to-end. Harvest 200+ computational tests from Lean 4's upstream `tests/compiler/` directory plus computational `Std` (`HashMap`, `TreeMap`, `BitVec`) and `Batteries`, and a small chosen set of `Mathlib` number-theory/matrix programs, into CI. Most of Mathlib is `noncomputable` or proofs, so it is not a target. A closure enum depends on the whole program, so a facet that builds one module at a time conflicts with section 4.2 (open decision 2 in the Corrections).
- **Gate:** 200+ upstream Lean compiler tests pass bit-identically against `EmitC`, `vxc` compiles with zero errors on 1 thread and 16 threads with byte-identical output, and `vxc --audit` confirms zero untrusted assumptions exist outside the `lean_trusted` package.
