//===- diagnostic.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Diagnostic reporting module for formatting and displaying compiler errors and warnings.
//
//===----------------------------------------------------------------------===//

use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// Source-level location for diagnostics with line/column information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSpan {
    pub line: usize,
    pub column: usize,
    pub length: usize,
    /// The macro expansion that wrote the code at this place, or 0 for source code.
    pub expansion: u32,
}

impl SourceSpan {
    pub fn new(line: usize, column: usize, length: usize) -> Self {
        Self {
            line,
            column,
            length,
            expansion: 0,
        }
    }

    /// Convert from the AST-level Span (which has the same fields).
    pub fn from_ast_span(span: &crate::syntax::Span) -> Self {
        Self {
            line: span.line,
            column: span.column,
            length: span.length,
            expansion: span.expansion,
        }
    }
}

/// For each file, the place to report the code of each macro expansion at, by the expansion id
/// less 1. It is the macro call when another file declares the macro, because the places in such
/// code are in that other file. `None` keeps the places in the code.
pub type MacroCallSites = std::sync::Arc<
    std::collections::HashMap<crate::symbol::Symbol, Vec<Option<crate::syntax::Span>>>,
>;

/// Stable warning/error codes for diagnostics.
/// Warning codes use the W prefix, error codes use the E prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiagnosticCode {
    // --- Warnings (W1xxx) ---
    /// Unused variable binding
    W1001,
    /// A function in the program's own file that nothing calls, directly or through other
    /// functions, starting from `main`.
    W1002,
    /// Unreachable code after return, break, or continue
    W1003,
    /// `let mut x` where `x` never changes: it is never assigned, never borrowed `&mut`, and no
    /// method that changes it is called on it. The `mut` can go.
    W1004,
    /// A `let` that reuses a name already declared in the same block, so the first value can
    /// no longer be named.
    W1005,
    /// `&&x`, a borrow of a borrow, where `&x` was probably meant.
    W1006,
    /// An `as` cast that widens, such as `x as i64` when `x` is an `i32`. It cannot lose a value,
    /// and `i64::from(x)` says so.
    W1007,
    /// A match arm whose body is empty, such as `1 => {}`.
    W1008,
    /// Unused function parameter
    W1009,
    /// An `unsafe` block with nothing inside it that needs `unsafe`.
    W1010,
    /// An `as` cast to the type the value already has, such as `x as i32` when `x` is an `i32`.
    W1013,
    /// An `as` cast of a number known while compiling that does not fit the target type, such
    /// as `100000 as i8`, which gives -96. For a cast to `usize`, such as `(-1i64) as usize`, the
    /// program stops at that cast.
    W1014,
    /// `*&x`, a borrow that is dereferenced at once. It is the same as `x`.
    W1020,
    /// A `transfer` into the memory the value is already in. It only makes a copy.
    W1022,
    /// `spawn on(Topology::Current)`: the region runs where the code around it already runs.
    W1023,
    /// Implicit cross-topology transfer inserted via a `Relocatable` impl (a real data
    /// movement happens silently at the use site; write the transfer explicitly to
    /// silence).
    ///
    /// `Relocatable` answers "may this value move implicitly?" and is keyed on a user
    /// type. That is a different question from "what code moves bytes across this
    /// hardware edge?", which is `impl Transfer<Memory::A, Memory::B> for Topology::X`.
    /// Both were called `Transfer` before Vx#353.
    W1024,
    /// Use of a user-defined topology with no registered descriptor (not declared via
    /// `Topology <Name> { ... }` and not registered by a plugin). Often a typo of a
    /// built-in; defaults to host-like placement.
    W1025,
    /// A user-defined topology's memory is unreachable from the host (no transfer path),
    /// so data can never be moved to it. See the topology coherence check.
    W1026,
    /// A declared `relaxed` transfer edge does not preserve visibility (the seam engine
    /// shows a consumer may read stale data). See the topology coherence check.
    W1027,
    /// The working set of a memory space exceeds `capacity`, but the space is declared
    /// `overcommit`, so the cumulative-budget errors (E6010, and the cross-call E6027/E6028)
    /// are downgraded to this warning.
    W1028,
    /// A tensor placed in a memory space that declares a `capacity` has a *dynamic* (non-
    /// literal) shape, so the capacity check (E6009/E6010) could not run — the placement is
    /// unverified. Silence by making the shape static, or bounding it. Emitted only
    /// when the destination space actually declares a capacity.
    W1029,
    /// A topology's device index is not a compile-time constant (`GPU[i]` for a runtime `i`), so
    /// it cannot be resolved to a device instance and falls back to index 0. Every such spawn
    /// therefore targets the same device. Vx models one representative device per declared kind
    /// (#284), so a fleet program should index with constants or const generics.
    W1030,
    /// A proof obligation could not be discharged because no SMT solver was available, so the
    /// property is **unverified** rather than proved. Distinct from W1027, which means the solver
    /// ran and found a violation. Emitted only under `VX_ALLOW_UNVERIFIED`; without it a missing
    /// solver is an error, because silence used to be indistinguishable from success (Vx#374).
    W1031,
    /// The loop of a `spawn` region runs on one thread although each pass writes only memory of
    /// its own, so its passes could run at the same time. The warning points at what stops it: a
    /// call the compiler cannot show writes nothing, inline MLIR, a read of a row another pass
    /// writes, a `break` out of the loop, and the like. A region that calls `barrier()` asks
    /// for blocks and threads, so it is warned about whenever it runs on one thread, with the
    /// first thing that stopped the split: two threads that may write the same element, a `break`
    /// out of a loop that holds a `barrier()`, a write to block-shared memory with no `barrier()`
    /// after it, and the like.
    W1033,
    /// The program writes a variable that a closure copied, and uses the closure after the
    /// write. The closure keeps the value that it copied, so it does not see the write. A later
    /// release makes this an error (K4).
    W1034,
    /// A `match` arm in a `loop` or `while` can take `Cancelled` from a wait and stays in the
    /// loop. In a cancelled task each wait gives `Cancelled` at once, so the loop never ends (F4).
    W1035,
    /// A `drop` calls `send` or `recv`, which wait with no time limit of their own, outside the
    /// body of a call of `within`. A drop runs with cancellation off, so when the other end never acts, the
    /// wait holds up the drop until the limit of the drop: its type's `wait_limit`, 10 seconds by
    /// default. Then the wait gives up, as in a cancelled block. A `wait_limit` that calls them
    /// gets the warning too, because it runs before the drop and should only return a time.
    W1036,
    /// The tile of the sums of a lane matmul in a GPU kernel stays in shared memory, which makes
    /// the kernel slower. On a GPU with tensor cores, the compiler keeps the tile in registers
    /// when each use of the tile takes the row of its subgroup. The warning names the use or the
    /// matmul that keeps the tile in memory. With the tile in `Memory::REG`, the compiler keeps
    /// the tile in registers or reports an error (E6033).
    W1037,
    /// A `tasks` block that can fail, whose value nothing uses. When the block fails, the code
    /// after it goes on, and nothing sees the error.
    W1038,
    /// `?n` gives an extent the name of a constant or a const parameter. In the function, `n`
    /// is the extent, so the function cannot use the constant.
    W1039,
    /// The SMT solver could not start, so the compiler could not prove a condition that needs it.
    /// The warning gives the reason once for the compile, and each failed proof gives its own
    /// error. `VX_SOLVER=z3` uses z3 in place of the solver written in Vx.
    W1040,
    /// A `transfer` in a loop of host code copies a variable that the loop does not change, so
    /// each pass makes the same copy. A copy from a GPU also waits for the GPU. Put the
    /// `transfer` before the loop. A loop that uses the variable in another way gets no
    /// warning, because the use can change it, for example in a function that gets a `&`.
    W1041,

    // --- Parser Errors (E1xxx) ---
    /// Unexpected token
    E1001,
    /// Unexpected end of file
    E1002,
    /// Expected identifier
    E1003,
    /// Expected type
    E1004,
    /// Expected expression
    E1005,
    /// Unclosed delimiter (paren/brace/bracket)
    E1006,
    /// Missing semicolon
    E1007,
    /// Missing comma
    E1008,
    /// Invalid operator
    E1009,
    /// Unknown topology variant
    E1010,
    /// Unknown memory space
    E1011,
    /// Unknown element type
    E1012,
    /// Invalid macro invocation syntax
    E1013,
    /// Macro expansion went too far: macro calls nest more than 128 deep, each in the code that
    /// the call before it wrote, or the macro calls of one file write more than 1,000,000 tokens.
    /// A macro that calls itself with no end is the usual cause.
    E1014,

    // --- Name Resolution Errors (E2xxx) ---
    /// Undefined variable
    E2001,
    /// Undefined function
    E2002,
    /// Unknown enum
    E2003,
    /// Unknown enum variant
    E2004,
    /// Unknown struct field
    E2005,
    /// Module does not export function
    E2006,
    /// Method not found on type
    E2007,

    // --- Type Errors (E3xxx) ---
    /// Type mismatch in variable declaration
    E3001,
    /// Type mismatch in return
    E3002,
    /// Type mismatch in function argument
    E3003,
    /// Type mismatch in binary operation
    E3004,
    /// Type mismatch in relational operation
    E3005,
    /// Type mismatch in logical operation
    E3006,
    /// If branch type mismatch
    E3007,
    /// Enum payload type mismatch
    E3008,
    /// Enum payload arity mismatch
    E3009,
    /// Function argument count mismatch
    E3010,
    /// An `as` cast between two types that it does not convert, such as from an integer or a
    /// float to `bool`. Rust refuses the same casts. A comparison such as `x != 0` says which
    /// values count as true.
    E3011,
    /// Type mismatch in struct field initialization
    E3012,
    /// Missing struct field in initialization
    E3013,
    /// Range type mismatch
    E3014,
    /// Trait not implemented
    E3015,
    /// A generic call that leaves one of the callee's type parameters unbound: no argument
    /// fixes it, and no type declared for the result does either. Left alone, the parameter
    /// travelled into the instance's symbol name as its bare letter and `sizeof<T>()` folded
    /// to 8, so a buffer was sized for an element type that was never chosen. Spell the type
    /// argument out, as `Vec<i32>::new()`, or give the result a type, as
    /// `let v : Vec<i32> = Vec::new();`.
    E3016,
    /// Closure argument count or type mismatch
    E3017,
    /// An array literal whose elements are not scalars, are not all of one type, or which is
    /// empty. A number literal takes the type of the other elements; a typed value needs `as`.
    ///
    /// An array literal lowers to `tensor.from_elements`, whose element type must be a scalar,
    /// so `[a, b]` for tensors -- placed or not -- has nothing to lower to, and an empty
    /// literal has no element type to give it. Both used to be accepted by the checker (the
    /// element type silently stayed at its `f32` default) and then crash codegen with an
    /// internal error rather than a diagnostic. See Vx#354.
    E3018,
    /// A `match` arm whose integer literal cannot be represented in the scrutinee's type.
    ///
    /// The arm can never be selected, so the program does not mean what it says. Codegen used to
    /// parse the literal with a zero fallback, which turned an unrepresentable arm into a
    /// comparison against 0 -- so the arm fired for scrutinee 0, the most common value there is,
    /// with no diagnostic.
    E3019,
    /// A static call to a method several traits supply, where no impl takes the argument types
    /// written.
    ///
    /// Reported instead of an ambiguity (E3035), because ambiguity is not what went wrong: the
    /// call named one thing and the arguments ruled every candidate out. The message lists the
    /// impls that do exist, which is the edit.
    E3036,
    /// A `match` that no arm is guaranteed to match.
    ///
    /// A match over an enum must name every variant or carry a wildcard arm, wherever it sits.
    /// The uncovered value falls through, and when every written arm returns, the function
    /// falls off its end and hands back whatever was in the return slot.
    ///
    /// A scrutinee that is not an enum cannot be enumerated, so it is only asked for a wildcard
    /// in value position, where the fall-through edge would otherwise have no value to carry --
    /// codegen used to paper over that by evaluating the whole match to a constant zero.
    ///
    /// A `match` at the end of a function is in value position, because it gives the value that
    /// the function returns. So a `match` on a number whose arms all `return` needs a `_` arm
    /// there too.
    E3020,
    /// An enum variant whose payload is a `Pinned` or `Ref` tensor.
    ///
    /// A payload tensor is stored as its memref descriptor. Its drop frees a tensor in a memory
    /// space through the plugin that the memory's type names. `Pinned` and `Ref` give the
    /// location outside the tensor type, so the drop does not know it, and such a payload is
    /// refused.
    E3021,
    /// An `extern` function whose signature mentions a tensor.
    ///
    /// A tensor is a memref, and lowering expands a memref parameter into the seven scalars of
    /// its descriptor -- allocated pointer, aligned pointer, offset, and a size and stride per
    /// rank. So `fn c_take(t : Tensor<f32, [?, ?]>) -> i32` declares a C symbol taking seven
    /// arguments, which is not a signature anyone writes on the C side; the call links by name
    /// and passes something the callee never agreed to. Take a raw pointer and build the tensor
    /// in Vx (`Tensor<f32, [?, ?]>::from_ptr_2d`), which is what the corpus already does.
    E3022,
    /// A shaped tensor initialized from a scalar.
    ///
    /// `let a : Tensor<f32, [128, 64]> = 1.0` allocated and filled a whole buffer from something
    /// that reads as an assignment, and the two codegen paths disagreed about it: the AST path
    /// emitted the allocation and a `linalg.fill`, the flat path kept the bare constant and
    /// handed an `f32` to a call expecting a memref. `Tensor<T, [..]>::fill(v)` is the spelling.
    /// The rank-0 wrap (`Tensor<f32, []> = 1.0`) is a different thing and stays legal.
    E3023,
    /// `.shape[i]` on a tensor. It answered on any value, not only a tensor, and typed its
    /// answer as a rank-0 tensor. `extent(i)` is the read of a run-time extent.
    E3024,
    /// `extent(i)` with an index that is not a literal below the tensor's rank. Rank is
    /// static, so the index is checked here rather than read past the descriptor at run time.
    E3025,
    /// A placement query (`.topology()`) the checker cannot decide. Placement is a fact of the
    /// receiver's type, compared with `Some(Topology::..)` or `None`; it has no run-time value.
    E3026,
    /// A function with a non-void return type whose body can complete without returning. Reported
    /// here rather than left to codegen, where it surfaced as an MLIR verifier message naming an
    /// operation, with no source location.
    ///
    /// A `match` on a number with no `_` arm does not return on every path, so a body that ends
    /// in one can complete. An arm of a `match` that ends in one can complete too. It gets this
    /// error when its own `match` must give a value.
    E3028,
    /// A type name in a signature that names no declaration. An unknown name in type position
    /// parses as a user nominal, so without this a typo -- or a type constructor removed from the
    /// language -- compiled silently and did nothing.
    E3029,
    /// An operator applied to operand types it is not defined on -- `%` on a shaped tensor,
    /// `+`, `-`, `*`, `/` or `%` on a `bool`, or `-` on an unsigned integer or a `bool`. For
    /// `%`, the flat emitter would decline and fall back to a path that cannot lower it
    /// either, and an `i1` operand would reach `arith.remsi` and verify. `-` on an unsigned
    /// integer would wrap with no error, and `true + true` would be `false`.
    E3030,
    /// `impl Copy for X` where one of `X`'s fields is a type that moves. `Copy` promises a
    /// value survives being assigned elsewhere, and a field that does not survive it breaks
    /// that promise for the whole type -- which would be a way to duplicate a tensor, or any
    /// other placed value, without saying so. In `impl<T> Copy for Twice<T>`, a field of type
    /// `T` needs the bound `T : Copy`. A type with a `Drop` impl cannot be `Copy` either,
    /// because the drop of a `Copy` value does not run.
    E3031,
    /// A chain of generic instantiations that does not end -- `f<N - 1>()` whose base case
    /// is never reached. Reported here rather than left to run out of stack, which gave no
    /// file, no line and no message.
    E3032,
    /// A `comptime` block the evaluator could not finish. The block runs during compilation
    /// and leaves nothing behind, so one that cannot be run has no meaning -- and used to be
    /// emitted as ordinary run-time code, which hid the fact entirely.
    E3033,
    /// A `comptime` block inside another one. The outer block already runs at compile time,
    /// so the inner one asks for nothing extra, and nesting them is what made a block's
    /// value depend on evaluating a closure defined inside another block.
    E3034,
    /// A method name that more than one `impl` block defines for the same type. The impls
    /// are kept in a hash map, so which body a call reached used to change from one run of
    /// the compiler to the next; refusing the call is the only answer that is the same twice.
    /// Naming the trait, as in `Display::fmt(&x, f)`, chooses one impl.
    ///
    /// Two impls with no trait can also define one method, and both can apply to one value, as
    /// `impl<T> Two<T, i32>` and `impl<T> Two<i32, T>` do for a `Two<i32, i32>`. A method call
    /// `x.f()` uses the impl for the most specific type, whatever the order of the impls. When
    /// no impl is for a more specific type than the others, the call is this error. A bound
    /// does not make a type more specific. Give the method a different name in each impl.
    E3035,
    /// An impl of a trait that declares an associated type does not bind it. The trait's
    /// signatures are written against `Self::Item`, so with no binding there is nothing to put
    /// in their place, and the method's type becomes whatever the impl happened to write.
    E3037,
    /// `type Item = ..` in an impl whose trait declares no `Item`. Usually a misspelling:
    /// nothing reads the binding, so it would go on meaning nothing, in silence.
    E3038,
    /// `I::Item` disagrees with the impl for what `I` is: an argument bound it to one type and
    /// that impl binds `Item` to another.
    E3039,
    /// `I::Item` where no impl for what `I` is binds an associated type named `Item`: `I` has
    /// no such bound, or the name is misspelled.
    E3040,
    /// A struct field that names `I::Item`. Fields are laid out from the struct's parameters
    /// alone, so the projection is made a parameter instead, as `Map<I, F>` does with its
    /// closure.
    E3041,
    /// A bound on a type parameter, `T : Name`, where no trait called `Name` is declared or
    /// imported. Usually a misspelling or a missing `import`.
    E3042,
    /// A `for` loop over a reference to a type with no method to iterate it by. The loop
    /// calls `iter()` for `for x in &c` and `iter_mut()` for `for x in &mut c`, as Rust's
    /// collections do, so the type needs the one the loop asks for.
    E3043,
    /// A top-level `const` whose value is not known while compiling, or does not fit its
    /// declared type. A `const` holds a number or a `bool`: a literal, or arithmetic on
    /// literals and other `const`s. A `const` table holds a list of number literals, and is
    /// read one number at a time, as `TABLE[i]`.
    E3044,
    /// An integer literal that does not fit its type, such as `300` for a `u8`. A `usize`
    /// holds 0 up to the largest `i64`. A literal with no suffix is at most an `i64`, unless the
    /// code around it gives it a type: write `0x8000_0000_0000_0000u64` for a `u64`. A literal
    /// that needs more than 64 bits needs a type that holds it, such as `u128` or `u256`.
    E3045,
    /// A `for` loop over a tensor that is not a variable or a flat array literal, such as one a
    /// function call returns, or a nested array literal. The loop reads the tensor by index, so
    /// it needs a name: bind the tensor with `let` first. Also a loop over `&mut t`: the loop
    /// gives copies of the elements, so it cannot change them.
    E3046,
    /// A `reshape` call the compiler cannot check: the new shape has a different number of
    /// elements than the tensor (without `PadMode::Pad` or `PadMode::Trim`), a size is not known
    /// while compiling, or the arguments are not a shape such as `[4, 4]` and an optional
    /// `PadMode`. Also a `broadcast` whose new shape does not fit the tensor: an extent of the
    /// tensor is neither 1 nor the extent of the new shape, lined up from the right, or the new
    /// shape has fewer axes.
    E3047,
    /// An `if` with no `else` whose value is used, as in `let u = if c { .. };`. When the
    /// condition is false there is no branch to give a value. Add an `else`, or use the `if`
    /// as a statement.
    E3048,
    /// Two impls of the same trait for the same type: `impl Describe for Point` written twice,
    /// in one module or in two. A type has one impl of a trait, so a call could not choose
    /// between them. Remove one.
    E3049,
    /// A pattern inside a variant's payload that is not a name or `_`, such as the `3` in
    /// `Val(3)` or the `Inner::A(v)` in `Wrap(Inner::A(v))`. The compiler does not test such a
    /// pattern when it chooses an arm, so the arm would be taken for any payload. Bind the
    /// payload to a name and test it in the arm, with an `if` or another `match`.
    E3050,
    /// A `match` pattern of another type than the value matched: a variant of another enum, such
    /// as `Other::Red` in a `match` on a `Color`, a variant of an enum in a `match` on a number,
    /// `true` in a `match` on an `i32`, or `1` in a `match` on a `bool`. Write a pattern of the
    /// matched value's type.
    E3051,
    /// Arithmetic on fp8 or fp4 values (`f8e4m3`, `f8e5m2` or `f4e2m1`) with no written result
    /// type, as in `print(a * b)`. The compiler computes in f32 and rounds once to the written
    /// type, so the program must write it: `let c : f32 = a * b;`. Also `+=` and the other
    /// compound operators on these values, and any operator on tensors of them.
    E3052,
    /// An impl of `Send` or `Sync` with no `unsafe`, as in `impl Send for Handle {}`. The compiler
    /// derives both from the fields, and a raw pointer is neither. An impl claims one for a type
    /// that holds a raw pointer, and the compiler cannot check the claim. Write
    /// `unsafe impl Send for Handle {}`.
    E3053,
    /// `unsafe impl` of a trait other than `Send`, `Sync` or `Owned`, or of no trait at all. Only
    /// those three traits make a claim that the compiler cannot check. Remove `unsafe`.
    E3054,
    /// A task takes a value that is not `Send`, or reads a variable whose type is not `Sync`.
    /// A task that moves a value, copies it or writes it needs `Send`. A task that reads a
    /// variable in place shares it with the code around the task, so it needs `Sync`. The error
    /// names the field that makes the type fail.
    E3055,
    /// `spawn { .. }` outside a `tasks { .. }` block. The end of the `tasks` block waits for each
    /// task, so a task cannot outlive the variables it uses. A `spawn` in a closure, or directly in
    /// another task, is outside the block too. Put the `spawn` in a `tasks` block of its own.
    E3056,
    /// A task handle used in a way other than `h.join()`, or a `spawn` that is not the value of a
    /// `let` or a statement of its own. A task must not leave its `tasks` block, so the program
    /// cannot return a handle, store it, or pass it to a function. Write
    /// `let h = spawn { .. };` and later `h.join()`.
    E3057,
    /// A `break` or `continue` that leaves a task, a `return` with a value in a task that has no
    /// handle, or a task that joins another task. A `return` in a task ends the task, and its
    /// value is the result of the task. A task cannot join another task yet. Join both tasks in
    /// the `tasks` block.
    E3058,
    /// An `extern` declaration of `malloc`, `calloc`, `realloc`, `aligned_alloc` or `free` whose
    /// type is not C's. The compiler calls these functions too, and it can share only a
    /// declaration of C's type. A size is a 64-bit integer: `usize`, `i64` or `u64`. A pointer is
    /// a raw pointer to host memory. `free` returns nothing.
    E3059,
    /// A task that can fail, used in a way that could lose its failure. A task whose body gives
    /// `Result<T, E>` can fail, and its `join()` gives the `T`. When the task failed, the join
    /// leaves the `tasks` block, and the block gives the `Err`. So the task needs a handle,
    /// `let h = spawn { .. };`, and a join in its own block that always runs after the `spawn`.
    /// The block must give a `Result<U, E>` with the same `E`.
    E3060,
    /// An impl of a trait does not write a method that the trait requires: one the trait
    /// declares with no default body. A call to that method would otherwise fail where it is
    /// called, with "method not found", though the fault is in the impl.
    E3061,
    /// A struct literal that writes its fields in an order other than the struct's declaration.
    /// The fields run in the order the source writes them, so `P { y : f(), x : g() }` would run
    /// `f` before `g` and store `y` before `x`. Write the fields in the order the struct declares
    /// them.
    E3062,
    /// A `?` that cannot pass its error up. `x?` takes a `Result<T, E>`. It gives the `T` of an
    /// `Ok`, and it passes an `Err` up unchanged: to the function, which must return a
    /// `Result<_, E>` with the same `E`, to its closure, which must return one, or to its task or
    /// `tasks` block, which must give one. A `?` in a closure needs the closure's type written,
    /// `|x| -> Result<T, E> { .. }`. `?` does not convert the error. `.map_err(..)` converts it.
    E3063,
    /// A `break` or `continue` with no loop around it in its own function or closure. A closure
    /// body is not inside a loop around the closure, because the closure can run after the loop
    /// ends.
    E3064,
    /// A range index `q[a..b]` with ends that are not integers, or with literal ends and no rows
    /// (`q[2..2]`, `q[3..1]`). With literal ends, the number of rows, `b - a`, is part of the
    /// type of the range. With other ends, the type has `?` rows. A range past the last row is
    /// E8003.
    E3065,
    /// An `impl` in the wrong file, or with the wrong `extern`. Only the file that declares a
    /// struct or an enum writes a plain `impl` of it. `core` and `std` declare the built-in types,
    /// such as `i32` and `Tensor`. An impl in another file, for example to break an import cycle,
    /// is `extern impl`, so that a review finds each one. An `extern impl` in the file of the
    /// type is an error too. A macro cannot write `extern impl`: write it in the file.
    E3066,
    /// A read or a write through a `void` pointer, as `*p` or `p[i]`. A `*const void` is only an
    /// address, for example one that `p as *const void` made to give to a C function. It has no
    /// element type, so the compiler does not know what to read.
    E3067,
    /// A call that gives one extent name two different extents. In `fn add(a : Tensor<f32,
    /// [?n]>, b : Tensor<f32, [?n]>)`, both `?n` are one extent, so `add(x, y)` with the extents
    /// 5 and 7 is an error. When the compiler does not know an extent, it does not check it.
    E3068,
    /// A variable of the body with the name of an extent, or an assignment to an extent name.
    /// `?n` in the type of a parameter makes `n` a variable of the body that nothing changes.
    E3069,
    /// A shape in `Tensor<T, [..]>::new([..])`, `::uninit([..])` or `::fill([..], v)` that does not match the type. The shape is a list in brackets with one extent for each dimension,
    /// and a fixed dimension gets the extent of the type: `Tensor<f32, [?, 4]>::new([n, 4])`.
    E3070,
    /// Two `extern` declarations of one C function with different types. Both name one C
    /// symbol, so only one of the types can be right. Declare the function once, or give each
    /// declaration the same type. A raw pointer or a reference can point at any type.
    E3072,
    /// A C function with a struct parameter or result, used as a value, as in
    /// `let f = c_function;`. C passes a struct in other registers than Vx does, and the type
    /// of the value does not say which of the two the function is. So a call through the value
    /// would pass the struct the wrong way. Call the C function by its name.
    E3073,
    /// A call of `String::from_literal` whose argument is not a string literal. The argument can
    /// also be a `let` without `mut` whose value is a string literal. The call needs no `unsafe`
    /// because the compiler makes each literal, so it knows that the bytes are a C string. It
    /// does not know that for another pointer. For such a pointer, call `String::from_c_str` in
    /// `unsafe` code.
    E3074,
    /// A C function, declared in an `extern` block, that takes or returns an `i256` or a `u256`.
    /// C passes a 256-bit `_BitInt` in memory, but this compiler passes a 256-bit integer in
    /// registers, so C would read a wrong value. Pass a pointer to the value.
    E3075,

    // --- Borrow/Ownership Errors (E4xxx) ---
    /// Use of moved or consumed linear variable
    E4001,
    /// Cannot access mutably borrowed variable
    E4002,
    /// Cannot borrow as mutable (already immutably borrowed)
    E4003,
    /// Cannot borrow (already mutably borrowed)
    E4004,
    /// A value that points into this function's stack frame would outlive the function: a
    /// reference to a local, or a closure that uses one, returned (on its own or inside a
    /// struct), stored through a reference, or passed to a call that could store it there.
    /// What it points at is gone once the function returns. The same holds inside a function
    /// for a block: a variable declared outside a block cannot be given a value that points
    /// at a variable declared inside it. Nor can a variable keep a reference into a value with
    /// no name, such as `make_vec()` in `let r = &make_vec();`, when that value is dropped at
    /// the end of its statement. A closure cannot return a reference to its own parameter, or to
    /// the copy it keeps of a variable it uses (`|| &x`): each call has its own frame. A value
    /// whose `drop` can read a reference cannot hold a reference to a variable that is declared
    /// after it in the same block, when the type of that variable implements `Drop`. A block
    /// drops its variables in reverse order of declaration, so that variable is dropped first.
    /// Declare it before the value that holds the reference.
    E4005,
    /// An assignment through a shared reference: `*r = v`, `r.f = v` or `r[i] = v` where
    /// `r` is a `&T`. A shared reference only reads; writing needs a `&mut T`. A view through a
    /// `&`, such as `t[2]` with `t : &Tensor<..>`, only reads too: it cannot be declared `mut`,
    /// written, borrowed `&mut` or used for a `&mut self` call. The same for a
    /// `*const T` pointer and for a view of memory made from one: a write, a `&mut` borrow or a
    /// `&mut self` call through it. Writing needs a `*mut T`. A call through `f : &F` of a
    /// closure that changes a value it captures is one too. Pass the closure by value or as `&mut`.
    E4006,
    /// A value moved while a borrow of it is still used afterwards: `let r = &a; let b = a;`
    /// followed by a use of `r`. The borrow would point at a value that has moved away. A call
    /// uses its receiver after its arguments run, so `v.push(take(v))` and `&mut v[take(v)]`
    /// are such moves too.
    E4007,
    /// A value moved out from behind a reference: `let b = *r;` where `r` is a reference to a
    /// type that is not `Copy`. The reference does not own the value, so it cannot give it
    /// away. Copy or clone it instead. A method that takes `self` by value, called as `r.f()`,
    /// takes `*r` the same way, and so does a call through `f : &F` of a closure that moves a value
    /// it captures. A `match` on a reference binds references to parts of the value behind it,
    /// so `match r { Two::Both(p) => p.left }` cannot move `p.left` either. Through a raw pointer,
    /// `let b = *p;` and `let b = p[i];` are refused when the value has something to drop,
    /// since its owner drops it too. Only an `unsafe fn` such as `core::ptr::read(p)` may take
    /// it out.
    E4008,
    /// An assignment to a variable, or a field or element of it, while a `&` borrow of it is
    /// still used afterwards: `let r = &x; x = 2;` and then a use of `r`. The borrow would see
    /// the value change under it. A call uses its receiver, and what its earlier arguments
    /// borrow, after its arguments run. So in `g[0].push(if c { g = h; 1 } else { 0 })`, the
    /// argument must not assign `g`.
    E4009,
    /// A change to a variable declared without `mut`: assigning it, or a field or element of
    /// it, borrowing it `&mut`, or calling a method that takes `&mut self` on it. Declare it
    /// `let mut x`, or for a parameter `mut x : T`.
    E4010,
    /// A view of a tensor (a row `q[i]` or a field `h.t`) used where a tensor of its own is
    /// held: stored in a variable that already exists (`t = q[i]`) or a struct field
    /// (`h.t = q[i]`, `Holder { t : q[i] }`), passed to a function that takes the tensor by
    /// value (`f(q[i])`), or returned from a function that returns a tensor by value
    /// (`return q[i]`). A view shares its owner's memory and is not a copy. Bind it to a new
    /// variable with `let`, pass `q[i].clone()`, take the parameter by reference, or return a
    /// reference (`-> &mut Tensor<..>`).
    E4011,
    /// A call to the `drop` method of a `Drop` impl by hand: `x.drop()`. `drop` runs when the
    /// value is dropped, so calling it as well would run it twice. Write `drop(x)`, from
    /// `core::mem`, to drop a value early.
    E4012,
    /// A field moved out of a value that must keep it: `let x = p.a` where `p`'s type
    /// implements `Drop`, whose `drop` needs every field, or `let x = make().a`, where the
    /// value has no name and drops all its fields at the end of the statement. Borrow the
    /// field (`&p.a`), clone it, or bind the value to a variable first.
    E4013,
    /// A task that can still run when a variable that it uses ends or changes. A task in a loop
    /// that the same pass does not join runs at the same time as the next pass, so it must not
    /// write a variable from outside the loop, or read one that the loop writes. A task must not
    /// use a variable that ends before its `tasks` block, such as one of the loop body. Join the
    /// task in the same block: `let h = spawn { .. };` and then `h.join();`. A `return`, `break`
    /// or `continue` that leaves two `tasks` blocks waits only for the tasks of the inner one, so
    /// it cannot drop a value from outside the inner block yet.
    E4014,
    /// A `spawn` region that moves a value from the code around it: `let x = t;` or `f(t)`
    /// with a parameter that takes `t` by value, where `t` is declared before the region. The
    /// region only borrows what it uses, and the function drops `t` after the region. Borrow it
    /// (`&t`), or clone it (`t.clone()`).
    E4015,
    /// A borrow clause that is not well formed, or one that the body does not keep. In
    /// `ensures !points_into(return, *p)` the result cannot point into the memory under `*p`, and
    /// in `ensures !reaches(return, *p)` it also cannot point where a reference in `*p` points. In
    /// `ensures !keeps(p)` the body stores `p`, or a reference read through it, nowhere that
    /// outlives the call. `p` is a reference parameter. Each borrow clause is an `ensures` of its
    /// own.
    E4016,
    /// A closure that runs only once is copied, returned, passed or written outside a `let`. A
    /// closure whose body moves a value that it captures can run only once, because a second
    /// call would move the value again. Write such a closure in a `let` with no type, and call
    /// it there. A second call of it is E4001.
    E4017,
    /// A broadcast, or a view made from one, where the elements of a tensor must be in one block
    /// of memory: an argument of a function, a `&Tensor` part of a struct or tuple literal, an
    /// input of an `mlir!` block, a tensor that a closure captures, or the tensor of `reshape` or
    /// `transpose`. `t.broadcast([3, 4])` repeats the elements of `t` and does not copy them. A `&`
    /// variable that points to a broadcast, as `r` after `let r = &wide`, is one too. Pass a copy,
    /// made with `.clone()`.
    E4018,
    /// A write through a broadcast, or through a view made from one: an assignment to an element
    /// or a row of it, or a `&mut` borrow of it. Each element of the tensor shows at many indexes
    /// of the broadcast, so one write would change all of them. A broadcast is read-only, as in
    /// NumPy. Write to the tensor itself, or to a copy made with `.clone()`.
    E4019,
    /// A compound assignment such as `v += x` to a variable that a `let` made a view. Such a view
    /// is a row `q[i]`, a field `h.t`, `q.reshape(..)`, or a view of memory from a pointer. `+=` changes the
    /// elements of a tensor in place, and a view does not own its elements. Change the tensor
    /// that owns them (`q += x`), or give the variable a new tensor with `v = v + x`.
    E4020,

    // --- Safety Errors (E5xxx) ---
    /// Unsafe function call outside unsafe block. `Tensor<..>::uninit()` is one: its elements
    /// hold whatever the memory held, so the program says with `unsafe` that it writes each one
    /// before reading it.
    E5001,
    /// An operation that only an `unsafe` block allows, outside one. An access through a raw
    /// pointer, `*p`, `p[i]`, `p.field` or a method call `p.f()`, is one: the compiler cannot
    /// know that the value is still at the address. So is `assume`, and so is a cast from a
    /// `*const` pointer to a `*mut` pointer, because a `*const T` can point to memory that a `&`
    /// borrow keeps unchanged.
    E5002,
    /// Trusted code in a package that `vxc --no-trusted-code NAME` names: an `unsafe` block or
    /// `unsafe fn`, an `mlir!` block, an `extern` function, an `extern impl`, an `unsafe impl`, or
    /// a `requires` of an `extern fn`, which a call from C does not prove. Code that a macro of the
    /// package writes into another file is in the package too. So is code that a macro of another
    /// package writes into a file of the package. A `.vxlib` file of the package is an error too,
    /// because vxc cannot check the compiled code in it. The program that uses the package gives
    /// the flag, so a new version of the package cannot add trusted code without an error.
    /// `vxc --audit` lists the trusted code of a program.
    E5003,
    /// A call of `main`, or `main` used as a value. Only the runtime starts `main`. A `main` that
    /// takes a `Root` makes the capabilities of the program, so a second start would give them to
    /// code that did not get them.
    E5004,
    /// A call of a private function from another file, or such a function used as a value. A
    /// function, an associated function or a method with no `pub` is private to its file, as
    /// in Rust. A `pkg` function is visible to the files of its package only. So a
    /// library can keep a helper that only its own code may call, such as one that reads
    /// through a raw pointer. A struct, an enum, a trait or a constant has a level too, and a
    /// file that the level does not reach cannot name it. A method of a trait impl has the level
    /// of its trait.
    E5005,
    /// A signature that names a type, a trait or a constant that is less visible than the
    /// signature, such as a `pub fn` that takes a `pkg` struct. A caller could then hold a value
    /// of a type that it cannot name. A method of a type is no more visible than the type.
    E5006,
    /// A read or a change of a field from code that the level of the field does not reach. A
    /// field with no level is private to its file. `pub len` lets each file read and change
    /// it. `pub get len` lets each file read it, and only its own file change it. An assignment,
    /// a `&mut`, a method that takes `&mut self`, a struct literal and an `mlir!` block that
    /// makes a value each change a field. A program that links a library through its `.vxlib`
    /// is another package, so it can use a field of the library only where the level is `pub`.
    E5007,
    /// An impl of a sealed trait outside the package of the trait. Each file can use a
    /// `pub sealed trait`, but only its own package can implement it. So the package knows each
    /// impl of the trait, and it can add a method to the trait without breaking other packages.
    E5008,
    /// A use of a `pkg impl` outside its package. A call of a method of the impl uses it. So do an
    /// operator that the impl gives and a call of a generic function whose bound the impl
    /// satisfies. An impl with no level has the level of its trait. A `pkg impl Show for Plan`
    /// still keeps every other package from writing a second impl of `Show` for `Plan`.
    E5009,

    // --- Topology/Hardware Errors (E6xxx) ---
    /// Topology mismatch in function call
    E6001,
    /// Cannot transfer between memory spaces (no hardware path)
    E6002,
    /// A value is used from a topology that cannot see the memory space it lives in.
    /// The diagnostic names the value's space, the visible set of the topology reading it,
    /// and the cost of the transfer that would fix it -- so a misplaced handoff (an
    /// un-transferred KV cache in a disaggregated prefill/decode split, say) is a compile
    /// error that carries its own remedy. A `managed: cached` space the topology can reach
    /// across a declared seam is coherent in hardware and is not reported here. A move of a
    /// tensor reads no element, so a `let`, an argument, a store or a `return` of it is allowed.
    E6003,
    /// Transfer violates the boundary contract at a seam (per-seam local-completeness
    /// / soundness obligation is `sat`; a stale read can violate the contract).
    E6004,
    /// A user-defined topology declaration is incoherent: it cannot see its own default
    /// memory space (`default_space ∉ visibility`). See the topology coherence check.
    E6005,
    /// A `Memory` declaration's `within:` hierarchy forms a cycle (a space contains itself).
    E6006,
    /// A `Memory` sub-space's `capacity` exceeds its parent's capacity (a child cannot be
    /// larger than what contains it).
    E6007,
    /// A `Memory` declaration has a non-positive `capacity`, `bandwidth`, or `granule`.
    E6008,
    /// A statically-shaped tensor placed in a memory space exceeds that space's `capacity`.
    E6009,
    /// The working set placed in a memory space (the sum of its tiles) exceeds `capacity`.
    /// Downgraded to W1028 when the space is declared `overcommit`.
    E6010,
    /// A sub-space's `scope` is broader than its parent's (locality must narrow down `within:`).
    E6011,
    /// The same `Memory` or `Topology` name is declared by two compilation inputs (e.g. a
    /// `--machine` file and the program). Declarations are name-keyed, so one would silently
    /// shadow the other and the machine model in force would depend on load order (#281).
    E6012,
    /// A declared `transfer` edge carries an explicit cost *and* has one derivable from its
    /// endpoints' `bandwidth:` figures. An edge gets exactly one cost source, because two answers
    /// to "what does this hop cost" is not a model: the compiler routed by the declared number and
    /// reported the derived one, and nothing detected the disagreement.
    E6013,
    /// A program stages through host memory while a machine model is in force, and no host was
    /// declared. `--machine` describes an accelerator and says nothing about the machine it hangs
    /// off, so the host end of that seam was being reasoned about without anything describing it.
    /// `--host <file>` names one; `--host default` names the machine compiling the program.
    ///
    /// A host declares no capacity -- host memory is virtual, and a hard limit would reject
    /// programs that page rather than fail -- so this is about the host being *stated* rather than
    /// assumed, not about a budget.
    E6014,
    /// A structurally invalid transfer lowering (`impl transfer A -> B { ... }`): the same edge
    /// implemented twice in one compilation (which one is in force would be load order), or a
    /// lowering with no functions (an empty body cannot move anything, and accepting it would
    /// make `impl transfer` an inert annotation rather than code).
    E6015,
    /// A `Topology` or `Memory` declaration whose identity cannot be relied on. Three forms: a
    /// declared topology tries to override hardware facts of a built-in topology (like `arch:`,
    /// `chip:`, or transfer edges) -- the compiler refuses such overrides, though patching
    /// `dtypes:` is allowed on a topology that owns its memory space (except `CPU`); or two declared names collide
    /// on one dispatch id (custom ids are derived from the name by hashing), in which case which
    /// declaration is in force would be hash-iteration order -- observed as the same program
    /// getting a device image on some runs and not others for a topology, and as a `transfer`
    /// carrying the other space's capacity and granule for a memory space; or a topology whose
    /// `arch:` is not `nvptx64` has `Memory::GPU_HBM` as its memory. That memory belongs to the
    /// built-in NVIDIA GPU, so the tensors of the topology would go to that GPU, and its kernels
    /// would run elsewhere. Give the memory another name.
    E6016,
    /// A misuse of the `raw::` transfer-lowering primitives (Vx#353): a `raw::` call
    /// outside an `impl transfer` body, an unknown primitive name, a tile argument that
    /// is not a bare parameter name (the primitives are indexed, not addressed), a store
    /// into a tile not held by `&mut`, or a wrongly typed index/value.
    E6017,
    /// A `raw::` bounds obligation (`0 <= index < extent`) that could not be proven.
    /// Prove it with a loop bound or invariant the SMT prover can see, or assert it in
    /// an `unsafe` block -- which records the obligation as asserted-not-proven, the
    /// same standing an unverified `spec:` figure has.
    E6018,
    /// `raw::barrier()` anywhere but a top-level statement of the lowering body. The
    /// barrier's contract requires every lane to reach it; under a conditional or a
    /// loop that cannot be guaranteed syntactically, so it is rejected outright
    /// (conservative by design -- restructure the body so the barrier is unconditional).
    E6019,
    /// `raw::async_copy` in a lowering for an edge no declared topology equips with a
    /// copy engine. The capability lives in the machine file (`transfer A -> B
    /// copy_engine`); using an absent primitive is a compile error, not a fallback.
    E6020,
    /// A violation of the async/synchronization discipline in a lowering body: a
    /// destination read while an `async_copy` into it is still outstanding, a body that
    /// ends with copies no `async_wait` covers, or a lowering for a synchronizing edge
    /// whose body does not end with `raw::barrier()` (the seam obligation of
    /// `hir/seam.rs`: a relaxed publication makes a stale read reachable).
    E6021,
    /// An `impl transfer` lowering whose edge endpoints are not visible to a topology
    /// that declares the edge -- the lowering would execute on a part that cannot
    /// address the spaces it moves bytes between, which the transfer contract's space-visibility constraint forbids.
    E6022,
    /// An `impl transfer` lowering whose declared tile shape is not the shape the
    /// transfer at hand actually moves. A lowering is selected by edge, so nothing else
    /// relates the two, and the `raw::` primitives take their extents from the
    /// declaration: a smaller declaration copies part of the tile and leaves the rest
    /// uninitialised, a larger one stores past the end (observed as a SIGSEGV).
    E6023,
    /// A proof obligation could not be discharged because no SMT solver was available. Fails the
    /// compilation by default: an undischarged obligation is not a proved one, and treating the
    /// two alike is what let a missing z3 certify every seam in silence (Vx#374). Set
    /// `VX_ALLOW_UNVERIFIED=1` to downgrade this to W1031 and compile anyway.
    E6024,
    /// A placement naming a location the machine does not have: a memory space no declared
    /// topology holds, written either as the space or as the device that would hold it. The
    /// derivation between the two spellings has a like-named fallback, so an undeclared name
    /// resolves to a space that exists only in the placement that mentions it.
    ///
    /// A placement, a `spawn on` or an `on` clause also gets this error when it names a device
    /// that a declared topology does not have: `X[2]` when `X` has `count: 2`, or a bare `X`
    /// when `X` has more than one device.
    ///
    /// Each device of such a topology has its own copy of its memory. So a placement or a
    /// `transfer` that names that memory alone gets this error too: it does not say which copy.
    /// Name the device instead, as in `transfer(x, Topology::X[1])`.
    E6025,
    /// A tensor whose element type the target hardware cannot represent, placed on it anyway.
    ///
    /// The machine model states what a device has (`dtypes: [f32, f16, ...]`); this is the check
    /// that a placement stays inside it. An H100 has no fp4, so an fp4 tensor placed on one asks
    /// for silicon that is not there -- and the placement is in the type, so the question is
    /// answerable here rather than at a kernel launch on the machine that lacks the type.
    ///
    /// The check asks the device the value is on: the device of a `spawn` region, or the device
    /// that a placement or a `transfer` names. A placement that names only a memory asks the
    /// topology whose `memory:` it is.
    ///
    /// Only fires against a topology that declares `dtypes:`. An undeclared machine constrains
    /// nothing, which is what keeps every machine file written before the field kept working.
    E6026,
    /// A working set that overflows a space only across call boundaries: the peak along some
    /// call path -- what each caller still holds when it calls, plus the deepest callee's own
    /// peak -- exceeds the space's declared capacity, while every function on the path fits by
    /// itself (that case is E6010's). Computed by folding per-function capacity summaries over
    /// the call graph, after the per-function checks. Downgraded to W1028 when the space is
    /// declared `overcommit`.
    E6027,
    /// A recursive cycle that places tiles in a space with a declared capacity. The recursion
    /// depth is not known at compile time, so the true peak is unbounded and the placement is
    /// refused conservatively. Downgraded to W1028 when the space is declared `overcommit`.
    E6028,
    /// A pointer argument into one memory passed to a parameter that wants a pointer into another:
    /// a host `*mut f32` where `*mut f32 in Memory::GPU_HBM` is declared, or the reverse. The two
    /// are different types, and the C library or kernel behind the parameter reads the memory the
    /// declaration names, so the spaces must match exactly.
    E6029,
    /// A `spawn` region on a device hands out a tensor it makes, which the host could not free.
    /// The compiler makes such a tensor before the region instead, in the device's memory, when
    /// the region hands it out as a variable created with `Tensor<..>(..)`, `::new()` or
    /// `unsafe { ..::uninit() }`, with no type annotation, a size that uses nothing the region
    /// computes, and a name nothing outside the region already uses.
    E6030,
    /// A tensor shape that folds to a negative extent, or whose size is more than 2^63 - 1 bytes,
    /// the most an allocation can ask for. The size is known, and it is not one the generated
    /// code can allocate: it would wrap.
    E6031,
    /// An `across` loop that the topology or its place cannot have: a topology with no `levels:`
    /// or one whose arch cannot launch them (without `-fauto-schedule-levels`), a level the
    /// topology does not name, a loop outside a `spawn on` region or in the wrong order, a size
    /// that is not known when the kernel is compiled or is over the limit, or a jump out of the
    /// loop. Also a lane reduction (`lanes::sum` and the others) outside the code of a loop of
    /// blocks or subgroups, or with a tensor that is too large. Also two passes of the loop that
    /// may write the same element, or a pass that may read an element that another pass writes.
    /// A row from a `Distinct` tensor parameter, as in `y[idx[b]]`, keeps the passes apart, and so
    /// does a row of a range of a `DisjointRanges` table parameter, inside an `if` that keeps it
    /// below the end of the range.
    E6032,
    /// An index into a tensor in a `scope: thread` space that is not known when compiling. Such
    /// a tensor stays in registers, and a register has no address. So each index must be a
    /// constant, or made of constants and the variables of `for` loops with constant bounds, at
    /// most 1024 passes each. The code generator unrolls those loops. Also a tile of sums in such
    /// a space, with a row for each subgroup, that the compiler cannot keep in registers: a use
    /// other than a `lanes::fill`, `lanes::scale_rows`, lane matmul or `lanes::copy` of the row of
    /// its subgroup, a GPU without `mma.sync`, or more than 128 sums for each lane.
    E6033,
    /// An `aligned(N)` in a tensor type that the compiler cannot give: the space is not one whose
    /// storage the compiler lays out (`scope: sm`, `cta` or `thread`), or N is less than the
    /// `alignment:` of the space, which every tensor there has.
    E6034,
    /// A `Memory` declaration's `within:` names a space that is not built in, and that the
    /// program and its machine files do not declare. A typo in the name is the usual cause.
    E6035,
    /// A token of `transfer_async` that the program drops with no `.wait()`: at the end of its
    /// scope, or when an assignment gives its variable a new value. The copy may not be done
    /// then, so its target may not hold the data. Call `.wait()`, which gives the placed tensor.
    E6036,
    /// A placement whose memory is not built in and has no `scope:`. Such a memory has no
    /// address space on the target. Declare the memory with `scope: device`, `sm`, `cta` or
    /// `thread`.
    E6037,
    /// A `spawn on` body for a device that uses a value of a `HostOnly` type, or a value that holds
    /// one. A channel end, a lock and a semaphore are `HostOnly` because they can wait for the host.
    /// A GPU does not promise that its threads make progress, so such a wait can wait forever. Use
    /// the value before the `spawn on`, or after it. A `spawn on(Topology::CPU)` body runs on the
    /// host, so it can use the value.
    E6038,
    /// A `spawn` in a loop of its `tasks` block, with a count of passes that is not known at compile
    /// time, and tasks that use a memory with a capacity. Each pass starts a task, and the tasks run
    /// at the same time, so their working set has no bound. Use a `for` loop over a constant range,
    /// or join each task in its pass. Downgraded to W1028 when the space is declared `overcommit`.
    E6039,
    /// A channel of tensors in a memory with a capacity, with a room that is not known at compile
    /// time. The channel can hold that many tensors at once, so the working set has no bound.
    /// Downgraded to W1028 when the space is declared `overcommit`.
    E6040,
    /// A function that makes a channel of tensors in a memory with a capacity, and returns an end
    /// of that channel. The room of the channel is counted in the function that calls `channel`,
    /// only until that function returns.
    E6041,
    /// Code on device 1 or a later device of a declared GPU (`arch: nvptx64` with `count:`). The
    /// CUDA runtime gets only device 0 of a declared GPU, and the memory of every device is on
    /// the GPU of device 0. So the code has no GPU to run on yet. Run it on device 0.
    E6042,
    /// A register budget (`max_registers`) on a target that is not an NVIDIA GPU (`arch: nvptx64`).
    E6043,
    /// A register budget (`max_registers`) that is 0 or greater than 255.
    E6044,
    /// A `where Reachable<A, B>` clause that the compiler cannot check. A side is a bare name that
    /// is not a topology parameter of the function, a `Topology::X` that is not a parameter and
    /// not a declared or built-in topology, or `Topology::Current`. Or the clause is on a method,
    /// and a call of a method does not check it. Write a parameter (`<D : Topology>`) or a
    /// topology such as `Topology::CPU`, on a function that is not a method.
    E6045,
    /// An unsatisfied `where Reachable<A, B>` clause whose two sides are fixed topologies: the
    /// cost graph has no transfer path from A's default memory to B's. The compiler checks such
    /// a clause at the declaration, because no call can change its sides. Add a `transfer` edge
    /// to the topology, or remove the clause.
    E6046,

    // --- Tensor/Math Errors (E7xxx) ---
    /// Matmul dimension mismatch
    E7001,
    /// Matmul element type mismatch
    E7002,
    /// Reshape arithmetic mismatch
    E7003,
    /// Non-differentiable return type (autodiff)
    E7004,

    // --- Contract/Verification Errors (E8xxx) ---
    /// Cannot prove postcondition. When the solver found values for which it is false, a note
    /// gives them.
    E8001,
    /// Comptime assert failed
    E8002,
    /// Compile-time index out of range
    E8003,
    /// Compile-time evaluation exceeded the call-depth limit
    E8004,
    /// Compile-time evaluation ran more loop iterations than the budget allows. A loop whose
    /// end condition is never reached is the usual cause; without this it hung the compiler.
    E8005,
    /// A call does not meet the called function's precondition (`requires`)
    E8006,
    /// An access clause that does not hold: an `atomic(t)` whose body uses `t` without an atomic
    /// operation, other than to ask for its size, a `reads_only(t)` whose body may write `t`, or a `writes_only()` whose body may
    /// write memory
    E8007,
    /// A loop invariant that the prover cannot show to hold when the loop starts
    E8008,
    /// A loop invariant that the prover cannot show to hold in the next pass, after the loop
    /// body or after a `continue`
    E8009,
    /// An `mlir!` block whose `dialects` list does not match its body: the body uses an
    /// operation of a dialect that the list does not name, or the list names something that
    /// is not a dialect. The list is what the block says it uses, so it must be right.
    E8010,
    /// A pointer clause that is not well formed: `valid(p, n)`, `initialized(p, n)` or
    /// `!overlaps(p, q, n)`, where `p` and `q` are raw pointer parameters, and each clause is a
    /// `requires` or an `ensures` of its own. In an `ensures`, `return` can be the pointer. The
    /// fact of an `assume` is one such clause. A call through a function value or a trait would
    /// not prove a `requires`, so a safe function with one cannot be a function value, and a safe
    /// method of a trait impl cannot have one. A `frees` clause is an `ensures` of its
    /// own, `ensures frees(p)` or `ensures !frees(p)` for a parameter `p`, and a method of a trait
    /// impl cannot add a `!frees` that the trait method does not have. An `extern` function can
    /// also ensure a clause about numbers that names only its integer parameters and `return`.
    E8011,
    /// A body that breaks a pointer `ensures` of its function. The facts at a `return`, or at the
    /// end of the body, do not prove a clause such as `ensures valid(return, n)`. Or the body
    /// changes a parameter that such a clause names. Or the function says `ensures !frees(p)`,
    /// and its body gives `p`, or a value that it gets from `p`, to code that can free memory,
    /// such as a call without `!frees` for that parameter, a store or an `mlir!` block.
    E8012,
    /// A type invariant that is not well formed. An `invariant` comes after the last field of a
    /// struct, inside its braces. It can use the fields of the struct at any depth, the integer
    /// const parameters of the struct, numbers, operators, `as` and the pointer clauses `valid`,
    /// `initialized` and `overlaps`. It calls no other function, and it names no constant.
    E8013,
    /// Code outside the module of a type with an invariant changes a field of the type. Only
    /// the module (the `.vx` file) that declares the type can write a field, take a `&mut` to a
    /// field, call a method that takes `&mut self` on a field, move a field out of the value, or
    /// make a value of the type with a struct literal or an `mlir!` block. Other code calls a
    /// function of the module to change a value of the type. Then the invariant holds for each
    /// value of the type outside its module.
    E8014,
    /// A `safe` extern function through which C code makes or changes a value of a type with an
    /// invariant. The function returns such a value, or a function that returns one. Or it
    /// takes a `&mut` or a `*mut` to one, or a function that C code can call with one. C code
    /// does not keep the invariant, and a call of a `safe` function needs no `unsafe`. So C code
    /// could make or change such a value with no mark in the program. The same holds for a value
    /// with a field that the file of the function cannot change. Remove `safe`, so that each
    /// call is in an `unsafe` block.
    E8015,
    /// An `mlir!` block outside `unsafe` that the compiler cannot verify as safe. The compiler
    /// verifies a block whose operations are on a list of `arith` and `math` operations that give
    /// a defined result for every input, with no `overflow` or `fastmath` flags, and that takes
    /// and gives only numbers. Any other block goes in `unsafe { }`, because the compiler does not
    /// verify what its operations do.
    E8016,
    /// A `comptime` block, or an assert that the compiler runs while compiling, that makes more
    /// than 200,000 calls in all, on every path that it tries. A function that calls itself two or
    /// more times at each level is the usual cause.
    E8017,
    /// An `mlir!` block that uses a type name that starts with `!vx_fields`. The compiler gives
    /// these names to struct types in the MLIR that it generates. The names can change from one
    /// program to the next, so the block writes the struct type in full, such as
    /// `!llvm.struct<(i64, i64)>`.
    E8018,
    /// The compiler cannot prove the invariant of a type in the file that declares the type. A
    /// function of that file assumes the invariant for each value of the type that it gets. At
    /// each `return`, the invariant must hold again for the value that the function returns, and
    /// for each value behind a `&mut` parameter. Each struct literal of the type must also give a
    /// value for which the invariant holds. Add a check, such as an `if` that stops the program,
    /// so that the compiler knows the invariant holds.
    E8019,
    /// A call of a function with `without invariant` from another file. Such a function gets and
    /// gives back values whose invariant may not hold, so only the file that declares it can call
    /// it. Code in another file calls a function of that file without the clause.
    E8020,
    /// A function that changes a `&` tensor parameter with an atomic operation, but has no
    /// `ensures atomic(t)` for it. An atomic operation is a call whose function says `atomic` for
    /// that argument, as the element atomics of `core::sync::atomic` do, or an `mlir!` block with
    /// `ensures : [atomic(t)]`. A task sees what a call does to a tensor only in the signature of
    /// the function. So the clause tells it that the call changes the tensor, and another task
    /// may then use the tensor only in atomic operations.
    E8021,
    /// An `old(..)` that the prover cannot read. `old(p)` is the parameter `p` as it was where
    /// the function starts, so only an `ensures` can use it. It takes the name of one parameter,
    /// and the prover reads it only as an integer, such as `old(c).n` for a field `n : i32`.
    E8022,
    /// A branch, a division, a shift amount or an index depends on a secret value. The time of
    /// each of these can depend on the value, so the time can show the secret. A value is secret
    /// when it comes from the field of a `Secret<T>` or a `Choice`, also through local variables.
    /// Only `core::ct` reads that field. Compute both values and pick one with `ct_select`, or use
    /// masks. Call `declassify` first if the value can be public.
    E8101,
    /// A function of `core::ct` returns a value that depends on a secret as a plain number or a
    /// `bool`. The value then leaves `core::ct` without the type that protects it. Return a
    /// `Secret<T>` or a `Choice`. Only `declassify`, which `vxc --audit` lists, gives the plain
    /// value.
    E8103,
}

impl std::fmt::Display for DiagnosticCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum DiagnosticLevel {
    Warning,
    Error,
}

/// A secondary note attached to a diagnostic, providing additional context.
#[derive(Debug, Clone)]
pub struct Note {
    pub message: Cow<'static, str>,
    pub span: Option<SourceSpan>,
}

/// A suggested text edit that can fix the diagnostic.
#[derive(Debug, Clone)]
pub struct FixIt {
    pub message: Cow<'static, str>,
    pub span: SourceSpan,
    pub replacement: Cow<'static, str>,
}

/// The machine-readable payload of an admission verdict, carried alongside the human-readable
/// message so `--diagnostics-json` reports numbers rather than making a consumer parse prose
/// back out of a sentence (#282). Only the diagnostics an admission campaign keys on carry one.
#[derive(Debug, Clone, PartialEq)]
pub enum DiagnosticFacts {
    /// A capacity verdict: one tile against a space (E6009), or a function's whole working set
    /// against it (E6010 / W1028). `tiles` is `None` for the single-tile case.
    Capacity {
        space: String,
        required_bytes: u64,
        available_bytes: u64,
        tiles: Option<usize>,
    },
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub level: DiagnosticLevel,
    pub code: Option<DiagnosticCode>,
    pub message: Cow<'static, str>,
    pub span: Option<Span>,
    pub source_span: Option<SourceSpan>,
    /// The file the diagnostic is about, as the compiler was given it. Printed before the line
    /// and column so an editor can turn the message into a link. A `Symbol`, so every
    /// diagnostic about a file shares one copy of its name.
    pub file: Option<crate::symbol::Symbol>,
    pub notes: Vec<Note>,
    pub fix_its: Vec<FixIt>,
    /// Structured fields for `--diagnostics-json`; `None` for diagnostics with no campaign-
    /// relevant numbers. Never affects the rendered text.
    pub facts: Option<DiagnosticFacts>,
}

impl Diagnostic {
    pub fn error(msg: impl Into<Cow<'static, str>>) -> Self {
        Self {
            level: DiagnosticLevel::Error,
            code: None,
            message: msg.into(),
            span: None,
            source_span: None,
            file: None,
            notes: Vec::new(),
            fix_its: Vec::new(),
            facts: None,
        }
    }

    pub fn warning(msg: impl Into<Cow<'static, str>>) -> Self {
        Self {
            level: DiagnosticLevel::Warning,
            code: None,
            message: msg.into(),
            span: None,
            source_span: None,
            file: None,
            notes: Vec::new(),
            fix_its: Vec::new(),
            facts: None,
        }
    }

    pub fn with_span(mut self, span: Span) -> Self {
        self.span = Some(span);
        self
    }

    pub fn with_source_span(mut self, span: SourceSpan) -> Self {
        self.source_span = Some(span);
        self
    }

    pub fn with_code(mut self, code: DiagnosticCode) -> Self {
        self.code = Some(code);
        self
    }

    pub fn with_note(mut self, msg: impl Into<Cow<'static, str>>) -> Self {
        self.notes.push(Note {
            message: msg.into(),
            span: None,
        });
        self
    }

    pub fn with_note_at(mut self, msg: impl Into<Cow<'static, str>>, span: SourceSpan) -> Self {
        self.notes.push(Note {
            message: msg.into(),
            span: Some(span),
        });
        self
    }

    pub fn with_fix_it(
        mut self,
        msg: impl Into<Cow<'static, str>>,
        span: SourceSpan,
        replacement: impl Into<Cow<'static, str>>,
    ) -> Self {
        self.fix_its.push(FixIt {
            message: msg.into(),
            span,
            replacement: replacement.into(),
        });
        self
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let prefix = match self.level {
            DiagnosticLevel::Warning => "Warning",
            DiagnosticLevel::Error => "Error",
        };

        // Include diagnostic code if present
        if let Some(code) = &self.code {
            write!(f, "{}[{}]", prefix, code)?;
        } else {
            write!(f, "{}", prefix)?;
        }

        // The location, as `file:line:column` so an editor can turn it into a link. A diagnostic
        // with no position still names its file: in a build of many files that is what tells
        // the reader where to look.
        if let Some(s) = &self.source_span {
            match &self.file {
                Some(file) => write!(f, " at {}:{}:{}", file, s.line, s.column)?,
                None => write!(f, " at {}:{}", s.line, s.column)?,
            }
        } else if let Some(s) = &self.span {
            match &self.file {
                Some(file) => write!(f, " at {}:{}..{}", file, s.start, s.end)?,
                None => write!(f, " at {}..{}", s.start, s.end)?,
            }
        } else if let Some(file) = &self.file {
            write!(f, " in {}", file)?;
        }

        write!(f, ": {}", self.message)?;

        // Print notes
        for note in &self.notes {
            write!(f, "\n  note: {}", note.message)?;
            if let Some(span) = &note.span {
                write!(f, " (at {}:{})", span.line, span.column)?;
            }
        }

        // Print fix-its
        for fix in &self.fix_its {
            if fix.replacement.is_empty() {
                write!(f, "\n  help: {} -- remove", fix.message)?;
            } else {
                write!(
                    f,
                    "\n  help: {} -- replace with `{}`",
                    fix.message, fix.replacement
                )?;
            }
        }

        Ok(())
    }
}

/// Where diagnostics point: a file, and a place in it.
#[derive(Debug, Clone)]
pub struct Here {
    file: Option<crate::symbol::Symbol>,
    at: crate::syntax::Span,
}

#[derive(Debug, Clone)]
pub struct DiagnosticsVec {
    pub inner: Vec<Diagnostic>,
    /// The file whose code is being checked. Every diagnostic reported from now on names it.
    /// The checker sets it from each function it checks, and puts the previous one back after.
    pub file: Option<crate::symbol::Symbol>,
    /// Where the checker is in `file`: the statement it checks, or the function outside its
    /// statements. A diagnostic reported with no place of its own points there.
    pub at: crate::syntax::Span,
    /// Where to point for code that a macro of another file wrote.
    pub macro_call_sites: MacroCallSites,
}

impl DiagnosticsVec {
    pub fn new() -> Self {
        Self {
            inner: Vec::new(),
            file: None,
            at: crate::syntax::Span::default(),
            macro_call_sites: MacroCallSites::default(),
        }
    }

    /// Point at a statement that the checker starts, and return the place to put back after
    /// it. A statement that the compiler wrote has no place, and keeps the place around it.
    pub fn enter_statement(&mut self, span: crate::syntax::Span) -> crate::syntax::Span {
        let prev = self.at;
        if span != crate::syntax::Span::default() {
            self.at = span;
        }
        prev
    }

    /// Where diagnostics point now, to give back to `point_back`.
    pub fn here(&self) -> Here {
        Here {
            file: self.file.clone(),
            at: self.at,
        }
    }

    /// Point the diagnostics that follow at a declaration: in its file, at its name. A
    /// declaration that the compiler wrote has no file, and keeps the file of `outside`.
    pub fn point_at(&mut self, place: &crate::syntax::DeclPlace, outside: &Here) {
        self.file = place.file.clone().or_else(|| outside.file.clone());
        self.at = place.span;
    }

    pub fn point_back(&mut self, here: Here) {
        self.file = here.file;
        self.at = here.at;
    }

    /// `span`, or where the checker is when `span` is `None`. In code that a macro of another
    /// file wrote, it is the macro call.
    fn place(&self, span: Option<SourceSpan>) -> Option<SourceSpan> {
        let span = span.or_else(|| {
            (self.at != crate::syntax::Span::default()).then(|| SourceSpan::from_ast_span(&self.at))
        })?;
        let sites = self
            .file
            .as_ref()
            .and_then(|f| self.macro_call_sites.get(f));
        let index = span.expansion.checked_sub(1).map(|i| i as usize);
        match sites.zip(index).and_then(|(sites, i)| sites.get(i)) {
            Some(Some(call)) => Some(SourceSpan::from_ast_span(call)),
            _ => Some(span),
        }
    }

    pub fn report(&mut self, level: DiagnosticLevel, message: impl Into<Cow<'static, str>>) {
        if level == DiagnosticLevel::Error && self.error_count() >= 10 {
            if self.error_count() == 10 {
                self.inner.push(Diagnostic {
                    level: DiagnosticLevel::Error,
                    code: None,
                    message: "Too many errors. Please fix the errors and try again.".into(),
                    span: None,
                    source_span: None,
                    file: self.file.clone(),
                    notes: Vec::new(),
                    fix_its: Vec::new(),
                    facts: None,
                });
            }
            return;
        }

        self.inner.push(Diagnostic {
            level,
            code: None,
            message: message.into(),
            span: None,
            source_span: self.place(None),
            file: self.file.clone(),
            notes: Vec::new(),
            fix_its: Vec::new(),
            facts: None,
        });
    }

    /// Emit a warning with a diagnostic code and source span.
    /// Returns a mutable reference to the diagnostic for chaining notes/fix-its.
    pub fn warn(
        &mut self,
        code: DiagnosticCode,
        message: impl Into<Cow<'static, str>>,
        span: Option<SourceSpan>,
    ) -> &mut Diagnostic {
        self.inner.push(Diagnostic {
            level: DiagnosticLevel::Warning,
            code: Some(code),
            message: message.into(),
            span: None,
            source_span: self.place(span),
            file: self.file.clone(),
            notes: Vec::new(),
            fix_its: Vec::new(),
            facts: None,
        });
        self.inner.last_mut().unwrap()
    }

    /// Emit an error with a diagnostic code and optional source span.
    /// Returns a mutable reference to the diagnostic for chaining notes/fix-its.
    pub fn error_with_code(
        &mut self,
        code: DiagnosticCode,
        message: impl Into<Cow<'static, str>>,
        span: Option<SourceSpan>,
    ) -> &mut Diagnostic {
        self.inner.push(Diagnostic {
            level: DiagnosticLevel::Error,
            code: Some(code),
            message: message.into(),
            span: None,
            source_span: self.place(span),
            file: self.file.clone(),
            notes: Vec::new(),
            fix_its: Vec::new(),
            facts: None,
        });
        self.inner.last_mut().unwrap()
    }

    pub fn error_count(&self) -> usize {
        self.inner
            .iter()
            .filter(|d| d.level == DiagnosticLevel::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.inner
            .iter()
            .filter(|d| d.level == DiagnosticLevel::Warning)
            .count()
    }

    pub fn push(&mut self, message: String) {
        self.report(DiagnosticLevel::Error, message);
    }

    pub fn push_warning(&mut self, message: String) {
        self.report(DiagnosticLevel::Warning, message);
    }

    /// Adds W1040, a solver that could not start. It is about the whole compile, so it has no
    /// place and no file, and `drop_repeats` keeps one copy.
    pub fn warn_no_solver(&mut self, message: String) {
        self.inner.push(Diagnostic {
            level: DiagnosticLevel::Warning,
            code: Some(DiagnosticCode::W1040),
            message: message.into(),
            span: None,
            source_span: None,
            file: None,
            notes: Vec::new(),
            fix_its: Vec::new(),
            facts: None,
        });
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Diagnostic> {
        self.inner.iter()
    }

    /// Check if a specific warning code has been emitted.
    pub fn has_warning(&self, code: DiagnosticCode) -> bool {
        self.inner
            .iter()
            .any(|d| d.level == DiagnosticLevel::Warning && d.code == Some(code))
    }

    /// Check if a specific error code has been emitted.
    pub fn has_error(&self, code: DiagnosticCode) -> bool {
        self.inner
            .iter()
            .any(|d| d.level == DiagnosticLevel::Error && d.code == Some(code))
    }

    /// Drops each warning added since `start` that is already in `given`, and adds the rest to
    /// it. Two warnings are the same when their code, position and message are.
    pub fn drop_warnings_already_given(
        &mut self,
        start: usize,
        given: &mut std::collections::HashSet<WarningKey>,
    ) {
        let mut i = start;
        while i < self.inner.len() {
            let d = &self.inner[i];
            if d.level != DiagnosticLevel::Warning {
                i += 1;
                continue;
            }
            let at = d.source_span.as_ref().map(|s| (s.line, s.column, s.length));
            if given.insert((d.code, at, d.message.to_string())) {
                i += 1;
            } else {
                self.inner.remove(i);
            }
        }
    }

    /// Drops each diagnostic that repeats an earlier one. The checker checks some bodies twice,
    /// such as a method that a call checks again, and each problem is reported once.
    pub fn drop_repeats(&mut self) {
        let mut seen = std::collections::HashSet::new();
        self.inner
            .retain(|d| d.repeat_key().is_none_or(|key| seen.insert(key)));
    }
}

/// What makes two diagnostics one report: level, code, file, position and message.
pub type RepeatKey = (
    bool,
    Option<DiagnosticCode>,
    Option<crate::symbol::Symbol>,
    (usize, usize, usize),
    String,
);

impl Diagnostic {
    /// `None` for a diagnostic with no position: two of them with one message can be about two
    /// places, such as two casts that each need `unsafe`. A diagnostic about the whole compile
    /// has one key for the compile.
    pub fn repeat_key(&self) -> Option<RepeatKey> {
        let at = match &self.source_span {
            _ if self.is_about_the_compile() => (0, 0, 0),
            Some(s) if s.line > 0 => (s.line, s.column, s.length),
            _ => return None,
        };
        Some((
            self.level == DiagnosticLevel::Error,
            self.code,
            self.file.clone(),
            at,
            self.message.to_string(),
        ))
    }

    /// Whether the diagnostic is about the whole compile, not one place: W1040, a solver that
    /// could not start.
    pub fn is_about_the_compile(&self) -> bool {
        self.code == Some(DiagnosticCode::W1040)
    }
}

/// What makes two warnings the same: code, position (line, column, length) and message.
pub type WarningKey = (
    Option<DiagnosticCode>,
    Option<(usize, usize, usize)>,
    String,
);

impl IntoIterator for DiagnosticsVec {
    type Item = Diagnostic;
    type IntoIter = std::vec::IntoIter<Diagnostic>;

    fn into_iter(self) -> Self::IntoIter {
        self.inner.into_iter()
    }
}

impl<'a> IntoIterator for &'a DiagnosticsVec {
    type Item = &'a Diagnostic;
    type IntoIter = std::slice::Iter<'a, Diagnostic>;

    fn into_iter(self) -> Self::IntoIter {
        self.inner.iter()
    }
}

impl Default for DiagnosticsVec {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_diagnostic_display_error_no_span() {
        let d = Diagnostic::error("type mismatch");
        assert_eq!(d.to_string(), "Error: type mismatch");
    }

    #[test]
    fn test_diagnostic_display_warning_with_span() {
        let d = Diagnostic::warning("unused variable").with_span(Span { start: 5, end: 10 });
        assert_eq!(d.to_string(), "Warning at 5..10: unused variable");
    }

    #[test]
    fn test_diagnostic_error_with_span() {
        let d = Diagnostic::error("undeclared").with_span(Span { start: 0, end: 3 });
        assert_eq!(d.level, DiagnosticLevel::Error);
        assert_eq!(d.span, Some(Span { start: 0, end: 3 }));
    }

    #[test]
    fn test_diagnostics_vec_error_cap_at_10() {
        let mut diags = DiagnosticsVec::new();
        for i in 0..15 {
            diags.push(format!("error {}", i));
        }
        // 10 real errors + 1 "too many errors" message = 11 total
        assert_eq!(diags.error_count(), 11);
        assert_eq!(diags.len(), 11);
        // The 11th message should be the cap message
        assert!(diags.inner[10].message.contains("Too many errors"));
    }

    #[test]
    fn test_diagnostics_vec_warnings_not_capped() {
        let mut diags = DiagnosticsVec::new();
        for i in 0..20 {
            diags.push_warning(format!("warning {}", i));
        }
        assert_eq!(diags.len(), 20);
        assert_eq!(diags.error_count(), 0);
    }

    #[test]
    fn test_diagnostics_vec_mixed_error_warning_counting() {
        let mut diags = DiagnosticsVec::new();
        diags.push("error 1".to_string());
        diags.push_warning("warning 1".to_string());
        diags.push("error 2".to_string());
        diags.push_warning("warning 2".to_string());
        assert_eq!(diags.error_count(), 2);
        assert_eq!(diags.len(), 4);
    }

    #[test]
    fn test_diagnostics_vec_empty() {
        let diags = DiagnosticsVec::new();
        assert!(diags.is_empty());
        assert_eq!(diags.len(), 0);
        assert_eq!(diags.error_count(), 0);
    }

    #[test]
    fn test_diagnostics_vec_into_iter() {
        let mut diags = DiagnosticsVec::new();
        diags.push("e1".to_string());
        diags.push_warning("w1".to_string());
        let collected: Vec<_> = diags.into_iter().collect();
        assert_eq!(collected.len(), 2);
        assert_eq!(collected[0].level, DiagnosticLevel::Error);
        assert_eq!(collected[1].level, DiagnosticLevel::Warning);
    }

    // ---- New tests for extended diagnostic infrastructure ----

    #[test]
    fn test_diagnostic_with_code_display() {
        let d = Diagnostic::warning("unused variable 'x'").with_code(DiagnosticCode::W1001);
        assert_eq!(d.to_string(), "Warning[W1001]: unused variable 'x'");
    }

    #[test]
    fn test_diagnostic_with_source_span_display() {
        let d = Diagnostic::warning("unreachable code")
            .with_code(DiagnosticCode::W1003)
            .with_source_span(SourceSpan::new(10, 5, 3));
        assert_eq!(d.to_string(), "Warning[W1003] at 10:5: unreachable code");
    }

    #[test]
    fn a_diagnostic_with_a_file_prints_file_line_and_column() {
        let mut d = Diagnostic::warning("unreachable code")
            .with_code(DiagnosticCode::W1003)
            .with_source_span(SourceSpan::new(10, 5, 3));
        d.file = Some("src/main.vx".into());
        assert_eq!(
            d.to_string(),
            "Warning[W1003] at src/main.vx:10:5: unreachable code"
        );
    }

    #[test]
    fn a_diagnostic_with_a_byte_range_and_a_file_names_both() {
        let mut d = Diagnostic::error("bad token").with_span(Span { start: 5, end: 10 });
        d.file = Some("src/main.vx".into());
        assert_eq!(d.to_string(), "Error at src/main.vx:5..10: bad token");
    }

    #[test]
    fn a_diagnostic_with_a_file_but_no_position_still_names_the_file() {
        let mut d = Diagnostic::error("no `main` function");
        d.file = Some("src/main.vx".into());
        assert_eq!(d.to_string(), "Error in src/main.vx: no `main` function");
    }

    #[test]
    fn diagnostics_vec_stamps_its_file_on_every_report() {
        let mut diags = DiagnosticsVec::new();
        diags.file = Some("lib.vx".into());
        diags.warn(
            DiagnosticCode::W1001,
            "unused variable 'x'",
            Some(SourceSpan::new(3, 7, 1)),
        );
        diags.error_with_code(DiagnosticCode::E2001, "Undefined variable 'y'", None);
        diags.push("plain error".to_string());
        let rendered: Vec<String> = diags.iter().map(|d| d.to_string()).collect();
        assert_eq!(
            rendered,
            vec![
                "Warning[W1001] at lib.vx:3:7: unused variable 'x'",
                "Error[E2001] in lib.vx: Undefined variable 'y'",
                "Error in lib.vx: plain error",
            ]
        );
    }

    #[test]
    fn test_diagnostic_with_notes_display() {
        let d = Diagnostic::warning("unused variable 'x'")
            .with_code(DiagnosticCode::W1001)
            .with_note("declared here");
        assert_eq!(
            d.to_string(),
            "Warning[W1001]: unused variable 'x'\n  note: declared here"
        );
    }

    #[test]
    fn test_diagnostic_with_fix_it_display() {
        let d = Diagnostic::warning("unused variable 'x'")
            .with_code(DiagnosticCode::W1001)
            .with_fix_it("prefix with underscore", SourceSpan::new(2, 9, 1), "_x");
        assert_eq!(
            d.to_string(),
            "Warning[W1001]: unused variable 'x'\n  help: prefix with underscore -- replace with `_x`"
        );
    }

    #[test]
    fn test_diagnostic_with_fix_it_remove_display() {
        let d = Diagnostic::warning("unnecessary `mut`")
            .with_code(DiagnosticCode::W1004)
            .with_fix_it("remove `mut`", SourceSpan::new(2, 9, 4), "");
        assert_eq!(
            d.to_string(),
            "Warning[W1004]: unnecessary `mut`\n  help: remove `mut` -- remove"
        );
    }

    #[test]
    fn test_warn_method_creates_coded_warning() {
        let mut diags = DiagnosticsVec::new();
        diags.warn(
            DiagnosticCode::W1001,
            "unused variable 'x'",
            Some(SourceSpan::new(5, 9, 1)),
        );
        assert_eq!(diags.warning_count(), 1);
        assert!(diags.has_warning(DiagnosticCode::W1001));
        assert!(!diags.has_warning(DiagnosticCode::W1003));
    }

    #[test]
    fn test_warn_method_chaining() {
        let mut diags = DiagnosticsVec::new();
        let d = diags.warn(
            DiagnosticCode::W1001,
            "unused variable 'x'",
            Some(SourceSpan::new(5, 9, 1)),
        );
        d.notes.push(Note {
            message: "declared here".into(),
            span: None,
        });
        d.fix_its.push(FixIt {
            message: "prefix with underscore".into(),
            span: SourceSpan::new(5, 9, 1),
            replacement: "_x".into(),
        });
        assert_eq!(diags.inner[0].notes.len(), 1);
        assert_eq!(diags.inner[0].fix_its.len(), 1);
    }

    #[test]
    fn test_diagnostic_code_display() {
        assert_eq!(format!("{}", DiagnosticCode::W1001), "W1001");
        assert_eq!(format!("{}", DiagnosticCode::W1003), "W1003");
        assert_eq!(format!("{}", DiagnosticCode::E2001), "E2001");
        assert_eq!(format!("{}", DiagnosticCode::E3003), "E3003");
    }

    #[test]
    fn test_warning_count() {
        let mut diags = DiagnosticsVec::new();
        diags.push("error".to_string());
        diags.push_warning("warning1".to_string());
        diags.warn(DiagnosticCode::W1001, "warning2", None);
        assert_eq!(diags.error_count(), 1);
        assert_eq!(diags.warning_count(), 2);
    }

    #[test]
    fn test_error_with_code_creates_coded_error() {
        let mut diags = DiagnosticsVec::new();
        diags.error_with_code(
            DiagnosticCode::E2001,
            "Undefined variable 'x'",
            Some(SourceSpan::new(5, 9, 1)),
        );
        assert_eq!(diags.error_count(), 1);
        assert!(diags.has_error(DiagnosticCode::E2001));
        assert!(!diags.has_error(DiagnosticCode::E2002));
        let d = &diags.inner[0];
        assert_eq!(d.level, DiagnosticLevel::Error);
        assert_eq!(d.code, Some(DiagnosticCode::E2001));
        assert!(d.message.contains("Undefined variable"));
        assert_eq!(d.source_span, Some(SourceSpan::new(5, 9, 1)));
    }

    #[test]
    fn test_error_with_code_display() {
        let d = Diagnostic::error("Undefined variable 'x'")
            .with_code(DiagnosticCode::E2001)
            .with_source_span(SourceSpan::new(5, 9, 1));
        assert_eq!(d.to_string(), "Error[E2001] at 5:9: Undefined variable 'x'");
    }

    #[test]
    fn test_error_with_code_and_note() {
        let mut diags = DiagnosticsVec::new();
        let d = diags.error_with_code(
            DiagnosticCode::E4001,
            "Use of moved variable 'x'",
            Some(SourceSpan::new(10, 5, 1)),
        );
        d.notes.push(Note {
            message: "moved here".into(),
            span: Some(SourceSpan::new(8, 5, 1)),
        });
        let output = format!("{}", diags.inner[0]);
        assert!(output.contains("Error[E4001]"));
        assert!(output.contains("moved here"));
        assert!(output.contains("at 8:5"));
    }

    #[test]
    fn test_error_with_code_and_fix_it() {
        let mut diags = DiagnosticsVec::new();
        let d = diags.error_with_code(
            DiagnosticCode::E5001,
            "Call to unsafe function 'malloc'",
            Some(SourceSpan::new(3, 12, 6)),
        );
        d.fix_its.push(FixIt {
            message: "wrap in unsafe block".into(),
            span: SourceSpan::new(3, 12, 6),
            replacement: "unsafe { malloc(...) }".into(),
        });
        let output = format!("{}", diags.inner[0]);
        assert!(output.contains("Error[E5001]"));
        assert!(output.contains("wrap in unsafe block"));
    }

    #[test]
    fn test_has_error_negative() {
        let mut diags = DiagnosticsVec::new();
        diags.push("unstructured error".to_string());
        // has_error only matches coded errors
        assert!(!diags.has_error(DiagnosticCode::E2001));
    }
}
