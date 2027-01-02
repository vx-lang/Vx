//===- hir.rs - Vx Compiler ------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the High-Level Intermediate Representation (HIR) for Vx.
// It provides a flattened, bytecode-like representation that bridges the gap
// between the verbose Abstract Syntax Tree and the highly structured MLIR dialects,
// facilitating easier analysis and optimization.
//
// A top-level module with no imports of its own. registry, session, and metadata all store and
// replay these instructions, while the checker and the flattener that produce them depend on
// registry and session -- so this has to sit below all of them rather than inside hir/.
//
//===----------------------------------------------------------------------===//
/// High-Level Intermediate Representation (HIR)
/// Flat Array Bytecode replacing the AST.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Opcode {
    Nop = 0,
    Const = 1,
    Load = 2,
    /// `imm` is normally 0. `IMM_PARALLEL_INIT` marks the one store `lower_for` emits to
    /// initialize the induction variable of a loop the checker proved has disjoint passes — codegen
    /// renders it with a `vx.parallel_init` attribute so the device clone can offset it by the
    /// global thread id (#251). `IMM_PARALLEL_BOUND` marks the store of that loop's upper bound,
    /// which the host clone moves so each worker owns a contiguous range. Inert everywhere else.
    Store = 3,
    /// `imm` is normally 0. `IMM_PARALLEL_STEP` marks the latch increment of the same loop —
    /// rendered with `vx.parallel_step` so the device clone can widen the step to the grid stride
    /// (#251). Inert everywhere else.
    Add = 4,
    Sub = 5,
    Mul = 6,
    Div = 7,
    /// Call a function. `type_idx` is the callee's GID (its identity -- the flat codegen resolves the
    /// name and the result type from it); `imm` is the argument count `N`; the arguments are the
    /// `operand1`s of the N `Arg` instructions immediately preceding this `Call`. The result value is
    /// this instruction's register.
    Call = 8,
    Ret = 9,
    Matmul = 10,
    /// Scalar comparison; the relation (0=Eq,1=Ne,2=Lt,3=Gt,4=Le,5=Ge) is carried in `imm`, result
    /// is a `bool`.
    Cmp = 11,
    /// Scalar conversion (`as`); `type_idx` is the *target* type, `operand1` the source value.
    Cast = 12,
    /// Arithmetic negation (`-x`); `operand1` the source value.
    Neg = 13,
    /// Logical/bitwise not (`!x`); `operand1` the source value.
    Not = 14,
    /// Allocate a stack slot for a named local; the result register is the slot handle, `type_idx`
    /// its element type (matches the AST codegen's `alloca`-backed locals). Used only when a
    /// function has control flow, so values survive across basic blocks via memory.
    Alloca = 15,
    /// Load a value from a slot: `operand1` the slot handle; the result is the loaded value.
    SlotLoad = 16,
    /// Unconditional branch; `imm` is the target basic-block id.
    Br = 17,
    /// Conditional branch on `operand1` (a bool); `imm` packs the two targets as
    /// `then_block | (else_block << 32)`.
    CondBr = 18,
    /// Marks the entry of basic block `imm`. Branch targets are block ids; codegen turns each
    /// `BlockStart` into an MLIR block.
    BlockStart = 19,
    /// Opens a `vx.spawn` region on the topology whose dispatch id is the low 32 bits of `imm`
    /// (`arch::topology_dispatch_id`). The high 32 bits are one more than the index of the
    /// topology's name in the function's string table, since the id alone cannot give the name
    /// back. The instructions up to the matching `SpawnEnd` form the spawned kernel body.
    /// `operand1` carries the register budget of `on(...)` (`max_registers`), 0 when there is
    /// none. It is a number, not a register.
    Spawn = 20,
    /// Closes the `vx.spawn` region opened by the nearest preceding `Spawn` (maps to `vx.yield`).
    /// A region with a value yields `operand1` and is typed with it; this instruction's register
    /// is then the spawn's result.
    /// `imm` is the trip count of the region's outermost loop when the checker proved its
    /// iterations disjoint (0 otherwise) — codegen stamps it on the `vx.spawn` op as
    /// `vx_parallel_trip`, and the device pipeline grid-strides the loop and sizes the launch from
    /// it. The host path ignores it entirely (#251). Under `SPAWN_TWO_LEVEL` (bit 62, Vx#379) the
    /// low bits are a BLOCK count and bits 32..47 the thread width; `SPAWN_COOP` (bit 61, stage C)
    /// additionally marks the thread loop as cooperative — barriers inside it, no serial
    /// schedule, so the host refuses the region instead of running it. `SPAWN_RUN_TIME_TRIP`
    /// (bit 60) marks a parallel loop whose trip count is known only at run time.
    SpawnEnd = 21,
    /// Load a struct field: `operand1` is the aggregate's slot handle (from `Alloca`), `imm` the
    /// encoded field index (`encode_field_index`), and `type_idx` the field's type. The result
    /// is the loaded field value — the field-addressed counterpart of `SlotLoad`.
    /// Enum tags use this operation. Enum payloads use `EnumPayloadLoad` instead.
    /// `operand2` is unused and must be zero.
    FieldLoad = 22,
    /// Store into a struct field (no result): `operand1` is the aggregate's slot handle, `operand2`
    /// the value to store, and `imm` the encoded field index. Used to initialize a struct field by
    /// field — the field-addressed counterpart of `Store`.
    FieldStore = 23,
    /// Index a tensor along its outermost dimension: `operand1` is the base tensor, `operand2` the
    /// (scalar) index. Rank-reducing — `type_idx` is the result type: a rank-1-smaller tensor (a
    /// row/sub-view) or, when the last dimension is indexed, the scalar element. Chained for
    /// multi-dimensional access (`q[i][j]`). `imm` selects value vs. place: `0` = a value (the read
    /// form — codegen loads the scalar element / views the sub-view); `1` = an element **place** on
    /// the left of an assignment, so the following `TensorStore` writes into it instead of loading.
    TensorIndex = 24,
    // 25 was the built-in `dot`/`sum`/`max`/`min`, which are `std::tensor` methods now. It is
    // left unused on purpose: these numbers are the wire format of a serialized HIR body.
    /// Allocate storage for a tensor (`Tensor<T>([..])`): `type_idx` is the tensor type, `imm` its
    /// static byte size (element size × the product of the dims) — so the receiving side of a store
    /// has enough room. A `?` dimension's extent is the `operand1` of an `Arg` immediately before
    /// this instruction, one per `?` in order, and `imm` is then 0. The result is the tensor buffer.
    TensorAlloc = 26,
    /// Store a value into a tensor place (no result): `operand1` is the destination `TensorIndex`
    /// place, `operand2` the value. The place type selects the store: a row/sub-view place takes a
    /// slice (`o[i] = <slice>`); a scalar-element place (a `TensorIndex` with `imm = 1`) takes a
    /// scalar (`q[i][j] = <scalar>`).
    TensorStore = 27,
    /// Move a tensor to a memory space: `operand1` is the source, `type_idx` the result tensor (same
    /// element + shape, so the destination is sized to hold it). The low 32 bits of `imm` are the
    /// target space's dispatch id (`arch::memory_space_dispatch_id`); the high 32 bits are the
    /// topology id of where the source is now, when its type is `Pinned`, and 0 otherwise. A
    /// topology id is a positive `i32`, so bit 63 is free: it is [`TRANSFER_SHARED`]. Backs
    /// `transfer(src, Memory::X)`.
    Transfer = 28,
    /// One argument of the following `Call`: `operand1` is the argument's value register. The N-ary
    /// argument list a fixed two-operand instruction can't hold is spelled as N `Arg`s immediately
    /// preceding the `Call`, in order.
    Arg = 29,
    /// Print a value (`print(x)`, no result): `operand1` is the argument's value register, `type_idx`
    /// its type. A scalar routes to the `vx_print_*` FFI helper; a tensor is cast to an unranked memref
    /// and routed to `printMemref*` — the same runtime helpers the AST path calls.
    Print = 30,
    /// Print a string literal (no result): `imm` is the index into this function's string side table
    /// (`LocalWorkerState::local_string_table`). The flat codegen emits an `llvm.mlir.global internal
    /// constant` holding the (null-terminated) bytes and calls `@vx_print_str(!llvm.ptr) -> i32` — the
    /// same runtime helper the AST path uses for a string `print!` argument.
    PrintStr = 31,
    /// A string literal in *value* position (`let s = "…"`, a string function argument): `imm` is the
    /// index into this function's string side table. The flat codegen emits the same
    /// `llvm.mlir.global internal constant` as `PrintStr`, then `llvm.mlir.addressof @".str.<n>"` to
    /// yield a first-class `!llvm.ptr` value — matching the AST path's `StringLiteralExpr`. The
    /// register's result type is a pointer (`LoweredTy::Ptr`). (#231)
    StringConst = 32,
    /// Index a raw pointer (`p[i]` where `p : *mut T`/`*const T`): `operand1` is the base pointer,
    /// `operand2` the (scalar) index, `type_idx` the pointee element's scalar type (so codegen knows
    /// the GEP stride + load type). `imm` selects value vs. place: `0` = a value read (GEP then
    /// `llvm.load`); `1` = an element **place** on the left of an assignment (GEP only), consumed by
    /// the following `PtrStore`. This is `Vec`'s `self.data[i]` — the raw-pointer analogue of
    /// `TensorIndex`, GEP-addressed instead of memref-addressed. (#242)
    PtrIndex = 33,
    /// Store a value into a raw-pointer place (no result): `operand1` is the destination `PtrIndex`
    /// place (an `imm = 1` `PtrIndex`), `operand2` the value. The pointee element type comes from the
    /// place. The raw-pointer analogue of `TensorStore` — `Vec`'s `self.data[i] = val`. (#242)
    PtrStore = 34,
    /// Materialize a function pointer (`!llvm.ptr`) for a named function: `type_idx` is the target
    /// function's GID (resolved to symbol + signature via the callee/func-sig maps). Codegen emits
    /// `func.constant @name : (params)->ret` then a cast to `!llvm.ptr`. This is a bare function name
    /// used as a value (`apply_func(square, 5)`) or a closure's call function inside the
    /// `Closure_N -> ClosureK` adapter. (#242)
    FuncConst = 35,
    /// An indirect call through a function-pointer value (`f(x)` where `f : fn(..)->R`): `operand1` is
    /// the callee `!llvm.ptr`, `imm` the argument count (taken from the preceding `Arg`s, exactly like
    /// `Call`), and this instruction's own `type_idx` the scalar return type. Codegen reconstructs the
    /// function type `(arg types)->ret` from the actual argument registers, casts the pointer to it, and
    /// emits `call_indirect`. Backs `Closure1`'s `f_ptr(env, item)` and bare-fn-pointer calls. (#242)
    CallIndirect = 36,
    /// The address of a *by-value nested-aggregate field* (`&outer.inner`): `operand1` is the enclosing
    /// aggregate's slot/pointer, `imm` the encoded field index, and this instruction's own `type_idx`
    /// the nested aggregate's layout GID. Codegen GEPs to the field and yields the pointer, tracked as an
    /// aggregate slot so a chained access (`outer.inner.a`) or a method receiver (`self.iter.next()`)
    /// addresses through it. The nested-aggregate analogue of `FieldLoad` that stops at the pointer. (#242)
    FieldAddr = 37,
    /// CONDITIONAL abort: terminate unless `operand1` (a bool) holds. `imm` indexes this
    /// function's string side table for the message, exactly as `PrintStr` does.
    ///
    /// Terminating is the primitive and everything else is a use of it: `assert(c, m)` is this
    /// with the programmer's condition, and `abort()` is this with a constant `false`. Calling
    /// it is SAFE -- ending a process violates no memory-safety property, the same reason
    /// `std::process::abort` is safe in Rust.
    ///
    /// Emitted as `cf.assert`, which is target-portable in a way a hand-written branch onto
    /// libc `abort` is not: on the host `convert-cf-to-llvm` expands it to `puts` + `abort` +
    /// `unreachable`, and INSIDE A KERNEL `convert-gpu-to-nvvm` expands it to `__assertfail`
    /// with the message, file, line and a `noreturn` attribute. Both passes are already in the
    /// pipelines. An earlier draft desugared this by hand into `vx_print_str` + `abort` calls,
    /// which are `func` ops -- not device-lowerable, so a kernel containing one was dropped
    /// from GPU compilation entirely (Vx#362).
    Abort = 38,
    /// `barrier()` inside a spawn region (Vx#379): all threads of a block reach this point
    /// before any proceeds. On the device clone it becomes `gpu.barrier`; on the host path a
    /// serial loop already IS the barrier's ordering, so it lowers to a dead store the code
    /// around it never reads. Codegen carries it as a `vx.barrier`-tagged op so the device
    /// rewrite can find it after cloning (no operands, no result).
    Barrier = 39,
    /// `matmul_into(&mut dst, &a, &b)`: fill `dst` with zero and accumulate `a @ b` into it, in
    /// place. `operand1` = a, `operand2` = b, and — the one opcode that does this — `imm` is the
    /// DESTINATION register, because an effect instruction has only two operand fields and the
    /// destination is a third. Codegen emits `linalg.fill` + `linalg.matmul`, the same pair the
    /// AST path builds, which is exactly the shape `kernelKindOf` classifies for cuBLAS routing:
    /// this op exists so a matmul region no longer evicts the whole program from the flat path
    /// (and with it every other region's parallel proof).
    MatmulInto = 40,
    // 41 was a fused-attention op. It is left unused on purpose: these numbers are the
    // wire format of a serialized HIR body, so reusing 41 would misread an older stream.
    /// A differentiated call: `grad(f, x)`, `vjp(f, x, v)` or `jvp(f, x, v)`. `type_idx` is the
    /// *target* function's GID (its name and signature come from there), and `imm` packs the
    /// argument count in the low 32 bits with the mode above them -- `AUTODIFF_REVERSE` or
    /// `AUTODIFF_FORWARD`. The arguments are the `Arg` instructions immediately preceding, as for
    /// `Call`; forward mode carries its tangent as the last of them.
    ///
    /// Codegen materializes the target as a function constant and calls the Enzyme wrapper with
    /// it as the first argument. `vjp` has no mode of its own: the flattener lowers it as reverse
    /// mode followed by an ordinary multiply against the cotangent.
    AutoDiff = 42,
    /// Read a rank-0 tensor's element (`memref.load %t[]`): `operand1` is the tensor, the result
    /// the scalar. Emitted where a rank-0 value sits in scalar position — the arithmetic and
    /// comparison operands of a `let t : Tensor<el, [?, ?]> = <scalar>` local (Vx#396). Shaped tensors
    /// never emit this; their reads index.
    TensorLoad = 43,
    /// The runtime extent of one dimension of a tensor (`t.shape[k]` -> `memref.dim`):
    /// `operand1` the tensor, `operand2` the dimension index, the result an `i32`.
    TensorDim = 44,
    /// Zero a freshly allocated tensor (`Tensor<T, [..]>::new()`, no result): `operand1` is the
    /// buffer. Lowers to `linalg.fill` with a zero of the element type -- the same fill
    /// `MatmulInto` emits before accumulating, so there is one way a tensor gets zeroed.
    ///
    /// A separate instruction rather than a flag on `TensorAlloc` because the alloc's two operand
    /// fields are spoken for (`operand2` carries a memory-space dispatch id) and a register field
    /// pressed into service as a boolean is a decoding hazard, not a saving.
    TensorZero = 45,
    /// Fill a freshly allocated tensor with a value (`Tensor<T, [..]>::fill(v)`, no result):
    /// `operand1` is the buffer, `operand2` the value. Lowers to `linalg.fill`, the same fill
    /// `TensorZero` emits, with the value the source wrote instead of a zero.
    TensorFill = 46,
    /// A rank-1 or rank-2 view over memory the caller owns (`tensor_view_1d(ptr, len)`,
    /// `tensor_view_2d(ptr, rows, cols)`): `operand1` is the pointer, `type_idx` the tensor type. A `?` extent is the `operand1` of an `Arg`
    /// immediately before, one per `?` in order; a static one is the type's. Lowers to a memref
    /// descriptor built over the pointer, with row-major strides. The result is the view.
    TensorView = 47,
    /// An inline `mlir!` block: `imm` indexes the function's block table, the inputs are the
    /// `Arg`s before it, and the type is the block's declared result (a placeholder for void).
    InlineMlir = 48,
    /// `t.reshape([..])`: `operand1` reinterpreted with the result type's sizes and contiguous
    /// strides, over the same buffer. With `TENSOR_RESHAPE_BROADCAST` in `imm` it is
    /// `t.broadcast([..])`.
    TensorReshape = 49,
    /// `t.transpose([..])`: `operand1` viewed with its axes permuted and copied into a fresh
    /// buffer of the result type. `imm` packs the permutation, 4 bits per result axis, axis 0
    /// lowest.
    TensorTranspose = 50,
    /// `t.map(|v| ..)`: a fresh tensor of the result type, each element the closure applied to
    /// `operand1`'s. `operand2` is the closure's environment slot; `imm` indexes the type table
    /// at the closure adapter's GID.
    TensorMap = 51,
    /// `a % b`: the remainder, with the sign of the dividend for signed integers. Numbered after
    /// the tensor opcodes rather than beside `Div` because the discriminant is what a serialized
    /// flat HIR body carries, and renumbering the ones above it would silently reinterpret every
    /// artifact already written.
    Rem = 52,
    /// `a & b`, bitwise, on integers and `bool`.
    BitAnd = 53,
    /// `a | b`, bitwise, on integers and `bool`.
    BitOr = 54,
    /// `a ^ b`, bitwise, on integers and `bool`.
    BitXor = 55,
    /// `a << b`, on integers. Shifting by at least the operand's width is
    /// undefined, as it is in C and in LLVM; nothing checks it.
    Shl = 56,
    /// `a >> b`, on integers: arithmetic for a signed operand, logical for an
    /// unsigned one.
    Shr = 57,
    /// `t.reduce(init, |acc, x| ..)`: every element of `operand1` combined into one value of the
    /// element type, in any order, starting from the scalar the preceding `Arg` carries.
    /// `operand2` is the closure's environment slot; `imm` indexes the type table at the closure
    /// adapter's GID.
    TensorReduce = 58,
    /// `t.clone()`: a new tensor of `operand1`'s shape, holding a copy of its elements. The
    /// source may be a row, so the copy follows its strides; `type_idx` is the result type.
    TensorClone = 59,
    /// A top-level `const` table, read-only: `imm` is its position in the registry's
    /// `const_tables`, and the result is the tensor its global holds.
    ConstTable = 60,
    /// The address of a tensor's first element as a bare pointer (`t.as_ptr()`): `operand1` is
    /// the tensor register, and the result is a pointer value (`LoweredTy::Ptr`). A tensor in
    /// device memory answers with its device address, which is what a C library takes.
    TensorDataPtr = 61,
    /// Free what the owner tensor `operand1` holds, once it is no longer used (`Statement::Drop`,
    /// written by the checker). With `TENSOR_DROP_FLAG` in `imm`, `operand2` is a `bool` that
    /// is true once the tensor was moved, and then nothing is freed.
    TensorDrop = 62,
    /// `t.reshape(shape, PadMode::Pad)`: a new tensor of the result type, holding `operand1`'s
    /// elements in row order and then zeros. With `TENSOR_PAD_EACH_AXIS` in `imm` it is
    /// `t.pad(shape)` instead: each element keeps its index, and the zeros follow on every axis.
    TensorPad = 63,
    /// The first instructions of a `spawn` region with `across` loops (#252): one for each grid
    /// axis, `imm` 0 to 2, then one for the block, `imm` 3. `operand1` is the value, which the
    /// host computed before the region. The region takes it, and the runtime reads it to launch
    /// the kernel.
    LaunchDim = 64,
    /// Where this lane is in the launch, an `i32`: one of the `ACROSS_*` kinds in the low two
    /// bits of `imm`, and the grid axis or the lanes in `imm >> 2`. On the CPU copy of the region
    /// an index is 0 and a count is 1.
    AcrossId = 65,
    /// The first instruction of a region with `across` loops, after `Spawn`. The stack slots of
    /// the region go in its first block, so that code that lane 0 alone runs can declare a value
    /// that later code reads.
    AcrossRegion = 66,
    /// Opens a counted loop that the code generator writes as `affine.for`, from `operand1` to
    /// `operand2` with step 1. The result is the loop variable, of the range's type. With
    /// `AFFINE_FOR_BRANCHES` in `imm`, the body has blocks of its own. `AffineForEnd` closes it.
    AffineFor = 67,
    /// Closes the innermost open `AffineFor`.
    AffineForEnd = 68,
    /// Just before the `Br` back to the header of a loop that `-fauto-schedule-levels` made a
    /// plain loop: `imm` is the kind of its `across` level, one of `LOOP_HINT_*`. The code
    /// generator puts the level on that `Br` as metadata.
    LoopHint = 69,
    /// Load an enum payload: `operand1` is the enum slot, `type_idx` the payload's result type.
    /// `imm` encodes an `EnumPayloadIndex`. The layout supplies the field's address and metadata.
    /// `operand2` is unused and must be zero.
    EnumPayloadLoad = 70,
    /// A call to a lane routine (`lanes::sum`, `lanes::copy` and the others), or a lane matmul.
    /// `imm` is a `LaneCallImm`. The `Arg`s just before are the operands of its op, and the value
    /// is the value of the op, when it has one.
    LaneCall = 71,
    /// The stream that `Print` and `PrintStr` write to, from here on in this thread: standard error
    /// when `imm` is 1, standard output when it is 0. An `eprint!` and a `panic` are between two.
    PrintStream = 72,
    /// In a `tasks` block, before the drops of a `return`, `break` or `continue` that leaves it:
    /// waits until each task of the block ends. With `imm` 1, at the end of the block's body,
    /// before the drops of what its tasks use: it joins the tasks and cancels none of them.
    TasksWait = 73,
    /// Leaves the innermost `Spawn` region from its middle, with no value. It ends its block, as
    /// `Ret` does.
    RegionExit = 74,
    /// At the end of a task whose value is an `Err`: cancels the `tasks` block of the task (F3).
    TaskFailed = 75,
    /// Before the call of a `Drop` impl: turns cancellation off for this thread until `CancelOn`
    /// (F6). A wait in the `drop` then cannot give `Cancelled`, until the time limit in
    /// `operand1`, an `i64` in nanoseconds from the type's `Drop::wait_limit` (F6a).
    CancelOff = 76,
    /// After the call of a `Drop` impl: turns cancellation back on.
    CancelOn = 77,
    /// `h.join()`: waits for the task whose value is `operand1`, or is in the slot `operand1`.
    TaskJoin = 78,
    /// The `let` of a struct or enum: the lifetime of its slot `operand1` (from `Alloca`)
    /// starts, before the first store into it.
    LifetimeStart = 79,
    /// After the last use of a struct or enum: the lifetime of its slot `operand1` ends, so
    /// LLVM can give the slot's memory to another value.
    LifetimeEnd = 80,
    /// The address of one tensor element, as a raw pointer: `&t[i]`. `operand1` is the element
    /// place, a `TensorIndex` with `imm = 1`. The pointer points into the tensor's own buffer.
    TensorElementAddress = 81,
    /// Check that operand1 addresses the aggregate identified by type_idx. Generates no code.
    CheckAggregate = 84,
    /// `t as f32`: a fresh tensor of the result type, each element of `operand1` cast to the
    /// result's element type.
    TensorCast = 85,
    /// Rows `a` to `b - 1` of a tensor (`q[a..b]`): `operand1` is the tensor and `operand2` is
    /// `a`. The result type holds the number of rows, `b - a`. The result is a view that shares
    /// the memory of the tensor.
    TensorRange = 86,
    /// `c = a + b` (or `-`, `*`, `/`) on whole tensors, written into the buffer that `c`
    /// holds: `operand1` = a, `operand2` = b. As for `MatmulInto`, `imm` holds the destination
    /// register, in its low 32 bits. Its high 32 bits hold the operation, the `Opcode` of
    /// `Add`, `Sub`, `Mul` or `Div`. See `elementwise_into_imm`.
    ElementwiseInto = 87,
    /// `splat(x)`: a vector `<N x T>` with the scalar `operand1` in each lane. `imm` = N, and
    /// the element type is the one of `operand1`.
    VectorSplat = 88,
    /// `v[i] = x` on a vector: the vector `operand1` with lane `imm` replaced by the scalar
    /// `operand2`.
    VectorInsert = 89,
    /// At the start of a task: the task takes the value in the slot `operand1` at its `spawn`,
    /// because it moves or copies the variable. The task then works on a slot of its own. It
    /// never reads the slot outside, which the code around the task can use for a new value.
    TaskTakes = 90,
    /// `panic(msg)` in CPU code: one call to the runtime's `$vx_panic_at`, which prints the message
    /// and stops the program. `operand1` = the message, `operand2` = the file. As for
    /// `MatmulInto`, `imm` holds a register: the line. An `Abort` follows, to end the block.
    Panic = 91,
}

/// The `imm` of an `ElementwiseInto` that writes `op` of its operands into `dst`.
pub fn elementwise_into_imm(dst: Register, op: Opcode) -> u64 {
    assert!(matches!(
        op,
        Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::Shr
    ));
    ((op as u64) << 32) | dst.0 as u64
}

/// The destination register and the operation of an `ElementwiseInto`'s `imm`.
pub fn elementwise_into_parts(imm: u64) -> (Register, Option<Opcode>) {
    (Register(imm as u32), Opcode::from_u32((imm >> 32) as u32))
}

/// A zero-based variant and payload field, stored entirely in an instruction's immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnumPayloadIndex {
    pub variant: u32,
    pub field: u32,
}

/// Mark explicit field indices in field instructions.
pub const FIELD_INDEX_FLAG: u64 = 1 << 63;

/// Mark a field read whose value the function takes, and so must free or pass on: a tensor that
/// the body of a closure moves out of the closure.
pub const FIELD_TAKEN_FLAG: u64 = 1 << 62;

/// Mark a store to a field that borrows its tensor, such as `r : &Tensor<f32, [4]>`, or that may
/// borrow it. The struct never frees a borrowed tensor.
pub const FIELD_BORROWED_FLAG: u64 = 1 << 61;

/// Field identity belongs in the immediate, never in a register operand.
pub fn encode_field_index(index: usize) -> u64 {
    FIELD_INDEX_FLAG | u64::from(u32::try_from(index).expect("a field index must fit in u32"))
}

/// Decode a field index. A missing flag indicates a compiler bug.
pub fn decode_field_index(imm: u64) -> usize {
    assert_ne!(
        imm & FIELD_INDEX_FLAG,
        0,
        "a field instruction must carry FIELD_INDEX_FLAG"
    );
    usize::try_from(imm & !(FIELD_INDEX_FLAG | FIELD_TAKEN_FLAG | FIELD_BORROWED_FLAG))
        .expect("a field index must fit in usize")
}

/// Whether a field read takes the value it reads (`FIELD_TAKEN_FLAG`).
pub fn field_is_taken(imm: u64) -> bool {
    imm & FIELD_TAKEN_FLAG != 0
}

/// Whether a field store writes to a field that borrows its tensor (`FIELD_BORROWED_FLAG`).
pub fn field_is_borrowed(imm: u64) -> bool {
    imm & FIELD_BORROWED_FLAG != 0
}

impl EnumPayloadIndex {
    pub fn encode(self) -> u64 {
        u64::from(self.variant) | (u64::from(self.field) << 32)
    }

    pub fn decode(imm: u64) -> Self {
        Self {
            variant: imm as u32,
            field: (imm >> 32) as u32,
        }
    }
}

/// The `imm` of `Opcode::LaneCall`: the routine, the number of `Arg`s before the call, and where
/// the call runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LaneCallImm {
    /// The position of the routine in `lanes::LANE_ROUTINES`.
    pub routine: usize,
    /// The number of `Arg`s just before the call. They are its operands.
    pub operands: usize,
    pub site: crate::hir::check::lanes::LaneSite,
}

impl LaneCallImm {
    // Bits 0 to 7 hold the routine, 8 to 15 the operands, 16 to 19 the flags of the site, 20 to
    // 31 the row of `own_row`, and 32 to 63 the lanes.
    const SUBGROUP: u64 = 1 << 16;
    const SUBGROUP_ROW: u64 = 1 << 17;
    const OWN_ROW: u64 = 1 << 18;
    const LANE_OWN: u64 = 1 << 19;

    pub fn encode(self) -> u64 {
        assert!(
            self.routine < 1 << 8,
            "too many lane routines for the imm of a lane call"
        );
        assert!(
            self.operands < 1 << 8,
            "too many operands for the imm of a lane call"
        );
        assert!(
            self.site.lanes < 1 << 32,
            "too many lanes for the imm of a lane call"
        );
        assert!(
            !self.site.serial,
            "the flat HIR has no lane call on one lane"
        );
        let mut imm = self.routine as u64 | (self.operands as u64) << 8 | self.site.lanes << 32;
        if self.site.subgroup {
            imm |= Self::SUBGROUP;
        }
        if self.site.subgroup_row {
            imm |= Self::SUBGROUP_ROW;
        }
        if let Some(row) = self.site.own_row {
            assert!(
                row < 1 << 12,
                "a row of a subgroup's tile too far for a lane call"
            );
            imm |= Self::OWN_ROW | row << 20;
        }
        if self.site.lane_own {
            imm |= Self::LANE_OWN;
        }
        imm
    }

    pub fn decode(imm: u64) -> Self {
        Self {
            routine: (imm & 0xff) as usize,
            operands: ((imm >> 8) & 0xff) as usize,
            site: crate::hir::check::lanes::LaneSite {
                serial: false,
                subgroup: imm & Self::SUBGROUP != 0,
                subgroup_row: imm & Self::SUBGROUP_ROW != 0,
                own_row: (imm & Self::OWN_ROW != 0).then_some((imm >> 20) & 0xfff),
                lane_own: imm & Self::LANE_OWN != 0,
                lanes: imm >> 32,
            },
        }
    }
}

/// `Opcode::TensorStore`: the place is `tile[t]` in a lane loop of the code of a block, with `t`
/// the index of the loop. The loop goes from 0 over all of its lanes, so only lane `t` writes the
/// element.
pub const TENSOR_STORE_BLOCK_LANE_ELEMENT: u64 = 1;
/// `Opcode::TensorStore`: as `TENSOR_STORE_BLOCK_LANE_ELEMENT`, but `tile[w][t]` in the code of a
/// subgroup, with `w` the index of the subgroup loop.
pub const TENSOR_STORE_SUBGROUP_LANE_ELEMENT: u64 = 2;
/// The bits of a lane-element store's `imm` from here up give the row of the subgroup: 0 for
/// `t[w]`, and `c + 1` for `t[w][c]`.
pub const LANE_ROW_SHIFT: u64 = 32;
/// `Opcode::TensorStore`, and `Opcode::TensorIndex` that reads an element: the element belongs to
/// this lane alone, as `t[w][..][l]` in a lane loop of subgroup `w`, where `w` is the number of the
/// subgroup (docs/lane_reductions.md).
pub const LANE_OWN_SUBGROUP: u64 = 1 << 8;
/// As `LANE_OWN_SUBGROUP`, but `t[..][l]`, where one block or one subgroup has all of `t`.
pub const LANE_OWN_WHOLE: u64 = 1 << 9;
/// With `LANE_OWN_SUBGROUP` or `LANE_OWN_WHOLE`, the bits from here up to `LANE_ROW_SHIFT` give
/// the lanes of the lane loop.
pub const LANE_OWN_LANES_SHIFT: u64 = 16;

/// `Opcode::LoopHint`: the loop was `across` a level of blocks.
pub const LOOP_HINT_BLOCKS: u64 = 0;
/// `Opcode::LoopHint`: the loop was `across` a level of subgroups.
pub const LOOP_HINT_SUBGROUPS: u64 = 1;
/// `Opcode::LoopHint`: the loop was `across` a level of lanes.
pub const LOOP_HINT_LANES: u64 = 2;

/// `Opcode::AffineFor`'s `imm`: the body branches, so it goes in an `scf.execute_region`.
pub const AFFINE_FOR_BRANCHES: u64 = 1;

/// `Opcode::AcrossId`: the index of this lane in its block.
pub const ACROSS_LANE: u64 = 0;
/// `Opcode::AcrossId`: the step of a lane loop that shares its passes among the `imm >> 2` lanes:
/// that number on the GPU, and 1 on the CPU copy, which has one lane.
pub const ACROSS_STRIDE: u64 = 1;
/// `Opcode::AcrossId`: the number of lanes in the block (`raw::lanes()`). It is the step of a
/// lane loop that shares its passes among the most lanes an `i32` can count.
pub const ACROSS_EVERY_LANE: u64 = ACROSS_STRIDE | (0x7fff_ffff << 2);
/// `Opcode::AcrossId`: the index of this block on a grid axis.
pub const ACROSS_BLOCK: u64 = 2;
/// `Opcode::AcrossId`: the blocks on a grid axis.
pub const ACROSS_BLOCKS: u64 = 3;

/// `Opcode::Barrier`'s `imm`: the lanes of one subgroup wait for each other, not the block.
pub const BARRIER_SUBGROUP: u64 = 1;
/// `Opcode::Barrier`'s `imm`: a `raw::barrier()` of a user transfer lowering. It is a
/// `gpu.barrier` at once, as on the AST path.
pub const BARRIER_GPU: u64 = 2;

/// A bit of `Opcode::Transfer`'s `operand2`: a user `impl Transfer` lowering does the copy. The
/// body follows the transfer, and the transfer only places the tile. The other bits are the
/// string index of the arrival count, plus 1.
pub const TRANSFER_USER_LOWERED: u32 = 1 << 31;
/// A bit of `Opcode::Transfer`'s `operand2`: the transfer is a `transfer_async`, so a device can
/// copy in the background until a use of the tensor.
pub const TRANSFER_ASYNC: u32 = 1 << 30;
/// A bit of `Opcode::Transfer`'s `operand2`: the source is memory that nothing can write, a view
/// made from a `*const` pointer. See `TransferExpr::read_only_source`.
pub const TRANSFER_READ_ONLY_SOURCE: u32 = 1 << 29;
/// A bit of `Opcode::Transfer`'s `operand2`: the source is reached through a shared reference that
/// a parameter holds. See `TransferExpr::source_borrowed_for_call`.
pub const TRANSFER_SOURCE_BORROWED_FOR_CALL: u32 = 1 << 28;

/// `Opcode::TensorPad`'s `imm`: pad each axis (`t.pad(shape)`), not the flat row order.
pub const TENSOR_PAD_EACH_AXIS: u64 = 1;

/// `Opcode::TensorReshape`'s `imm`: `t.broadcast(shape)`, a view whose repeated axes have a
/// stride of 0.
pub const TENSOR_RESHAPE_BROADCAST: u64 = 1;

/// `Opcode::TensorDrop`'s `imm`: `operand2` is the moved flag.
pub const TENSOR_DROP_FLAG: u64 = 1;
/// `Opcode::TensorDrop`'s `imm`: the tensor is a field of a struct being dropped.
pub const TENSOR_DROP_FIELD: u64 = 2;
/// `Opcode::TensorDrop`'s `imm`: the bits from here up hold the dispatch id of the device memory
/// of a field, or zero.
pub const TENSOR_DROP_PLACED_SHIFT: u32 = 32;

/// Reverse mode for `Opcode::AutoDiff`: the gradient, through `__enzyme_autodiff_grad_*`.
pub const AUTODIFF_REVERSE: u64 = 0;
/// Forward mode for `Opcode::AutoDiff`: the tangent, through `__enzyme_fwddiff_jvp_*`.
pub const AUTODIFF_FORWARD: u64 = 1;
/// Where the mode sits in `Opcode::AutoDiff`'s `imm`; the argument count is below it.
pub const AUTODIFF_MODE_SHIFT: u32 = 32;

impl Opcode {
    /// Recover an opcode from its `#[repr(u32)]` discriminant, e.g. when decoding a serialized flat
    /// HIR body (`crate::metadata`). Returns `None` for an out-of-range value -- a checked conversion,
    /// never a `transmute`, so a corrupt/forward-version stream is rejected rather than UB.
    pub fn from_u32(v: u32) -> Option<Self> {
        use Opcode::*;
        Some(match v {
            0 => Nop,
            1 => Const,
            2 => Load,
            3 => Store,
            4 => Add,
            5 => Sub,
            6 => Mul,
            7 => Div,
            52 => Rem,
            53 => BitAnd,
            54 => BitOr,
            55 => BitXor,
            56 => Shl,
            57 => Shr,
            58 => TensorReduce,
            59 => TensorClone,
            60 => ConstTable,
            61 => TensorDataPtr,
            62 => TensorDrop,
            64 => LaunchDim,
            65 => AcrossId,
            66 => AcrossRegion,
            67 => AffineFor,
            68 => AffineForEnd,
            69 => LoopHint,
            70 => EnumPayloadLoad,
            71 => LaneCall,
            79 => LifetimeStart,
            80 => LifetimeEnd,
            84 => CheckAggregate,
            85 => TensorCast,
            86 => TensorRange,
            87 => ElementwiseInto,
            88 => VectorSplat,
            89 => VectorInsert,
            90 => TaskTakes,
            91 => Panic,
            8 => Call,
            9 => Ret,
            10 => Matmul,
            11 => Cmp,
            12 => Cast,
            13 => Neg,
            14 => Not,
            15 => Alloca,
            16 => SlotLoad,
            17 => Br,
            18 => CondBr,
            19 => BlockStart,
            20 => Spawn,
            21 => SpawnEnd,
            22 => FieldLoad,
            23 => FieldStore,
            24 => TensorIndex,
            26 => TensorAlloc,
            27 => TensorStore,
            28 => Transfer,
            29 => Arg,
            30 => Print,
            31 => PrintStr,
            32 => StringConst,
            33 => PtrIndex,
            34 => PtrStore,
            35 => FuncConst,
            36 => CallIndirect,
            37 => FieldAddr,
            38 => Abort,
            39 => Barrier,
            40 => MatmulInto,
            42 => AutoDiff,
            43 => TensorLoad,
            44 => TensorDim,
            45 => TensorZero,
            46 => TensorFill,
            47 => TensorView,
            48 => InlineMlir,
            49 => TensorReshape,
            50 => TensorTranspose,
            51 => TensorMap,
            81 => TensorElementAddress,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Register(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeIdx(pub u32);

/// Bit 63 of a `Transfer`'s `imm`: the source is a `&` tensor and the edge is `: shared`.
pub const TRANSFER_SHARED: u64 = 1 << 63;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct HirInstruction {
    /// The specific operation (e.g. Add, Call, Store, Branch)
    pub opcode: Opcode,
    /// Register index for the first operand
    pub operand1: Register,
    /// Register index for the second operand
    pub operand2: Register,
    /// Lightweight 32-bit index pointing into the `LOCAL_TYPE_STREAM`
    /// to fetch the resolved 256-bit GID for this instruction's type.
    pub type_idx: TypeIdx,
    /// Inline scalar immediate value (e.g. f64 or i64)
    pub imm: u64,
}

impl HirInstruction {
    pub fn new(
        opcode: Opcode,
        operand1: Register,
        operand2: Register,
        type_idx: TypeIdx,
        imm: u64,
    ) -> Self {
        Self {
            opcode,
            operand1,
            operand2,
            type_idx,
            imm,
        }
    }
}

/// `imm` tag on the induction-variable init `Store` of a grid-stridable loop (see `Store`'s doc).
/// A distinct constant per site, even though both are 1 today, so a reader grepping either name
/// finds the emitting and the consuming side rather than a bare literal.
pub const IMM_PARALLEL_INIT: u64 = 1;
/// `imm` tag on the latch `Add` of the same loop (see `Add`'s doc).
pub const IMM_PARALLEL_STEP: u64 = 1;

/// `imm` tags for the two-level mapping (Vx#379): the induction-variable init `Store` and latch
/// `Add` of a BLOCK-mapped loop -- offset by `blockIdx.x`, stride `gridDim.x`. Every thread of a
/// block walks the same block iterations (redundant execution on identical values is the
/// two-level model's block-scope semantics); only thread-mapped loops partition within a block.
pub const IMM_BLOCK_INIT: u64 = 2;
pub const IMM_BLOCK_STEP: u64 = 2;
/// The same pair for a THREAD-mapped loop -- offset by `threadIdx.x`, stride `blockDim.x`. At a
/// 1x1x1 launch both mappings collapse to the serial loop, which is what keeps the launcher's
/// EXPECT degeneracy and the host path exact.
pub const IMM_THREAD_INIT: u64 = 3;
pub const IMM_THREAD_STEP: u64 = 3;

/// `imm` tag on the loop-bound `Store` of a stridable loop -- the slot the header compares the
/// induction variable against.
///
/// The init and step tags alone are enough for a GPU, which wants each thread to walk a STRIDE
/// through the iteration space so that neighbouring threads touch neighbouring addresses. A CPU
/// wants the opposite: each worker should own a CONTIGUOUS range, or every cache line is fetched
/// by every worker and written back under false sharing. A contiguous range needs the upper bound
/// moved as well as the lower, so the host clone needs this third marker.
///
/// These need values of their own rather than reusing `IMM_PARALLEL_INIT`. The existing tags are
/// told apart by OPCODE -- an init is a `Store`, a step is an `Add` -- which is why both are 1. A
/// bound is also a `Store`, so sharing the value would make it indistinguishable from the init.
pub const IMM_PARALLEL_BOUND: u64 = 4;
/// The same tag for the BLOCK-mapped loop of a two-level region (Vx#379). A thread-mapped loop has
/// no bound tag: on the host a block's thread loops run serially inside one worker, which is the
/// schedule the erased barriers already assume.
pub const IMM_BLOCK_BOUND: u64 = 5;

/// `imm` tag on the `Alloca` of a scalar or a vector whose address the code takes (`&x`). Its
/// slot is an `llvm.alloca`, so `&x` is a `!llvm.ptr`. The `Alloca` of a struct holds its size in
/// `imm` instead.
pub const IMM_ADDRESS_TAKEN: u64 = 1;

#[cfg(test)]
mod enum_payload_tests {
    use super::*;

    #[rstest::rstest]
    #[case::first(0, 0, 0)]
    #[case::different_indices(7, 11, 0x0000_000b_0000_0007)]
    #[case::largest(u32::MAX, u32::MAX, u64::MAX)]
    fn enum_payload_indices_keep_both_immediates(
        #[case] variant: u32,
        #[case] field: u32,
        #[case] encoded: u64,
    ) {
        let index = EnumPayloadIndex { variant, field };
        assert_eq!(
            (index.encode(), EnumPayloadIndex::decode(encoded)),
            (encoded, index),
            "variant and field must occupy separate halves of the immediate"
        );
    }

    #[test]
    fn enum_payload_load_has_a_distinct_wire_opcode() {
        assert_eq!(
            (Opcode::EnumPayloadLoad as u32, Opcode::from_u32(70)),
            (70, Some(Opcode::EnumPayloadLoad)),
            "enum payload loads must retain their own wire opcode"
        );
    }
}

#[cfg(test)]
mod lane_call_tests {
    use super::*;
    use crate::hir::check::lanes::LaneSite;

    #[rstest::rstest]
    #[case::block(LaneSite { lanes: 256, ..LaneSite::default() })]
    #[case::subgroup_row(LaneSite { subgroup: true, subgroup_row: true, lanes: 32, ..LaneSite::default() })]
    #[case::first_row(LaneSite { subgroup: true, own_row: Some(0), ..LaneSite::default() })]
    #[case::later_row(LaneSite { subgroup: true, own_row: Some(4095), ..LaneSite::default() })]
    #[case::row_in_registers(LaneSite { subgroup: true, own_row: Some(0), lane_own: true, ..LaneSite::default() })]
    fn a_lane_call_decodes_to_the_call_that_was_encoded(#[case] site: LaneSite) {
        let call = LaneCallImm {
            routine: 255,
            operands: 255,
            site,
        };
        assert_eq!(LaneCallImm::decode(call.encode()), call);
    }
}
