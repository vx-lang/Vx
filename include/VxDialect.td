#ifndef VX_DIALECT
#define VX_DIALECT

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/SymbolInterfaces.td"

def Vx_Dialect : Dialect {
    let name = "vx";
    let summary = "The Vx compiler MLIR dialect.";
    let description = [{
        The `vx` dialect models heterogeneous execution and memory spaces.
    }];
    let cppNamespace = "::mlir::vx";
    // Vx's ops print their inherent attributes through attr-dict. LLVM 24 made the
    // stricter prop-dict rule the default; opt out until the ops move to prop-dict.
    let useStrictPropertiesInAssemblyFormat = 0;
}

// Base class for Vx operations.
class Vx_Op<string mnemonic, list<Trait> traits = []> :
    Op<Vx_Dialect, mnemonic, traits>;

// A spawn operation to execute a region of code on a specific topology
def Vx_SpawnOp : Vx_Op<"spawn"> {
    let summary = "Spawns execution on a specific topology.";
    let arguments = (ins I32Attr:$topology);
    let results = (outs Variadic<AnyType>:$results);
    let regions = (region AnyRegion:$body);
    let assemblyFormat = "`topology` `(` $topology `)` $body attr-dict (`:` type($results)^)?";
}

// At the start of a task: the task takes the value of type `value_type` in
// `slot` at its `spawn`, because it moves or copies the variable. The lowering
// of the task copies the value into the task, and the task then uses a slot of
// its own. The op declares no memory effects, so no pass deletes it first.
def Vx_TakeAtSpawnOp : Vx_Op<"take_at_spawn"> {
    let summary = "A task takes the value in a slot at its spawn.";
    let arguments = (ins AnyType:$slot, TypeAttr:$value_type);
}

// A transfer operation to move memory/execution context between topologies
// It reads the source and allocates the copy. The general write is the copy
// into the target's memory, and keeps an unused transfer from being deleted.
// The copy is freed by a `vx.free` that convert-vx-to-standard places after
// its last use, so the buffer-deallocation analysis must not free it too.
def Vx_TransferOp : Vx_Op<"transfer", [MemoryEffects<[MemWrite]>]> {
    let summary = "Transfers a tensor to a target topology.";
    let arguments = (ins Arg<AnyType, "the value to copy", [MemRead]>:$src,
                         I32Attr:$target_topology);
    let results = (outs Res<AnyType, "the copy on the target topology",
                            [MemAlloc]>:$dst);
}

// Allocates a tensor in a device's memory, with nothing copied into it: a
// placed `Tensor<..>::uninit()`. Like a transfer's copy, it is freed through the
// plugin that allocated it. Inside a `vx.spawn` region, or for host memory, it
// is a plain `memref.alloc`.
def Vx_AllocOp : Vx_Op<"alloc"> {
    let summary = "Allocates a tensor on a target topology.";
    let arguments = (ins Variadic<Index>:$dynamicSizes,
                         I32Attr:$target_topology);
    let results = (outs Res<AnyMemRef, "the new buffer", [MemAlloc]>:$dst);
    let assemblyFormat = "`(` $dynamicSizes `)` attr-dict `:` type($dst)";
}

// Frees the buffer a transfer allocated, after its last use. On the host it
// becomes `memref.dealloc`; on a device it becomes `vx_plugin_free`, which must
// run after the work already given to that device.
def Vx_FreeOp : Vx_Op<"free"> {
    let summary = "Frees the buffer a vx.transfer allocated.";
    let arguments = (ins Arg<AnyType, "the buffer to free", [MemFree]>:$buffer,
                         I32Attr:$topology);
    let assemblyFormat = "$buffer attr-dict `:` type($buffer)";
}

// Heap memory as a raw pointer, for library code such as `std::alloc`. One
// function in convert-vx-to-standard lowers the three ops and picks the call for
// the target and the topology, so a library names no C function. The alignment
// is an operand, so that it can be a run-time value.

// `bytes` of uninitialised memory at `align`, a power of two, or null when there
// is none.
def Vx_HeapAllocOp : Vx_Op<"heap_alloc"> {
    let summary = "Allocates heap memory and gives a raw pointer to it.";
    let arguments = (ins I64:$bytes, I64:$align, I32Attr:$topology);
    let results = (outs Res<AnyType, "the new block", [MemAlloc]>:$ptr);
    let assemblyFormat = "$bytes `,` $align attr-dict `:` type($ptr)";
}

// The block at `ptr`, of `old_bytes`, resized to `new_bytes`, with its contents
// and its alignment. Null when there is no memory, and then `ptr` is still valid.
// A null `ptr` makes a new block.
def Vx_HeapGrowOp : Vx_Op<"heap_grow", [AllTypesMatch<["ptr", "result"]>]> {
    let summary = "Resizes a heap block and keeps its contents.";
    let arguments = (ins Arg<AnyType, "the block to resize", [MemRead, MemFree]>:$ptr,
                         I64:$old_bytes, I64:$new_bytes, I64:$align,
                         I32Attr:$topology);
    let results = (outs Res<AnyType, "the resized block", [MemAlloc]>:$result);
    let assemblyFormat =
        "$ptr `,` $old_bytes `,` $new_bytes `,` $align attr-dict `:` type($result)";
}

// Gives back a block from `vx.heap_alloc` or `vx.heap_grow`, with the alignment
// and the topology it was made with. Null is a no-op.
def Vx_HeapFreeOp : Vx_Op<"heap_free"> {
    let summary = "Frees a heap block.";
    let arguments = (ins Arg<AnyType, "the block to free", [MemFree]>:$ptr,
                         I64:$align, I32Attr:$topology);
    let assemblyFormat = "$ptr `,` $align attr-dict `:` type($ptr)";
}

// The point where a tensor's owner gives it up, written by the checker.
// convert-vx-to-standard frees the buffer when it is a heap buffer this
// function owns, and erases the drop otherwise. With `unless`,
// nothing is freed when the flag is true: the tensor was moved. With
// `field`, the buffer is a tensor field of a struct being dropped, which owned
// it. With `owned_only`, a buffer this function does not own is left alone
// rather than reported as an error. With `placed`, the field is a tensor in a
// device memory, and the plugin of that topology frees it.
def Vx_DropOp : Vx_Op<"drop"> {
    let summary = "Frees a tensor whose owner gives it up.";
    let arguments = (ins Arg<AnyType, "the buffer to free", [MemFree]>:$buffer,
        Optional<I1>:$moved, UnitAttr:$owned_only, UnitAttr:$field,
        OptionalAttr<I32Attr>:$placed);
    let assemblyFormat = "$buffer (`unless` $moved^)? attr-dict `:` type($buffer)";
}

// A yield operation to terminate vx.spawn regions
def Vx_YieldOp : Vx_Op<"yield", [Pure, Terminator, ReturnLike]> {
    let summary = "Terminates a vx.spawn region.";
    let arguments = (ins Variadic<AnyType>:$results);
    let assemblyFormat = "($results^ `:` type($results))? attr-dict";
}

// In a `tasks` block, before a `return`, `break` or `continue` leaves it: waits
// until each task of the block ends, so that the drops before the exit run with
// no task running. It reads and writes memory, so nothing moves across it. With
// `join`, it is at the end of the block's body, before the drops of what the
// tasks use: it joins the tasks as the end of the block does, and cancels none
// of them.
def Vx_TasksWaitOp : Vx_Op<"tasks_wait", [MemoryEffects<[MemRead, MemWrite]>]> {
    let summary = "Waits for the tasks of the enclosing tasks block.";
    let arguments = (ins UnitAttr:$join);
    let assemblyFormat = "attr-dict";
}

// `h.join()`: a use of the value of the task of `h`, or of the slot that holds it.
// The lowering of the task waits for the task before each use of its value, so the
// code after the join runs after the task. It reads and writes memory, so nothing
// moves across it. The lowering erases it.
def Vx_TaskJoinOp : Vx_Op<"task_join", [MemoryEffects<[MemRead, MemWrite]>]> {
    let summary = "Waits for a task at its join.";
    let arguments = (ins AnyType:$handle);
    let assemblyFormat = "$handle attr-dict `:` type($handle)";
}

// A dispatch operation to execute an outlined kernel
// The kernel may read and write any buffer it is given.
def Vx_DispatchOp : Vx_Op<"dispatch", [MemoryEffects<[MemRead, MemWrite]>]> {
    let summary = "Dispatches an outlined kernel.";
    let arguments = (ins FlatSymbolRefAttr:$callee, Variadic<AnyType>:$operands);
    let results = (outs Variadic<AnyType>:$results);
    let assemblyFormat = "$callee `(` $operands `)` attr-dict `:` functional-type($operands, results)";
}

// A launch operation to launch a hardware kernel
// The kernel may read and write any buffer it is given.
def Vx_LaunchOp : Vx_Op<"launch", [MemoryEffects<[MemRead, MemWrite]>]> {
    let summary = "Launches an outlined hardware kernel.";
    // `topology` is the device this launch targets, the same id `vx.kernel`
    // carries. The launch is what becomes the call into a plugin, so a plugin
    // could not tell one device from another without it -- which is the whole
    // of disaggregated execution (#331).
    let arguments = (ins FlatSymbolRefAttr:$callee, I32Attr:$topology,
                         Variadic<AnyType>:$operands);
    let results = (outs Variadic<AnyType>:$results);
    let assemblyFormat = "$callee `(` $operands `)` attr-dict `:` functional-type($operands, results)";
}

// A native kernel function operation. Like a function, its body is an
// automatic-allocation scope: `memref.alloca`/`llvm.alloca` for kernel-local
// values (cloned in from the outlined `vx.spawn` region) are scoped to the
// kernel invocation, matching the `func.func` it lowers to.
def Vx_KernelOp : Vx_Op<"kernel", [IsolatedFromAbove, Symbol, SymbolName,
                                   SymbolVisibility,
                                   AutomaticAllocationScope]> {
    let summary = "A native hardware kernel function.";
    let arguments = (ins SymbolNameAttr:$sym_name, TypeAttr:$function_type,
                         I32Attr:$topology,
                         OptionalAttr<StrAttr>:$sym_visibility);
    let regions = (region AnyRegion:$body);
    let assemblyFormat = "$sym_name `(` $topology `)` attr-dict `:` $function_type $body";
}

// Thread ID query
def Vx_ThreadIdOp : Vx_Op<"thread_id", [Pure]> {
    let summary = "Returns the thread ID for a given dimension.";
    let arguments = (ins StrAttr:$dimension);
    let results = (outs Index:$result);
    let assemblyFormat = "$dimension attr-dict `:` type($result)";
}


// Block ID query
def Vx_BlockIdOp : Vx_Op<"block_id", [Pure]> {
    let summary = "Returns the block ID for a given dimension.";
    let arguments = (ins StrAttr:$dimension);
    let results = (outs Index:$result);
    let assemblyFormat = "$dimension attr-dict `:` type($result)";
}

// A return operation to terminate vx.spawn regions from anywhere
def Vx_ReturnOp : Vx_Op<"return", [Pure, Terminator, ReturnLike]> {
    let summary = "Returns from a vx.spawn region.";
    let arguments = (ins Variadic<AnyType>:$results);
    let assemblyFormat = "($results^ `:` type($results))? attr-dict";
}

// Block-level synchronization inside a spawn region (Vx#379). The device
// clone rewrites it to gpu.barrier; the host lowering erases it, because a
// serial loop already provides the ordering a barrier asks for. Deliberately
// NOT Pure: a pure no-result op would be folded away before the device clone
// ever saw it. It orders memory, so it reads and writes it.
def Vx_BarrierOp : Vx_Op<"barrier", [MemoryEffects<[MemRead, MemWrite]>]> {
    let summary = "All threads of a block reach this point before any proceeds.";
    let assemblyFormat = "attr-dict";
}

// A hint for the scheduler of the Apple GPU, which an `mlir!` block can write
// between its simdgroup loads and its multiplies. It orders no memory. NOT
// Pure, so that nothing moves or removes it before the Metal printer.
def Vx_SubgroupScheduleBarrierOp : Vx_Op<"subgroup_schedule_barrier",
                                         [MemoryEffects<[MemRead, MemWrite]>]> {
    let summary = "The threads of a subgroup meet here. No memory is ordered.";
    let description = [{
        The Metal printer writes `simdgroup_barrier(mem_flags::mem_none)`. Every
        other code generator drops the op. Every thread of the subgroup must
        reach it.
    }];
    let assemblyFormat = "attr-dict";
}

// A table is a fixed-size `vector<16xi8>`. A scalable vector is not accepted.
def Vx_ByteTable : AllOfType<[FixedVectorOfRankAndType<[1], [I8]>, VectorOfLength<[16]>],
                             "vector<16xi8>", "::mlir::VectorType">;

// `<16 x u8>.lookup`: lane `k` of the result is lane `idx[k] & 15` of `table`.
// `vx-to-llvm` writes the byte shuffle of the target where it has one.
def Vx_LookupOp : Vx_Op<"lookup", [Pure,
        AllTypesMatch<["table", "idx", "result"]>]> {
    let summary = "A lookup in a table of 16 bytes for each lane.";
    let arguments = (ins Vx_ByteTable:$table, Vx_ByteTable:$idx);
    let results = (outs Vx_ByteTable:$result);
    let assemblyFormat = "$table `,` $idx attr-dict `:` type($result)";
}

// `<16 x u8>.lookup_or_zero`: lane `k` of the result is lane `idx[k] & 15` of
// `table`, or 0 when `idx[k]` is 128 or more. `vx-to-llvm` writes the
// instruction of the target that does exactly this.
def Vx_LookupOrZeroOp : Vx_Op<"lookup_or_zero", [Pure,
        AllTypesMatch<["table", "idx", "result"]>]> {
    let summary = "A lookup in a table of 16 bytes for each lane, or 0.";
    let arguments = (ins Vx_ByteTable:$table, Vx_ByteTable:$idx);
    let results = (outs Vx_ByteTable:$result);
    let assemblyFormat = "$table `,` $idx attr-dict `:` type($result)";
}

// `rsqrt_estimate` of a vector of `f32` or `f64`: an estimate of `1 / sqrt` of
// each lane. `vx-to-llvm` writes the estimate instruction of the target, or
// `1 / sqrt(x)` on a target that has none.
def Vx_RsqrtEstimateOp : Vx_Op<"rsqrt_estimate", [Pure,
        AllTypesMatch<["x", "result"]>]> {
    let summary = "An estimate of 1 / sqrt of each lane.";
    let arguments = (ins VectorOfRankAndType<[1], [F32, F64]>:$x);
    let results = (outs VectorOfRankAndType<[1], [F32, F64]>:$result);
    let assemblyFormat = "$x attr-dict `:` type($result)";
}

// An integer, or a vector of integers. The ops below take each lane of a vector
// on its own.
def Vx_CtValue : AnyTypeOf<[AnySignlessInteger,
                            VectorOfRankAndType<[1], [AnySignlessInteger]>]>;

// A select whose time does not depend on `cond`: `a` when `cond` is not 0, else
// `b`. For vectors, each lane of the result is the lane of `a` when that lane
// of `cond` is not 0, else the lane of `b`. LLVM can turn a select into a
// branch, and the time of a branch on a secret shows the secret. `vx-to-llvm`
// writes `test` and `cmov` on x86-64 and `tst` and `csel` on AArch64 for an
// integer. For a vector, and for an integer on other targets, it writes the
// mask arithmetic `(a & m) | (b & ~m)` on a mask `m` that passed through
// `vx.ct_barrier`.
def Vx_CtSelectOp : Vx_Op<"ct_select", [Pure,
        AllTypesMatch<["cond", "a", "b", "result"]>]> {
    let summary = "A select with no branch on its condition.";
    let arguments = (ins Vx_CtValue:$cond, Vx_CtValue:$a, Vx_CtValue:$b);
    let results = (outs Vx_CtValue:$result);
    let assemblyFormat = "$cond `,` $a `,` $b attr-dict `:` type($result)";
}

// Gives back `x` through an empty assembly statement, so the optimizer knows
// nothing about the result. Code that makes a mask from a secret passes it
// through this, and the optimizer cannot turn the use of the mask into a
// branch. BoringSSL's `value_barrier` does the same. A vector goes through
// vector registers on x86-64 and AArch64.
def Vx_CtBarrierOp : Vx_Op<"ct_barrier", [Pure,
        AllTypesMatch<["x", "result"]>]> {
    let summary = "The same value, hidden from the optimizer.";
    let arguments = (ins Vx_CtValue:$x);
    let results = (outs Vx_CtValue:$result);
    let assemblyFormat = "$x attr-dict `:` type($result)";
}

// Stops the program when two sizes differ. It writes `message` and both sizes
// to standard error. `cf.assert` cannot do this, because its message is fixed.
// The op has no region and is no call, so it does not stop loop fusion or
// inlining. `vx-lower-host-asserts` lowers it.
def Vx_CheckSameSizeOp : Vx_Op<"check_same_size", [MemoryEffects<[MemWrite]>]> {
    let summary = "Stops the program when two sizes differ.";
    let arguments = (ins Index:$first, Index:$second, StrAttr:$message);
    let assemblyFormat = "$first `,` $second `,` $message attr-dict";
    let hasCanonicalizeMethod = 1;
}

// The op of a lane routine. Each one has two expansions, and each expansion
// writes its code before the op. The caller then erases the op.
def Vx_LaneOpInterface : OpInterface<"LaneOpInterface"> {
    let cppNamespace = "::mlir::vx";
    let methods = [
        InterfaceMethod<[{
            Writes the loops of the CPU, which do all of the work of the op. The
            host lowering uses them, and so does a kernel with `serial`. Returns
            the value that replaces the result of the op, or no value.
        }], "::mlir::Value", "expandOnHost", (ins "::mlir::OpBuilder &":$b)>,
        InterfaceMethod<[{
            Writes the code of the op in the device copy of a kernel: the code of
            the lanes, or the loops of the CPU with `serial`. Returns the value
            that replaces the result of the op, or no value. Returns `failure()`
            for an op that the device copy expands in a step of its own, because
            that step looks at other ops too.
        }], "::mlir::FailureOr<::mlir::Value>", "expandInKernel",
        (ins "::mlir::OpBuilder &":$b), [{}], [{ return ::mlir::failure(); }]>,
    ];
}

// A lane reduction (`lanes::sum` and the others): every lane of the block, or of
// the subgroup with `subgroup`, gets the sum or the larger of the first `count`
// elements of `input`. With `ordered`, the order is the one that
// docs/lane_reductions.md gives. The device clone expands it into shuffles and
// barriers, and the host lowering into loops. With `serial`, the kernel runs on
// one lane, and the device clone also gets the loops. With `own_row`, in the code of
// a subgroup, `input` is the row of the tile that the `vx.lane_element` stores of the
// subgroup write. It reads and writes memory so that nothing moves it past a write
// of `input` or into a branch.
def Vx_LaneReduceOp : Vx_Op<"lane_reduce", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface>]> {
    let summary = "Combine the first elements of a tensor over the lanes.";
    let arguments = (ins AnyMemRef:$input, I32:$count, StrAttr:$kind,
                     UnitAttr:$ordered, UnitAttr:$subgroup,
                     UnitAttr:$serial, UnitAttr:$own_row);
    let results = (outs F32:$result);
}

// `lanes::argmax`: every lane gets the index of the larger value of the first
// `count` pairs of `values` and `indices`. A pair with an index below 0 is
// empty, and of two equal values the lower index wins. The attributes mean what
// they mean for `vx.lane_reduce`.
def Vx_LaneArgmaxOp : Vx_Op<"lane_argmax", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface>]> {
    let summary = "The index of the larger value over the lanes.";
    let arguments = (ins AnyMemRef:$values, AnyMemRef:$indices, I32:$count,
                     UnitAttr:$ordered, UnitAttr:$subgroup, UnitAttr:$serial,
                     UnitAttr:$own_row);
    let results = (outs I32:$result);
}

// `lanes::sort` and `lanes::sort_descending`: the first `count` elements of
// `input`, an `i64` tensor whose size is a power of two, in order. The other
// elements do not change. `lanes` is the number of lanes of the block, or 32 in
// the code of a subgroup. The device clone expands it into a sorting network in
// registers, and the host lowering and `serial` into loops. It reads and writes
// memory so that nothing moves it past a use of `input` or into a branch.
def Vx_LaneSortOp : Vx_Op<"lane_sort", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface, ["expandInKernel"]>]> {
    let summary = "Sort the first elements of a tensor with the lanes.";
    let arguments = (ins AnyMemRef:$input, I32:$count, I64Attr:$lanes,
                     UnitAttr:$descending, UnitAttr:$subgroup,
                     UnitAttr:$serial);
}

// `acc = acc + (lhs as f32) @ (rhs as f32)` in the code of a subgroup, or with
// no `acc +` when `accumulate` is not set. `acc` is an `f32` matrix, and `lhs`
// and `rhs` are matrices of `f32`, `bf16` or `f16`. Each element of `acc` gets
// the sum of its products from 0, in the order of `k`, and then its old value.
// The device clone gives the elements to the lanes of the subgroup, and the host
// lowering and `serial` compute them in loops.
def Vx_LaneMatmulOp : Vx_Op<"lane_matmul", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface>]> {
    let summary = "A matmul of tiles with the lanes of a subgroup.";
    let arguments = (ins AnyMemRef:$acc, AnyMemRef:$lhs, AnyMemRef:$rhs,
                     I64Attr:$lanes, UnitAttr:$accumulate, UnitAttr:$subgroup,
                     UnitAttr:$serial, UnitAttr:$subgroup_row);
}

// `lanes::matmul_scaled` in the code of a subgroup, or of a block of `lanes` lanes.
// `acc` is an `f32` matrix, `lhs` and `rhs` are `f4E2M1FN` matrices, and
// `lhs_scale` and `rhs_scale` hold the scale of each block of k: both `f8E4M3FN`
// (NVFP4) or both `f8E8M0FNU` (MXFP4). Each element (i, j) of `acc` gets the sum
// over k of lhs[i][k] * lhs_scale[i][k / B] * rhs[k][j] * rhs_scale[k / B][j],
// from 0 and in the order of k, and then its old value. B is the k size of `lhs`
// over the k size of `lhs_scale`. An `f8E4M3FN` scale counts without its sign
// bit, as the tensor core reads it. The device clone gives the elements to the
// lanes of the subgroup or the block, and the host lowering and `serial`
// compute them in loops.
def Vx_LaneMatmulScaledOp : Vx_Op<"lane_matmul_scaled", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface, ["expandInKernel"]>]> {
    let summary = "A matmul of tiles with block scales, with the lanes of a block or a subgroup.";
    let arguments = (ins AnyMemRef:$acc, AnyMemRef:$lhs, AnyMemRef:$lhs_scale,
                     AnyMemRef:$rhs, AnyMemRef:$rhs_scale, I64Attr:$lanes,
                     UnitAttr:$subgroup, UnitAttr:$serial, UnitAttr:$subgroup_row);
}

// `lanes::copy_async`: the lanes of a block copy the tile of `source` at `place`
// into `tile`, in the background. An element past the end of `source` copies as
// zero. The result is a token for `vx.lane_copy_wait`.
def Vx_LaneCopyAsyncOp : Vx_Op<"lane_copy_async", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface>]> {
    let summary = "Start a copy of a tile into shared memory.";
    let arguments = (ins AnyMemRef:$tile, AnyMemRef:$source,
                     Variadic<AnySignlessInteger>:$place, I64Attr:$lanes,
                     UnitAttr:$serial, UnitAttr:$subgroup);
    let results = (outs I32:$token);
}

// `lanes::copy_rows_async`: as `vx.lane_copy_async`, but row `r` of `tile`
// comes from row `ids[place[0] + r]` of `source`, at the column `place[1]`. A
// row whose id is outside `source`, or past the end of `ids`, copies as zeros.
def Vx_LaneCopyRowsAsyncOp
    : Vx_Op<"lane_copy_rows_async", [MemoryEffects<[MemRead, MemWrite]>,
                                     DeclareOpInterfaceMethods<
                                         Vx_LaneOpInterface>]> {
  let summary =
      "Start a copy of the rows that a list of ids chooses into shared memory.";
  let arguments = (ins AnyMemRef:$tile, AnyMemRef:$source, AnyMemRef:$ids,
      Variadic<AnySignlessInteger>:$place, I64Attr:$lanes, UnitAttr:$serial,
      UnitAttr:$subgroup);
  let results = (outs I32:$token);
}

// `vx.lane_copy_async` with `map`, the address of a tensor map of `source` in
// device memory, or 0. The host makes the map before the launch. The GPU
// copies the tile with TMA when the map is not 0.
def Vx_LaneCopyAsyncMapOp : Vx_Op<"lane_copy_async_map", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface>]> {
    let summary = "Start a copy of a tile into shared memory, with a tensor map.";
    let arguments = (ins AnyMemRef:$tile, AnyMemRef:$source, I64:$map,
                     Variadic<AnySignlessInteger>:$place, I64Attr:$lanes,
                     UnitAttr:$serial, UnitAttr:$subgroup);
    let results = (outs I32:$token);
}

// `subgroup_row` on a lane matmul, a lane copy, a lane fill or a lane scale says
// that its tile (the accumulator, the source of a copy out, or the tile of a fill
// or a scale) is `t[w]`,
// where `w` is the index of a subgroup loop that gives each subgroup one pass at
// most. So each lane of a subgroup has the same row in each of them.

// `lanes::copy`: the lanes of a block copy a tile in shared memory to or from the
// part of a tensor at `place`. When `dst` is in shared memory, it is the tile, and
// an element past the end of `src` copies as zero. Otherwise `src` is the tile,
// and an element past the end of `dst` is not written. The copy ends before the
// next op, for every lane of the block, or of the subgroup with `subgroup`.
def Vx_LaneCopyOp : Vx_Op<"lane_copy", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface, ["expandInKernel"]>]> {
    let summary = "Copy a tile to or from shared memory.";
    let arguments = (ins AnyMemRef:$dst, AnyMemRef:$src,
                     Variadic<AnySignlessInteger>:$place, I64Attr:$lanes,
                     UnitAttr:$serial, UnitAttr:$subgroup,
                     UnitAttr:$subgroup_row);
}

// `lanes::fill`: the lanes of a block set each element of `tile`, in shared
// memory, to `value`. The fill ends before the next op, for every lane of the
// block, or of the subgroup with `subgroup`.
def Vx_LaneFillOp : Vx_Op<"lane_fill", [MemoryEffects<[MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface, ["expandInKernel"]>]> {
    let summary = "Set each element of a tile in shared memory.";
    let arguments = (ins AnyMemRef:$tile, AnyType:$value, I64Attr:$lanes,
                     UnitAttr:$serial, UnitAttr:$subgroup,
                     UnitAttr:$subgroup_row);
}

// `lanes::scale_rows`: the lanes of a block multiply each element of row `i` of
// `tile`, a matrix in shared memory, by element `i` of `scale`. It ends before
// the next op, for every lane of the block, or of the subgroup with `subgroup`.
def Vx_LaneScaleRowsOp : Vx_Op<"lane_scale_rows", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface, ["expandInKernel"]>]> {
    let summary = "Multiply each row of a tile in shared memory by a value.";
    let arguments = (ins AnyMemRef:$tile, AnyMemRef:$scale, I64Attr:$lanes,
                     UnitAttr:$serial, UnitAttr:$subgroup,
                     UnitAttr:$subgroup_row);
}

// `lanes::prefetch`: the lanes of a block, or of the subgroup with `subgroup`,
// ask for a part of `source` to come into the L2 cache. `bounds` is the place of
// the part and then its shape, each with one number for each dimension of
// `source`. It reads no value. The write effect keeps the folder from erasing it.
def Vx_LanePrefetchOp : Vx_Op<"lane_prefetch", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface>]> {
    let summary = "Ask for a part of a tensor to come into the L2 cache.";
    let arguments = (ins AnyMemRef:$source,
                     Variadic<AnySignlessInteger>:$bounds, I64Attr:$lanes,
                     UnitAttr:$serial, UnitAttr:$subgroup);
}

// Waits until the copy of `token` ends, and then for every lane of the block,
// or of the subgroup with `subgroup`.
def Vx_LaneCopyWaitOp : Vx_Op<"lane_copy_wait", [MemoryEffects<[MemRead, MemWrite]>,
        DeclareOpInterfaceMethods<Vx_LaneOpInterface>]> {
    let summary = "Wait for a copy of a tile into shared memory.";
    let arguments = (ins I32:$token, UnitAttr:$serial, UnitAttr:$subgroup);
}

// The launch shape of a `vx.spawn` region with `across` loops (#252): the
// blocks on grid axis 0 to 2, or the threads of a block (axis 3). The outlining passes the value after the kernel's arguments,
// and the runtime reads it there.
def Vx_LaunchDimOp : Vx_Op<"launch_dim", [MemoryEffects<[MemWrite]>]> {
    let summary = "One size of the launch shape of a spawn region.";
    let arguments = (ins I32:$value, I32Attr:$axis);
    let assemblyFormat = "$value `axis` `(` $axis `)` attr-dict";
}

#endif // VX_DIALECT
