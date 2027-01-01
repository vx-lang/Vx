//===- generator.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Code generator module orchestrating the compilation pipeline from AST to MLIR to binary.
//
//===----------------------------------------------------------------------===//
use super::*;
use melior::ir::r#type::{MemRefType, ShapedTypeLike, TypeLike};

use crate::codegen::lower::{LowerError, LowerToMelior};
use crate::mlir_ty::ScalarTy;
use crate::syntax;

/// The locals that an expression whose type is inferred declares, in order, with their types.
type AstLocals = Vec<(crate::symbol::Symbol, Option<LocalId>, Option<syntax::Type>)>;

fn push_unknown_pattern_ast(pat: &syntax::Pattern, locals: &mut AstLocals) {
    match pat {
        syntax::Pattern::Identifier(n, local) => locals.push((n.clone(), *local, None)),
        syntax::Pattern::EnumVariant {
            payload: Some(pats),
            ..
        } => {
            for p in pats {
                push_unknown_pattern_ast(p, locals);
            }
        }
        syntax::Pattern::Wildcard
        | syntax::Pattern::Literal(_)
        | syntax::Pattern::EnumVariant { payload: None, .. } => {}
    }
}

/// What the end of a block undoes.
pub(crate) enum Undo {
    /// A local that the block declares. Its value and its facts end with the block.
    Declared(LocalId),
    /// The local that a name found before the block declared another local of that name.
    Name(crate::symbol::Symbol, Option<LocalId>),
}

pub struct MeliorGenerator<'c> {
    pub(crate) context: &'c Context,
    pub(crate) module: Module<'c>,
    /// The value of each local of the function being lowered, and its MLIR type.
    pub(crate) env: HashMap<LocalId, (Value<'c, 'c>, Type<'c>)>,
    pub(crate) ast_env: HashMap<LocalId, syntax::Type>,
    /// The local that each name finds at this point of the function. A use that the checker made
    /// has no ID and finds its local here, as does a statement that names a local, such as a drop.
    pub(crate) names: HashMap<crate::symbol::Symbol, LocalId>,
    /// The ID of the next local that the code generator makes itself.
    pub(crate) next_local: u32,
    /// Locals bound to a tensor the compiler allocated, as against a view over memory it does
    /// not control.
    pub(crate) owned_tensors: std::collections::HashSet<LocalId>,
    /// The `printMemref*` helpers declared so far; each is declared on its first use.
    pub(crate) declared_tensor_prints: std::collections::HashSet<&'static str>,
    /// The locals of the function being lowered that are borrowed with `&x`. Each gets a stack
    /// slot, so every borrow of it is the same address.
    pub(crate) address_taken: std::collections::HashSet<LocalId>,
    /// Declared memory spaces, keyed by space, so a `transfer` can emit the sub-space descriptor
    /// (granule/capacity/scope/parent) as IR metadata for later passes (see subspace_scheduling.md).
    pub(crate) memories: HashMap<syntax::MemorySpace, syntax::MemoryDecl>,
    /// Transfer lowerings by (from, to, topology) -- `impl Transfer<Memory::From,
    /// Memory::To> for Topology::X` -- the single method's body each. Sema records the
    /// key it chose on the `TransferExpr`; the body is inlined at the site in place of
    /// the builtin copy.
    ///
    /// The topology is in the key because the edge alone does not identify a lowering:
    /// an Ampere part and a Hopper part both declare `Memory::L2 -> Memory::SMEM` and
    /// move it with different instructions.
    pub(crate) transfer_impls: HashMap<(String, String, String), syntax::Function>,
    /// Declared topologies by name, so a `Pinned`/tensor value on a declared topology resolves the
    /// memory that topology actually names (`Topology SmemDev { memory: Memory::SMEM }`) when
    /// picking its address space, instead of guessing a like-named space (#258).
    pub(crate) topologies: HashMap<crate::symbol::Symbol, crate::arch::TopologyDescriptor>,
    /// Next free byte per granule'd sub-space — a bump allocator that assigns each tile a
    /// granule-rounded `offset` within its sub-space (SS2). Reset at each function boundary, since
    /// a sub-space (e.g. per-SM SMEM) is reused across kernels.
    pub(crate) subspace_offsets: HashMap<syntax::MemorySpace, u64>,
    pub(crate) structs: HashMap<crate::symbol::Symbol, syntax::StructDecl>,
    #[allow(clippy::type_complexity)]
    pub(crate) enums:
        HashMap<crate::symbol::Symbol, Vec<(crate::symbol::Symbol, Option<Vec<syntax::Type>>)>>,
    /// Each generic enum's type parameter names, in order, so a use like `Pair<i64, i8>`
    /// can bind every one of them. `enums` keeps only the variants.
    pub(crate) enum_generics: HashMap<crate::symbol::Symbol, Vec<crate::symbol::Symbol>>,
    pub(crate) functions: HashMap<crate::symbol::Symbol, (Type<'c>, Vec<Type<'c>>)>,
    pub(crate) syntax_functions: HashMap<crate::symbol::Symbol, syntax::Function>,
    /// The `unsafe fn` type of each `extern` function, for a call and for a use as a value.
    extern_types: HashMap<crate::symbol::Symbol, syntax::Type>,
    pub(crate) enzyme_decls: std::collections::HashSet<String>,
    pub string_counter: usize,
    /// The program's `const` tables by name; `generate_module` adds each one's global.
    pub(crate) const_tables: HashMap<crate::symbol::Symbol, crate::registry::ConstTable>,
    pub current_return_type: Option<Type<'c>>,
    /// The function returns a `&Tensor` or `&mut Tensor`, so a `return` gives back the tensor's
    /// own memref. See `returns_reference`.
    pub(crate) current_returns_reference: bool,
    /// The buffer the caller allocated for this function's tensor result, when it returns through
    /// one. A `return` writes its value in here and returns nothing. `None` for every other return
    /// type, which still returns by value. See `returns_through_slot`.
    pub current_return_slot: Option<melior::ir::Value<'c, 'c>>,
    /// The return slot offered to the expression currently being returned, so an op that would
    /// allocate a fresh result buffer writes into the caller's instead -- the named return value
    /// optimization, matching what the flat path does through `FnEmit::nrvo_slot`.
    ///
    /// Set by `return` around the expression it returns, and taken by the outermost op that can
    /// use it. A consumer takes it before lowering its own operands, so a nested op never mistakes
    /// the slot for its own scratch.
    pub(crate) nrvo_slot: Option<melior::ir::Value<'c, 'c>>,
    /// Drops marked `after_value` in the block being lowered, waiting for the statement they
    /// precede: the buffer the name held at the drop, and the name of its moved flag.
    pub(crate) queued_drops: Vec<WaitingDrop<'c>>,
    /// The `queued_drops` of the statement being lowered: they run once its value is computed.
    pub(crate) value_drops: Vec<WaitingDrop<'c>>,
    pub expected_type: Option<Type<'c>>,
    /// The levels of the `across` loops around the code, for the lane reductions.
    pub(crate) across_kinds: Vec<crate::arch::LevelKind>,
    /// The blocks and lanes of a GPU region whose `across` loops run in parallel.
    pub(crate) across_map: Option<crate::codegen::lower::across::AcrossMap<'c>>,
    pub in_spawn: bool,
    /// The next `for` loop is the one loop of a `spawn` region that the checker's recorded split
    /// named. It gets marks so that a later pass can run its passes on threads or host workers.
    pub(crate) mark_next_for: bool,
    /// The block loop and the thread loops that the checker's recorded two-level split named,
    /// while their `spawn` region is lowered.
    pub(crate) two_level_plan: Option<crate::hir::check::parallel::TwoLevelPlan>,
    /// The declared `arch:` of each open `spawn` region, innermost last. `None` for a topology
    /// that declares none, such as every built-in one.
    pub(crate) spawn_arches: Vec<Option<String>>,
    pub break_blocks: Vec<*const melior::ir::Block<'c>>,
    /// The open `tasks` blocks that can fail: the block after each, which takes the value of
    /// the block, and the type `Result<U, E>` of that value.
    pub tasks_leaves: Vec<(*const melior::ir::Block<'c>, syntax::Type)>,
    /// Set inside a `tasks` block that runs its tasks one after another, at their `spawn`s: a
    /// block that can fail, or that an exit leaves, when `region_value_slot` declines it.
    pub tasks_inline: bool,
    /// The open `tasks` blocks whose region a `return`, `break` or `continue` leaves,
    /// innermost last.
    pub(crate) tasks_exits: Vec<crate::codegen::lower::expr::TasksExits<'c>>,
    /// The open task bodies that a `return` or a `?` can leave, innermost last.
    pub(crate) task_bodies: Vec<crate::codegen::lower::expr::TaskBody<'c>>,
    /// The lowered type of each variant's payload, by the enum's struct name, then the variant
    /// and the position. A slot can be wider than a variant's payload, or a byte slot that
    /// holds payloads of different kinds, so a `match` reads the payload back as this type.
    pub(crate) enum_payloads: std::cell::RefCell<EnumPayloads<'c>>,
    /// The memref type of each tensor payload, by the same keys. The slot holds its descriptor.
    pub(crate) enum_tensor_payloads: std::cell::RefCell<EnumPayloads<'c>>,
    /// The length of each LLVM array type that `llvm_array` made. The MLIR C API cannot read the
    /// length back from the type, and `llvm_type_size_align` needs it.
    pub(crate) llvm_array_lengths: std::cell::RefCell<HashMap<Type<'c>, u32>>,
    /// The tag layout of each payload-carrying enum, by struct name.
    pub(crate) enum_tag_layouts: std::cell::RefCell<HashMap<String, crate::layout::EnumTagLayout>>,
    /// `Box` and `NonNull`, when they are the standard ones: their pointer is never null.
    pub(crate) never_null_structs: std::collections::HashSet<crate::symbol::Symbol>,
    pub continue_blocks: Vec<*const melior::ir::Block<'c>>,
    /// The locals whose value in `env` is the slot that holds them.
    pub(crate) allocs: std::collections::HashSet<LocalId>,
    /// The struct slots whose lifetime a `let` started, by their `llvm.alloca` value. Only
    /// these get an end.
    pub(crate) started_slots: std::collections::HashSet<usize>,
    /// How many drops lower their statements now (`WaitingDrop::Call`).
    pub(crate) in_drop: u32,
    /// In a drop, one list for each statement that is being lowered: the slots that a borrow of a
    /// value made in the statement. The call of the statement takes the address and does not keep
    /// it, so the slot ends with the statement. LLVM can then give the slots of the drops at each
    /// exit of a function one place.
    pub(crate) statement_slots: Vec<Vec<melior::ir::Value<'c, 'c>>>,
    /// The locals that a `match` arm binds to a tensor payload. The enum owned the tensor, as a
    /// struct owns a tensor field, so the drop of such a local frees it as a field.
    pub(crate) payload_tensors: std::collections::HashSet<LocalId>,
    /// One frame per block being lowered: what the end of the block undoes.
    pub(crate) blocks: Vec<Vec<Undo>>,
    pub(crate) is_lvalue_context: bool,
    /// The indices of an assignment's place, computed before its value. The next
    /// `flatten_indices` uses them in place of the index expressions.
    pub(crate) place_indices: Option<Vec<Value<'c, 'c>>>,
    pub(crate) mlir_block_counter: usize,
    pub(crate) has_returned: bool,
    pub(crate) current_filename: String,
    /// The file of the function being emitted, which each `spawn` of a task in it names. It is
    /// not `current_filename` for a function from an imported module.
    pub(crate) function_file: Option<String>,
    pub(crate) di_compile_unit: Option<melior::ir::Attribute<'c>>,
    pub(crate) di_subprogram: Option<melior::ir::Attribute<'c>>,
    pub current_span: syntax::types::Span,
    pub(crate) index_ty: Type<'c>,
    pub(crate) i32_ty: Type<'c>,
    pub(crate) i64_ty: Type<'c>,
    pub(crate) f32_ty: Type<'c>,
    pub(crate) f64_ty: Type<'c>,
    pub(crate) f16_ty: Type<'c>,
    pub(crate) bf16_ty: Type<'c>,
    pub(crate) i1_ty: Type<'c>,
    pub(crate) ptr_ty: Type<'c>,
    pub(crate) none_ty: Type<'c>,
    /// Whether to transport host-proven `assert` facts across a device `spawn` seam as
    /// `llvm.intr.assume` certificates (`vxc --emit-seam-certs`). Off by default so
    /// ordinary lowering is unchanged. See `crate::codegen::lower::seam_cert`.
    pub emit_seam_certs: bool,
    /// `-fbounds-checks`: check the index of a row before its offset is computed.
    pub bounds_checks: bool,
    /// For `--emit-ptx` and `--emit-msl`: a function that holds a `spawn` keeps the Vx name and
    /// type of each parameter, so the compiler can describe the parameters of its GPU kernel.
    pub describe_params: bool,
    /// The `spawn` regions lowered so far.
    pub(crate) spawns: usize,
    /// Host-proven facts (the conditions of `assert`s lowered so far in the current
    /// function) available for transport into a device kernel body. Reset per function.
    pub(crate) assert_facts: Vec<syntax::Expr>,
    /// The multiple-of facts of the current function's parameters, in parameter order: the
    /// `?n` of a parameter's type with the `n % N == 0` a `requires` of the function states
    /// about it. The function's entry and each device region assume them. Reset per function.
    pub(crate) extent_mults: Vec<(LocalId, Vec<(usize, u64)>)>,
}

/// `memref<2x3xf32>` as `memref<?x?xf32>`, with the same rank and element type. A memref with a
/// layout or a memory space, and any other type, is returned unchanged: there is no shape to erase
/// there without losing the rest of the type with it.
pub(crate) fn memref_without_extents(ty: Type<'_>) -> Type<'_> {
    match MemRefType::try_from(ty) {
        Ok(m) if m.memory_space().is_none() && has_default_layout(ty) => {
            MemRefType::new(m.element(), &vec![i64::MIN; m.rank()], None, None).into()
        }
        _ => ty,
    }
}

/// Whether `ty` is a memref with no layout of its own, so its elements follow one another in
/// row-major order. `strided<[1]>` is a layout, although it leaves each index as it is.
pub(crate) fn has_default_layout(ty: Type<'_>) -> bool {
    use melior::ir::attribute::AttributeLike;
    MemRefType::try_from(ty)
        .is_ok_and(|m| m.layout().is_affine_map() && m.affine_map().is_identity())
}

/// The layout `strided<[strides], offset: offset>` of a memref. `i64::MIN` in either is a `?`.
pub(crate) fn strided_layout<'c>(
    context: &'c Context,
    offset: i64,
    strides: &[i64],
) -> melior::ir::Attribute<'c> {
    unsafe {
        melior::ir::Attribute::from_raw(mlir_sys::mlirStridedLayoutAttrGet(
            context.to_raw(),
            offset,
            strides.len() as isize,
            strides.as_ptr(),
        ))
    }
}

/// The order the flat code generator emits the program's functions in, as indices into
/// `functions`. It takes the last function from a list that starts as the functions in source
/// order, then adds the functions that one calls, sorted by name. The two code generators then
/// write functions in one order, so a linker reports undefined symbols in one order too.
fn flat_emission_order(functions: &[crate::syntax::Function]) -> Vec<usize> {
    let index: HashMap<&str, usize> = functions
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.as_ref(), i))
        .collect();
    let mut worklist: Vec<String> = functions
        .iter()
        .filter(|f| f.generics.is_empty())
        .map(|f| f.name.to_string())
        .collect();
    let mut seen = std::collections::HashSet::new();
    let mut order = Vec::with_capacity(functions.len());
    while let Some(name) = worklist.pop() {
        if !seen.insert(name.clone()) {
            continue;
        }
        let Some(&i) = index.get(name.as_str()) else {
            continue;
        };
        order.push(i);
        let mut uses = std::collections::HashSet::new();
        for stmt in &functions[i].body {
            crate::hir::TypeChecker::extract_use_names_stmt(stmt, &mut uses);
        }
        let mut uses: Vec<_> = uses.into_iter().collect();
        uses.sort();
        worklist.extend(uses);
    }
    // A function the walk did not visit keeps its place after the others.
    let visited: std::collections::HashSet<usize> = order.iter().copied().collect();
    order.extend((0..functions.len()).filter(|i| !visited.contains(i)));
    order
}

/// The functions in `operations` without the imported ones (the first `exported_imports.len()`)
/// that nothing reaches: an imported module's function is emitted only when the program calls it,
/// directly or through another function it calls. A function is reached by any `@name` in a
/// reached function's code. An imported `extern fn` is always reached, because C code linked into
/// the program can call it. Also returns every name the kept functions refer to.
fn keep_reached_functions<'c>(
    operations: Vec<melior::ir::Operation<'c>>,
    exported_imports: &[bool],
) -> (
    Vec<melior::ir::Operation<'c>>,
    std::collections::HashSet<String>,
) {
    use melior::ir::operation::OperationLike;
    let symbol = regex::Regex::new(r#"@(?:"((?:[^"\\]|\\.)*)"|([A-Za-z0-9_$.]+))"#)
        .expect("a valid pattern");
    let texts: Vec<String> = operations.iter().map(|op| op.to_string()).collect();
    let names: HashMap<String, usize> = operations
        .iter()
        .enumerate()
        .filter_map(|(i, op)| {
            let name = op.attribute("sym_name").ok()?;
            let name = melior::ir::attribute::StringAttribute::try_from(name).ok()?;
            Some((name.value().to_string(), i))
        })
        .collect();
    let imported = exported_imports.len();
    let mut reached: Vec<bool> = (0..operations.len())
        .map(|i| i >= imported || exported_imports[i])
        .collect();
    let mut pending: Vec<usize> = (0..operations.len()).filter(|&i| reached[i]).collect();
    let mut referenced = std::collections::HashSet::new();
    while let Some(i) = pending.pop() {
        for found in symbol.captures_iter(&texts[i]) {
            let name = found
                .get(1)
                .or_else(|| found.get(2))
                .map_or("", |m| m.as_str());
            referenced.insert(name.to_string());
            if let Some(&j) = names.get(name) {
                if !reached[j] {
                    reached[j] = true;
                    pending.push(j);
                }
            }
        }
    }
    let kept = operations
        .into_iter()
        .zip(reached)
        .filter_map(|(op, keep)| keep.then_some(op))
        .collect();
    (kept, referenced)
}

/// Whether a lowered return type travels through a buffer the caller allocated, rather than
/// coming back by value: a tensor whose extents are all known at compile time.
///
/// The same rule the flat path applies in `flat::returns_through_slot`, and the two have to agree
/// -- every fixture runs on both back ends against one set of CHECK lines, and a caller on one
/// path can link a body compiled by the other. A `?` extent gives the caller no size to reserve,
/// and a memory space means the buffer is not the caller's to allocate, so both keep returning a
/// descriptor. A cell that holds a descriptor is a reference, which also comes back by value.
pub(crate) fn returns_through_slot(ty: Type<'_>) -> bool {
    MemRefType::try_from(ty).is_ok_and(|m| {
        m.memory_space().is_none()
            && has_default_layout(ty)
            && !is_any_memref(m.element())
            && memref_dims(ty).iter().all(Option::is_some)
    })
}

/// The memref that holds one value of `ty`, `memref<ty>`.
pub(crate) fn cell_of(ty: Type<'_>) -> Type<'_> {
    MemRefType::new(ty, &[], None, None).into()
}

/// A memref of any rank, `memref<*xf32>` for the element `f32`.
pub(crate) fn unranked_memref(element: Type<'_>) -> Type<'_> {
    let no_space = mlir_sys::MlirAttribute {
        ptr: std::ptr::null(),
    };
    unsafe {
        Type::from_raw(mlir_sys::mlirUnrankedMemRefTypeGet(
            element.to_raw(),
            no_space,
        ))
    }
}

/// A memref of `rank` whose extents are known only when the program runs, `memref<?x?xf32>`.
pub(crate) fn dynamic_memref(element: Type<'_>, rank: usize) -> Type<'_> {
    MemRefType::new(element, &vec![i64::MIN; rank], None, None).into()
}

/// The element of `ty` when `ty` is a memref of one value, such as `memref<f64>`,
/// `memref<vector<4xf64>>` or `memref<memref<f64>>`. The slot of a local is one.
pub(crate) fn one_value_memref_element(ty: Type<'_>) -> Option<Type<'_>> {
    let memref = MemRefType::try_from(ty).ok()?;
    (memref.rank() == 0).then(|| memref.element())
}

/// The element type of a vector, a tensor or a memref. `None` for any other type.
pub(crate) fn shaped_element(ty: Type<'_>) -> Option<Type<'_>> {
    ty.is_shaped()
        .then(|| unsafe { Type::from_raw(mlir_sys::mlirShapedTypeGetElementType(ty.to_raw())) })
}

/// The extents of a memref type, with `None` for one only known when the program runs (a `?`
/// in `memref<4x?xf32>`). Empty for any other type.
pub(crate) fn memref_dims(ty: Type<'_>) -> Vec<Option<i64>> {
    let Ok(memref) = MemRefType::try_from(ty) else {
        return Vec::new();
    };
    (0..memref.rank())
        .map(|d| match memref.dim_size(d) {
            Ok(melior::ir::r#type::DimSize::Static(n)) => i64::try_from(n).ok(),
            _ => None,
        })
        .collect()
}

/// The stride of the last axis of a memref type. `None` for a memref of rank 0, and for a stride
/// known only when the program runs, such as that of a broadcast view.
pub(crate) fn last_stride(ty: Type<'_>) -> Option<i64> {
    let rank = MemRefType::try_from(ty).ok()?.rank();
    if rank == 0 {
        return None;
    }
    let mut strides = vec![0i64; rank];
    let mut offset = 0i64;
    let result = unsafe {
        mlir_sys::mlirMemRefTypeGetStridesAndOffset(ty.to_raw(), strides.as_mut_ptr(), &mut offset)
    };
    (result.value != 0)
        .then_some(strides[rank - 1])
        .filter(|s| *s != i64::MIN)
}

/// The extents of a memref type, with `ShapedType::kDynamic` for one only known when the
/// program runs, as `MemRefType::new` takes them.
pub(crate) fn memref_shape(ty: Type<'_>) -> Vec<i64> {
    memref_dims(ty)
        .iter()
        .map(|d| d.unwrap_or(i64::MIN))
        .collect()
}

/// The extents of a vector type: `[2, 4]` for `vector<2x4xf32>`. `None` for any other type, and
/// for a scalable vector, whose extents are only known when the program runs.
pub(crate) fn vector_shape(ty: Type<'_>) -> Option<Vec<i64>> {
    let raw = ty.to_raw();
    if !ty.is_vector() || unsafe { mlir_sys::mlirVectorTypeIsScalable(raw) } {
        return None;
    }
    let rank = unsafe { mlir_sys::mlirShapedTypeGetRank(raw) };
    Some(
        (0..rank as isize)
            .map(|d| unsafe { mlir_sys::mlirShapedTypeGetDimSize(raw, d) })
            .collect(),
    )
}

/// Whether `ty` is a memref with a `strided<..>` layout, such as a row of a larger tensor.
pub(crate) fn is_strided_memref(ty: Type<'_>) -> bool {
    use melior::ir::attribute::AttributeLike;
    MemRefType::try_from(ty).is_ok_and(|memref| memref.layout().is_strided_layout())
}

/// The memory space of a memref type: `1` in `memref<4xf32, 1>`. `None` for the default space
/// and for any other type.
pub(crate) fn memory_space(ty: Type<'_>) -> Option<melior::ir::Attribute<'_>> {
    MemRefType::try_from(ty).ok()?.memory_space()
}

/// The memref type `ty` in memory space `space`, with the same shape, element and layout.
pub(crate) fn memref_in_space<'c>(
    ty: Type<'c>,
    space: Option<melior::ir::Attribute<'c>>,
) -> Option<Type<'c>> {
    let memref = MemRefType::try_from(ty).ok()?;
    let layout = Some(memref.layout());
    Some(MemRefType::new(memref.element(), &memref_shape(ty), layout, space).into())
}

/// The field types of an LLVM struct type, in order. Empty for any other type.
pub(crate) fn llvm_struct_fields(ty: Type<'_>) -> Vec<Type<'_>> {
    if !ty.is_llvm_struct_type() {
        return Vec::new();
    }
    let count = unsafe { mlir_sys::mlirLLVMStructTypeGetNumElementTypes(ty.to_raw()) };
    (0..count)
        .map(|i| unsafe {
            Type::from_raw(mlir_sys::mlirLLVMStructTypeGetElementType(ty.to_raw(), i))
        })
        .collect()
}

/// The memref in a cell, `memref<memref<A>>`: the type a reference to a tensor has.
pub(crate) fn memref_in_cell(ty: Type<'_>) -> Option<Type<'_>> {
    one_value_memref_element(ty).filter(|inner| is_any_memref(*inner))
}

/// Whether `ty` is a memref, with a rank (`memref<4xf32>`) or without one (`memref<*xf32>`).
pub(crate) fn is_any_memref(ty: Type<'_>) -> bool {
    ty.is_mem_ref() || ty.is_unranked_mem_ref()
}

/// The name of an LLVM struct that has one, such as `Closure_1` in
/// `!llvm.struct<"Closure_1", (ptr)>`. `None` for a struct with no name, and for any other type.
pub(crate) fn llvm_struct_name(ty: Type<'_>) -> Option<String> {
    if !ty.is_llvm_struct_type() || unsafe { mlir_sys::mlirLLVMStructTypeIsLiteral(ty.to_raw()) } {
        return None;
    }
    let name = unsafe {
        melior::StringRef::from_raw(mlir_sys::mlirLLVMStructTypeGetIdentifier(ty.to_raw()))
    };
    name.as_str().ok().map(str::to_string)
}

/// The width in bits of an integer or a float type, so `i8` gives 8 and `bf16` gives 16. `None`
/// for anything with no width of its own, such as `index`, a pointer or an aggregate.
pub(crate) fn scalar_bits(ty: Type<'_>) -> Option<u32> {
    signless_int_bits(ty).or_else(|| {
        ty.is_float()
            .then(|| unsafe { mlir_sys::mlirFloatTypeGetWidth(ty.to_raw()) })
    })
}

/// The width in bits of a signless integer type, so `i8` gives 8. `None` for any other type,
/// `index` among them.
pub(crate) fn signless_int_bits(ty: Type<'_>) -> Option<u32> {
    melior::ir::r#type::IntegerType::try_from(ty)
        .ok()
        .filter(|int| int.is_signless())
        .map(|int| int.width())
}

/// The lowered payload type of each enum variant: by the enum's struct name, then by the
/// variant and the position.
pub(crate) type EnumPayloads<'c> =
    std::collections::HashMap<String, std::collections::HashMap<(String, usize), Type<'c>>>;

/// Lowered payload facts for an enum before its struct name and tag storage are chosen.
struct EnumPayloadLayout<'c> {
    slots: Vec<Type<'c>>,
    variants: Vec<Vec<crate::layout::PayloadInfo>>,
    payloads: Vec<((String, usize), Type<'c>)>,
    tensor_payloads: Vec<((String, usize), Type<'c>)>,
}

/// A drop waiting for the value of the statement it precedes.
pub(crate) enum WaitingDrop<'c> {
    /// The buffer to free, read where the drop was: the owner, or (`field`) a tensor field of
    /// a struct being dropped.
    Tensor {
        buffer: melior::ir::Value<'c, 'c>,
        flag: Option<syntax::IdentifierExpr>,
        field: bool,
        /// For a field in a device memory: the topology whose plugin frees it.
        placed: Option<i32>,
    },
    /// The statements that run a drop: a `Drop` impl's `drop`, with cancellation off around
    /// it, or a `match` on an enum whose arms hold more drops.
    Call(Vec<Statement>),
    /// The `llvm.alloca` of a struct whose lifetime ends.
    LifetimeEnd(melior::ir::Value<'c, 'c>),
}

impl<'c> MeliorGenerator<'c> {
    /// Start a block: a `let` in it hides an outer variable of the same name only until the
    /// block ends, as in Rust. Returns the depth `close_blocks_to` takes it back to.
    pub(crate) fn open_block(&mut self) -> usize {
        self.blocks.push(Vec::new());
        self.blocks.len() - 1
    }

    /// End every block opened above `depth`: its locals end, and each name finds what it found
    /// before the block.
    pub(crate) fn close_blocks_to(&mut self, depth: usize) {
        while self.blocks.len() > depth {
            let frame = self.blocks.pop().expect("a frame above depth");
            for undo in frame.into_iter().rev() {
                match undo {
                    Undo::Declared(local) => {
                        self.env.remove(&local);
                        self.ast_env.remove(&local);
                        self.allocs.remove(&local);
                        self.owned_tensors.remove(&local);
                    }
                    Undo::Name(name, Some(local)) => {
                        self.names.insert(name, local);
                    }
                    Undo::Name(name, None) => {
                        self.names.remove(&name);
                    }
                }
            }
        }
    }

    /// Starts the local `local` that a `let`, a parameter or a pattern declares: from here on,
    /// `name` finds it. Its value and its facts end with the block.
    pub(crate) fn declare(
        &mut self,
        name: &crate::symbol::Symbol,
        local: Option<LocalId>,
    ) -> LocalId {
        let local = local.unwrap_or_else(|| panic!("the binder of `{name}` has no ID"));
        if let Some(frame) = self.blocks.last_mut() {
            if !frame
                .iter()
                .any(|u| matches!(u, Undo::Name(n, _) if n == name))
            {
                frame.push(Undo::Name(name.clone(), self.names.get(name).copied()));
            }
            frame.push(Undo::Declared(local));
        }
        self.names.insert(name.clone(), local);
        local
    }

    /// Starts a local that the code generator makes itself, with a new ID.
    pub(crate) fn declare_new(&mut self, name: &str) -> LocalId {
        let local = LocalId(self.next_local);
        self.next_local += 1;
        self.declare(&name.into(), Some(local))
    }

    /// The local that `id` names: its own ID. A use with no ID names a function, a constant or a
    /// static, never a local in scope.
    pub(crate) fn local_of(&self, id: &syntax::IdentifierExpr) -> Option<LocalId> {
        assert!(
            id.local.is_some() || !self.names.contains_key(&id.name),
            "the use of `{}` has no ID, but a local of that name is in scope",
            id.name
        );
        id.local
    }

    /// The value of the local that `id` names, and its MLIR type.
    pub(crate) fn value_of(
        &self,
        id: &syntax::IdentifierExpr,
    ) -> Option<(Value<'c, 'c>, Type<'c>)> {
        self.env.get(&self.local_of(id)?).copied()
    }

    /// The type of the local that `id` names.
    pub(crate) fn ast_type_of(&self, id: &syntax::IdentifierExpr) -> Option<&syntax::Type> {
        self.ast_env.get(&self.local_of(id)?)
    }

    /// Whether the value of `local` in `env` is the slot that holds it.
    pub(crate) fn in_a_slot(&self, local: Option<LocalId>) -> bool {
        local.is_some_and(|l| self.allocs.contains(&l))
    }

    pub fn loc(&self) -> melior::ir::Location<'c> {
        melior::ir::Location::new(
            self.context,
            &self.current_filename,
            self.current_span.line,
            self.current_span.column,
        )
    }

    /// The MLIR signature a Vx function is emitted with, given its declared one.
    ///
    /// A statically shaped tensor result is not a result at all: it is a buffer the caller
    /// allocated and passed as the first parameter, so the function returns nothing. Every
    /// consumer -- the definition, a call, a function constant -- goes through here, because a
    /// caller that disagreed with the definition about this would build a call MLIR rejects.
    pub(crate) fn abi_signature(
        &self,
        name: &str,
        ret_ty: Type<'c>,
        arg_tys: &[Type<'c>],
    ) -> (Option<Type<'c>>, Vec<Type<'c>>) {
        self.abi_signature_of(self.returns_reference(name), ret_ty, arg_tys)
    }

    /// `abi_signature` of a function that returns a reference when `reference` is true. A call
    /// through a function value knows only the type of the function, which tells this.
    pub(crate) fn abi_signature_of(
        &self,
        reference: bool,
        ret_ty: Type<'c>,
        arg_tys: &[Type<'c>],
    ) -> (Option<Type<'c>>, Vec<Type<'c>>) {
        // A `void` function has no result, both in its definition and in the type of its address.
        if ret_ty == self.none_ty {
            return (None, arg_tys.to_vec());
        }
        if reference {
            return (Some(self.reference_result_ty(ret_ty)), arg_tys.to_vec());
        }
        if !returns_through_slot(ret_ty) {
            return (Some(ret_ty), arg_tys.to_vec());
        }
        let mut with_slot = Vec::with_capacity(arg_tys.len() + 1);
        with_slot.push(ret_ty);
        with_slot.extend_from_slice(arg_tys);
        (None, with_slot)
    }

    /// Whether the function `name` returns a `&Tensor` or `&mut Tensor`. Its result is the
    /// memref of the tensor it names, as in the flat code generator, and never a copy.
    pub(crate) fn returns_reference(&self, name: &str) -> bool {
        self.syntax_functions
            .get(name)
            .is_some_and(|f| crate::codegen::flat::borrowed_tensor_memref(&f.return_type).is_some())
    }

    /// The type a function that returns a reference gives back: the descriptor that the cell
    /// `ret_ty`, `memref<memref<A>>`, holds. A cell on the callee's stack would be gone once it
    /// returns, so the caller makes a cell of its own for the descriptor.
    pub(crate) fn reference_result_ty(&self, ret_ty: Type<'c>) -> Type<'c> {
        memref_in_cell(ret_ty)
            .unwrap_or_else(|| panic!("a reference to a tensor is a cell, not {ret_ty}"))
    }

    /// Whether a call to `name` passes a buffer for the result. A reference names a tensor that
    /// already exists, so it comes back as the result.
    pub(crate) fn uses_return_slot(&self, name: &str, ret_ty: Type<'c>) -> bool {
        returns_through_slot(ret_ty) && !self.returns_reference(name)
    }

    pub fn is_memref(&self, ty: &Type<'c>) -> bool {
        is_any_memref(*ty)
    }

    /// The `vx.owned_args` attribute of a `func.call_indirect` whose function takes `params`
    /// after `skip` other arguments, such as a closure's environment: the arguments that the
    /// function takes by value and frees.
    pub(crate) fn owned_args_attr(
        &self,
        params: &[syntax::Type],
        skip: usize,
    ) -> Option<(melior::ir::Identifier<'c>, melior::ir::Attribute<'c>)> {
        let owned: Vec<i32> = params
            .iter()
            .enumerate()
            .filter(|(_, ty)| matches!(owned_tensor(ty), Some(None)))
            .map(|(i, _)| i32::try_from(skip + i).expect("an argument number fits an i32"))
            .collect();
        (!owned.is_empty()).then(|| {
            (
                melior::ir::Identifier::new(self.context, "vx.owned_args"),
                melior::ir::attribute::DenseI32ArrayAttribute::new(self.context, &owned).into(),
            )
        })
    }

    /// Whether the innermost `spawn` region runs on a `spirv64` topology.
    pub(crate) fn in_spirv_region(&self) -> bool {
        self.spawn_arches
            .last()
            .cloned()
            .flatten()
            .is_some_and(|a| {
                crate::arch::DeviceTarget::from_arch(&a) == Some(crate::arch::DeviceTarget::Spirv64)
            })
    }

    /// Whether `ty` is the slot of a local that holds a value, not a reference: a memref of one
    /// value that is not a memref, such as `memref<f64>` or `memref<vector<4xf64>>`.
    pub fn is_scalar_memref(&self, ty: &Type<'c>) -> bool {
        one_value_memref_element(*ty).is_some_and(|elem| !is_any_memref(elem))
    }

    /// Adapt a closure-literal environment struct (`Closure_N`, the by-value capture record) to a
    /// nominal stdlib closure struct (`Closure0/1/2/3<Args.., Ret>`, laid out `{env: *mut i8, func}`).
    /// A closure passed where an API takes a `ClosureK` (e.g. `VecIter::map`'s `f: Closure1<T,NewItem>`)
    /// reaches codegen as a `Closure_N` value; the two share the `{ptr, ptr}` shape but not the
    /// fields, so we materialize `{env: &spilled_env, func: &Closure_N_call}` here. Returns `None`
    /// when the pair isn't a `Closure_N` -> `ClosureK` adaptation, so the caller falls back to its
    /// normal coercion. See `check_closure_expr` (produces `Closure_N`) and closure.vx (`ClosureK`).
    pub(crate) fn adapt_closure_to_nominal(
        &mut self,
        block: &melior::ir::Block<'c>,
        env_val: Value<'c, 'c>,
        env_ty: Type<'c>,
        target_ty: Type<'c>,
    ) -> Result<Option<Value<'c, 'c>>, crate::codegen::lower::LowerError> {
        // Source must be a generated closure-env struct; target a nominal ClosureK (digit after
        // "Closure"). Both are `!llvm.struct<"NAME", (...)>`.
        let env_name = match llvm_struct_name(env_ty) {
            Some(n) if n.starts_with("Closure_") => n,
            _ => return Ok(None),
        };
        let is_nominal_closure = llvm_struct_name(target_ty)
            .map(|n| {
                n.starts_with("Closure")
                    && n[7..].chars().next().is_some_and(|c| c.is_ascii_digit())
            })
            .unwrap_or(false);
        if !is_nominal_closure {
            return Ok(None);
        }

        // The closure's call function: `Closure_N_call(_env, args..) -> ret`.
        let call_fn_name = format!("{}_call", env_name);
        let (ret_ty, arg_types) = self
            .functions
            .get(call_fn_name.as_str())
            .cloned()
            .ok_or_else(|| format!("closure call fn {} not found", call_fn_name))?;
        let (ret, args) = self.abi_signature(&call_fn_name, ret_ty, &arg_types);
        let fn_ty = melior::ir::r#type::FunctionType::new(self.context, &args, ret.as_slice());
        let const_op = melior::ir::operation::OperationBuilder::new("func.constant", self.loc())
            .add_attributes(&[(
                melior::ir::Identifier::new(self.context, "value"),
                melior::ir::attribute::FlatSymbolRefAttribute::new(self.context, &call_fn_name)
                    .into(),
            )])
            .add_results(&[fn_ty.into()])
            .build()?;
        let fn_val: Value = block.append_operation(const_op).result(0)?.into();
        // Function value -> opaque ptr for storage in the struct's `func` field.
        let ptr_ty = self.ptr_ty;
        let fn_ptr_op = melior::ir::operation::OperationBuilder::new(
            "builtin.unrealized_conversion_cast",
            self.loc(),
        )
        .add_operands(&[fn_val])
        .add_results(&[ptr_ty])
        .build()?;
        let fn_ptr: Value = block.append_operation(fn_ptr_op).result(0)?.into();

        // Spill the env struct to a stack slot and take its address (the captures live there).
        let i32_ty = self.i32_ty;
        let one_op = melior::ir::operation::OperationBuilder::new("llvm.mlir.constant", self.loc())
            .add_results(&[i32_ty])
            .add_attributes(&[(
                melior::ir::Identifier::new(self.context, "value"),
                melior::ir::attribute::IntegerAttribute::new(i32_ty, 1).into(),
            )])
            .build()?;
        let one: Value = block.append_operation(one_op).result(0)?.into();
        let alloca_op = melior::ir::operation::OperationBuilder::new("llvm.alloca", self.loc())
            .add_operands(&[one])
            .add_results(&[ptr_ty])
            .add_attributes(&[(
                melior::ir::Identifier::new(self.context, "elem_type"),
                melior::ir::attribute::TypeAttribute::new(env_ty).into(),
            )])
            .build()?;
        let env_ptr: Value = block.append_operation(alloca_op).result(0)?.into();
        block.append_operation(
            melior::ir::operation::OperationBuilder::new("llvm.store", self.loc())
                .add_operands(&[env_val, env_ptr])
                .build()?,
        );

        // Build the nominal `{env, func}` struct: field 0 = env ptr, field 1 = func ptr.
        let undef_op = melior::ir::operation::OperationBuilder::new("llvm.mlir.undef", self.loc())
            .add_results(&[target_ty])
            .build()?;
        let mut agg: Value = block.append_operation(undef_op).result(0)?.into();
        for (pos, field_val) in [env_ptr, fn_ptr].into_iter().enumerate() {
            let ins_op =
                melior::ir::operation::OperationBuilder::new("llvm.insertvalue", self.loc())
                    .add_operands(&[agg, field_val])
                    .add_attributes(&[(
                        melior::ir::Identifier::new(self.context, "position"),
                        melior::ir::attribute::DenseI64ArrayAttribute::new(
                            self.context,
                            &[pos as i64],
                        )
                        .into(),
                    )])
                    .add_results(&[target_ty])
                    .build()?;
            agg = block.append_operation(ins_op).result(0)?.into();
        }
        Ok(Some(agg))
    }

    pub fn coerce_type(
        &mut self,
        block: &melior::ir::Block<'c>,
        val: Value<'c, 'c>,
        from_ty: Type<'c>,
        to_ty: Type<'c>,
    ) -> Result<Value<'c, 'c>, crate::codegen::lower::LowerError> {
        if from_ty == to_ty {
            return Ok(val);
        }
        // A closure literal given where a `ClosureK` is expected, as in a `return` or an assignment.
        if let Some(adapted) = self.adapt_closure_to_nominal(block, val, from_ty, to_ty)? {
            return Ok(adapted);
        }

        // Scalar -> tensor: broadcast the scalar across a fresh buffer (fill),
        // rather than emitting an invalid f32->memref bitcast. Handles static,
        // identity-layout memrefs whose element type matches the scalar. See #148.
        if self.is_memref(&to_ty) && !self.is_memref(&from_ty) {
            let fills = MemRefType::try_from(to_ty).is_ok_and(|m| {
                m.has_static_shape()
                    && m.memory_space().is_none()
                    && has_default_layout(to_ty)
                    && m.element() == from_ty
            });
            if fills {
                let alloc_op =
                    melior::ir::operation::OperationBuilder::new("memref.alloc", self.loc())
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "operandSegmentSizes"),
                            melior::ir::attribute::DenseI32ArrayAttribute::new(
                                self.context,
                                &[0, 0],
                            )
                            .into(),
                        )])
                        .add_results(&[to_ty])
                        .build()
                        .unwrap();
                let dst: Value<'c, 'c> = block.append_operation(alloc_op).result(0).unwrap().into();

                let region = melior::ir::Region::new();
                let fblock =
                    melior::ir::Block::new(&[(from_ty, self.loc()), (from_ty, self.loc())]);
                let yield_op =
                    melior::ir::operation::OperationBuilder::new("linalg.yield", self.loc())
                        .add_operands(&[fblock.argument(0).unwrap().into()])
                        .build()
                        .unwrap();
                fblock.append_operation(yield_op);
                region.append_block(fblock);

                let fill_op =
                    melior::ir::operation::OperationBuilder::new("linalg.fill", self.loc())
                        .add_operands(&[val, dst])
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "operandSegmentSizes"),
                            melior::ir::attribute::DenseI32ArrayAttribute::new(
                                self.context,
                                &[1, 1],
                            )
                            .into(),
                        )])
                        .add_regions([region])
                        .build()
                        .unwrap();
                block.append_operation(fill_op);
                return Ok(dst);
            }
        }

        // Two memrefs in the same memory space, with one element type and rank, are the same
        // buffer; only the static extents differ. `Tensor::fill` on a static type lowers to the
        // dynamic form, while a match merge block takes its type from the annotation.
        if is_any_memref(from_ty) && is_any_memref(to_ty) {
            if let (Ok(from), Ok(to)) = (MemRefType::try_from(from_ty), MemRefType::try_from(to_ty))
            {
                if from.element() == to.element()
                    && from.rank() == to.rank()
                    && memory_space(from_ty) == memory_space(to_ty)
                {
                    let cast_op =
                        melior::ir::operation::OperationBuilder::new("memref.cast", self.loc())
                            .add_operands(&[val])
                            .add_results(&[to_ty])
                            .build()
                            .unwrap();
                    return Ok(block.append_operation(cast_op).result(0)?.into());
                }
            }
        }

        if from_ty == self.i32_ty && to_ty == self.i64_ty {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.extsi", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }
        if from_ty == self.i64_ty && to_ty == self.i32_ty {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.trunci", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }
        if from_ty == self.f32_ty && to_ty == self.f64_ty {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.extf", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }
        if from_ty == self.f32_ty && (to_ty == self.bf16_ty || to_ty == self.f16_ty) {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.truncf", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }
        if (from_ty == self.bf16_ty || from_ty == self.f16_ty) && to_ty == self.f32_ty {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.extf", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }
        if (from_ty == self.f64_ty || from_ty == self.f32_ty)
            && (to_ty == self.f32_ty || to_ty == self.f16_ty || to_ty == self.bf16_ty)
        {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.truncf", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        if (from_ty == self.bf16_ty || from_ty == self.f16_ty)
            && (to_ty == self.f32_ty || to_ty == self.f64_ty)
        {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.extf", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        // Any other pair of float types, which includes every pair with an fp8 or fp4 side. Two
        // different types of one width (`f8e4m3` and `f8e5m2`) go through f32, which holds every
        // value of both, so the value rounds only once.
        if from_ty.is_float() && to_ty.is_float() && from_ty != to_ty {
            let from_bits = scalar_bits(from_ty).unwrap_or(0);
            let to_bits = scalar_bits(to_ty).unwrap_or(0);
            let convert =
                |op: &str, v: Value<'c, 'c>, ty: Type<'c>| -> Result<Value<'c, 'c>, LowerError> {
                    let op = melior::ir::operation::OperationBuilder::new(op, self.loc())
                        .add_operands(&[v])
                        .add_results(&[ty])
                        .build()?;
                    Ok(block.append_operation(op).result(0)?.into())
                };
            return match from_bits.cmp(&to_bits) {
                std::cmp::Ordering::Greater => convert("arith.truncf", val, to_ty),
                std::cmp::Ordering::Less => convert("arith.extf", val, to_ty),
                std::cmp::Ordering::Equal => {
                    let wide = convert("arith.extf", val, self.f32_ty)?;
                    convert("arith.truncf", wide, to_ty)
                }
            };
        }

        // A `bool` is `i1`, and `sitofp` would make `true` into -1.0.
        let is_number_int = |t: Type<'c>| melior::ir::TypeLike::is_integer(&t) && t != self.i1_ty;

        if is_number_int(from_ty) && to_ty.is_float() {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.sitofp", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        if from_ty.is_float() && is_number_int(to_ty) {
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.fptosi", self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        // `index` has no direct fp conversion, so route through i64 (#186). This
        // is the loop-index-in-float-context path: `for i in 0..n { i as f32 }`,
        // where `i` is lowered as MLIR `index`. Without this the fallback emits a
        // bitcast (unrealized_conversion_cast index->f32) that survives LLVM
        // lowering as an unreconciled `i64 to index` cast and fails translation.
        if from_ty == self.index_ty && to_ty.is_float() {
            let to_i64 =
                melior::ir::operation::OperationBuilder::new("arith.index_cast", self.loc())
                    .add_operands(&[val])
                    .add_results(&[self.i64_ty])
                    .build()
                    .unwrap();
            let i64_val: Value<'c, 'c> = block.append_operation(to_i64).result(0)?.into();
            let cast_op = melior::ir::operation::OperationBuilder::new("arith.sitofp", self.loc())
                .add_operands(&[i64_val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        if from_ty.is_float() && to_ty == self.index_ty {
            let to_i64 = melior::ir::operation::OperationBuilder::new("arith.fptosi", self.loc())
                .add_operands(&[val])
                .add_results(&[self.i64_ty])
                .build()
                .unwrap();
            let i64_val: Value<'c, 'c> = block.append_operation(to_i64).result(0)?.into();
            let cast_op =
                melior::ir::operation::OperationBuilder::new("arith.index_cast", self.loc())
                    .add_operands(&[i64_val])
                    .add_results(&[to_ty])
                    .build()
                    .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        let from_bits = signless_int_bits(from_ty);
        let to_bits = signless_int_bits(to_ty);

        if (from_ty == self.index_ty && to_bits.is_some())
            || (from_bits.is_some() && to_ty == self.index_ty)
        {
            let cast_op =
                melior::ir::operation::OperationBuilder::new("arith.index_cast", self.loc())
                    .add_operands(&[val])
                    .add_results(&[to_ty])
                    .build()
                    .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        // The two types differ, so the two widths differ.
        if let (Some(from_bits), Some(to_bits)) = (from_bits, to_bits) {
            let op_name = if from_bits > to_bits {
                "arith.trunci"
            } else {
                "arith.extsi"
            };
            let cast_op = melior::ir::operation::OperationBuilder::new(op_name, self.loc())
                .add_operands(&[val])
                .add_results(&[to_ty])
                .build()
                .unwrap();
            return Ok(block.append_operation(cast_op).result(0)?.into());
        }

        if val.r#type() == to_ty {
            return Ok(val);
        }

        // A scalar-`memref` reference coerced to a bare `!llvm.ptr` — passing `&x` for a *mutable* scalar
        // local (a `memref<i32>` descriptor) to a `&i32` parameter (which lowers to `!llvm.ptr`). A raw
        // bitcast of the multi-word descriptor to a single pointer produces an `unrealized_conversion_cast`
        // that fails LLVM translation. Extract the memref's aligned data pointer instead, matching how a
        // nested `&mut r` is lowered (#278) — the resulting `!llvm.ptr` aliases the same storage. (#273)
        if to_ty == self.ptr_ty && self.is_scalar_memref(&from_ty) {
            let raw_idx = block
                .append_operation(
                    melior::ir::operation::OperationBuilder::new(
                        "memref.extract_aligned_pointer_as_index",
                        self.loc(),
                    )
                    .add_operands(&[val])
                    .add_results(&[self.index_ty])
                    .build()
                    .unwrap(),
                )
                .result(0)?
                .into();
            let raw_i64 = block
                .append_operation(
                    melior::ir::operation::OperationBuilder::new("arith.index_cast", self.loc())
                        .add_operands(&[raw_idx])
                        .add_results(&[self.i64_ty])
                        .build()
                        .unwrap(),
                )
                .result(0)?
                .into();
            let ptr = block
                .append_operation(
                    melior::ir::operation::OperationBuilder::new("llvm.inttoptr", self.loc())
                        .add_operands(&[raw_i64])
                        .add_results(&[self.ptr_ty])
                        .build()
                        .unwrap(),
                )
                .result(0)?
                .into();
            return Ok(ptr);
        }

        // The reverse: `&y` of a variable that is not `mut` is a bare `!llvm.ptr`, given where a
        // `memref<i32>` reference is kept, as in `let mut r = &x; r = &y`. The memref is a rank-0
        // descriptor whose two pointers are `val` and whose offset is 0.
        if from_ty == self.ptr_ty && self.is_scalar_memref(&to_ty) {
            use melior::ir::operation::OperationBuilder;
            let desc_ty =
                Type::parse(self.context, "!llvm.struct<(ptr, ptr, i64)>").ok_or_else(|| {
                    crate::codegen::lower::LowerError::from("a rank-0 descriptor".to_string())
                })?;
            let mut desc: Value = block
                .append_operation(
                    OperationBuilder::new("llvm.mlir.undef", self.loc())
                        .add_results(&[desc_ty])
                        .build()?,
                )
                .result(0)?
                .into();
            let zero: Value = block
                .append_operation(
                    OperationBuilder::new("llvm.mlir.constant", self.loc())
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "value"),
                            melior::ir::attribute::IntegerAttribute::new(self.i64_ty, 0).into(),
                        )])
                        .add_results(&[self.i64_ty])
                        .build()?,
                )
                .result(0)?
                .into();
            for (pos, part) in [(0, val), (1, val), (2, zero)] {
                desc = block
                    .append_operation(
                        OperationBuilder::new("llvm.insertvalue", self.loc())
                            .add_operands(&[desc, part])
                            .add_attributes(&[(
                                melior::ir::Identifier::new(self.context, "position"),
                                melior::ir::attribute::DenseI64ArrayAttribute::new(
                                    self.context,
                                    &[pos],
                                )
                                .into(),
                            )])
                            .add_results(&[desc_ty])
                            .build()?,
                    )
                    .result(0)?
                    .into();
            }
            return Ok(block
                .append_operation(
                    OperationBuilder::new("builtin.unrealized_conversion_cast", self.loc())
                        .add_operands(&[desc])
                        .add_results(&[to_ty])
                        .build()?,
                )
                .result(0)?
                .into());
        }

        if cfg!(debug_assertions) {
            println!(
                "Warning: Falling back to bitcast from {from_ty} to {to_ty}\nBacktrace:\n{:?}",
                std::backtrace::Backtrace::force_capture()
            );
        }
        // Default to unrealized_conversion_cast if nothing matches but we need a cast
        let cast_op = melior::ir::operation::OperationBuilder::new(
            "builtin.unrealized_conversion_cast",
            self.loc(),
        )
        .add_operands(&[val])
        .add_results(&[to_ty])
        .build()
        .unwrap();
        Ok(block.append_operation(cast_op).result(0)?.into())
    }

    pub fn new(context: &'c Context, filename: String) -> Self {
        let registry = DialectRegistry::new();
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();

        let location = Location::unknown(context);
        let module = Module::new(location);

        let index_ty = Type::parse(context, "index").unwrap();
        let i32_ty = Type::parse(context, "i32").unwrap();
        let i64_ty = Type::parse(context, "i64").unwrap();
        let f32_ty = Type::parse(context, "f32").unwrap();
        let f64_ty = Type::parse(context, "f64").unwrap();
        let f16_ty = Type::parse(context, "f16").unwrap();
        let bf16_ty = Type::parse(context, "bf16").unwrap();
        let i1_ty = Type::parse(context, "i1").unwrap();
        let ptr_ty = Type::parse(context, "!llvm.ptr").unwrap();
        let none_ty = Type::parse(context, "none").unwrap();

        Self {
            context,
            module,
            env: HashMap::new(),
            ast_env: HashMap::new(),
            names: HashMap::new(),
            next_local: 0,
            owned_tensors: std::collections::HashSet::new(),
            declared_tensor_prints: std::collections::HashSet::new(),
            address_taken: std::collections::HashSet::new(),
            memories: HashMap::new(),
            transfer_impls: HashMap::new(),
            topologies: HashMap::new(),
            subspace_offsets: HashMap::new(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            enum_generics: HashMap::new(),
            functions: HashMap::new(),
            syntax_functions: HashMap::new(),
            extern_types: HashMap::new(),
            enzyme_decls: std::collections::HashSet::new(),
            string_counter: 0,
            const_tables: HashMap::new(),
            current_return_type: None,
            current_returns_reference: false,
            current_return_slot: None,
            nrvo_slot: None,
            queued_drops: Vec::new(),
            value_drops: Vec::new(),
            expected_type: None,
            across_kinds: Vec::new(),
            across_map: None,
            in_spawn: false,
            mark_next_for: false,
            two_level_plan: None,
            spawn_arches: Vec::new(),
            break_blocks: Vec::new(),
            tasks_leaves: Vec::new(),
            tasks_inline: false,
            tasks_exits: Vec::new(),
            task_bodies: Vec::new(),
            enum_payloads: Default::default(),
            enum_tensor_payloads: Default::default(),
            llvm_array_lengths: Default::default(),
            enum_tag_layouts: Default::default(),
            never_null_structs: Default::default(),
            continue_blocks: Vec::new(),
            allocs: std::collections::HashSet::new(),
            started_slots: std::collections::HashSet::new(),
            in_drop: 0,
            statement_slots: Vec::new(),
            payload_tensors: std::collections::HashSet::new(),
            blocks: Vec::new(),
            is_lvalue_context: false,
            place_indices: None,
            mlir_block_counter: 0,
            has_returned: false,
            current_filename: filename,
            function_file: None,
            di_compile_unit: None,
            di_subprogram: None,
            current_span: syntax::types::Span {
                line: 1,
                column: 1,
                length: 1,
                expansion: 0,
            },
            index_ty,
            i32_ty,
            i64_ty,
            f32_ty,
            f64_ty,
            f16_ty,
            bf16_ty,
            i1_ty,
            ptr_ty,
            none_ty,
            emit_seam_certs: false,
            bounds_checks: false,
            describe_params: false,
            spawns: 0,
            assert_facts: Vec::new(),
            extent_mults: Vec::new(),
        }
    }

    pub fn into_module(self) -> Module<'c> {
        self.module
    }

    pub fn generate(
        &mut self,
        program: &Program,
        modules: &HashMap<crate::symbol::Symbol, Program>,
    ) -> Result<String, LowerError> {
        let location = self.loc();
        self.module = melior::ir::Module::new(location);

        let di_file_str = format!("#llvm.di_file<\"{}\" in \"\">", self.current_filename);
        let di_cu_str = format!(
            "#llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_C, file = {}, producer = \"vx\", isOptimized = false, emissionKind = Full>",
            di_file_str
        );
        self.di_compile_unit = melior::ir::Attribute::parse(self.context, &di_cu_str);

        // Add llvm.module_flags
        let module_flags_attr = melior::ir::Attribute::parse(
            self.context,
            "{\"Dwarf Version\" = 4 : i32, \"Debug Info Version\" = 3 : i32}",
        );
        if let Some(flags) = module_flags_attr {
            use melior::ir::operation::OperationMutLike;
            self.module
                .as_operation_mut()
                .set_attribute("llvm.module_flags", flags);
        }
        // The program frees its tensors at their drops; see the flat code generator.
        use melior::ir::operation::OperationMutLike;
        self.module
            .as_operation_mut()
            .set_attribute("vx.drops", melior::ir::Attribute::unit(self.context));

        self.generate_module(program, modules)?;

        // After `generate_module`, which is what fills `self.topologies`.
        let local_devices = crate::arch::local_device_aliases(self.topologies.iter());
        let attr = crate::codegen::flat::local_devices_attr(&local_devices);
        if let Some(value) = attr.strip_prefix(", vx.local_devices = ") {
            let value = melior::ir::Attribute::parse(self.context, value)
                .expect("vx.local_devices is a valid array attribute");
            self.module
                .as_operation_mut()
                .set_attribute("vx.local_devices", value);
        }

        let op = self.module.as_operation();
        let s = format!("{}", op);
        Ok(s)
    }

    /// A read-only global for each `const` table in `programs`, in name order.
    fn add_const_tables<'p>(
        &mut self,
        programs: impl Iterator<Item = &'p Program>,
    ) -> Result<(), LowerError> {
        use melior::ir::attribute::{Attribute, StringAttribute, TypeAttribute};
        use melior::ir::operation::OperationBuilder;
        use melior::ir::Identifier;
        for c in programs.flat_map(|p| &p.consts) {
            if let Ok(Some(table)) = crate::registry::ConstTable::from_decl(c) {
                self.const_tables.insert(c.name.clone(), table);
            }
        }
        let mut tables: Vec<_> = self.const_tables.values().collect();
        tables.sort_by(|a, b| a.name.cmp(&b.name));
        for table in tables {
            let memty = self.table_type(table)?;
            let elem = crate::mlir_ty::mlir_scalar(&table.elem)
                .expect("a table's element has an MLIR type");
            let init = format!(
                "dense<[{}]> : tensor<{}x{}>",
                table.values.join(", "),
                table.len,
                elem
            );
            let attr =
                |name: &str, value: Attribute<'c>| (Identifier::new(self.context, name), value);
            let global = OperationBuilder::new("memref.global", self.loc())
                .add_attributes(&[
                    attr(
                        "sym_name",
                        StringAttribute::new(self.context, &table.symbol()).into(),
                    ),
                    attr(
                        "sym_visibility",
                        StringAttribute::new(self.context, "private").into(),
                    ),
                    attr("type", TypeAttribute::new(memty).into()),
                    attr(
                        "initial_value",
                        Attribute::parse(self.context, &init).expect("a table's values parse"),
                    ),
                    attr("constant", Attribute::parse(self.context, "unit").unwrap()),
                ])
                .build()?;
            self.module.body().append_operation(global);
        }
        Ok(())
    }

    pub(crate) fn generate_module(
        &mut self,
        program: &Program,
        modules: &HashMap<crate::symbol::Symbol, Program>,
    ) -> Result<(), LowerError> {
        // Walked in name order rather than straight off `modules.values()`. A HashMap iterates in
        // an order that depends on the process's random hash seed, and the loops below decide the
        // order function bodies and extern declarations are emitted in -- so the same program
        // compiled twice came out with its functions in a different order.
        let sorted_modules: Vec<&Program> = {
            let mut names: Vec<&crate::symbol::Symbol> = modules.keys().collect();
            names.sort();
            names.into_iter().map(|n| &modules[n]).collect()
        };
        self.add_const_tables(std::iter::once(program).chain(sorted_modules.iter().copied()))?;
        for s in &program.structs {
            self.structs.insert(s.name.clone(), s.clone());
        }
        for e in &program.enums {
            self.enums.insert(e.name.clone(), e.variants.clone());
            self.enum_generics.insert(
                e.name.clone(),
                e.generics.iter().map(|g| g.name().into()).collect(),
            );
        }
        for m in &program.memories {
            self.memories
                .insert(syntax::MemorySpace::from_name(m.name.as_ref()), m.clone());
        }
        for t in &program.topologies {
            self.topologies.insert(t.name.clone(), t.descriptor.clone());
        }
        for li in &program.transfer_impls {
            if li.methods.len() == 1 {
                self.transfer_impls.insert(
                    (
                        li.from.name(),
                        li.to.name(),
                        li.topology.display_name().to_string(),
                    ),
                    li.methods[0].clone(),
                );
            }
        }
        // This generator knows a struct by its name only. So `Box` counts as the standard one
        // only when no other module declares a struct of that name.
        for (module_path, name) in [("std::box", "Box"), ("core::ptr", "NonNull")] {
            let declared: Vec<&str> = std::iter::once(program)
                .chain(sorted_modules.iter().copied())
                .filter(|m| m.structs.iter().any(|s| s.name.as_ref() == name))
                .map(|m| m.module_path.as_ref())
                .collect();
            if declared == [module_path] {
                self.never_null_structs.insert(name.into());
            }
        }
        for module in sorted_modules.iter().copied() {
            for s in &module.structs {
                self.structs.insert(s.name.clone(), s.clone());
            }
            for e in &module.enums {
                self.enums.insert(e.name.clone(), e.variants.clone());
                self.enum_generics.insert(
                    e.name.clone(),
                    e.generics.iter().map(|g| g.name().into()).collect(),
                );
            }
            // Memories and topologies too. `--machine` loads the SKU as a peer
            // *module* (driver.rs), so taking these from the main program alone
            // meant a machine model contributed nothing here: a `vx.transfer`
            // came out carrying `space` and a cost but no `capacity` and no
            // `scope`, because the lookup that adds them found no declaration.
            //
            // Nothing failed. The attributes a device backend reads to place a
            // tile were simply absent, and a lowering keyed on `scope` did the
            // right thing for a program compiled on the flat path -- which does
            // merge them -- and quietly nothing for the same program on the AST
            // path.
            for m in &module.memories {
                self.memories
                    .insert(syntax::MemorySpace::from_name(m.name.as_ref()), m.clone());
            }
            for t in &module.topologies {
                self.topologies.insert(t.name.clone(), t.descriptor.clone());
            }
            for li in &module.transfer_impls {
                if li.methods.len() == 1 {
                    self.transfer_impls.insert(
                        (
                            li.from.name(),
                            li.to.name(),
                            li.topology.display_name().to_string(),
                        ),
                        li.methods[0].clone(),
                    );
                }
            }
        }
        for ext in &program.externs {
            self.extern_types.insert(ext.name.clone(), extern_type(ext));
            let ret_ty = self.lower_type(&ext.return_type)?;
            let mut arg_tys = Vec::new();
            for (_, ty) in &ext.params {
                arg_tys.push(self.lower_type(ty)?);
            }
            self.functions.insert(ext.name.clone(), (ret_ty, arg_tys));
        }

        // Declare vx_init_signals
        let sig_init_ty = melior::ir::r#type::FunctionType::new(self.context, &[], &[]);
        let sig_init_decl = melior::ir::operation::OperationBuilder::new("func.func", self.loc())
            .add_attributes(&[
                (
                    melior::ir::Identifier::new(self.context, "sym_name"),
                    melior::ir::attribute::StringAttribute::new(self.context, "vx_init_signals")
                        .into(),
                ),
                (
                    melior::ir::Identifier::new(self.context, "function_type"),
                    melior::ir::attribute::TypeAttribute::new(sig_init_ty.into()).into(),
                ),
                (
                    melior::ir::Identifier::new(self.context, "sym_visibility"),
                    melior::ir::attribute::StringAttribute::new(self.context, "private").into(),
                ),
            ])
            .add_regions([melior::ir::Region::new()])
            .build()?;
        self.module.body().append_operation(sig_init_decl);

        for module_prog in sorted_modules.iter().copied() {
            for ext in &module_prog.externs {
                self.extern_types.insert(ext.name.clone(), extern_type(ext));
                let ret_ty = self.lower_type(&ext.return_type)?;
                let mut arg_tys = Vec::new();
                for (_, ty) in &ext.params {
                    arg_tys.push(self.lower_type(ty)?);
                }
                self.functions.insert(ext.name.clone(), (ret_ty, arg_tys));
            }
        }

        let mut operations = Vec::new();

        for module_prog in sorted_modules.iter().copied() {
            // Skip generic *templates* — only their concrete instantiations (in `program.functions`,
            // collected as monomorphizations) are codegen'd. Imported modules now retain their
            // generic free functions so the env can instantiate cross-module generic calls (#204).
            for func in module_prog
                .functions
                .iter()
                .filter(|f| f.generics.is_empty())
            {
                let ret_ty = self.lower_type(&func.return_type)?;
                let mut arg_tys = Vec::new();
                for (_, ty) in &func.params {
                    arg_tys.push(self.lower_type(ty)?);
                }
                self.functions.insert(func.name.clone(), (ret_ty, arg_tys));
                self.syntax_functions
                    .insert(func.name.clone(), func.clone());
            }
        }

        for func in &program.functions {
            let ret_ty = self.lower_type(&func.return_type)?;
            let mut arg_tys = Vec::new();
            for (_, ty) in &func.params {
                arg_tys.push(self.lower_type(ty)?);
            }
            self.functions.insert(func.name.clone(), (ret_ty, arg_tys));
            self.syntax_functions
                .insert(func.name.clone(), func.clone());
        }

        // Emit module functions (concrete only; generic templates are skipped — see above).
        let mut exported_imports = Vec::new();
        for module_prog in sorted_modules.iter().copied() {
            for func in module_prog
                .functions
                .iter()
                .filter(|f| f.generics.is_empty())
            {
                operations.push(self.generate_function(func)?);
                exported_imports.push(func.exported);
            }
        }

        let mut own = Vec::with_capacity(program.functions.len());
        for func in &program.functions {
            own.push(Some(self.generate_function(func)?));
        }
        for i in flat_emission_order(&program.functions) {
            operations.push(own[i].take().expect("each function is emitted once"));
        }
        let (operations, referenced) = keep_reached_functions(operations, &exported_imports);

        let body = self.module.body();

        let mut all_externs = program.externs.clone();
        for module_prog in sorted_modules.iter().copied() {
            all_externs.extend(module_prog.externs.clone());
        }

        let mut seen_externs = std::collections::HashSet::new();
        let mut unique_externs = Vec::new();
        for ext in all_externs {
            // The name alone is the key, because *mut u8 and *mut i8 are one C pointer type.
            // Types come from self.functions.get(name). E3072 refuses declarations whose C types differ.
            if seen_externs.insert(ext.name.clone()) {
                unique_externs.push(ext);
            }
        }

        for ext in &unique_externs {
            let name = &ext.name;
            if name.as_ref() == "printf" || **name == *"vx_internal_printf" {
                continue;
            }
            // An imported module's extern is declared only when a function calls it.
            let own = program.externs.iter().any(|e| e.name == *name);
            if !own && !referenced.contains(name.as_ref()) {
                continue;
            }
            let (ret_ty, arg_tys) = self.functions.get(name).ok_or_else(|| {
                crate::codegen::lower::LowerError::from(format!("Function not found: {}", name))
            })?;

            // An `extern` keeps the C convention: its return type is whatever the foreign
            // function actually returns, never a slot we invented. Nothing in the stdlib returns
            // an aggregate from C today, and guessing at the platform's rule for one would
            // produce a call that links and is wrong.
            assert!(
                !returns_through_slot(*ret_ty),
                "extern '{name}' returns a tensor by value; the C return convention for an \
                 aggregate is not modelled (#643)"
            );
            let mut actual_ret_tys = Vec::new();
            if !ret_ty.is_none() {
                actual_ret_tys.push(*ret_ty);
            }

            // FunctionType::new takes arg_tys and ret_tys
            let func_type =
                melior::ir::r#type::FunctionType::new(self.context, arg_tys, &actual_ret_tys);

            // Define the string attribute for the function name
            let name_attr = melior::ir::attribute::StringAttribute::new(self.context, name);
            let type_attr = melior::ir::attribute::TypeAttribute::new(func_type.into());

            let mut builder = melior::ir::operation::OperationBuilder::new("func.func", self.loc())
                .add_attributes(&[
                    (
                        melior::ir::Identifier::new(self.context, "sym_name"),
                        name_attr.into(),
                    ),
                    (
                        melior::ir::Identifier::new(self.context, "function_type"),
                        type_attr.into(),
                    ),
                    (
                        melior::ir::Identifier::new(self.context, "sym_visibility"),
                        melior::ir::attribute::StringAttribute::new(self.context, "private").into(),
                    ),
                ]);
            // `vx-c-abi` passes the arguments and results of an `extern` as the C ABI of the
            // target says.
            builder = builder.add_attributes(&[(
                melior::ir::Identifier::new(self.context, "vx.c_abi"),
                melior::ir::attribute::Attribute::unit(self.context),
            )]);
            if gets_device_pointer(ext.params.iter().map(|(_, t)| t)) {
                builder = builder.add_attributes(&[(
                    melior::ir::Identifier::new(self.context, "vx.gets_device_pointer"),
                    melior::ir::attribute::Attribute::unit(self.context),
                )]);
            }
            // A narrow number goes to and from C widened, as `c_widening` says.
            let params = ext.params.iter().map(|(_, t)| t);
            if params
                .chain([&ext.return_type])
                .any(|t| c_widening(t).is_some())
            {
                assert_eq!(
                    arg_tys.len(),
                    ext.params.len(),
                    "each parameter of extern '{name}' is one MLIR parameter"
                );
                let mark =
                    |t: &syntax::Type| c_widening(t).map_or("{}".into(), |m| format!("{{{m}}}"));
                let args: Vec<String> = ext.params.iter().map(|(_, t)| mark(t)).collect();
                let mut attrs = vec![("arg_attrs", format!("[{}]", args.join(", ")))];
                if !actual_ret_tys.is_empty() {
                    attrs.push(("res_attrs", format!("[{}]", mark(&ext.return_type))));
                }
                for (key, text) in attrs {
                    let attr = melior::ir::Attribute::parse(self.context, &text)
                        .ok_or_else(|| LowerError::from(format!("bad {key} {text}")))?;
                    builder = builder
                        .add_attributes(&[(melior::ir::Identifier::new(self.context, key), attr)]);
                }
            }

            let region = melior::ir::Region::new();
            let func_op = builder.add_regions([region]).build()?;

            body.append_operation(func_op);
        }

        for op in operations {
            body.append_operation(op);
        }
        Ok(())
    }

    /// A stack slot that holds the value of a parameter, in the function's first block.
    fn emit_param_slot(
        &self,
        val: Value<'c, 'c>,
        ty: melior::ir::Type<'c>,
        block: &melior::ir::BlockRef<'c, 'c>,
    ) -> Result<Value<'c, 'c>, LowerError> {
        use melior::ir::attribute::{IntegerAttribute, TypeAttribute};
        use melior::ir::operation::OperationBuilder;
        use melior::ir::Identifier;
        let one = block
            .append_operation(
                OperationBuilder::new("llvm.mlir.constant", self.loc())
                    .add_results(&[self.i32_ty])
                    .add_attributes(&[(
                        Identifier::new(self.context, "value"),
                        IntegerAttribute::new(self.i32_ty, 1).into(),
                    )])
                    .build()?,
            )
            .result(0)?
            .into();
        let slot = block
            .append_operation(
                OperationBuilder::new("llvm.alloca", self.loc())
                    .add_operands(&[one])
                    .add_results(&[self.ptr_ty])
                    .add_attributes(&[(
                        Identifier::new(self.context, "elem_type"),
                        TypeAttribute::new(ty).into(),
                    )])
                    .build()?,
            )
            .result(0)?
            .into();
        block.append_operation(
            OperationBuilder::new("llvm.store", self.loc())
                .add_operands(&[val, slot])
                .build()?,
        );
        Ok(slot)
    }

    pub(crate) fn generate_function(
        &mut self,
        func: &Function,
    ) -> Result<melior::ir::Operation<'c>, LowerError> {
        self.env.clear();
        self.ast_env.clear();
        self.names.clear();
        self.next_local = u32::try_from(func.locals.len()).expect("fewer than 2^32 locals");
        self.allocs.clear();
        self.owned_tensors.clear();
        self.payload_tensors.clear();
        self.started_slots.clear();
        self.function_file = func.file.as_ref().map(|f| f.to_string());
        self.subspace_offsets.clear(); // per-function sub-space bump allocator (SS2)
        self.address_taken = syntax::locals_with_address_taken(&func.locals, &func.body);
        // The multiple-of facts of the parameters, from the `?n` of their types and the
        // `n % N == 0` of the function's `requires`. A kernel from a `.vxlib` has no
        // `requires`, so it gets no facts and no assume.
        self.extent_mults.clear();
        for (p, axis, n) in crate::codegen::lower::extent_mult_facts(func) {
            let local = func.param_local(p).expect("a parameter has an ID");
            match self.extent_mults.last_mut() {
                Some((last, mults)) if *last == local => mults.push((axis, n)),
                _ => self.extent_mults.push((local, vec![(axis, n)])),
            }
        }
        let is_main = func.name.as_ref() == "main";
        let true_ret_ty = self.lower_type(&func.return_type)?;
        let ret_ty = if is_main { self.i32_ty } else { true_ret_ty };

        let mut declared_tys = Vec::new();
        for (_, ty) in &func.params {
            declared_tys.push(self.lower_type(ty)?);
        }
        // The return slot, when there is one, becomes the first parameter and the result goes
        // away. `arg_tys` is what the block arguments are built from below, so a declared
        // parameter `i` is block argument `i + slot_args`.
        let (abi_ret, arg_tys) = self.abi_signature(&func.name, ret_ty, &declared_tys);
        let slot_args = arg_tys.len() - declared_tys.len();

        let mut actual_ret_tys = Vec::new();
        if let Some(rt) = abi_ret.filter(|rt| !rt.is_none()) {
            actual_ret_tys.push(rt);
        }
        let func_type =
            melior::ir::r#type::FunctionType::new(self.context, &arg_tys, &actual_ret_tys);
        let name_attr = melior::ir::attribute::StringAttribute::new(self.context, &func.name);
        let type_attr = melior::ir::attribute::TypeAttribute::new(func_type.into());
        let di_file_str = format!("#llvm.di_file<\"{}\" in \"\">", self.current_filename);
        let di_cu_str = format!(
            "#llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_C, file = {}, producer = \"vx\", isOptimized = false, emissionKind = Full>",
            di_file_str
        );
        let di_subp_str = format!(
            "#llvm.di_subprogram<id = distinct[1]<>, compileUnit = {}, scope = {}, name = \"{}\", file = {}, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>",
            di_cu_str, di_file_str, func.name, di_file_str
        );
        self.di_subprogram = melior::ir::Attribute::parse(self.context, &di_subp_str);

        let mlir_str = format!(
            "module {{ func.func private @dummy() loc(fused<{}>[\"{}\":1:1]) }}",
            di_subp_str, self.current_filename
        );
        let dummy_module = melior::ir::Module::parse(self.context, &mlir_str).ok_or_else(|| {
            crate::codegen::lower::LowerError::from(format!("Failed to parse module: {}", mlir_str))
        })?;
        use melior::ir::operation::OperationLike;
        use melior::ir::BlockLike;
        let dummy_op = dummy_module.body().first_operation().ok_or_else(|| {
            crate::codegen::lower::LowerError::from("No first operation".to_string())
        })?;
        let func_loc = dummy_op.location();

        let mut block_args = Vec::new();
        for ty in &arg_tys {
            block_args.push((*ty, self.loc()));
        }
        let region = melior::ir::Region::new();
        let mut current_block = region.append_block(Block::new(&block_args));

        // Map arguments into the environment, past the return slot when there is one.
        for (i, (name, ast_ty)) in func.params.iter().enumerate() {
            let arg_val: Value = current_block.argument(i + slot_args)?.into();
            let arg_ty = arg_tys[i + slot_args];
            let local = self.declare(name, func.param_local(i));
            // A borrowed struct needs one address for all its borrows, as a local does.
            // Without a slot, each `&x` copied `x` to a new place.
            if self.address_taken.contains(&local) && arg_ty.is_llvm_struct_type() {
                let slot = self.emit_param_slot(arg_val, arg_ty, &current_block)?;
                self.env.insert(local, (slot, arg_ty));
                self.allocs.insert(local);
            } else {
                self.env.insert(local, (arg_val, arg_ty));
            }
            self.ast_env.insert(local, ast_ty.clone());
            // A `requires n % N == 0` of the function, for the `?n` of a parameter's type,
            // reaches LLVM as an assume at the function's entry, so every access the body
            // makes can fold on it.
            if let Some((_, mults)) = self.extent_mults.iter().find(|(l, _)| *l == local) {
                crate::codegen::lower::assume_extents_are_multiples(
                    self,
                    arg_val,
                    arg_ty,
                    mults,
                    current_block,
                )?;
            }
        }
        // The caller's buffer is block argument 0; `return` writes into it. Cleared with
        // `current_return_type` at the end of the function.
        self.current_return_slot = match slot_args {
            0 => None,
            _ => Some(current_block.argument(0)?.into()),
        };

        if is_main {
            // Call vx_init_signals
            let sig_init_call =
                melior::ir::operation::OperationBuilder::new("func.call", self.loc())
                    .add_attributes(&[(
                        melior::ir::Identifier::new(self.context, "callee"),
                        melior::ir::attribute::FlatSymbolRefAttribute::new(
                            self.context,
                            "vx_init_signals",
                        )
                        .into(),
                    )])
                    .add_results(&[])
                    .build()?;
            current_block.append_operation(sig_init_call);
        }

        self.current_return_type = Some(ret_ty);
        self.current_returns_reference = self.returns_reference(&func.name);
        // Facts are scoped to the function being lowered so a proven `assert` cannot be
        // transported into a device kernel in an unrelated function (which could name the
        // same variable but bind a different, non-dominating SSA value).
        self.assert_facts.clear();
        let spawns = self.spawns;
        let mut terminated = false;
        for stmt in &func.body {
            if let Some(b) = self.generate_statement(stmt, current_block)? {
                current_block = b;
            } else {
                terminated = true;
                break;
            }
        }

        // Append a fall-through terminator only when control actually reaches the
        // end of the body (no explicit `return`/`break` terminated it first).
        if !terminated {
            if is_main {
                // `main` is the C entry point and always lowers to `-> i32`. An
                // explicit `return <expr>` in main is honored like any other
                // function (see #210) -- its i32 value becomes the process exit
                // code -- so we only synthesize `return 0` when the body has no
                // trailing return (e.g. a main that just prints).
                let i32_ty = self.i32_ty;
                let c0_op = current_block.append_operation(
                    melior::ir::operation::OperationBuilder::new("arith.constant", self.loc())
                        .add_results(&[i32_ty])
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "value"),
                            melior::ir::attribute::IntegerAttribute::new(i32_ty, 0).into(),
                        )])
                        .build()?,
                );
                let c0 = c0_op.result(0)?.into();
                current_block.append_operation(
                    melior::ir::operation::OperationBuilder::new("func.return", self.loc())
                        .add_operands(&[c0])
                        .build()?,
                );
            } else if syntax::is_void_ty(&func.return_type) {
                current_block.append_operation(
                    melior::ir::operation::OperationBuilder::new("func.return", self.loc())
                        .build()?,
                );
            } else if current_block.terminator().is_none() {
                // The checker refuses a body that can end without returning a value (E3028), so
                // nothing reaches this block. It follows a `match` whose arms all return, as in
                // the flat code generator.
                current_block.append_operation(
                    melior::ir::operation::OperationBuilder::new("llvm.unreachable", self.loc())
                        .build()?,
                );
            }
        }

        self.current_return_type = None;
        self.current_return_slot = None;
        self.current_returns_reference = false;

        let mut func_attributes = vec![
            (
                melior::ir::Identifier::new(self.context, "sym_name"),
                name_attr.into(),
            ),
            (
                melior::ir::Identifier::new(self.context, "function_type"),
                type_attr.into(),
            ),
        ];
        // A tensor taken by value belongs to the function, which frees it. One placed in
        // another memory names the topology its plugin frees it on, and so does a placed
        // result, which the caller then frees.
        let mut per_arg: Vec<String> = vec!["{}".to_string(); slot_args];
        per_arg.extend(func.params.iter().map(|(_, ty)| match owned_tensor(ty) {
            Some(None) => "{vx.owned}".to_string(),
            Some(Some(p)) => self.placed_attr(&p),
            // C passes a narrow number to an `extern fn` widened.
            None => match c_widening(ty).filter(|_| func.exported) {
                Some(mark) => format!("{{{mark}}}"),
                None => self.borrowed_tensor_attr(ty),
            },
        }));
        let text = format!("[{}]", per_arg.join(", "));
        let attr = melior::ir::Attribute::parse(self.context, &text)
            .ok_or_else(|| LowerError::from(format!("bad argument attributes {text}")))?;
        func_attributes.push((melior::ir::Identifier::new(self.context, "arg_attrs"), attr));
        let result_attr = match (slot_args, owned_tensor(&func.return_type)) {
            (0, Some(Some(p))) => Some(self.placed_attr(&p)),
            // A returned reference names a tensor that the caller does not own.
            _ if self.returns_reference(&func.name) => Some("{vx.reference}".to_string()),
            // An `extern fn` gives a narrow result back to C widened.
            _ if func.exported => c_widening(&func.return_type).map(|m| format!("{{{m}}}")),
            _ => None,
        };
        if let Some(attr) = result_attr {
            let text = format!("[{attr}]");
            let attr = melior::ir::Attribute::parse(self.context, &text)
                .ok_or_else(|| LowerError::from(format!("bad result attributes {text}")))?;
            func_attributes.push((melior::ir::Identifier::new(self.context, "res_attrs"), attr));
        }

        // `main` deliberately carries no `llvm.emit_c_interface`.
        //
        // The attribute makes `convert-func-to-llvm` synthesize an `_mlir_ciface_main` wrapper and
        // copy this function's location onto it -- including the `distinct !DISubprogram` that
        // location fuses, once debug emission was turned on. A distinct DISubprogram may be
        // attached to one function only, so LLVM's verifier rejected the module, the execution
        // engine returned null, and `--action emit-obj` dereferenced it and died with SIGSEGV for
        // every program that reached this path.
        //
        // Nothing wanted the wrapper. The ciface convention is how the dispatcher finds an
        // *outlined kernel* -- `runtime/vx_host_call.h` builds `_vx_ciface_<kernel>` and the
        // attribute is set for that in `KernelOpLowering` -- and `main` is entered through its
        // ordinary symbol.
        let _ = is_main;

        // A function declared `-> !` is `noreturn` to LLVM. A call to it runs at most once, so it
        // is also `cold` and `noinline`: a small function that calls it stays small enough to
        // inline.
        if syntax::is_never_ty(&func.return_type) {
            let attr = melior::ir::Attribute::parse(
                self.context,
                "[\"noreturn\", \"cold\", \"noinline\"]",
            )
            .ok_or_else(|| LowerError::from("bad noreturn attribute".to_string()))?;
            func_attributes.push((
                melior::ir::Identifier::new(self.context, "passthrough"),
                attr,
            ));
        }

        if self.describe_params && self.spawns > spawns {
            let quoted =
                |s: String| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
            let list = |items: Vec<String>| format!("[{}]", items.join(", "));
            for (name, items) in [
                (
                    "vx.param_names",
                    func.params
                        .iter()
                        .map(|(n, _)| quoted(n.to_string()))
                        .collect(),
                ),
                (
                    "vx.param_types",
                    func.params
                        .iter()
                        .map(|(_, t)| quoted(t.to_string()))
                        .collect(),
                ),
            ] {
                let text = list(items);
                let attr = melior::ir::Attribute::parse(self.context, &text)
                    .ok_or_else(|| LowerError::from(format!("bad {name} attribute: {text}")))?;
                func_attributes.push((melior::ir::Identifier::new(self.context, name), attr));
            }
        }

        // An `extern fn` stays exported: `vx-hide-program-symbols` skips a function with `vx.pub`.
        if func.exported {
            func_attributes.push((
                melior::ir::Identifier::new(self.context, "vx.pub"),
                melior::ir::Attribute::unit(self.context),
            ));
            // `vx-c-abi` takes the parameters and result as a C caller passes them.
            func_attributes.push((
                melior::ir::Identifier::new(self.context, "vx.c_abi"),
                melior::ir::Attribute::unit(self.context),
            ));
        }
        // That pass gives a function with `vx.private` internal linkage.
        if is_file_private(func) {
            func_attributes.push((
                melior::ir::Identifier::new(self.context, "vx.private"),
                melior::ir::Attribute::unit(self.context),
            ));
        }

        let func_op = melior::ir::operation::OperationBuilder::new("func.func", func_loc)
            .add_attributes(&func_attributes)
            .add_regions([region])
            .build()?;

        Ok(func_op)
    }

    /// Emit the runtime check for `assert(cond)` / `assert(cond, "msg")` (Vx#361).
    ///
    /// `cf.assert` rather than a hand-rolled branch, because MLIR lowers it for whichever
    /// target the code reaches and both passes are already in the pipelines: on the host
    /// `convert-cf-to-llvm` expands it to a branch onto `puts` + `abort` + `unreachable`, and
    /// INSIDE A KERNEL `convert-gpu-to-nvvm` expands it to `__assertfail` with the message,
    /// file, line and a `noreturn` attribute. `cf` is in `isDeviceLowerableDialect`, so the op
    /// also passes the kernel's device-ready gate.
    ///
    /// That portability is why there is no kernel guard here. An earlier version skipped
    /// emission under `in_spawn`, reasoning that the op would lower to a call to the HOST's
    /// `abort` in PTX -- which was the host pipeline's behaviour applied to device code, and
    /// wrong. A kernel assertion is a real assertion (Vx#362).
    ///
    /// A condition the checker already folded to `true` is dropped rather than emitted: there
    /// is nothing to test at run time, and E8002 has already rejected the false ones.
    fn emit_runtime_assert(
        &mut self,
        s: &syntax::AssertStmt,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
        // A literal `assert(true)` is not worth a branch. Anything less obvious is left to
        // the optimiser, which sees the same constant the checker did; a statically-FALSE
        // condition never reaches codegen at all (E8002 rejects it).
        if matches!(
            &*s.expr,
            syntax::Expr::Identifier(id) if id.name.as_ref() == "true"
        ) {
            return Ok(Some(block));
        }
        let (cond, _ty, block) = self.generate_expr(&s.expr, block)?;
        let msg = s.failure_message();
        let op = melior::ir::operation::OperationBuilder::new("cf.assert", self.loc())
            .add_operands(&[cond])
            .add_attributes(&[(
                melior::ir::Identifier::new(self.context, "msg"),
                melior::ir::attribute::StringAttribute::new(self.context, &msg).into(),
            )])
            .build()?;
        block.append_operation(op);
        Ok(Some(block))
    }

    pub(crate) fn generate_statement(
        &mut self,
        stmt: &Statement,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
        if matches!(stmt, Statement::Drop(_)) {
            return self.generate_statement_inner(stmt, block);
        }
        if let Some(level) = crate::codegen::lower::across::runs_on_lane0(self, stmt) {
            return crate::codegen::lower::across::lower_on_lane0(self, stmt, level, block);
        }
        let mine = std::mem::take(&mut self.queued_drops);
        let outer = std::mem::replace(&mut self.value_drops, mine);
        let lowered = self.generate_statement_inner(stmt, block);
        let left = std::mem::replace(&mut self.value_drops, outer);
        let next = lowered?;
        let Some(mut b) = next else {
            return Ok(None);
        };
        for d in left {
            b = self.emit_waiting_drop(d, b)?;
        }
        Ok(Some(b))
    }

    /// `Statement::Drop`: free the owner's buffer now, or once the next statement has its
    /// value. The buffer is read now, before an assignment can give the name a new one.
    fn lower_drop(
        &mut self,
        d: &syntax::stmt::DropStmt,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
        // A drop finds its variable by its ID, because a later `let` can hide its name. The
        // drop of an old value behind a reference has its place in `expr`, and no ID.
        let local = d.local;
        if d.ends_lifetime {
            let local = local.expect("a drop that ends a lifetime holds the ID of its variable");
            let (value, _) = self.env.get(&local).copied().ok_or_else(|| {
                LowerError::from(format!(
                    "the end of the lifetime of an unknown name {}",
                    d.name
                ))
            })?;
            // A struct that is not `mut` and not borrowed is a value with no slot.
            if !self.started_slots.contains(&Self::slot_key(value)) {
                return Ok(Some(block));
            }
            let drop = WaitingDrop::LifetimeEnd(value);
            if d.after_value {
                self.queued_drops.push(drop);
                return Ok(Some(block));
            }
            return self.emit_waiting_drop(drop, block).map(Some);
        }
        if let Some(stmts) = d.call_statements() {
            let drop = WaitingDrop::Call(stmts);
            if d.after_value {
                self.queued_drops.push(drop);
                return Ok(Some(block));
            }
            return self.emit_waiting_drop(drop, block).map(Some);
        }
        // The tensor itself, or a tensor field of a struct being dropped.
        let place = d.expr.as_deref().cloned().unwrap_or_else(|| {
            let mut id = syntax::IdentifierExpr::new(d.name.clone(), d.span);
            id.local = Some(local.expect("a drop of a variable holds the ID of its variable"));
            Expr::Identifier(id)
        });
        let (buffer, ty, block) = self.generate_expr(&place, block)?;
        // A rank-0 tensor is a plain number here: there is nothing to free.
        if !self.is_memref(&ty) {
            return Ok(Some(block));
        }
        let drop = WaitingDrop::Tensor {
            buffer,
            flag: d.flag_use(),
            field: d.expr.is_some() || local.is_some_and(|l| self.payload_tensors.contains(&l)),
            placed: d.placement.as_ref().and_then(|p| self.placed_topology(p)),
        };
        if d.after_value {
            self.queued_drops.push(drop);
            return Ok(Some(block));
        }
        self.emit_waiting_drop(drop, block).map(Some)
    }

    /// Run one waiting drop in `block`. Returns the block to go on in: calling a `Drop` impl
    /// under a moved flag branches.
    fn emit_waiting_drop(
        &mut self,
        d: WaitingDrop<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
        match d {
            WaitingDrop::Tensor {
                buffer,
                flag,
                field,
                placed,
            } => {
                self.emit_drop(buffer, flag, field.then_some(placed), block)?;
                Ok(block)
            }
            WaitingDrop::Call(stmts) => {
                self.in_drop += 1;
                let lowered = self.generate_drop_statements(&stmts, block);
                self.in_drop -= 1;
                lowered
            }
            WaitingDrop::LifetimeEnd(slot) => {
                self.emit_lifetime_marker("llvm.intr.lifetime.end", slot, block)?;
                Ok(block)
            }
        }
    }

    /// The statements of a drop, one after the other.
    fn generate_drop_statements(
        &mut self,
        stmts: &[Statement],
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
        let mut block = block;
        for stmt in stmts {
            block = self
                .generate_statement_inner(stmt, block)?
                .ok_or_else(|| LowerError::from("a drop ended its block".to_string()))?;
        }
        Ok(block)
    }

    /// The key of a struct's `llvm.alloca` in `started_slots`.
    pub(crate) fn slot_key(slot: melior::ir::Value<'c, 'c>) -> usize {
        melior::ir::ValueLike::to_raw(&slot).ptr as usize
    }

    /// `llvm.intr.lifetime.start` or `.end` on a struct's `llvm.alloca`. LLVM gives two slots
    /// one place in the frame when their lifetimes do not overlap.
    pub(crate) fn emit_lifetime_marker(
        &mut self,
        op: &str,
        slot: melior::ir::Value<'c, 'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<(), LowerError> {
        let marker = melior::ir::operation::OperationBuilder::new(op, self.loc())
            .add_operands(&[slot])
            .build()?;
        block.append_operation(marker);
        Ok(())
    }

    /// `vx.drop %buffer`, or `vx.drop %buffer unless %moved` when the tensor has a moved flag.
    /// `field`: the buffer is a tensor field of a struct being dropped, with the topology whose
    /// plugin frees it when it is in a device memory.
    pub(crate) fn emit_drop(
        &mut self,
        buffer: melior::ir::Value<'c, 'c>,
        flag: Option<syntax::IdentifierExpr>,
        field: Option<Option<i32>>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<(), LowerError> {
        let mut operands = vec![buffer];
        if let Some(mut flag) = flag {
            flag.span = self.current_span;
            let (moved, _, _) = self.generate_expr(&Expr::Identifier(flag), block)?;
            operands.push(moved);
        }
        let mut op = melior::ir::operation::OperationBuilder::new("vx.drop", self.loc())
            .add_operands(&operands);
        if let Some(placed) = field {
            op = op.add_attributes(&[(
                melior::ir::Identifier::new(self.context, "field"),
                melior::ir::Attribute::unit(self.context),
            )]);
            if let Some(topology) = placed {
                let i32_ty = melior::ir::r#type::IntegerType::new(self.context, 32).into();
                op = op.add_attributes(&[(
                    melior::ir::Identifier::new(self.context, "placed"),
                    melior::ir::attribute::IntegerAttribute::new(i32_ty, topology.into()).into(),
                )]);
            }
        }
        block.append_operation(op.build()?);
        Ok(())
    }

    /// Run the drops waiting for the value of the statement being lowered: once a `return` has
    /// its value, before it leaves.
    pub(crate) fn run_value_drops(
        &mut self,
        mut block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
        for d in std::mem::take(&mut self.value_drops) {
            block = self.emit_waiting_drop(d, block)?;
        }
        Ok(block)
    }

    /// Run the drops waiting for a block's last expression, which is lowered without
    /// `generate_statement`.
    pub(crate) fn run_queued_drops(
        &mut self,
        mut block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
        for d in std::mem::take(&mut self.queued_drops) {
            block = self.emit_waiting_drop(d, block)?;
        }
        Ok(block)
    }

    /// Generate a block's last expression, then run the drops waiting for its value. A
    /// statement inside the expression, in an `if` for example, must not run them.
    pub(crate) fn generate_block_value(
        &mut self,
        expr: &Expr,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
        let waiting = std::mem::take(&mut self.queued_drops);
        let generated = self.generate_expr(expr, block);
        self.queued_drops.extend(waiting);
        let (val, ty, block) = generated?;
        let block = self.run_queued_drops(block)?;
        Ok((val, ty, block))
    }

    fn generate_statement_inner(
        &mut self,
        stmt: &Statement,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
        if self.in_drop == 0 {
            return self.generate_one_statement(stmt, block);
        }
        self.statement_slots.push(Vec::new());
        let lowered = self.generate_one_statement(stmt, block);
        let slots = self
            .statement_slots
            .pop()
            .expect("each statement of a drop has a list");
        let end = lowered?;
        if let Some(end) = end {
            for slot in slots {
                self.emit_lifetime_marker("llvm.intr.lifetime.end", slot, end)?;
            }
        }
        Ok(end)
    }

    fn generate_one_statement(
        &mut self,
        stmt: &Statement,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
        self.current_span = stmt.span();
        match stmt {
            Statement::Return(s) => LowerToMelior::lower(s, self, block),
            Statement::LetDecl(s) => {
                // `let h = b` of a tensor that a `match` took out of an enum: `h` owns it now.
                let from_payload = matches!(&s.expr, Expr::Identifier(id)
                    if self.local_of(id).is_some_and(|l| self.payload_tensors.contains(&l)));
                if from_payload {
                    let local = s.local.expect("a `let` has an ID");
                    self.payload_tensors.insert(local);
                }
                LowerToMelior::lower(s, self, block)
            }
            Statement::Assign(s) => LowerToMelior::lower(s, self, block),
            Statement::CompoundAssign(s) => LowerToMelior::lower(s, self, block),
            // An `if`/`match` whose every path returns is a statement that control does not
            // leave. Lower it, then report termination: without this the enclosing block branches
            // to a merge block nothing reaches, which the MLIR verifier rejects as a block with
            // no terminator. The same predicate stops the parser rewriting it to `return <expr>`.
            Statement::ExprStmt(s) => {
                // `abort()`, `panic(msg)` and a call to a `-> !` function end the block they are
                // in: nothing after them runs.
                if let Expr::FunctionCall(c) = &s.expr {
                    let never = self
                        .syntax_functions
                        .get(&c.name)
                        .is_some_and(|f| syntax::is_never_ty(&f.return_type));
                    if crate::syntax::is_abort_or_panic(c) || never {
                        let out = LowerToMelior::lower(s, self, block)?;
                        if let Some(b) = out {
                            b.append_operation(
                                melior::ir::operation::OperationBuilder::new(
                                    "llvm.unreachable",
                                    self.loc(),
                                )
                                .build()?,
                            );
                        }
                        return Ok(None);
                    }
                }
                let diverges = crate::syntax::expr::diverges_on_every_path(&s.expr);
                let out = LowerToMelior::lower(s, self, block)?;
                if !diverges {
                    return Ok(out);
                }
                // The block the statement hands back is never reached, and nothing will be
                // lowered into it, but it still needs a terminator. It may hold the placeholder
                // value of an `unsafe` block.
                if let Some(b) = out.filter(|b| b.terminator().is_none()) {
                    b.append_operation(
                        melior::ir::operation::OperationBuilder::new(
                            "llvm.unreachable",
                            self.loc(),
                        )
                        .build()?,
                    );
                }
                Ok(None)
            }
            Statement::ForLoop(s) => LowerToMelior::lower(s, self, block),
            Statement::Assert(s) => {
                // The condition is also a fact the host proves; record it so it can be
                // transported across a device `spawn` seam as an `llvm.intr.assume`
                // certificate (see `crate::codegen::lower::seam_cert`).
                if self.emit_seam_certs {
                    self.assert_facts.push((*s.expr).clone());
                }
                self.emit_runtime_assert(s, block)
            }
            Statement::Loop(s) => LowerToMelior::lower(s, self, block),
            Statement::Break(s) => LowerToMelior::lower(s, self, block),
            Statement::Continue(s) => LowerToMelior::lower(s, self, block),
            Statement::MacroCall(_) => panic!("Macros should be expanded before codegen"),
            Statement::Drop(d) => self.lower_drop(d, block),
            Statement::Error(_) => Ok(None),
        }
    }

    /// Generate an expression with its own expected type, then restore the caller's type.
    pub(crate) fn generate_expr_with_expected_type(
        &mut self,
        expr: &Expr,
        block: melior::ir::BlockRef<'c, 'c>,
        expected_type: Option<Type<'c>>,
    ) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
        let previous = std::mem::replace(&mut self.expected_type, expected_type);
        let lowered = self.generate_expr(expr, block);
        self.expected_type = previous;
        lowered
    }

    pub(crate) fn generate_expr(
        &mut self,
        expr: &Expr,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
        self.current_span = expr.span();
        match expr {
            Expr::Identifier(e) => LowerToMelior::lower(e, self, block),
            Expr::BinaryOp(e) => LowerToMelior::lower(e, self, block),
            Expr::RelationalOp(e) => LowerToMelior::lower(e, self, block),
            Expr::LogicalOp(e) => LowerToMelior::lower(e, self, block),
            Expr::UnaryOp(e) => LowerToMelior::lower(e, self, block),
            Expr::StructInit(e) => LowerToMelior::lower(e, self, block),
            Expr::MemberAccess(e) => LowerToMelior::lower(e, self, block),
            Expr::IndexAccess(e) => LowerToMelior::lower(e, self, block),
            // `abort()` -- terminate unconditionally, expressed as a conditional abort whose
            // condition is `false`. One form serves both `abort` and `assert`, and it inherits
            // the same target portability: `abort` + `unreachable` on the host, `__assertfail`
            // inside a kernel. Handled here rather than in the general call lowering because it
            // has no Vx-level definition to resolve -- it is a primitive, like `print`. Safe to
            // call; ending a process breaks no memory-safety property.
            //
            // `panic(msg)` calls the runtime's `$vx_panic_at`, which prints `panic: <msg>` and
            // `  at <file>:<line>` to standard error and stops the program. One call keeps the
            // caller small enough to inline. The abort after it prints nothing. A kernel cannot
            // print, so there it only aborts.
            Expr::FunctionCall(e) if syntax::is_abort_or_panic(e) => {
                let mut block = block;
                let mut abort_msg = "abort() called";
                if e.name.as_ref() == "panic" {
                    abort_msg = "panic";
                    if !self.in_spawn {
                        let [msg, file, line] = &e.args[..] else {
                            panic!("the checker gives each panic its file and line");
                        };
                        let (msg, msg_ty, b) = self.generate_expr(msg, block)?;
                        let (file, file_ty, b) = self.generate_expr(file, b)?;
                        let (line, line_ty, b) = self.generate_expr(line, b)?;
                        block = b;
                        let cold =
                            melior::ir::Attribute::parse(self.context, "[\"noreturn\", \"cold\"]")
                                .ok_or_else(|| {
                                    LowerError::from("bad noreturn attribute".to_string())
                                })?;
                        let passthrough = melior::ir::Identifier::new(self.context, "passthrough");
                        crate::codegen::lower::declare_runtime_void(
                            self,
                            syntax::PANIC_AT,
                            &[msg_ty, file_ty, line_ty],
                            &[(passthrough, cold)],
                        )?;
                        crate::codegen::lower::call_runtime_void_with(
                            self,
                            block,
                            syntax::PANIC_AT,
                            &[(msg, msg_ty), (file, file_ty), (line, line_ty)],
                        )?;
                        abort_msg = "";
                    }
                }
                let never =
                    melior::ir::operation::OperationBuilder::new("arith.constant", self.loc())
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "value"),
                            melior::ir::attribute::IntegerAttribute::new(
                                melior::ir::r#type::IntegerType::new(self.context, 1).into(),
                                0,
                            )
                            .into(),
                        )])
                        .add_results(
                            &[melior::ir::r#type::IntegerType::new(self.context, 1).into()],
                        )
                        .build()?;
                let never_v = block.append_operation(never).result(0)?.into();
                let assert_op =
                    melior::ir::operation::OperationBuilder::new("cf.assert", self.loc())
                        .add_operands(&[never_v])
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "msg"),
                            melior::ir::attribute::StringAttribute::new(self.context, abort_msg)
                                .into(),
                        )])
                        .build()?;
                block.append_operation(assert_op);
                let zero =
                    melior::ir::operation::OperationBuilder::new("arith.constant", self.loc())
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "value"),
                            melior::ir::attribute::IntegerAttribute::new(self.i32_ty, 0).into(),
                        )])
                        .add_results(&[self.i32_ty])
                        .build()?;
                Ok((
                    block.append_operation(zero).result(0)?.into(),
                    self.i32_ty,
                    block,
                ))
            }
            // `h.join()`: a use of the task's value here, so that `VxLowering` waits for the task
            // here. A task that runs in place has ended already.
            e if syntax::task_join_handle(e).is_some() => {
                let handle = syntax::task_join_handle(e).expect("matched above");
                let (val, ty, block) = self.generate_expr(handle, block)?;
                block.append_operation(
                    melior::ir::operation::OperationBuilder::new("vx.task_join", self.loc())
                        .add_operands(&[val])
                        .build()?,
                );
                Ok((val, ty, block))
            }
            // A `tasks` block that runs its tasks one after another needs no wait: at an exit,
            // each task has ended. A block that runs them on threads waits for them. The value is
            // never read. The join at the end of the body cancels no task.
            e if syntax::is_tasks_wait(e) || syntax::is_tasks_join(e) => {
                if !self.tasks_inline {
                    let mut wait =
                        melior::ir::operation::OperationBuilder::new("vx.tasks_wait", self.loc());
                    if syntax::is_tasks_join(e) {
                        let join = melior::ir::Identifier::new(self.context, "join");
                        wait = wait
                            .add_attributes(&[(join, melior::ir::Attribute::unit(self.context))]);
                    }
                    block.append_operation(wait.build()?);
                }
                let zero =
                    melior::ir::operation::OperationBuilder::new("arith.constant", self.loc())
                        .add_attributes(&[(
                            melior::ir::Identifier::new(self.context, "value"),
                            melior::ir::attribute::IntegerAttribute::new(self.i32_ty, 0).into(),
                        )])
                        .add_results(&[self.i32_ty])
                        .build()?;
                Ok((
                    block.append_operation(zero).result(0)?.into(),
                    self.i32_ty,
                    block,
                ))
            }
            Expr::FunctionCall(e) => LowerToMelior::lower(e, self, block),
            Expr::MethodCall(e) => LowerToMelior::lower(e, self, block),
            Expr::SpawnOn(e) => LowerToMelior::lower(e, self, block),
            Expr::Array(e) => LowerToMelior::lower(e, self, block),
            Expr::If(e) => LowerToMelior::lower(e, self, block),
            Expr::EnumVariant(e) => LowerToMelior::lower(e, self, block),
            Expr::Match(e) => LowerToMelior::lower(e, self, block),
            Expr::Number(e) => LowerToMelior::lower(e, self, block),
            Expr::UnsafeBlock(e) => LowerToMelior::lower(e, self, block),
            Expr::TaskBlock(_) => {
                unreachable!("the checker makes each `tasks` and `spawn` a block")
            }
            Expr::Grad(e) => LowerToMelior::lower(e, self, block),
            Expr::Vjp(e) => LowerToMelior::lower(e, self, block),
            Expr::Jvp(e) => LowerToMelior::lower(e, self, block),
            Expr::Transfer(e) => LowerToMelior::lower(e, self, block),
            Expr::Borrow(e) => LowerToMelior::lower(e, self, block),
            Expr::StringLiteral(e) => LowerToMelior::lower(e, self, block),
            Expr::Closure(e) => LowerToMelior::lower(e, self, block),
            Expr::ComptimeBlock(e) => LowerToMelior::lower(e, self, block),
            Expr::Dereference(e) => LowerToMelior::lower(e, self, block),
            Expr::AsCast(e) => LowerToMelior::lower(e, self, block),
            Expr::IndirectCall(e) => LowerToMelior::lower(e, self, block),
            Expr::Print(e) => LowerToMelior::lower(e, self, block),
            Expr::Println(e) => LowerToMelior::lower(e, self, block),
            Expr::InlineMlir(e) => LowerToMelior::lower(e, self, block),
            Expr::Topology(e) => LowerToMelior::lower(e, self, block),
            Expr::SizeOf(e) => LowerToMelior::lower(e, self, block),
            // Constructs with no runtime lowering: report a diagnostic instead of a
            // `todo!()` panic. (Match is exhaustive so a new Expr variant forces a decision.)
            Expr::Range(_) => Err(LowerError::from(
                "a range (`a..b`) is only valid as a `for`-loop bound, not as a value".to_string(),
            )),
            Expr::MemorySpace(_) => Err(LowerError::from(
                "a memory space (`Memory::...`) is not a runtime value".to_string(),
            )),
            Expr::VecMacro(_) => Err(LowerError::from(
                "`vec![...]` is not supported at this codegen position".to_string(),
            )),
            Expr::TransferPredicate(_) => Err(LowerError::from(
                "`Reachable<A, B>` is a comptime predicate; it may only appear as an \
                 `if comptime` condition"
                    .to_string(),
            )),
            Expr::MacroCall(_) => Err(LowerError::from(
                "internal error: macro call reached codegen (macros must be expanded first)"
                    .to_string(),
            )),
        }
    }

    /// Byte size + alignment of a type for `sizeof<T>()`: a scalar by its element, any other
    /// pointer/borrow 8, a tensor and a borrow of one by its memref descriptor, and a nominal
    /// struct (or a monomorphized generic instance of one) as the aligned sum of its
    /// recursively-sized fields, as the layout pass does
    /// (`crate::layout::LayoutComputer::struct_layout`). An enum is sized from the type that it
    /// lowers to (`enum_size_align`), because this generator stores an enum as a tag and a slot
    /// that the layout pass does not know. Only a tensor and a borrow of one need their own case:
    /// they lower to a memref, which is not an LLVM type. `None` for an unmodelled type (closure,
    /// generic scalar), and the caller falls back to 8.
    pub(crate) fn type_size_align(&self, ty: &syntax::Type, depth: u32) -> Option<(usize, usize)> {
        use crate::layout::scalar_size_align;
        if depth > 32 {
            return None; // guard against a pathological/cyclic nesting
        }
        if let Some(size_align) = self.enum_size_align(ty) {
            return Some(size_align);
        }
        match ty {
            syntax::Type::Scalar(e) => scalar_size_align(e),
            // `lower_type` gives a borrow of a tensor the tensor's own descriptor, not a pointer.
            syntax::Type::Borrow { inner, .. } if tensor_field_rank(inner).is_some() => {
                self.type_size_align(inner, depth + 1)
            }
            syntax::Type::Pointer(..) | syntax::Type::Borrow { .. } | syntax::Type::Ref(..) => {
                Some((8, 8))
            }
            syntax::Type::Simd(e, lanes) => crate::layout::vector_size_align(e, *lanes),
            syntax::Type::Pinned(inner, _)
            | syntax::Type::Verified(inner)
            | syntax::Type::Distinct(inner)
            | syntax::Type::DisjointRanges(inner) => self.type_size_align(inner, depth),
            // A tensor is held as its memref descriptor. A rank-0 tensor is a plain number.
            syntax::Type::Tensor(_, dims, _) if !dims.is_empty() => {
                Some((crate::layout::tensor_descriptor_bytes(dims.len()), 8))
            }
            // `Holder<i64>`: the fields with `T` replaced by `i64`.
            syntax::Type::GenericInstance(base, args) => {
                let syntax::Type::Struct(name, _) = &**base else {
                    return self.type_size_align(base, depth);
                };
                let decl = self.structs.get(name)?;
                let mapping = decl
                    .generics
                    .iter()
                    .zip(args)
                    .map(|(param, arg)| (param.name().into(), arg.clone()))
                    .collect();
                let fields: Vec<_> = decl
                    .fields
                    .iter()
                    .map(|(_, t)| t.substitute(&mapping))
                    .collect();
                self.fields_size_align(&fields, depth)
            }
            syntax::Type::Struct(name, _) => {
                syntax::types::assert_no_type_args_in_name(name);
                let decl = self.structs.get(name)?;
                let fields: Vec<_> = decl.fields.iter().map(|(_, t)| t.clone()).collect();
                self.fields_size_align(&fields, depth)
            }
            _ => None,
        }
    }

    /// Byte size and alignment of an enum: the size of the type that it lowers to, a tag and a
    /// payload slot. `None` when `ty` is not an enum. An enum that does not lower, or whose
    /// lowered type has no size here, is a compiler bug: the caller's default of 8 bytes is the
    /// wrong size that this function exists to replace, so it panics instead.
    fn enum_size_align(&self, ty: &syntax::Type) -> Option<(usize, usize)> {
        let name = match ty {
            syntax::Type::GenericInstance(base, _) => match &**base {
                syntax::Type::Struct(name, _) => name.to_string(),
                _ => return None,
            },
            syntax::Type::Struct(name, _) => {
                syntax::types::assert_no_type_args_in_name(name);
                name.to_string()
            }
            _ => return None,
        };
        if !self.enums.contains_key(name.as_str()) {
            return None;
        }
        let lowered = self
            .lower_type(ty)
            .unwrap_or_else(|e| panic!("sizeof: the enum {name} does not lower: {e:?}"));
        let size_align = self.llvm_type_size_align(lowered);
        assert!(
            size_align.is_some(),
            "sizeof: the enum {name} lowers to {lowered}, which has no known size"
        );
        size_align
    }

    /// Byte size and alignment of a struct with these field types, in order.
    fn fields_size_align(&self, fields: &[syntax::Type], depth: u32) -> Option<(usize, usize)> {
        use crate::layout::align_up;
        let mut offset = 0usize;
        let mut align = 1usize;
        for fty in fields {
            let (fsize, falign) = self.type_size_align(fty, depth + 1)?;
            offset = align_up(offset, falign) + fsize;
            align = align.max(falign);
        }
        Some((align_up(offset, align), align))
    }

    /// The lowered slot types and payload value domains of an enum.
    ///
    /// One slot holds every variant, so it is sized for the widest of them. Taking the
    /// first variant that had a payload made the slot too narrow for all the others, and
    /// the value was cut down to fit. `mapping` substitutes the enum's type parameters
    /// when the caller has them.
    ///
    /// A payload with no width of its own -- a pointer, or a nested aggregate -- keeps
    /// the old rule and takes the slot only if nothing else has claimed it. When payloads of
    /// different kinds meet at one position, such as a struct and a number, the slot is bytes.
    fn enum_payload_layout(
        &self,
        enum_def: &[(crate::symbol::Symbol, Option<Vec<syntax::Type>>)],
        mapping: Option<&std::collections::HashMap<crate::symbol::Symbol, syntax::Type>>,
    ) -> Result<EnumPayloadLayout<'c>, LowerError> {
        let arity = enum_def
            .iter()
            .filter_map(|(_, p)| p.as_ref().map(Vec::len))
            .max()
            .unwrap_or(0);
        let mut variants: Vec<Vec<crate::layout::PayloadInfo>> =
            (0..enum_def.len()).map(|_| Vec::new()).collect();
        if arity == 0 {
            return Ok(EnumPayloadLayout {
                slots: vec![self.none_ty],
                variants,
                payloads: Vec::new(),
                tensor_payloads: Vec::new(),
            });
        }
        let mut slots = Vec::with_capacity(arity);
        let mut payloads = Vec::new();
        let mut tensor_payloads = Vec::new();
        for position in 0..arity {
            let mut slot = self.none_ty;
            let mut widest = 0u32;
            let mut scalars: Vec<Type<'c>> = Vec::new();
            let mut by_variant: Vec<(String, Type<'c>)> = Vec::new();
            let mut mixed = false;
            for (variant_index, (v_name, payload)) in enum_def.iter().enumerate() {
                let Some(types) = payload else { continue };
                let Some(ty) = types.get(position) else {
                    continue;
                };
                let ty = match mapping {
                    Some(m) => ty.substitute(m),
                    None => ty.clone(),
                };
                let ty = match ty {
                    syntax::Type::Distinct(inner) | syntax::Type::DisjointRanges(inner) => *inner,
                    ty => ty,
                };
                let mut lowered = self.lower_type(&ty)?;
                let mut tensor = false;
                if let (Some(tensor_ty), true) = (tensor_payload_of(&ty), lowered.is_mem_ref()) {
                    let rank = tensor_field_rank(&ty).expect("a tensor payload has a rank");
                    let tensor_memref = memref_without_extents(self.lower_type(tensor_ty)?);
                    tensor_payloads.push(((v_name.to_string(), position), tensor_memref));
                    lowered = self.tensor_descriptor_ty(rank);
                    tensor = true;
                } else if lowered.is_mem_ref() {
                    lowered = self.ptr_ty;
                }
                let (size, align) = self.llvm_type_size_align(lowered).ok_or_else(|| {
                    LowerError::from(format!(
                        "the legacy code generator cannot measure enum payload type {ty}"
                    ))
                })?;
                let info = crate::layout::PayloadInfo {
                    size: size as u64,
                    align: align as u64,
                    domain: self.enum_payload_domain(&ty, lowered, tensor, size),
                };
                variants[variant_index].push(info);
                payloads.push(((v_name.to_string(), position), lowered));
                by_variant.push((v_name.to_string(), lowered));
                let bits = scalar_bits(lowered);
                if slot != self.none_ty
                    && (bits.is_some() != scalar_bits(slot).is_some()
                        || bits.is_none() && slot != lowered)
                {
                    mixed = true;
                }
                if bits.is_some() && !scalars.contains(&lowered) {
                    scalars.push(lowered);
                }
                match bits {
                    Some(b) if b > widest => {
                        widest = b;
                        slot = lowered;
                    }
                    None if slot == self.none_ty => slot = lowered,
                    _ => {}
                }
            }
            if mixed {
                slot = self.enum_byte_slot(&by_variant)?;
            } else if scalars.len() > 1 && scalars.iter().any(|t| t.is_float()) {
                slot = melior::ir::r#type::IntegerType::new(self.context, widest).into();
            }
            slots.push(slot);
        }
        Ok(EnumPayloadLayout {
            slots,
            variants,
            payloads,
            tensor_payloads,
        })
    }

    fn enum_payload_domain(
        &self,
        ty: &syntax::Type,
        lowered: Type<'c>,
        tensor: bool,
        size: usize,
    ) -> crate::layout::ValueDomain {
        if !tensor && matches!(ty, syntax::Type::Scalar(syntax::ElementType::Bool)) {
            return crate::layout::ValueDomain::boolean();
        }
        if !tensor && self.is_never_null_pointer(ty) {
            return crate::layout::ValueDomain::nonzero_pointer();
        }
        if !tensor {
            let base = match ty {
                syntax::Type::GenericInstance(base, _) => base.as_ref(),
                other => other,
            };
            if let syntax::Type::Struct(name, _) | syntax::Type::Enum(name, _) = base {
                if let Some(enum_def) = self.enums.get(name) {
                    if !enum_has_payload(enum_def) {
                        return crate::layout::ValueDomain::tag_only_enum(enum_def.len() as u64);
                    }
                }
            }
        }
        if !tensor {
            let nested = llvm_struct_name(lowered)
                .and_then(|name| self.enum_tag_layouts.borrow().get(&name).cloned())
                .and_then(|layout| layout.payload_domain());
            if let Some(domain) = nested {
                return domain;
            }
        }
        crate::layout::ValueDomain::full(u32::try_from(size.saturating_mul(8)).unwrap_or(u32::MAX))
    }

    fn record_enum_payload_layout(&self, struct_name: &str, layout: &EnumPayloadLayout<'c>) {
        if !layout.payloads.is_empty() {
            let mut payloads = self.enum_payloads.borrow_mut();
            let types = payloads.entry(struct_name.to_string()).or_default();
            for ((variant, position), ty) in &layout.payloads {
                types.insert((variant.clone(), *position), *ty);
            }
        }
        if !layout.tensor_payloads.is_empty() {
            let mut tensors = self.enum_tensor_payloads.borrow_mut();
            let types = tensors.entry(struct_name.to_string()).or_default();
            for ((variant, position), ty) in &layout.tensor_payloads {
                types.insert((variant.clone(), *position), *ty);
            }
        }
    }

    /// A slot of bytes that holds the payload of any of these variants, when their payloads are
    /// of different kinds: as large as the largest, and aligned as the most strictly aligned.
    fn enum_byte_slot(&self, by_variant: &[(String, Type<'c>)]) -> Result<Type<'c>, LowerError> {
        let (mut size, mut align) = (0usize, 1usize);
        for (_, ty) in by_variant {
            let (s, a) = self.llvm_type_size_align(*ty).ok_or_else(|| {
                LowerError::from(format!(
                    "the legacy code generator cannot put a payload of type {ty} in an enum whose \
                     variants carry different kinds of payload"
                ))
            })?;
            size = size.max(s);
            align = align.max(a);
        }
        let unit = melior::ir::r#type::IntegerType::new(self.context, (align * 8) as u32).into();
        let len = crate::layout::align_up(size, align) / align;
        Ok(self.llvm_array(unit, len as u32))
    }

    /// The byte size and alignment of a lowered type, laid out as C lays out a struct. `None` for
    /// a type this does not model, such as a vector or a memref.
    pub(crate) fn llvm_type_size_align(&self, ty: Type<'c>) -> Option<(usize, usize)> {
        use crate::layout::align_up;
        if let Some(bits) = scalar_bits(ty) {
            let size = (bits as usize).div_ceil(8).next_power_of_two();
            return Some((size, size));
        }
        if ty.is_index() || ty.is_llvm_pointer_type() {
            return Some((8, 8));
        }
        if self.is_llvm_array(ty) {
            let len = *self.llvm_array_lengths.borrow().get(&ty)?;
            let element =
                unsafe { Type::from_raw(mlir_sys::mlirLLVMArrayTypeGetElementType(ty.to_raw())) };
            let (size, align) = self.llvm_type_size_align(element)?;
            return Some((len as usize * size, align));
        }
        // A struct with no fields given yet has no size.
        if !ty.is_llvm_struct_type() || unsafe { mlir_sys::mlirLLVMStructTypeIsOpaque(ty.to_raw()) }
        {
            return None;
        }
        let (mut offset, mut align) = (0usize, 1usize);
        for field in llvm_struct_fields(ty) {
            let (fsize, falign) = self.llvm_type_size_align(field)?;
            offset = align_up(offset, falign) + fsize;
            align = align.max(falign);
        }
        Some((align_up(offset, align), align))
    }

    /// The LLVM array of `len` values of type `element`.
    pub(crate) fn llvm_array(&self, element: Type<'c>, len: u32) -> Type<'c> {
        let ty = melior::dialect::llvm::r#type::array(element, len);
        self.llvm_array_lengths.borrow_mut().insert(ty, len);
        ty
    }

    /// The LLVM struct named `name`, as `!llvm.struct<"name">` is. It has the fields that it was
    /// first given, or none yet.
    fn struct_named(&self, name: &str) -> Type<'c> {
        unsafe {
            Type::from_raw(mlir_sys::mlirLLVMStructTypeIdentifiedGet(
                self.context.to_raw(),
                melior::StringRef::new(name).to_raw(),
            ))
        }
    }

    /// The LLVM struct named `name` with these fields, as `!llvm.struct<"name", (fields)>` is. An
    /// error when the struct of that name already has other fields.
    fn named_struct(&self, name: &str, fields: &[Type<'c>]) -> Result<Type<'c>, LowerError> {
        let ty = self.struct_named(name);
        let raw: Vec<_> = fields.iter().map(|field| field.to_raw()).collect();
        let set = unsafe {
            mlir_sys::mlirLLVMStructTypeSetBody(
                ty.to_raw(),
                raw.len() as isize,
                raw.as_ptr(),
                false,
            )
        };
        if set.value == 0 {
            return Err(LowerError::from(format!(
                "the struct `{name}` already has the fields of {ty}"
            )));
        }
        Ok(ty)
    }

    /// How a struct field of type `ty` is laid out. A tensor is its memref descriptor, the
    /// layout the default code generator uses too, so its shape and offset travel with it.
    /// Any other memref (a reference to a scalar) is a bare pointer.
    pub(crate) fn field_type(&self, ty: &syntax::Type) -> Result<Type<'c>, LowerError> {
        if let Some(rank) = tensor_field_rank(ty) {
            return Ok(self.tensor_descriptor_ty(rank));
        }
        let lowered = self.lower_type(ty)?;
        Ok(if lowered.is_mem_ref() {
            self.ptr_ty
        } else {
            lowered
        })
    }

    /// The `vx.placed` mark of a placed parameter or result. A placement written as a device
    /// holds that device's memory; on-chip memory, by the address space its type is given, is
    /// scratch nothing frees.
    fn placed_attr(&self, p: &syntax::Placement) -> String {
        match self.placed_topology(p) {
            Some(topology) => format!("{{vx.placed = {topology} : i32}}"),
            None => "{vx.placed}".to_string(),
        }
    }

    /// The marks of a `&Tensor` or `&mut Tensor` parameter, which is a slot that holds the tensor.
    /// The marks describe the tensor, so they cannot use the `llvm.` names that describe the
    /// slot. `vx.tensor_access` is "readonly" for `&` and "noalias" for `&mut`. `vx.align` is the
    /// `alignment:` of the tensor's memory space. A GPU kernel that reads the tensor uses both.
    fn borrowed_tensor_attr(&self, ty: &syntax::Type) -> String {
        let syntax::Type::Borrow { is_mut, inner, .. } = ty else {
            return "{}".to_string();
        };
        let syntax::Type::Tensor(_, _, placement) = inner.as_ref() else {
            return "{}".to_string();
        };
        let access = if *is_mut { "noalias" } else { "readonly" };
        let align = placement
            .as_ref()
            .and_then(|p| self.memories.get(&p.space))
            .and_then(|m| m.alignment.as_ref())
            .map(|a| format!(", vx.align = {} : i64", a.0))
            .unwrap_or_default();
        format!("{{vx.tensor_access = \"{access}\"{align}}}")
    }

    /// The topology a placed tensor's memory belongs to, which frees it; `None` for on-chip
    /// scratch, which nothing frees.
    pub(crate) fn placed_topology(&self, p: &syntax::Placement) -> Option<i32> {
        if on_chip(crate::arch::topology_address_space(
            &p.topology,
            &self.memories,
            &self.topologies,
        )) {
            return None;
        }
        Some(crate::arch::memory_space_dispatch_id(
            &self.placement_space(p),
        ))
    }

    /// The memory that `p` places a tensor in. Name resolution did not run on this AST, so when
    /// the source names a device, `p.space` is only the guess of the parser.
    pub(crate) fn placement_space(&self, p: &syntax::Placement) -> syntax::MemorySpace {
        match p.written() {
            syntax::Written::Device => {
                crate::arch::topology_default_space(&p.topology, &self.topologies)
            }
            syntax::Written::Space => p.space.clone(),
        }
    }

    pub(crate) fn enum_payload_type(&self, name: &str) -> Option<Type<'c>> {
        let enum_def = self.enums.get(name)?;
        if !enum_has_payload(enum_def) {
            return None;
        }
        self.generic_enum_type(name, enum_def).ok()
    }

    /// The struct type of an enum with payloads: an `i32` tag and then the slots, or just the
    /// slots when the tag shares a payload.
    fn enum_struct_type(
        &self,
        name: &str,
        slots: &[Type<'c>],
        tag_layout: crate::layout::EnumTagLayout,
    ) -> Result<Type<'c>, LowerError> {
        let mut fields = Vec::with_capacity(slots.len() + 1);
        if matches!(tag_layout, crate::layout::EnumTagLayout::Explicit { .. }) {
            fields.push(self.i32_ty);
        }
        for (index, slot) in slots.iter().enumerate() {
            let mut field = *slot;
            if let crate::layout::EnumTagLayout::Niche { tag, .. } = &tag_layout {
                if tag.slot == index {
                    if let Some(width) = signless_int_bits(field) {
                        if width < tag.width {
                            field = melior::ir::r#type::IntegerType::new(self.context, tag.width)
                                .into();
                        }
                    }
                }
            }
            fields.push(field);
        }
        let ty = self.named_struct(name, &fields)?;
        self.enum_tag_layouts
            .borrow_mut()
            .insert(name.to_string(), tag_layout);
        Ok(ty)
    }

    /// Whether a value of this type is a pointer that is never null: a host reference, a `Box`
    /// or a `NonNull`. A reference in GPU memory can be null, since its memory starts at address 0.
    fn is_never_null_pointer(&self, ty: &syntax::Type) -> bool {
        match ty {
            syntax::Type::Borrow {
                mem_space: None, ..
            } => matches!(
                crate::layout::structural_field_info(ty),
                Some((8, 8, crate::layout::FieldTy::Opaque))
            ),
            syntax::Type::GenericInstance(base, args) if args.len() == 1 => {
                matches!(&**base, syntax::Type::Struct(name, _) if self.never_null_structs.contains(name))
            }
            _ => false,
        }
    }

    /// The tag layout of a payload-carrying enum struct type.
    pub(crate) fn enum_tag_layout(
        &self,
        enum_ty: Type<'c>,
    ) -> Option<crate::layout::EnumTagLayout> {
        let name = llvm_struct_name(enum_ty)?;
        self.enum_tag_layouts.borrow().get(&name).cloned()
    }

    /// The physical payload fields of an enum struct, without an explicit tag.
    pub(crate) fn enum_payload_slots(&self, enum_ty: Type<'c>) -> Vec<Type<'c>> {
        if llvm_struct_name(enum_ty).is_none() {
            return Vec::new();
        }
        let mut fields = llvm_struct_fields(enum_ty);
        match self.enum_tag_layout(enum_ty) {
            Some(crate::layout::EnumTagLayout::Explicit { .. }) => {
                fields.remove(0);
            }
            Some(crate::layout::EnumTagLayout::Niche { .. }) => {}
            None if fields
                .first()
                .is_some_and(|ty| signless_int_bits(*ty) == Some(32)) =>
            {
                fields.remove(0);
            }
            None => {}
        }
        fields
    }

    /// The field path and scalar type of an enum's niche tag inside the enum value.
    pub(crate) fn niche_tag_path(
        &self,
        enum_ty: Type<'c>,
        tag: &crate::layout::NicheTag,
    ) -> Result<(Vec<i64>, Type<'c>), LowerError> {
        let mut fields = llvm_struct_fields(enum_ty);
        let mut current = *fields.get(tag.slot).ok_or_else(|| {
            LowerError::from(format!(
                "the niche tag slot {} is outside enum type {enum_ty}",
                tag.slot
            ))
        })?;
        let mut path = vec![tag.slot as i64];
        loop {
            if (current.is_llvm_pointer_type() && tag.width == 64)
                || signless_int_bits(current) == Some(tag.width)
            {
                return Ok((path, current));
            }
            let inner_slot = llvm_struct_name(current).and_then(|name| {
                let layouts = self.enum_tag_layouts.borrow();
                match layouts.get(&name) {
                    Some(crate::layout::EnumTagLayout::Niche { tag, .. }) => Some(tag.slot),
                    _ => None,
                }
            });
            if let Some(slot) = inner_slot {
                fields = llvm_struct_fields(current);
                current = *fields.get(slot).ok_or_else(|| {
                    LowerError::from(format!(
                        "the nested niche tag slot {slot} is outside enum type {current}"
                    ))
                })?;
                path.push(slot as i64);
                continue;
            }
            fields = llvm_struct_fields(current);
            if fields.len() == 1 {
                current = fields[0];
                path.push(0);
                continue;
            }
            return Err(LowerError::from(format!(
                "cannot find the scalar niche tag of width {} in enum type {enum_ty}",
                tag.width
            )));
        }
    }

    /// Whether `ty` is an LLVM array, such as `!llvm.array<8 x i8>`. Every array type has the
    /// TypeID of the array type class, so one array of any size tells them apart.
    pub(crate) fn is_llvm_array(&self, ty: Type<'c>) -> bool {
        let i8_ty = melior::ir::r#type::IntegerType::new(self.context, 8).into();
        ty.id() == melior::dialect::llvm::r#type::array(i8_ty, 1).id()
    }

    /// The LLVM struct a memref of `rank` lowers to: allocated and aligned pointers, offset,
    /// sizes and strides.
    pub(crate) fn tensor_descriptor_ty(&self, rank: usize) -> Type<'c> {
        self.spaced_descriptor_ty(rank, 0)
    }

    /// The fields of the descriptor of a memref of `rank` in address space `space`: its two
    /// pointers are in that space.
    pub(crate) fn descriptor_fields(&self, rank: usize, space: u32) -> Vec<Type<'c>> {
        let ptr = melior::dialect::llvm::r#type::pointer(self.context, space);
        let mut fields = vec![ptr, ptr, self.i64_ty];
        if rank > 0 {
            let sizes = self.llvm_array(self.i64_ty, rank as u32);
            fields.extend([sizes, sizes]);
        }
        fields
    }

    /// The descriptor of a memref of `rank` in address space `space`.
    pub(crate) fn spaced_descriptor_ty(&self, rank: usize, space: u32) -> Type<'c> {
        let fields = self.descriptor_fields(rank, space);
        melior::dialect::llvm::r#type::r#struct(self.context, &fields, false)
    }

    fn generic_enum_type(
        &self,
        name: &str,
        enum_def: &[(crate::symbol::Symbol, Option<Vec<syntax::Type>>)],
    ) -> Result<Type<'c>, LowerError> {
        let payload = self.enum_payload_layout(enum_def, None)?;
        let tag_layout = crate::layout::enum_tag_layout(&payload.variants).ok_or_else(|| {
            LowerError::from(format!("enum `{name}` has an unsupported payload layout"))
        })?;
        self.record_enum_payload_layout(name, &payload);
        self.enum_struct_type(name, &payload.slots, tag_layout)
    }

    /// The type arguments of a generic instance, joined into a name that is safe inside a
    /// struct name: `[i32, f32]` becomes `i32_f32`. A struct or an enum gives its own name. Its
    /// layout can hold this instance, as `enum Value { Array(Vec<Value>) }` does, so lowering
    /// it here would not end.
    fn type_args_name(&self, args: &[syntax::Type]) -> Result<String, LowerError> {
        let names = args
            .iter()
            .map(|a| {
                let lowered = match a {
                    syntax::Type::Struct(name, _) | syntax::Type::Enum(name, _) => name.to_string(),
                    syntax::Type::GenericInstance(base, inner) => match &**base {
                        syntax::Type::Struct(name, _) | syntax::Type::Enum(name, _) => {
                            format!("{name}_{}", self.type_args_name(inner)?)
                        }
                        _ => self.lower_type_str(a)?,
                    },
                    _ => self.lower_type_str(a)?,
                };
                Ok(lowered
                    .replace("::", "_")
                    .replace("!", "")
                    .replace("<", "_")
                    .replace(">", "_")
                    .replace(" ", "_")
                    .replace(",", "_")
                    .replace("\"", "")
                    .replace("(", "_")
                    .replace(")", "_")
                    .replace(".", "_"))
            })
            .collect::<Result<Vec<_>, LowerError>>()?;
        Ok(names.join("_"))
    }

    pub(crate) fn lower_type(
        &self,
        ty: &syntax::Type,
    ) -> Result<Type<'c>, crate::codegen::lower::LowerError> {
        // A token of `transfer_async` is its tensor: the copy is done when it is made. A token of
        // a lane copy is a number.
        if syntax::types::is_copy_token(ty) {
            return Ok(melior::ir::r#type::IntegerType::new(self.context, 32).into());
        }
        if let Some(inner) = syntax::types::transfer_token_inner(ty) {
            return self.lower_type(inner);
        }
        match ty {
            syntax::Type::Tensor(el_ty, dims, top) => self.lower_tensor_type(el_ty, dims, top),
            syntax::Type::Scalar(el_ty) => self.element_type(el_ty),
            syntax::Type::Ref(inner, _)
            | syntax::Type::Pinned(inner, _)
            | syntax::Type::Verified(inner)
            | syntax::Type::Distinct(inner)
            | syntax::Type::DisjointRanges(inner) => self.lower_type(inner),
            syntax::Type::Borrow { inner, .. } | syntax::Type::Pointer(inner, _, _) => {
                // A raw pointer's placement is a fact for the type checker, not for the C ABI:
                // a C function takes one pointer type whatever memory it addresses, so the
                // placement is erased here and the pointer is a plain `!llvm.ptr`.
                let mem: Option<&syntax::MemorySpace> = match ty {
                    syntax::Type::Borrow { mem_space, .. } => mem_space.as_ref(),
                    syntax::Type::Pointer(..) => None,
                    _ => unreachable!(),
                };
                // A raw pointer is a pointer, whatever it points at. Only a borrow of a tensor is
                // the cell that holds the tensor's descriptor.
                let is_pointer = matches!(ty, syntax::Type::Pointer(..));
                // The pointee is lowered only to find a tensor. A struct or an enum is not one,
                // and lowering it can come back here: `Vec<Value>` in `Value` holds a
                // `*mut Value`.
                let nominal = matches!(
                    &**inner,
                    syntax::Type::Struct(..)
                        | syntax::Type::Enum(..)
                        | syntax::Type::GenericInstance(..)
                );
                let pointee = if is_pointer || nominal {
                    None
                } else {
                    Some(self.lower_type(inner)?)
                };
                if let Some(tensor) = pointee.filter(|t| t.is_mem_ref()) {
                    // A borrowed tensor is the slot holding its descriptor, and every tensor
                    // this backend allocates is dynamically shaped. Naming the static shape
                    // here left the call site casting between two memref element types, which
                    // `memref.cast` cannot do (Vx#417).
                    return Ok(
                        MemRefType::new(memref_without_extents(tensor), &[], None, None).into(),
                    );
                }
                // A space with no honest target mapping (an undeclared custom space, or one
                // whose declaration gives no `scope:`) is an error, not a silent fallback --
                // the old code answered "4", NVPTX read-only constant memory (#258).
                let addr_space = match mem {
                    None => crate::arch::AddressSpace::Host,
                    Some(m) => crate::arch::declared_address_space(m, self.memories.get(m))
                        .ok_or_else(|| LowerError::from(unmappable_space_message(m)))?,
                };
                // Placement is erased into the C ABI, so no `arch:` is in hand here: `None`
                // means nothing was declared, not a target this compiler does not know.
                let space = crate::arch::address_space_for_arch(None, addr_space);
                Ok(melior::dialect::llvm::r#type::pointer(
                    self.context,
                    space as u32,
                ))
            }
            syntax::Type::Struct(name, _) => {
                syntax::types::assert_no_type_args_in_name(name);
                if let Some(enum_def) = self.enums.get(name) {
                    // An enum with a payload is a `{tag, payload}`. Any other enum is its tag.
                    if enum_has_payload(enum_def) {
                        return self.generic_enum_type(name, enum_def);
                    }
                    return Ok(self.i32_ty);
                }
                if let Some(decl) = self.structs.get(name).cloned() {
                    let fields = decl
                        .fields
                        .iter()
                        .map(|(_, ty)| self.field_type(ty))
                        .collect::<Result<Vec<_>, _>>()?;
                    self.named_struct(name, &fields)
                } else if syntax::is_void_ty(ty) {
                    Ok(self.none_ty)
                } else {
                    Ok(self.struct_named(name))
                }
            }
            syntax::Type::GenericInstance(base, args) => {
                let syntax::Type::Struct(name, _) = &**base else {
                    return Err(LowerError::from(
                        "internal: generic-instance base is not a struct".to_string(),
                    ));
                };
                if let Some(decl) = self.structs.get(name).cloned() {
                    let mut mapping: std::collections::HashMap<
                        crate::symbol::Symbol,
                        syntax::Type,
                    > = std::collections::HashMap::new();
                    for (i, param) in decl.generics.iter().enumerate() {
                        if i >= args.len() {
                            return Err(LowerError::from(format!(
                                "generic type `{}` expects {} type argument(s), got {}",
                                name,
                                decl.generics.len(),
                                args.len()
                            )));
                        }
                        mapping.insert(param.name().into(), args[i].clone());
                    }
                    let fields = decl
                        .fields
                        .iter()
                        .map(|(_, ty)| self.field_type(&ty.substitute(&mapping)))
                        .collect::<Result<Vec<_>, _>>()?;
                    let args_str = self.type_args_name(args)?;
                    self.named_struct(&format!("{name}_{args_str}"), &fields)
                } else if let Some(enum_def) = self.enums.get(name).cloned() {
                    // As for an enum that is not generic: with no payload, it is its tag.
                    if !enum_has_payload(&enum_def) {
                        return Ok(self.i32_ty);
                    }
                    let ty_arg = args.first().ok_or_else(|| {
                        LowerError::from(format!(
                            "generic enum `{}` used with no type argument",
                            name
                        ))
                    })?;
                    // Every parameter the declaration names, paired with the argument
                    // in the same position. Binding only a parameter literally called
                    // `T` left `Pair<T, E>`'s second one generic, and the payload of
                    // whichever variant carried it reached codegen unsubstituted.
                    let mut mapping: std::collections::HashMap<
                        crate::symbol::Symbol,
                        syntax::Type,
                    > = std::collections::HashMap::new();
                    match self.enum_generics.get(name) {
                        Some(params) if !params.is_empty() => {
                            for (p, a) in params.iter().zip(args.iter()) {
                                mapping.insert(p.clone(), a.clone());
                            }
                        }
                        // A declaration this generator never saw: the old guess is
                        // still better than nothing for the common one-parameter enum.
                        _ => {
                            mapping.insert("T".into(), ty_arg.clone());
                        }
                    }
                    let args_str = self.type_args_name(args)?;
                    let payload = self.enum_payload_layout(&enum_def, Some(&mapping))?;
                    let tag_layout =
                        crate::layout::enum_tag_layout(&payload.variants).ok_or_else(|| {
                            LowerError::from(format!(
                                "generic enum `{name}` has an unsupported payload layout"
                            ))
                        })?;
                    // `&T` and `*mut T` have the same name here, but only an `Option` of
                    // the first has no tag. So an enum with a shared tag gets a name of its own.
                    let struct_name = match &tag_layout {
                        crate::layout::EnumTagLayout::Niche { .. } => {
                            format!("{name}_{args_str}_nonnull")
                        }
                        crate::layout::EnumTagLayout::Explicit { .. } => {
                            format!("{name}_{args_str}")
                        }
                    };
                    self.record_enum_payload_layout(&struct_name, &payload);
                    self.enum_struct_type(&struct_name, &payload.slots, tag_layout)
                } else {
                    Err(LowerError::from(format!(
                        "generic struct or enum `{}` not found during codegen",
                        name
                    )))
                }
            }
            syntax::Type::Generic(_, _) => Err(LowerError::from(format!(
                "internal: generic type reached codegen (should have been monomorphized): {:?}",
                ty
            ))),
            syntax::Type::Simd(el_ty, n) => {
                let element = self.element_type(el_ty)?;
                let shape = [*n as i64];
                Ok(unsafe {
                    Type::from_raw(mlir_sys::mlirVectorTypeGet(
                        1,
                        shape.as_ptr(),
                        element.to_raw(),
                    ))
                })
            }
            syntax::Type::Enum(name, _) => {
                syntax::types::assert_no_type_args_in_name(name);
                if let Some(enum_def) = self.enums.get(name) {
                    // As for a struct-spelled enum above.
                    if enum_has_payload(enum_def) {
                        return self.generic_enum_type(name, enum_def);
                    }
                }
                Ok(self.i32_ty)
            }
            syntax::Type::Function(..) => Ok(self.ptr_ty),
            syntax::Type::Closure(_, _) => Ok(melior::dialect::llvm::r#type::r#struct(
                self.context,
                &[self.ptr_ty, self.ptr_ty],
                false,
            )),
            syntax::Type::Module(..) => Ok(self.none_ty),
            syntax::Type::Const(expr) => Err(LowerError::from(format!(
                "cannot lower a const generic argument to an MLIR type: {:?}",
                expr
            ))),
            syntax::Type::Unknown => Err(LowerError::from(
                "internal: a value whose type the checker did not infer reached codegen"
                    .to_string(),
            )),
        }
    }

    /// A type argument as text, for the name of a generic struct: `type_args_name` joins these.
    fn lower_type_str(
        &self,
        ty: &syntax::Type,
    ) -> Result<String, crate::codegen::lower::LowerError> {
        if let syntax::Type::Function(..) = ty {
            return Ok("!llvm.ptr".to_string());
        }
        if let syntax::Type::Const(expr) = ty {
            if let syntax::Expr::Number(n) = &**expr {
                return Ok(n.value.to_string());
            } else if let syntax::Expr::StringLiteral(s) = &**expr {
                return Ok(s.value.to_string());
            } else if let Some(value) = crate::syntax::types::const_value_text(expr) {
                // `8 / 2` and `4` are one type, so they get one name.
                return Ok(value);
            } else if let Some(key) = crate::syntax::identity::const_key(expr) {
                // Without the places in the source, so `N + 1` written twice is one name.
                return Ok(key
                    .chars()
                    .map(|c| if c.is_alphanumeric() { c } else { '_' })
                    .collect());
            } else {
                return Ok(format!("{:?}", expr)
                    .replace(" ", "_")
                    .replace("\"", "")
                    .replace("(", "_")
                    .replace(")", "_"));
            }
        }
        let t = self.lower_type(ty)?;
        Ok(t.to_string())
    }

    /// Lowers a Vx `Tensor(ElementType, dims, topology)` to an MLIR `memref<...>` type.
    fn lower_tensor_type(
        &self,
        el_ty: &ElementType,
        dims: &[syntax::Dim],
        top: &Option<syntax::Placement>,
    ) -> Result<Type<'c>, crate::codegen::lower::LowerError> {
        let element = self.element_type(el_ty)?;

        // Rank is the list's length: `Tensor<f32, []>` is `memref<f32>`, and a `?` dimension
        // is a `?` in the memref, so a rank-1 dynamic tensor is `memref<?xf32>` and not the
        // rank 2 every run-time shape used to be assumed to have (Vx#404).
        let shape = dims
            .iter()
            .map(|dim| match dim {
                syntax::Dim::Static(syntax::Expr::Number(NumberExpr { value, .. })) => value
                    .parse::<f64>()
                    .map(|n| n as i64)
                    .map_err(|_| LowerError::from(format!("a tensor extent of {value}"))),
                _ => Ok(i64::MIN),
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Address space follows the topology's default memory space (single source of truth
        // in `arch`), so on-`Topology` and in-`MemorySpace` values of one buffer agree. A
        // topology whose memory has no honest target mapping is an error rather than a silent
        // fallback to constant memory (#258).
        let addr_space = match top.as_ref() {
            None => crate::arch::AddressSpace::Host,
            Some(p) => {
                crate::arch::topology_address_space(&p.topology, &self.memories, &self.topologies)
                    .ok_or_else(|| {
                    LowerError::from(format!(
                    "topology '{}' has no memory space that maps to this target's address spaces; \
                     declare its memory with a `scope:` (device/sm/cta/thread)",
                    p.topology.display_name()
                ))
                })?
            }
        };

        let space = (addr_space != crate::arch::AddressSpace::Host).then(|| {
            // The target is the placement's topology: its declared `arch:` when it has one.
            // Only a declared topology can have one, so a built-in placement names no target
            // and keeps today's numbering.
            let arch: Option<&str> = match top.as_ref() {
                Some(p) => match &p.topology {
                    syntax::Topology::Custom(name, _) => self
                        .topologies
                        .get(name)
                        .and_then(|d| d.arch.as_ref())
                        .map(|a| a.as_ref()),
                    _ => None,
                },
                None => None,
            };
            let number = crate::arch::address_space_for_arch(arch, addr_space);
            melior::ir::attribute::IntegerAttribute::new(self.i64_ty, number.into()).into()
        });
        Ok(MemRefType::new(element, &shape, None, space).into())
    }

    /// The MLIR type of a tensor's element or of a number, such as `f32` or `i1`.
    fn element_type(&self, el_ty: &ElementType) -> Result<Type<'c>, LowerError> {
        Ok(scalar_type(self.context, element_scalar(el_ty)?))
    }

    /// The MLIR type of a tensor element that a transfer or a `raw::` primitive can move: an
    /// integer of 8 to 64 bits, `f16`, `bf16`, `f32` or `f64`. `None` for any other element.
    pub(crate) fn movable_element_type(&self, el_ty: &ElementType) -> Option<Type<'c>> {
        let int = |bits| Some(melior::ir::r#type::IntegerType::new(self.context, bits).into());
        match el_ty {
            ElementType::F16 => Some(self.f16_ty),
            ElementType::F32 => Some(self.f32_ty),
            ElementType::F64 => Some(self.f64_ty),
            ElementType::BF16 => Some(self.bf16_ty),
            ElementType::I8 | ElementType::U8 => int(8),
            ElementType::I16 | ElementType::U16 => int(16),
            ElementType::I32 | ElementType::U32 => Some(self.i32_ty),
            ElementType::I64 | ElementType::U64 | ElementType::USize => Some(self.i64_ty),
            _ => None,
        }
    }

    /// The type of a `const` table, `memref<64xf64>`.
    pub(crate) fn table_type(
        &self,
        table: &crate::registry::ConstTable,
    ) -> Result<Type<'c>, LowerError> {
        let element = self.element_type(&table.elem)?;
        Ok(MemRefType::new(element, &[table.len as i64], None, None).into())
    }

    pub fn infer_ast_type(&self, expr: &Expr) -> Option<syntax::Type> {
        let mut locals = Vec::new();
        self.infer_ast_type_in(expr, &mut locals)
    }

    pub(crate) fn infer_match_arm_ast_type(
        &self,
        arm: &syntax::MatchArm,
        scrutinee: Option<&syntax::Type>,
        binds_references: bool,
    ) -> Option<syntax::Type> {
        let mut locals = Vec::new();
        self.infer_bind_pattern_ast(&arm.pattern, scrutinee, binds_references, &mut locals);
        self.infer_ast_block_in(&arm.body, &mut locals)
    }

    fn infer_bind_ast_stmts(&self, stmts: &[syntax::Statement], locals: &mut AstLocals) {
        for stmt in stmts {
            if let syntax::Statement::LetDecl(l) = stmt {
                let ty = l
                    .ty_ann
                    .clone()
                    .or_else(|| self.infer_ast_type_in(&l.expr, locals));
                locals.push((l.name.clone(), l.local, ty));
            }
        }
    }

    fn infer_ast_tail_in(
        &self,
        stmts: &[syntax::Statement],
        ret: Option<&Expr>,
        locals: &mut AstLocals,
    ) -> Option<syntax::Type> {
        let ret = ret?;
        let mark = locals.len();
        self.infer_bind_ast_stmts(stmts, locals);
        let ty = self.infer_ast_type_in(ret, locals);
        locals.truncate(mark);
        ty
    }

    fn infer_ast_block_in(
        &self,
        stmts: &[syntax::Statement],
        locals: &mut AstLocals,
    ) -> Option<syntax::Type> {
        let (last, prefix) = stmts.split_last()?;
        let syntax::Statement::ExprStmt(e) = last else {
            return None;
        };
        if e.has_semi {
            return None;
        }
        self.infer_ast_tail_in(prefix, Some(&e.expr), locals)
    }

    fn infer_bind_pattern_ast(
        &self,
        pattern: &syntax::Pattern,
        scrutinee: Option<&syntax::Type>,
        binds_references: bool,
        locals: &mut AstLocals,
    ) {
        match pattern {
            syntax::Pattern::Wildcard
            | syntax::Pattern::Literal(_)
            | syntax::Pattern::EnumVariant { payload: None, .. } => {}
            syntax::Pattern::Identifier(n, local) => {
                locals.push((n.clone(), *local, scrutinee.cloned()));
            }
            syntax::Pattern::EnumVariant {
                enum_name: en,
                type_args,
                variant_name: vn,
                payload: Some(pats),
            } => {
                for (position, pat) in pats.iter().enumerate() {
                    let syntax::Pattern::Identifier(n, local) = pat else {
                        push_unknown_pattern_ast(pat, locals);
                        continue;
                    };
                    let ty = match scrutinee {
                        // A `match` through a reference binds a reference to the payload.
                        Some(syntax::Type::Borrow {
                            inner,
                            mem_space,
                            is_mut,
                            region_id,
                        }) if binds_references => {
                            crate::codegen::lower::expr::variant_payload_type(
                                self,
                                en,
                                type_args.as_deref(),
                                vn,
                                position,
                                Some(inner),
                            )
                            .map(|payload| syntax::Type::Borrow {
                                inner: Box::new(payload),
                                mem_space: mem_space.clone(),
                                is_mut: *is_mut,
                                region_id: *region_id,
                            })
                        }
                        _ => crate::codegen::lower::expr::variant_payload_type(
                            self,
                            en,
                            type_args.as_deref(),
                            vn,
                            position,
                            scrutinee,
                        ),
                    };
                    locals.push((n.clone(), *local, ty));
                }
            }
        }
    }

    fn infer_ast_type_in(&self, expr: &Expr, locals: &mut AstLocals) -> Option<syntax::Type> {
        match expr {
            Expr::StringLiteral(_) => Some(syntax::Type::Pointer(
                Box::new(syntax::Type::Scalar(syntax::ElementType::I8)),
                None,
                false,
            )),
            Expr::IndexAccess(ix) => {
                let mut base = self.infer_ast_type_in(&ix.base, locals)?;
                if let syntax::Type::Borrow { inner, .. } | syntax::Type::Ref(inner, _) = base {
                    base = *inner;
                }
                match base {
                    syntax::Type::Pointer(inner, ..) => Some(*inner),
                    syntax::Type::Tensor(el, dims, place) if dims.len() > 1 => {
                        Some(syntax::Type::Tensor(el, dims[1..].to_vec(), place))
                    }
                    syntax::Type::Tensor(el, dims, _) if dims.len() == 1 => {
                        Some(syntax::Type::Scalar(el))
                    }
                    _ => None,
                }
            }
            // A cast's value has the target type by definition (`my_closure as ||->i32`), and the
            // indirect-call path needs it in `ast_env` to rebuild the callee signature.
            Expr::AsCast(c) => Some(c.target_ty.clone()),
            // An `unsafe { .. }` block has the type of its tail expression. Without this arm an
            // unannotated `let` over one records nothing in `ast_env`, so every consumer is blind
            // to a type the checker already computed -- and a redundant annotation then decides
            // which code is generated. The flat path's inference already sees through it.
            Expr::UnsafeBlock(u) => self.infer_ast_tail_in(&u.stmts, u.ret.as_deref(), locals),
            Expr::ComptimeBlock(cb) => self.infer_ast_tail_in(&cb.stmts, cb.ret.as_deref(), locals),
            // A `spawn` block that gives a value has the type of its tail expression too.
            Expr::SpawnOn(s) => self.infer_ast_tail_in(&s.stmts, s.ret.as_deref(), locals),
            // An `if` that gives a value has the type of its `then` branch, or its `else` branch
            // when the `then` branch yields none.
            Expr::If(i) => self
                .infer_ast_block_in(&i.then_block, locals)
                .or_else(|| self.infer_ast_block_in(i.else_block.as_deref()?, locals)),
            // A bare array literal is a rank-1 tensor of scalar elements, and a nested
            // initializer list has one dimension per level. The checker types both as
            // `Tensor`, so recovering that here lets an arm or an unannotated binding name
            // the type its value has.
            Expr::Array(arr) => {
                let first = arr.initializer_values().first().copied()?;
                let syntax::Type::Scalar(elem) = self.infer_ast_type_in(first, locals)? else {
                    return None;
                };
                let shape = arr
                    .initializer_shape()
                    .unwrap_or_else(|| vec![arr.elements.len()]);
                let dims: Vec<syntax::Dim> = shape
                    .into_iter()
                    .map(|n| {
                        syntax::Dim::Static(Expr::Number(syntax::NumberExpr {
                            written: None,
                            value: n.to_string().into(),
                            ty: Some(syntax::ElementType::I32),
                            span: syntax::Span::default(),
                        }))
                    })
                    .collect();
                Some(syntax::Type::Tensor(elem, dims, None))
            }
            // A `match` that gives a value has the type of an arm's last expression.
            Expr::Match(m) => {
                let scrutinee = self.infer_ast_type_in(&m.expr, locals);
                for arm in &m.arms {
                    let mark = locals.len();
                    self.infer_bind_pattern_ast(
                        &arm.pattern,
                        scrutinee.as_ref(),
                        m.binds_references,
                        locals,
                    );
                    let ty = self.infer_ast_block_in(&arm.body, locals);
                    locals.truncate(mark);
                    if ty.is_some() {
                        return ty;
                    }
                }
                None
            }
            Expr::BinaryOp(b) if b.op == syntax::expr::BinaryOp::MatMul => {
                let syntax::Type::Tensor(elem, ls, place) =
                    self.infer_ast_type_in(&b.lhs, locals)?
                else {
                    return None;
                };
                let syntax::Type::Tensor(_, rs, _) = self.infer_ast_type_in(&b.rhs, locals)? else {
                    return None;
                };
                if ls.len() == 2 && rs.len() == 2 {
                    Some(syntax::Type::Tensor(
                        elem,
                        vec![ls[0].clone(), rs[1].clone()],
                        place,
                    ))
                } else {
                    None
                }
            }
            Expr::BinaryOp(b) => {
                let l = self.infer_ast_type_in(&b.lhs, locals);
                if matches!(l, Some(syntax::Type::Tensor(..) | syntax::Type::Simd(..))) {
                    return l;
                }
                let r = self.infer_ast_type_in(&b.rhs, locals);
                if matches!(r, Some(syntax::Type::Tensor(..) | syntax::Type::Simd(..))) {
                    return r;
                }
                l.or_else(|| b.operand_ty.clone().map(syntax::Type::Scalar))
            }
            Expr::UnaryOp(u) => self.infer_ast_type_in(&u.expr, locals),
            Expr::RelationalOp(_) | Expr::LogicalOp(_) => {
                Some(syntax::Type::Scalar(syntax::ElementType::Bool))
            }
            Expr::Topology(_) => Some(syntax::Type::Scalar(syntax::ElementType::I32)),
            // A number has the type the checker gave it.
            Expr::Number(n) => n.ty.clone().map(syntax::Type::Scalar),
            // `let p = &mut x` binds a reference. Recording that is what tells a later read of
            // `p` to hand the reference back rather than load through it; an unannotated binding
            // recorded nothing, so the read could not tell `p` from a scalar local of its own.
            Expr::Borrow(b) => Some(syntax::Type::Borrow {
                inner: Box::new(self.infer_ast_type_in(&b.expr, locals)?),
                mem_space: None,
                is_mut: b.is_mut,
                region_id: syntax::REGION_UNSET as usize,
            }),
            // Only a literal of a struct with no type parameters has a type here. With
            // `s.ty()` for a generic one, a `let` of a tuple such as `(out, 1)` would keep
            // its parts in memory.
            Expr::StructInit(s) => self
                .structs
                .get(&s.name)
                .filter(|decl| decl.generics.is_empty())
                .map(|_| syntax::Type::Struct(s.name.clone(), s.type_id)),
            // A variant has the type the checker gives it. Without this, a `match &h` on an
            // unannotated `let h = Holder::Full(..)` could not find the enum behind `&h`.
            Expr::EnumVariant(e) => {
                let base = e.enum_name.as_ref();
                if !self.enums.contains_key(base) {
                    return None;
                }
                Some(match e.type_args.as_deref() {
                    Some(args) if !args.is_empty() => syntax::Type::GenericInstance(
                        Box::new(syntax::Type::Struct(base.into(), None)),
                        args.to_vec(),
                    ),
                    // `Maybe::Some(5)` does not write `T`, so its type is not known here.
                    _ if self.enum_generics.get(base).is_some_and(|g| !g.is_empty()) => {
                        return None;
                    }
                    _ => syntax::Type::Enum(base.into(), None),
                })
            }
            // The parser reads `true` and `false` as names, and the lowering makes each an `i1`.
            Expr::Identifier(id) if matches!(id.name.as_ref(), "true" | "false") => {
                Some(syntax::Type::Scalar(syntax::ElementType::Bool))
            }
            Expr::Identifier(id) => {
                let declared_here = locals.iter().rev().find(|(n, l, _)| match id.local {
                    Some(local) => *l == Some(local),
                    None => n == &id.name,
                });
                if let Some((_, _, ty)) = declared_here {
                    return ty.clone();
                }
                self.ast_type_of(id).cloned().or_else(|| {
                    // A bare function name used as a *value* (`let f = probe`) is a function pointer;
                    // recover its signature from the function registry so a later indirect call `f(..)`
                    // can build the callee type (#268). The frontend already types this via `self.lookup`;
                    // this is the codegen counterpart, keeping `ast_env` populated so `lower/expr.rs`'s
                    // indirect-call path does not hit "Missing signature for function pointer".
                    self.syntax_functions
                        .get(&id.name)
                        .map(|f| {
                            syntax::Type::Function(
                                f.params.iter().map(|(_, t)| t.clone()).collect(),
                                Box::new(f.return_type.clone()),
                                f.is_unsafe,
                            )
                        })
                        .or_else(|| self.extern_types.get(&id.name).cloned())
                })
            }
            Expr::MemberAccess(ma) => {
                // A `let` of a tuple with no type written records no type here, but the checker
                // put the type of the struct on the field read.
                let mut base_ty = self
                    .infer_ast_type_in(&ma.base, locals)
                    .or_else(|| ma.struct_ty.clone())?;
                if let syntax::Type::Borrow { inner, .. } = base_ty {
                    base_ty = *inner;
                }
                let mut generic_args = None;
                if let syntax::Type::GenericInstance(inner, args) = base_ty {
                    base_ty = *inner;
                    generic_args = Some(args);
                }
                if let syntax::Type::Struct(s_name, _) = base_ty {
                    if let Some(decl) = self.structs.get(&s_name) {
                        for (n, t) in &decl.fields {
                            if n == &ma.member {
                                let mut resolved_ty = t.clone();
                                if let Some(args) = generic_args {
                                    let mut mapping: std::collections::HashMap<
                                        crate::symbol::Symbol,
                                        syntax::Type,
                                    > = std::collections::HashMap::new();
                                    for (i, param) in decl.generics.iter().enumerate() {
                                        if i < args.len() {
                                            mapping.insert(param.name().into(), args[i].clone());
                                        }
                                    }
                                    resolved_ty = resolved_ty.substitute(&mapping);
                                }
                                return Some(resolved_ty);
                            }
                        }
                    }
                }
                None
            }
            Expr::FunctionCall(fc) => {
                let name = fc.name.to_string();
                // `Tensor<T>([d0, d1, ...])` constructor: recover the static shape so slice
                // indexing / vectorized reductions know the tile dims (mirrors sema in hir/expr).
                // The newer spelling writes the whole type, placement included, so there is
                // nothing to recover -- hand it back as written.
                if matches!(
                    name.as_str(),
                    "Tensor::new" | "Tensor::uninit" | "Tensor::fill"
                ) {
                    return fc.type_args.as_ref().and_then(|a| a.first()).cloned();
                }
                if name.starts_with("Tensor")
                    && !name.contains("::")
                    && !name.contains('$')
                    && !name.contains("__")
                {
                    let el_ty = match fc.type_args.as_ref().and_then(|a| a.first()) {
                        Some(syntax::Type::Scalar(el)) => el.clone(),
                        _ => syntax::ElementType::F32,
                    };
                    let dims = match fc.args.first() {
                        Some(Expr::Array(arr)) => match arr.initializer_shape() {
                            // Initializer list `Tensor<T>([[..],[..]])`: shape from the nesting.
                            Some(shape) => shape
                                .into_iter()
                                .map(|n| {
                                    Expr::Number(syntax::NumberExpr {
                                        written: None,
                                        value: n.to_string().into(),
                                        ty: Some(syntax::ElementType::I32),
                                        span: syntax::Span::default(),
                                    })
                                })
                                .collect(),
                            None => arr.elements.clone(),
                        },
                        _ => fc.args.clone(),
                    };
                    let dims = dims.into_iter().map(syntax::Dim::Static).collect();
                    return Some(syntax::Type::Tensor(el_ty, dims, None));
                }
                // `tensor_view_1d(p, len)` or `tensor_view_2d(p, rows, cols)` over literal
                // extents is a statically shaped view, which is how the checker types it.
                // Recovering it here is what keeps an unannotated binding and a redundantly
                // annotated one generating the same code; run-time extents stay unshaped, as
                // they are for the checker too.
                let view_rank = crate::syntax::expr::tensor_view_rank(&name);
                if let Some(rank) = view_rank.filter(|r| fc.args.len() == r + 1) {
                    let dims: Vec<Expr> = fc.args[1..rank + 1]
                        .iter()
                        .filter(|a| matches!(a, Expr::Number(_)))
                        .cloned()
                        .collect();
                    if dims.len() == rank {
                        let el_ty = match self.infer_ast_type_in(&fc.args[0], locals) {
                            Some(syntax::Type::Pointer(inner, _, _)) => match *inner {
                                syntax::Type::Scalar(e) => Some(e),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(el_ty) = el_ty {
                            let dims = dims.into_iter().map(syntax::Dim::Static).collect();
                            return Some(syntax::Type::Tensor(el_ty, dims, None));
                        }
                    }
                }
                if let Some((elem, lanes, _)) = crate::syntax::expr::builtin_splat_call(
                    fc,
                    self.functions.contains_key("splat"),
                ) {
                    return Some(syntax::Type::Simd(elem.clone(), lanes));
                }
                self.syntax_functions
                    .get(&fc.name)
                    .map(|decl| decl.return_type.clone())
                    .or_else(|| match self.extern_types.get(&fc.name) {
                        Some(syntax::Type::Function(_, ret, _)) => Some(ret.as_ref().clone()),
                        _ => None,
                    })
            }
            // `transfer(x, space)` relocates x but preserves its shape, so a slice of a
            // transferred tensor (`q[i]` inside a spawn) can still recover its static dims.
            // The transfer of a tensor, owned or borrowed, is a new tensor in `space`.
            Expr::Transfer(e) => match self.infer_ast_type_in(&e.expr, locals)? {
                syntax::Type::Borrow { inner, .. } => match *inner {
                    syntax::Type::Tensor(el, dims, _) => Some(syntax::Type::Tensor(
                        el,
                        dims,
                        Some(syntax::Placement::at(e.space.clone())),
                    )),
                    _ => None,
                },
                syntax::Type::Tensor(el, dims, _) => Some(syntax::Type::Tensor(
                    el,
                    dims,
                    Some(syntax::Placement::at(e.space.clone())),
                )),
                other => Some(other),
            },
            Expr::Dereference(d) => match self.infer_ast_type_in(&d.expr, locals)? {
                syntax::Type::Pointer(inner, ..)
                | syntax::Type::Borrow { inner, .. }
                | syntax::Type::Ref(inner, ..) => Some(*inner),
                _ => None,
            },
            Expr::MethodCall(mc) => {
                let mut base_ty = self.infer_ast_type_in(&mc.base, locals)?;
                if let syntax::Type::Borrow { inner, .. } = base_ty {
                    base_ty = *inner;
                }
                // `t.as_ptr()` on a tensor: a pointer to its elements, in the tensor's memory,
                // as the checker types it.
                if let syntax::Type::Tensor(el, _, place) = &base_ty {
                    if matches!(mc.method_name.as_ref(), "as_ptr" | "as_mut_ptr") {
                        return Some(syntax::Type::Pointer(
                            Box::new(syntax::Type::Scalar(el.clone())),
                            place.clone(),
                            mc.method_name.as_ref() == "as_mut_ptr",
                        ));
                    }
                }
                if let syntax::Type::GenericInstance(inner, _) = base_ty {
                    base_ty = *inner;
                }
                if let syntax::Type::Struct(s_name, _) = base_ty {
                    let mangled = format!("{}_{}", s_name, mc.method_name);
                    self.syntax_functions
                        .get(mangled.as_str())
                        .map(|decl| decl.return_type.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn flatten_indices(
        &mut self,
        expr: &Expr,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Option<(
        Value<'c, 'c>,
        Type<'c>,
        Vec<Value<'c, 'c>>,
        melior::ir::BlockRef<'c, 'c>,
    )> {
        let given = self.place_indices.take();
        self.flatten_indices_given(expr, block, given.as_deref())
    }

    /// The indices of `t[i][j]` as `index` values, left to right.
    pub fn index_values(
        &mut self,
        expr: &Expr,
        mut block: melior::ir::BlockRef<'c, 'c>,
    ) -> Option<(Vec<Value<'c, 'c>>, melior::ir::BlockRef<'c, 'c>)> {
        let mut exprs = Vec::new();
        let mut place = expr;
        while let Expr::IndexAccess(ix) = place {
            exprs.push(ix.index.as_ref());
            place = &ix.base;
        }
        let mut values = Vec::with_capacity(exprs.len());
        for idx in exprs.into_iter().rev() {
            let (v, b) = self.index_value(idx, block)?;
            values.push(v);
            block = b;
        }
        Some((values, block))
    }

    /// The operation that turns the integer value of `expr` into an `index`, from its Vx type.
    pub fn index_cast_of(&self, expr: &Expr) -> &'static str {
        match self.infer_ast_type(expr) {
            Some(syntax::Type::Scalar(e)) => crate::mlir_ty::index_cast_op(&e),
            _ => "arith.index_cast",
        }
    }

    fn index_value(
        &mut self,
        idx: &Expr,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Option<(Value<'c, 'c>, melior::ir::BlockRef<'c, 'c>)> {
        // The index is a value even when the element is wanted as a place: `&a[*i]`.
        let prev_lvalue = std::mem::replace(&mut self.is_lvalue_context, false);
        let lowered = self.generate_expr(idx, block);
        self.is_lvalue_context = prev_lvalue;
        let (idx_val, _, block) = lowered.ok()?;

        let actual_idx = if !idx_val.r#type().is_index() {
            let cast_op =
                melior::ir::operation::OperationBuilder::new(self.index_cast_of(idx), self.loc())
                    .add_operands(&[idx_val])
                    .add_results(&[self.index_ty])
                    .build()
                    .ok()?;
            block.append_operation(cast_op).result(0).ok()?.into()
        } else {
            idx_val
        };
        Some((actual_idx, block))
    }

    fn flatten_indices_given(
        &mut self,
        expr: &Expr,
        block: melior::ir::BlockRef<'c, 'c>,
        given: Option<&[Value<'c, 'c>]>,
    ) -> Option<(
        Value<'c, 'c>,
        Type<'c>,
        Vec<Value<'c, 'c>>,
        melior::ir::BlockRef<'c, 'c>,
    )> {
        match expr {
            Expr::IndexAccess(syntax::IndexAccessExpr {
                base,
                index: idx,
                span: _,
            }) => {
                let (base_val, base_ty, mut indices, block) =
                    self.flatten_indices_given(base, block, given)?;
                let (actual_idx, block) = match given.and_then(|g| g.get(indices.len())) {
                    Some(v) => (*v, block),
                    None => self.index_value(idx, block)?,
                };
                indices.push(actual_idx);
                Some((base_val, base_ty, indices, block))
            }
            _ => {
                // A raw pointer is indexed through its value, so `&(*p).data[i]` loads `data`
                // even when the element is wanted as a place. So is a tensor field, whose
                // descriptor points at the buffer: `&s.t[1]` loads `s.t`.
                let base_ty = self.infer_ast_type(expr);
                let is_raw_ptr = matches!(base_ty, Some(syntax::Type::Pointer(..)));
                let tensor_field = matches!(expr, Expr::MemberAccess(_))
                    && matches!(base_ty, Some(syntax::Type::Tensor(..)));
                let prev_lvalue = self.is_lvalue_context;
                self.is_lvalue_context &= !is_raw_ptr && !tensor_field;
                let lowered = self.generate_expr(expr, block);
                self.is_lvalue_context = prev_lvalue;
                let (mut val, mut ty, block) = lowered.ok()?;
                // A call that returns `&Tensor` gives the cell that holds the tensor.
                if matches!(expr, Expr::FunctionCall(_) | Expr::MethodCall(_)) {
                    val = crate::codegen::lower::expr::load_tensor_slot(self, &block, val, &mut ty)
                        .ok()?;
                }
                Some((val, ty, Vec::new(), block))
            }
        }
    }
}

/// The diagnostic for a memory space that cannot be mapped to a target address space: an
/// undeclared custom space, or a declaration carrying no `scope:`. Reported instead of silently
/// lowering into NVPTX constant (read-only) memory, which is what every declared space used to
/// get (#258).
fn unmappable_space_message(mem: &syntax::MemorySpace) -> String {
    format!(
        "memory space '{}' has no address space on this target; declare it with a `scope:` \
         (device/sm/cta/thread) so it maps to global/shared/private memory",
        mem.name()
    )
}

/// The rank of a tensor a struct field holds as a descriptor, or `None` for any other type. A
/// reference to a tensor is held as the descriptor too, as on the flat code generator: a pointer
/// to the cell that holds the descriptor would dangle after the function that made the cell
/// returns. Writes through a `&mut` still reach the tensor, because the descriptor points at its
/// data.
pub(crate) fn tensor_field_rank(ty: &syntax::Type) -> Option<usize> {
    match ty {
        syntax::Type::Tensor(_, dims, _) => Some(dims.len()),
        // `Pinned<T, ..>` and `Verified<T>` are a tensor with a claim about it.
        syntax::Type::Pinned(inner, _)
        | syntax::Type::Verified(inner)
        | syntax::Type::Distinct(inner)
        | syntax::Type::DisjointRanges(inner) => tensor_field_rank(inner),
        syntax::Type::Borrow { inner, .. } if matches!(**inner, syntax::Type::Tensor(..)) => {
            tensor_field_rank(inner)
        }
        _ => None,
    }
}

/// The tensor a payload holds, through the wrappers a payload may name. A `&Tensor` is the
/// descriptor of the tensor it borrows, as a struct field is, so a match arm reads its
/// binding back as the tensor itself, not as the cell a borrow of it is.
pub(crate) fn tensor_payload_of(ty: &syntax::Type) -> Option<&syntax::Type> {
    match ty {
        syntax::Type::Tensor(..) => Some(ty),
        syntax::Type::Pinned(inner, _)
        | syntax::Type::Verified(inner)
        | syntax::Type::Distinct(inner)
        | syntax::Type::DisjointRanges(inner) => tensor_payload_of(inner),
        syntax::Type::Borrow { inner, .. } if matches!(**inner, syntax::Type::Tensor(..)) => {
            tensor_payload_of(inner)
        }
        _ => None,
    }
}

/// The MLIR scalar type of an element type, with an error for the ones codegen cannot lower.
fn element_scalar(el_ty: &ElementType) -> Result<ScalarTy, LowerError> {
    if let Some(scalar) = ScalarTy::of(el_ty) {
        return Ok(scalar);
    }
    Err(LowerError::from(match el_ty {
        ElementType::Generic(_) => "internal: generic element type reached codegen \
                                    (monomorphization should have instantiated it)"
            .to_string(),
        _ => "sub-8-bit float element types are capacity/declaration-only; \
              their codegen is not implemented"
            .to_string(),
    }))
}

/// The MLIR type of a scalar.
fn scalar_type(context: &Context, scalar: ScalarTy) -> Type<'_> {
    match scalar {
        ScalarTy::Int(bits) => melior::ir::r#type::IntegerType::new(context, bits).into(),
        ScalarTy::F16 => Type::float16(context),
        ScalarTy::BF16 => Type::bfloat16(context),
        ScalarTy::F32 => Type::float32(context),
        ScalarTy::F64 => Type::float64(context),
        ScalarTy::F8E4M3FN => Type::float8_e4m3fn(context),
        ScalarTy::F8E5M2 => Type::float8_e5m2(context),
        ScalarTy::F4E2M1FN => Type::float4_e2m1fn(context),
        ScalarTy::F8E8M0FNU => Type::float8_e8m0fnu(context),
    }
}

/// Whether some variant of the enum carries a payload, so its values need room for it.
pub(crate) fn enum_has_payload(
    enum_def: &[(crate::symbol::Symbol, Option<Vec<syntax::Type>>)],
) -> bool {
    enum_def
        .iter()
        .any(|(_, p)| p.as_ref().is_some_and(|p| !p.is_empty()))
}

/// `{vx.placed = 500 : i32}`: a placed parameter or result, and the topology the plugin that
/// allocated it frees it on, the number a transfer to that memory carries. On-chip memory, shared
/// or per-thread, is scratch nothing frees: it is `{vx.placed}` with no topology.
pub(crate) fn placed_attr(space: &syntax::MemorySpace, on_chip: bool) -> String {
    if on_chip {
        return "{vx.placed}".to_string();
    }
    format!(
        "{{vx.placed = {} : i32}}",
        crate::arch::memory_space_dispatch_id(space)
    )
}

/// The tensor a value of type `ty` is, seen through `Verified<..>` and `Pinned<..>`, which add a
/// proof or a location to the same buffer: `Some(None)` for host memory, `Some(Some(p))` for one
/// placed by `p`, `None` for a type that is not a tensor. A token of `transfer_async` is its
/// tensor.
pub(crate) fn owned_tensor(ty: &syntax::Type) -> Option<Option<syntax::Placement>> {
    if let Some(inner) = syntax::types::transfer_token_inner(ty) {
        return owned_tensor(inner);
    }
    match ty {
        syntax::Type::Tensor(_, _, placement) => Some(placement.clone()),
        syntax::Type::Verified(inner)
        | syntax::Type::Distinct(inner)
        | syntax::Type::DisjointRanges(inner) => owned_tensor(inner),
        syntax::Type::Pinned(inner, top) => match owned_tensor(inner)? {
            Some(p) => Some(Some(p)),
            None => {
                let p = syntax::Placement::on(top.clone());
                Some((p.space != syntax::MemorySpace::CPUDRAM).then_some(p))
            }
        },
        _ => None,
    }
}

/// The placement written in a tensor type, seen through `Verified<..>` and `Pinned<..>`. Only
/// this one gives the tensor's memref a memory space, which keeps it out of a return slot.
pub(crate) fn written_placement(ty: &syntax::Type) -> Option<&syntax::Placement> {
    match ty {
        syntax::Type::Tensor(_, _, placement) => placement.as_ref(),
        syntax::Type::Verified(inner)
        | syntax::Type::Distinct(inner)
        | syntax::Type::DisjointRanges(inner)
        | syntax::Type::Pinned(inner, _) => written_placement(inner),
        _ => None,
    }
}

/// The type of an `extern` function used as a value: an `unsafe fn`, unless it is declared `safe`.
fn extern_type(ext: &syntax::decl::ExternDecl) -> syntax::Type {
    syntax::Type::Function(
        ext.params.iter().map(|(_, t)| t.clone()).collect(),
        Box::new(ext.return_type.clone()),
        !ext.is_safe,
    )
}

/// Whether a parameter is a pointer into memory other than host memory, such as GPU memory. A
/// memory parameter `in Memory::M` counts too, because a call can bind it to GPU memory. A C
/// function with such a parameter gets `vx.gets_device_pointer`, and on an Apple GPU each call
/// to it waits for the GPU first.
pub(crate) fn gets_device_pointer<'a>(params: impl IntoIterator<Item = &'a syntax::Type>) -> bool {
    params.into_iter().any(|t| {
        matches!(t, syntax::Type::Pointer(_, Some(place), _)
            if place.space != syntax::MemorySpace::CPUDRAM)
    })
}

/// The mark of a parameter or a result of type `ty` of a C function. On x86-64, the C ABI widens a
/// number narrower than 32 bits to 32 bits: a `u8`, `u16` or `bool` with zeros, and an `i8` or
/// `i16` with its sign bit. clang marks such a number `zeroext` or `signext`, and a C function
/// that clang builds reads all 32 bits. `vx-c-abi` removes the marks on a target whose C ABI does
/// not widen.
pub(crate) fn c_widening(ty: &syntax::Type) -> Option<&'static str> {
    use syntax::ElementType::{Bool, I16, I8, U16, U8};
    match ty {
        syntax::Type::Scalar(U8 | U16 | Bool) => Some("llvm.zeroext"),
        syntax::Type::Scalar(I8 | I16) => Some("llvm.signext"),
        _ => None,
    }
}

/// Whether only the file of `func` can call it, so that it gets internal linkage: no other
/// object file can link to it. `main` has no level, and C can call an `extern fn`.
pub(crate) fn is_file_private(func: &syntax::Function) -> bool {
    func.visibility == crate::gid::Visibility::Private
        && !func.exported
        && func.name.as_ref() != "main"
}

/// Whether an address space is on-chip scratch: shared memory or per-thread memory.
pub(crate) fn on_chip(space: Option<crate::arch::AddressSpace>) -> bool {
    matches!(
        space,
        Some(crate::arch::AddressSpace::Workgroup | crate::arch::AddressSpace::Private)
    )
}

#[cfg(test)]
mod tests {
    use super::{
        cell_of, has_default_layout, memref_without_extents, returns_through_slot, scalar_type,
        strided_layout, MeliorGenerator, ScalarTy,
    };
    use melior::dialect::llvm::r#type::r#struct;
    use melior::ir::attribute::IntegerAttribute;
    use melior::ir::r#type::{IntegerType, MemRefType};
    use melior::ir::Type;

    fn context() -> melior::Context {
        let registry = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&registry);
        let context = melior::Context::new();
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        context
    }

    #[test]
    fn only_a_call_written_by_the_program_can_use_an_extern_named_splat() {
        use crate::syntax::{ElementType::U32, Expr, FunctionCallExpr, NumberExpr, Span, Type};

        let context = context();
        let mut gen = MeliorGenerator::new(&context, String::new());
        let vector = Type::Simd(U32, 4);
        let scalar = Type::Scalar(U32);
        let arg = Expr::Number(NumberExpr::new("5".into(), Some(U32), Span::default()));
        let mut call = FunctionCallExpr::new(
            "splat".into(),
            Some(vec![vector.clone()]),
            vec![arg],
            Span::default(),
        );
        assert_eq!(
            gen.infer_ast_type(&Expr::FunctionCall(call.clone())),
            Some(vector.clone())
        );
        gen.functions
            .insert("splat".into(), (gen.i32_ty, vec![gen.i32_ty]));
        gen.extern_types.insert(
            "splat".into(),
            Type::Function(vec![scalar.clone()], Box::new(scalar.clone()), false),
        );
        assert_eq!(
            gen.infer_ast_type(&Expr::FunctionCall(call.clone())),
            Some(scalar)
        );
        call.by_the_compiler = true;
        assert_eq!(gen.infer_ast_type(&Expr::FunctionCall(call)), Some(vector));
    }

    /// A use with no ID names no local, so a use with no ID of a local in scope stops the code
    /// generator. The code generator does not find the local by the name of the use.
    #[test]
    #[should_panic(expected = "the use of `x` has no ID, but a local of that name is in scope")]
    fn a_use_with_no_id_of_a_local_in_scope_stops_the_code_generator() {
        let context = context();
        let mut gen = MeliorGenerator::new(&context, String::new());
        gen.declare_new("x");
        let use_ = crate::syntax::IdentifierExpr::new("x".into(), crate::syntax::Span::default());
        gen.local_of(&use_);
    }

    #[rstest::rstest]
    #[case("scalar", "vector")]
    #[case("vector", "unknown")]
    #[case("unknown", "vector")]
    fn a_vector_on_either_side_of_a_product_gives_its_type(#[case] lhs: &str, #[case] rhs: &str) {
        use crate::syntax::{
            BinaryOp, BinaryOpExpr, ElementType::U32, Expr, IdentifierExpr, Span, Type,
        };

        let context = context();
        let mut gen = MeliorGenerator::new(&context, String::new());
        let vector = Type::Simd(U32, 4);
        let mut locals = std::collections::HashMap::new();
        for (name, ty) in [("vector", vector.clone()), ("scalar", Type::Scalar(U32))] {
            let local = gen.declare_new(name);
            gen.ast_env.insert(local, ty);
            locals.insert(name, local);
        }
        // "unknown" names no local, so its use has no ID.
        let id = |name: &str| {
            let mut use_ = IdentifierExpr::new(name.into(), Span::default());
            use_.local = locals.get(name).copied();
            Box::new(Expr::Identifier(use_))
        };
        let mut product = BinaryOpExpr::new(id(lhs), BinaryOp::Mul, id(rhs), Span::default());
        product.operand_ty = Some(U32);
        assert_eq!(gen.infer_ast_type(&Expr::BinaryOp(product)), Some(vector));
    }

    /// Each scalar type that the generator builds is the type that MLIR reads from its spelling.
    #[test]
    fn a_built_scalar_type_is_the_type_its_spelling_names() {
        let context = context();
        let ints = [1, 4, 8, 16, 32, 64, 128, 256].map(ScalarTy::Int);
        let floats = [
            ScalarTy::F16,
            ScalarTy::BF16,
            ScalarTy::F32,
            ScalarTy::F64,
            ScalarTy::F8E4M3FN,
            ScalarTy::F8E5M2,
            ScalarTy::F4E2M1FN,
            ScalarTy::F8E8M0FNU,
        ];
        for scalar in ints.into_iter().chain(floats) {
            let parsed = Type::parse(&context, scalar.spelling()).unwrap();
            assert_eq!(scalar_type(&context, scalar), parsed, "{scalar:?}");
        }
    }

    /// `memref<4xf32>` has the default layout. `memref<4xf32, strided<[1]>>` has a layout of its
    /// own, although that layout leaves each index as it is.
    #[test]
    fn a_strided_layout_is_not_the_default_layout() {
        let context = context();
        let f32_ty = Type::float32(&context);
        let plain: Type = MemRefType::new(f32_ty, &[4], None, None).into();
        let layout = strided_layout(&context, 0, &[1]);
        let strided: Type = MemRefType::new(f32_ty, &[4], Some(layout), None).into();
        assert!(has_default_layout(plain));
        assert!(!has_default_layout(strided));
    }

    /// A memref with the default layout loses its extents. A memref with a layout of its own
    /// keeps them.
    #[test]
    fn only_a_memref_with_the_default_layout_loses_its_extents() {
        let context = context();
        let f32_ty = Type::float32(&context);
        let plain: Type = MemRefType::new(f32_ty, &[4], None, None).into();
        let unknown: Type = MemRefType::new(f32_ty, &[i64::MIN], None, None).into();
        let layout = strided_layout(&context, 0, &[1]);
        let strided: Type = MemRefType::new(f32_ty, &[4], Some(layout), None).into();
        assert_eq!(memref_without_extents(plain), unknown);
        assert_eq!(memref_without_extents(strided), strided);
    }

    /// A function returns a tensor through a buffer that the caller makes only when the caller
    /// knows the size of the tensor and can put the buffer in its own memory.
    #[test]
    fn only_a_tensor_with_known_extents_returns_through_a_slot() {
        let context = context();
        let f32_ty = Type::float32(&context);
        let space = IntegerAttribute::new(IntegerType::new(&context, 64).into(), 1).into();
        let known: Type = MemRefType::new(f32_ty, &[4], None, None).into();
        let unknown: Type = MemRefType::new(f32_ty, &[i64::MIN], None, None).into();
        let spaced: Type = MemRefType::new(f32_ty, &[4], None, Some(space)).into();
        let layout = strided_layout(&context, 0, &[1]);
        let strided: Type = MemRefType::new(f32_ty, &[4], Some(layout), None).into();
        assert!(returns_through_slot(known));
        assert!(!returns_through_slot(unknown));
        assert!(!returns_through_slot(spaced));
        assert!(!returns_through_slot(strided));
        assert!(!returns_through_slot(cell_of(known)));
        assert!(!returns_through_slot(f32_ty));
    }

    /// An enum whose variants carry one kind of payload lowers to a tag and that payload. The tag
    /// is padded to the alignment of the payload.
    #[test]
    fn a_tag_and_one_payload_take_the_size_of_both() {
        let context = context();
        let gen = MeliorGenerator::new(&context, String::new());
        let ty = r#struct(&context, &[gen.i32_ty, gen.i64_ty], false);
        assert_eq!(gen.llvm_type_size_align(ty), Some((16, 8)));
    }

    /// An enum whose variants carry different kinds of payload lowers to a tag and a slot of
    /// bytes, written as an array of its most strictly aligned unit.
    #[test]
    fn a_tag_and_a_byte_slot_take_the_size_of_both() {
        let context = context();
        let gen = MeliorGenerator::new(&context, String::new());
        let ty = r#struct(
            &context,
            &[gen.i32_ty, gen.llvm_array(gen.i64_ty, 2)],
            false,
        );
        assert_eq!(gen.llvm_type_size_align(ty), Some((24, 8)));
    }
}
