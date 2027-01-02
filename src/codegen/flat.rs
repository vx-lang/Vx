//===- flat.rs - Vx Compiler ---------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Flat codegen (#200): lower a function's flat HIR stream (`local_hir_stream`
// + `local_type_stream`, produced by `hir/flatten.rs`) to MLIR, driven by the
// instruction array instead of an AST walk (doc §Phase 7 "O(1) array codegen").
//
// Current subset: scalar arithmetic (params, const, add/sub/mul/div, compare,
// return); intra-function control flow (basic-block markers, (conditional)
// branches, and `alloca`/store/load'd scalar locals — the memory model the flat
// HIR uses so values cross blocks); fixed-arity scalar calls (`func.call`, callee
// via the registry's `fn_sigs`); all-scalar-field structs (`llvm.alloca`/GEP +
// `llvm.load`/`store`); and the tensor surface (`memref` alloc, element + row
// access, sub-views via `reinterpret_cast`, `vector.reduction`, elementwise
// `vector` ops, row `vector.store`, and `vx.transfer`; tensor shapes come from a
// side table the lowerer fills). `emit_function_mlir` emits one
// `func.func` as text (SSA name = producing instruction's register; blocks become
// `^bbN:` labels); `emit_module_mlir` emits a whole program (needed for calls).
// The caller parses + verifies with melior. The AST path stays the oracle: the
// emitter returns `None` for any stream (or module) using opcodes outside this
// subset, so nothing half-lowered is ever emitted.
//
//===----------------------------------------------------------------------===//
use crate::bytecode::{HirInstruction, Opcode, AFFINE_FOR_BRANCHES};
use crate::codegen::element_op::{
    comparison, element_op, ElementOp, NumberKind, Operator, Relation,
};
use crate::decline::{Decline, Lowered};
use crate::gid::TypeId;
use crate::hir::flatten::{ptr_gid, tensor_gid_of, DYN_DIM};
use crate::mlir_ty::{mlir_scalar, FunctionTy, MemrefTy, MlirTy, ScalarTy, VectorTy};
use crate::registry::ImmutableGlobalRegistry;
use crate::syntax::scalar_of;
use crate::syntax::{is_void_ty, Dim, ElementType, Function, Type};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

mod emit;

/// An unsupported construct permits AST fallback. Conflicting layouts stop compilation.
#[derive(Debug)]
pub enum ModuleEmitError {
    Declined(Decline),
    ConflictingLayouts {
        first: Box<crate::layout::GeneratedAggregateLayout>,
        second: Box<crate::layout::GeneratedAggregateLayout>,
    },
    RegistryLayoutConflict {
        registry: Box<crate::registry::TypeDefinition>,
        generated: Box<crate::layout::GeneratedAggregateLayout>,
    },
}

impl From<Decline> for ModuleEmitError {
    fn from(why: Decline) -> Self {
        Self::Declined(why)
    }
}

impl std::fmt::Display for ModuleEmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Declined(why) => write!(f, "{why}"),
            Self::ConflictingLayouts { first, second } => write!(
                f,
                "Internal compiler error: generated layouts disagree for type {:?}.\n\
                 First layout:\n{first:#?}\nSecond layout:\n{second:#?}",
                first.type_id
            ),
            Self::RegistryLayoutConflict {
                registry,
                generated,
            } => write!(
                f,
                "Internal compiler error: registry and generated layouts disagree for type {:?}.\n\
                 Registry layout:\n{registry:#?}\nGenerated layout:\n{generated:#?}",
                generated.type_id
            ),
        }
    }
}

impl std::error::Error for ModuleEmitError {}

/// The MLIR type string for a scalar element type. Integers are signless (signedness lives in the
/// op, e.g. `divsi`/`divui`); `bool` is `i1`.
/// Format a float so MLIR can parse it back: Rust's `{:?}` prints `0.00001` as `1e-5`,
/// and MLIR needs a decimal point before the exponent (Vx#384). A non-finite value is written
/// as its bit pattern in hex at `bits` width — MLIR does not accept `inf` / `-inf` / `NaN`
/// as float attribute text (Vx#2081).
fn mlir_float_literal(value: f64, elem: &ElementType) -> String {
    if !value.is_finite() {
        // Bit patterns differ by type. f16 and bf16 are both 16 bits, but infinity and NaN
        // use different encodings, so the element type is required (not only the width).
        return match elem {
            ElementType::F16 => {
                let sign = ((value.to_bits() >> 63) as u16) << 15;
                let mag = if value.is_nan() { 0x7E00u16 } else { 0x7C00u16 };
                format!("0x{:04X}", sign | mag)
            }
            ElementType::BF16 => {
                let sign = ((value.to_bits() >> 63) as u16) << 15;
                let mag = if value.is_nan() { 0x7FC0u16 } else { 0x7F80u16 };
                format!("0x{:04X}", sign | mag)
            }
            ElementType::F32 => format!("0x{:08X}", (value as f32).to_bits()),
            ElementType::F64 => format!("0x{:016X}", value.to_bits()),
            // `f8e8m0` has no sign and no infinity: 0xFF is its NaN.
            ElementType::F8E8M0 if value.is_nan() => "0xFF".to_string(),
            other => panic!("mlir_float_literal: non-finite float for unexpected type {other:?}"),
        };
    }
    let text = format!("{value:?}");
    match text.split_once(['e', 'E']) {
        // `1e-5` -> `1.0e-5`. A mantissa that already has a point is left as Rust printed it.
        Some((mantissa, exponent)) if !mantissa.contains('.') => format!("{mantissa}.0e{exponent}"),
        _ => text,
    }
}

fn is_signed(e: &ElementType) -> bool {
    use ElementType::*;
    matches!(e, I4 | I8 | I16 | I32 | I64 | I128 | I256)
}

fn int_bits(e: &ElementType) -> Option<u32> {
    use ElementType::*;
    Some(match e {
        Bool => 1,
        I4 | U4 => 4,
        I8 | U8 => 8,
        I16 | U16 => 16,
        I32 | U32 => 32,
        I64 | U64 | USize => 64,
        I128 | U128 => 128,
        I256 | U256 => 256,
        _ => return None,
    })
}

fn float_bits(e: &ElementType) -> Option<u32> {
    use ElementType::*;
    Some(match e {
        F4E2M1 => 4,
        F8E4M3 | F8E5M2 | F8E8M0 => 8,
        F16 | BF16 => 16,
        F32 => 32,
        F64 => 64,
        _ => return None,
    })
}

/// The `arith` conversion op for a scalar `as` cast (#214), or `Some("")` when the cast is a no-op
/// (same MLIR type — e.g. `i32 as u32`, which only reinterprets signedness). `None` declines an
/// unsupported pair. Signedness of the *integer* side selects the sign-aware op.
pub(crate) fn cast_op(src: &ElementType, tgt: &ElementType) -> Option<&'static str> {
    if mlir_scalar(src)? == mlir_scalar(tgt)? {
        return Some(""); // same underlying type -> reinterpret, no op
    }
    match (src.is_float(), tgt.is_float()) {
        (false, false) => {
            let (sb, tb) = (int_bits(src)?, int_bits(tgt)?);
            Some(if tb < sb {
                "arith.trunci"
            } else if is_signed(src) {
                "arith.extsi"
            } else {
                "arith.extui"
            })
        }
        (false, true) => Some(if is_signed(src) {
            "arith.sitofp"
        } else {
            "arith.uitofp"
        }),
        (true, false) => Some(if is_signed(tgt) {
            "arith.fptosi"
        } else {
            "arith.fptoui"
        }),
        (true, true) => {
            let (sb, tb) = (float_bits(src)?, float_bits(tgt)?);
            Some(if tb > sb {
                "arith.extf"
            } else {
                "arith.truncf"
            })
        }
    }
}

/// Appends to `out` the MLIR text that converts `x`, one `src` number, to `tgt` with the rule of
/// `as`, and returns the name of the result. Each name it makes starts with `p`. It returns `x`
/// when the two types have one MLIR type. A cast to `usize` from an integer needs a check of its
/// range, which this text does not make.
fn element_cast_text(
    out: &mut String,
    p: &str,
    x: &str,
    src: &ElementType,
    tgt: &ElementType,
) -> Lowered<String> {
    let s = mlir_scalar(src).ok_or(crate::emitter_gap!())?;
    let t = mlir_scalar(tgt).ok_or(crate::emitter_gap!())?;
    let r = format!("{p}r");
    if src.is_float() && tgt.int_bits().is_some() && *tgt != ElementType::Bool {
        float_to_integer_text(out, p, x, &r, src, tgt)?;
        return Ok(r);
    }
    let op = cast_op(src, tgt).ok_or(crate::emitter_gap!())?;
    if op.is_empty() {
        return Ok(x.to_string());
    }
    // Two float types of one width (`f16` and `bf16`): neither `extf` nor `truncf` converts
    // between them. f32 holds every value of both, so this rounds once.
    if src.is_float() && tgt.is_float() && src.bits() == tgt.bits() {
        *out += &format!(
            "  {p}w = arith.extf {x} : {s} to f32\n  {r} = arith.truncf {p}w : f32 to {t}\n"
        );
        return Ok(r);
    }
    *out += &format!("  {r} = {op} {x} : {s} to {t}\n");
    Ok(r)
}

/// Appends to `out` the MLIR text of `x as tgt` from a float `src`, named `n`, as
/// `docs/lang/types.md` says. A cast to `usize` stops the program for NaN and for a value outside
/// 0 to `i64::MAX`. Any other cast saturates: NaN gives 0, and a value outside `tgt` gives the
/// nearest end of `tgt`. `arith.fptosi` alone gives poison there. Each name starts with `p`.
fn float_to_integer_text(
    out: &mut String,
    p: &str,
    a: &str,
    n: &str,
    src: &ElementType,
    tgt: &ElementType,
) -> Lowered<()> {
    let s = mlir_scalar(src).ok_or(crate::emitter_gap!())?;
    let t = mlir_scalar(tgt).ok_or(crate::emitter_gap!())?;
    let bits = tgt.int_bits().ok_or(crate::emitter_gap!())?;
    // The compares are in f32, which holds each value of the narrower floats and each bound
    // below up to 2^64. An f64 source, or a target wider than 64 bits, needs f64. A GPU such
    // as Apple's has no f64.
    let w = if s == "f64" || bits > 64 {
        "f64"
    } else {
        "f32"
    };
    let mut x = a.to_string();
    if s != "f32" && s != "f64" {
        *out += &format!("  {p}f32 = arith.extf {x} : {s} to f32\n");
        x = format!("{p}f32");
    }
    if w == "f64" && s != "f64" {
        *out += &format!("  {p}f64 = arith.extf {x} : f32 to f64\n");
        x = format!("{p}f64");
    }
    // The bit pattern of a bound, which MLIR reads back without rounding. Each bound is a power
    // of two, so f32 holds it exactly too.
    let float = |v: f64| match w {
        "f64" => format!("0x{:016X}", v.to_bits()),
        _ => format!("0x{:08X}", (v as f32).to_bits()),
    };
    if *tgt == ElementType::USize {
        *out += &format!(
            "  {p}zero = arith.constant {} : {w}\n  \
             {p}end = arith.constant {} : {w}\n  \
             {p}nonnegative = arith.cmpf oge, {x}, {p}zero : {w}\n  \
             {p}below = arith.cmpf olt, {x}, {p}end : {w}\n  \
             {p}fits = arith.andi {p}nonnegative, {p}below : i1\n  \
             cf.assert {p}fits, \"cast to usize is out of range\"\n  \
             {n} = arith.fptoui {x} : {w} to {t}\n",
            float(0.0),
            float(2f64.powi(63)),
        );
        return Ok(());
    }
    let signed = tgt.is_signed_int();
    let (low, high, op) = if signed {
        let end = 2f64.powi(bits as i32 - 1);
        (-end, end, "arith.fptosi")
    } else {
        (0.0, 2f64.powi(bits as i32), "arith.fptoui")
    };
    // The ends of `T`: all ones, and for a signed type all ones shifted right by one.
    let (min, max) = if signed {
        (format!("{p}min"), format!("{p}max"))
    } else {
        (format!("{p}zero"), format!("{p}ones"))
    };
    *out += &format!(
        "  {p}low = arith.constant {} : {w}\n  \
         {p}high = arith.constant {} : {w}\n  \
         {p}nan = arith.cmpf uno, {x}, {x} : {w}\n  \
         {p}under = arith.cmpf olt, {x}, {p}low : {w}\n  \
         {p}over = arith.cmpf oge, {x}, {p}high : {w}\n  \
         {p}in = {op} {x} : {w} to {t}\n  \
         {p}zero = arith.constant 0 : {t}\n  \
         {p}ones = arith.constant -1 : {t}\n",
        float(low),
        float(high),
    );
    if signed {
        *out += &format!(
            "  {p}one = arith.constant 1 : {t}\n  \
             {p}max = arith.shrui {p}ones, {p}one : {t}\n  \
             {p}min = arith.xori {p}max, {p}ones : {t}\n"
        );
    }
    *out += &format!(
        "  {p}top = arith.select {p}over, {max}, {p}in : {t}\n  \
         {p}ends = arith.select {p}under, {min}, {p}top : {t}\n  \
         {n} = arith.select {p}nan, {p}zero, {p}ends : {t}\n"
    );
    Ok(())
}

/// Recover the element type a type-stream GID stands for: the flat-driven counterpart of reading
/// a scalar type off the AST.
fn elem_of_gid(gid: TypeId) -> Option<ElementType> {
    crate::hir::flatten::scalar_of_gid(gid)
}

/// The layout GID of the aggregate a pointer/borrow points *to* (`self : &mut Vec<i32>` → the
/// `Vec` layout GID), when that aggregate is modelled in `ctx.aggs`. This is what lets a
/// `FieldLoad`/`FieldStore` through a `self` pointer GEP the field — the pointer register is tracked
/// in `agg_of` exactly as an aggregate slot is. `None` for a non-pointer, or a pointee whose layout
/// isn't modelled. (#242)
fn pointee_agg_gid(ty: &Type, ctx: &EmitCtx) -> Option<TypeId> {
    let inner = match ty {
        Type::Borrow { inner, .. } => inner.as_ref(),
        Type::Pointer(inner, ..) => inner.as_ref(),
        _ => return None,
    };
    ctx.agg_gid(inner)
}

/// Whether a type lowers to an opaque `!llvm.ptr` — a `*const T`/`*mut T`, a `&T` borrow, or a
/// function/closure type (a materialized function pointer). The ABI of string values, FFI pointer
/// arguments/results, and function pointers (matching the AST codegen's `lower_type`). (#231/#235/#242)
/// Strip the checker-level wrappers (`Verified<T>`, `Ref<T, Memory>`, `Pinned<T, Topology>`)
/// down to the runtime type, as the AST codegen's `lower_type` does.
fn peel_wrappers(ty: &Type) -> &Type {
    match ty {
        Type::Verified(inner) | Type::Distinct(inner) | Type::DisjointRanges(inner) => {
            peel_wrappers(inner)
        }
        Type::Ref(inner, _) | Type::Pinned(inner, _) => peel_wrappers(inner),
        _ => ty,
    }
}

/// The memref spelling of a tensor type (rank-0 included), peeling wrappers first:
/// `Tensor<f32, [2, 3]>` is `memref<2x3xf32>` and `Tensor<f32, [?, ?]>` is `memref<?x?xf32>`, the rank
/// the oracle assumes for a shape it does not know (Vx#404).
///
/// `None` for a non-tensor, or for a `Tensor` dimension that is not a literal. A shaped value
/// reaching a dynamic position is cast to it rather than spelled as one, so a signature written
/// here never contradicts what the body produces.
fn tensor_memref_of_type(ty: &Type) -> Option<MemrefTy> {
    match peel_wrappers(ty) {
        Type::Tensor(elem, dims, _) => {
            let mut shape = Vec::with_capacity(dims.len());
            for d in dims {
                shape.push(match d {
                    Dim::Dyn(_) => None,
                    _ => Some(d.literal()?.parse::<i64>().ok()?),
                });
            }
            Some(MemrefTy::new(shape, ScalarTy::of(elem)?))
        }
        _ => None,
    }
}

/// The memref of the tensor that a `&Tensor` or `&mut Tensor` names. A function that returns
/// such a reference returns the memref, as a parameter of that type is the memref.
pub(crate) fn borrowed_tensor_memref(ty: &Type) -> Option<MemrefTy> {
    match peel_wrappers(ty) {
        Type::Borrow { inner, .. } => tensor_memref_of_type(inner),
        _ => None,
    }
}

/// The memref spelling of a return type that travels through a caller-allocated slot: a tensor
/// whose extents are all known at compile time.
///
/// The caller has to reserve the buffer, so it has to know how big it is. A `?` extent is only
/// known once the callee runs, so those keep returning a descriptor over a buffer the callee
/// allocated -- the case #642 still owes a free for.
/// The AST path applies the same rule in `generator::returns_through_slot`, and the two have to
/// agree: every fixture runs on both back ends against one set of CHECK lines, and a caller on one
/// path can link a body compiled by the other.
pub(crate) fn returns_through_slot(ty: &Type) -> Option<MemrefTy> {
    // A placed tensor stays where it was placed: the callee hands back its buffer, which the
    // caller frees through its plugin, rather than copying it into a slot on the caller's stack.
    if crate::codegen::generator::written_placement(ty).is_some() {
        return None;
    }
    let memty = tensor_memref_of_type(ty)?;
    memty.has_static_shape().then_some(memty)
}

/// The stream position of the instruction whose result buffer can be the return slot itself, so
/// the function allocates nothing: the named-return-value optimization C++ and Rust both perform.
///
/// This only names the candidate. Producing instructions opt in through `nrvo_slot`, because only
/// the emitter of an op knows whether it allocates a fresh buffer of the full result shape (a
/// `TensorAlloc`, a `linalg` result, a matmul) or hands back a view into someone else's storage (a
/// row, a reinterpreted cast) -- writing a view's contents into the caller's slot is a copy, not a
/// rename. An instruction that does not opt in simply leaves `op_ret` to copy.
///
/// Conservative on purpose: it applies only when every `Ret` returns the same register. Two
/// producers reaching two returns could both be live on one path, and binding both to the slot
/// would let writes to one corrupt the other.
fn nrvo_candidate(hir: &[HirInstruction]) -> Option<usize> {
    let mut returned: Option<u32> = None;
    for ins in hir {
        if ins.opcode != Opcode::Ret || ins.type_idx.0 == u32::MAX {
            continue;
        }
        match returned {
            Some(r) if r != ins.operand1.0 => return None, // two returns, two values
            _ => returned = Some(ins.operand1.0),
        }
    }
    // The register a `Ret` names is the position of the instruction that produced it.
    Some(returned? as usize)
}

fn is_ptr_ty(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Pointer(..) | Type::Borrow { .. } | Type::Function(..)
    )
}

/// The `vx.placed` mark of a placed parameter or result. On-chip memory, by its built-in kind or
/// its declared scope, is scratch nothing frees.
fn placed_attr(p: &crate::syntax::Placement, ctx: &EmitCtx) -> String {
    let id = crate::arch::memory_space_dispatch_id(&p.space) as u64;
    let on_chip = declared_scratch(id, ctx)
        || crate::codegen::generator::on_chip(crate::arch::builtin_address_space(&p.space));
    crate::codegen::generator::placed_attr(&p.space, on_chip)
}

/// A declared memory space that is on-chip scratch: shared or per-thread memory.
fn declared_scratch(id: u64, ctx: &EmitCtx) -> bool {
    ctx.subspaces
        .get(&id)
        .and_then(|s| s.scope.as_deref())
        .is_some_and(|s| matches!(s, "sm" | "cta" | "thread"))
}

/// The device whose memory a tensor placed in the space with dispatch id `id` is allocated
/// in, or `None` for host memory and on-chip scratch.
pub(crate) fn placed_device(id: u64, ctx: &EmitCtx) -> Option<i32> {
    let host_or_on_chip = [
        crate::syntax::MemorySpace::LocalSRAM,
        crate::syntax::MemorySpace::CPUDRAM,
    ]
    .iter()
    .any(|m| crate::arch::memory_space_dispatch_id(m) as u64 == id);
    if id == 0 || host_or_on_chip || declared_scratch(id, ctx) {
        return None;
    }
    Some(id as i32)
}

/// The size and alignment in bytes of a scalar element, for the facts `valid(p, n)` gives LLVM.
fn scalar_bytes(ty: &Type) -> Option<u64> {
    match ty {
        Type::Scalar(e) => match e {
            ElementType::I8 | ElementType::U8 | ElementType::Bool => Some(1),
            ElementType::I16 | ElementType::U16 | ElementType::F16 | ElementType::BF16 => Some(2),
            ElementType::I32 | ElementType::U32 | ElementType::F32 => Some(4),
            ElementType::I64 | ElementType::U64 | ElementType::USize | ElementType::F64 => Some(8),
            _ => None,
        },
        _ => None,
    }
}

/// The attributes of a raw pointer parameter that `requires valid(p, n)` names: it is not null,
/// and aligned for its element.
fn valid_pointer_attrs(ty: &Type) -> String {
    match ty {
        Type::Pointer(inner, ..) => match scalar_bytes(inner) {
            Some(align) => format!(" {{llvm.nonnull, llvm.align = {align} : i64}}"),
            None => " {llvm.nonnull}".to_string(),
        },
        _ => String::new(),
    }
}

/// An `llvm.intr.assume` for each `valid(p, n)` of `func`, at the start of its body: `p` points at
/// `n` elements. A length that is not a parameter or a number gives none.
fn valid_pointer_assumes(
    func: &Function,
    valid: &[(usize, crate::hir::check::pointer_clauses::Length)],
    arg_offset: u32,
) -> String {
    use crate::hir::check::pointer_clauses::Length;
    let mut out = String::new();
    for (k, (p, len)) in valid.iter().enumerate() {
        let Type::Pointer(inner, ..) = &func.params[*p].1 else {
            continue;
        };
        let Some(size) = scalar_bytes(inner) else {
            continue;
        };
        let count = match len {
            Length::Constant(c) => {
                out += &format!("  %vx_valid{k}_n = arith.constant {c} : i64\n");
                format!("%vx_valid{k}_n")
            }
            Length::Param(j) => {
                let arg = format!("%arg{}", *j as u32 + arg_offset);
                match &func.params[*j].1 {
                    Type::Scalar(ElementType::I64 | ElementType::U64 | ElementType::USize) => arg,
                    Type::Scalar(e @ (ElementType::I32 | ElementType::I16 | ElementType::I8)) => {
                        let from = mlir_scalar(e).unwrap_or("i32");
                        out += &format!("  %vx_valid{k}_n = arith.extsi {arg} : {from} to i64\n");
                        format!("%vx_valid{k}_n")
                    }
                    Type::Scalar(e @ (ElementType::U32 | ElementType::U16 | ElementType::U8)) => {
                        let from = mlir_scalar(e).unwrap_or("i32");
                        out += &format!("  %vx_valid{k}_n = arith.extui {arg} : {from} to i64\n");
                        format!("%vx_valid{k}_n")
                    }
                    _ => continue,
                }
            }
            Length::Other => continue,
        };
        let ptr = format!("%arg{}", *p as u32 + arg_offset);
        out += &format!(
            "  %vx_valid{k}_t = arith.constant true\n  \
             %vx_valid{k}_s = arith.constant {size} : i64\n  \
             %vx_valid{k}_b = arith.muli {count}, %vx_valid{k}_s : i64\n  \
             llvm.intr.assume %vx_valid{k}_t [\"dereferenceable\"({ptr}, %vx_valid{k}_b : \
             !llvm.ptr, i64)] : i1\n"
        );
    }
    out
}

fn param_alias_attrs(ty: &Type, ctx: &EmitCtx) -> String {
    let alias = borrow_alias_attr(ty, ctx);
    // A borrowed tensor has the `alignment:` of its space. A GPU kernel puts it on the pointer.
    let align = match ty {
        Type::Borrow { inner, .. } => match inner.as_ref() {
            Type::Tensor(_, _, Some(p)) => ctx
                .subspaces
                .get(&(crate::arch::memory_space_dispatch_id(&p.space) as u64))
                .and_then(|s| s.alignment),
            _ => None,
        },
        _ => None,
    };
    match (alias.as_str(), align) {
        (_, None) => alias,
        ("", Some(n)) => format!(" {{vx.align = {n} : i64}}"),
        (a, Some(n)) => format!("{}, vx.align = {n} : i64}}", a.trim_end_matches('}')),
    }
}

/// Whether `ty` is a tensor, also inside `Verified`, `Distinct`, `DisjointRanges` or `Pinned`.
fn is_tensor(ty: &Type) -> bool {
    match ty {
        Type::Tensor(..) => true,
        Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Pinned(inner, _) => is_tensor(inner),
        _ => false,
    }
}

/// The marks that tell LLVM what the borrow checker proved about a parameter (#275), with a leading
/// space, or `""` for none. During the call, nothing else uses the value of a `&mut T`, so it is
/// `llvm.noalias`. Nothing writes the value of a `&T`, so it is `llvm.noalias` and `llvm.readonly`,
/// as Rust marks it. Two `&T` can point to one value, because `noalias` applies only to memory
/// that something writes during the call. A `SharedCell` in T lets code write through the `&`, so
/// such a `&T` gets no mark. A `&Tensor` is only `llvm.readonly`: the element atomics of
/// `core::sync::atomic` change a tensor through a `&`, so another task can change it during the
/// call. A raw pointer gets no mark.
fn borrow_alias_attr(ty: &Type, ctx: &EmitCtx) -> String {
    match ty {
        Type::Borrow { is_mut: true, .. } => " {llvm.noalias}".to_string(),
        Type::Borrow {
            is_mut: false,
            inner,
            ..
        } if ctx
            .shared_cell_types
            .contains(&crate::syntax::types::Mangle::mangle(&**inner)) =>
        {
            String::new()
        }
        Type::Borrow {
            is_mut: false,
            inner,
            ..
        } if is_tensor(inner) => " {llvm.readonly}".to_string(),
        Type::Borrow { is_mut: false, .. } => " {llvm.noalias, llvm.readonly}".to_string(),
        // A tensor taken by value belongs to the function, which frees it. One placed in
        // another memory names the topology its plugin frees it on.
        _ => match crate::codegen::generator::owned_tensor(ty) {
            Some(Some(p)) => format!(" {}", placed_attr(&p, ctx)),
            Some(None) => " {vx.owned}".to_string(),
            None => String::new(),
        },
    }
}

/// The `llvm.store` attribute dict for a disjoint place-write (M2b-2): the store belongs to alias scope
/// `own` and does not alias the `siblings` scopes (fields the borrow checker proved disjoint). All
/// scopes share the module domain `distinct[0]`; each scope is `distinct[k]`. Rendered with a leading
/// space for direct concatenation after the store's value/pointer operands, or `""` (via the caller's
/// `unwrap_or_default`) when the store isn't a tagged place-write.
///
/// Like `param_alias_attrs`, an `-O0` differential can't see this (alias metadata only bites under
/// optimization), so its soundness rests on the borrow checker + the structural field-disjointness the
/// lowerer computed, not on a runtime oracle. (#275, §5.4)
fn alias_store_attrs(own: u32, siblings: &[u32]) -> String {
    let scope = |k: u32| {
        format!(
            "#llvm.alias_scope<id = distinct[{k}]<>, domain = #llvm.alias_scope_domain<id = distinct[0]<>>>"
        )
    };
    if siblings.is_empty() {
        format!(" {{alias_scopes = [{}]}}", scope(own))
    } else {
        let noalias = siblings
            .iter()
            .map(|s| scope(*s))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            " {{alias_scopes = [{}], noalias_scopes = [{noalias}]}}",
            scope(own)
        )
    }
}

/// The operator of a binary opcode, as the table of operations names it.
fn operator_of(op: Opcode) -> Option<Operator> {
    Some(match op {
        Opcode::Add => Operator::Add,
        Opcode::Sub => Operator::Sub,
        Opcode::Mul => Operator::Mul,
        Opcode::Div => Operator::Div,
        Opcode::Rem => Operator::Rem,
        Opcode::BitAnd => Operator::BitAnd,
        Opcode::BitOr => Operator::BitOr,
        Opcode::BitXor => Operator::BitXor,
        Opcode::Shl => Operator::Shl,
        Opcode::Shr => Operator::Shr,
        _ => return None,
    })
}

/// The operations for a binary opcode on elements of type `e`, from the table that both code
/// generators read.
fn element_op_of(op: Opcode, e: &ElementType) -> Option<ElementOp> {
    element_op(operator_of(op)?, NumberKind::of(e))
}

/// The `arith` operation for a binary opcode on numbers of type `e`.
fn arith_op(op: Opcode, e: &ElementType) -> Option<&'static str> {
    element_op_of(op, e).map(|o| o.arith)
}

/// The `arith.cmp{i,f}` operation and its predicate for a `Cmp` on operands of type `e`. The
/// relation code is the instruction's `imm`: 0=Eq, 1=Ne, 2=Lt, 3=Gt, 4=Le, 5=Ge, as
/// `flatten::rel_code` writes it.
fn cmp_op(rel: u64, e: &ElementType) -> Option<(&'static str, &'static str)> {
    let rel = match rel {
        0 => Relation::Eq,
        1 => Relation::Ne,
        2 => Relation::Lt,
        3 => Relation::Gt,
        4 => Relation::Le,
        5 => Relation::Ge,
        _ => return None,
    };
    let c = comparison(rel, NumberKind::of(e));
    Some((c.op, c.predicate))
}

/// A resolved callee for the flat emitter: the MLIR symbol name to `func.call`, and its scalar
/// return element type (`None` for a non-scalar/void return, which this subset declines). Keyed by
/// the callee's GID — the identity a `Call` instruction carries in its `type_idx`.
pub struct Callee {
    pub name: String,
    pub ret: Option<ElementType>,
    /// The GID of the callee's return type when it is a nominal aggregate (struct/enum) -- the call
    /// then returns an `!llvm.struct` by value, spilled to a slot at the call site (#215).
    pub ret_agg: Option<TypeId>,
    /// Whether the callee returns an opaque `!llvm.ptr` (a `*const`/`*mut`/`&` return, e.g. an FFI
    /// allocator). The call's result is then a pointer value tracked in `ptr_of`. (#235)
    pub ret_ptr: bool,
    /// For a returned reference to a struct (`&Noisy` from `Vec::get_ref`), the struct's GID, so
    /// a field read through the result, `v.get_ref(0).id`, knows its layout.
    pub ret_pointee: Option<TypeId>,
    /// Whether the callee returns `void`. The call emits `func.call @name(..) : (..) -> ()` and binds
    /// no result register — the statement-position form (`bump(&mut x);`) used by `&mut` mutators. (#230)
    pub ret_void: bool,
    /// The memref spelling when the callee returns a statically shaped tensor (wrappers peeled) --
    /// the call's result is then a memref value tracked in `mem_of`.
    pub ret_tensor: Option<MemrefTy>,
    /// The vector type a callee returning `<N x T>` gives back.
    pub ret_vec: Option<VectorTy>,
    /// Whether the returned tensor is placed in another memory. Such a result is handed back
    /// as a buffer, never through a slot on the caller's stack.
    pub ret_placed: bool,
    /// The callee returns a reference to a tensor. The call returns the memref of a tensor that
    /// already exists, so the caller makes no slot for it.
    pub ret_reference: bool,
    /// The memref spelling of each tensor parameter, by value or by reference; `None` for any
    /// other parameter. A row passed in is a strided view, and is cast to this at the call.
    pub param_tensors: Vec<Option<MemrefTy>>,
    /// For `ensures valid(return, n)`: the length `n` and the size of an element in bytes. After
    /// the call, an `llvm.intr.assume` says that `n` elements at the result can be read.
    pub ret_valid: Option<(crate::hir::check::pointer_clauses::Length, u64)>,
}

/// GID → callee: the reverse of the registry's name-keyed `fn_sigs`. A `Call`'s `type_idx` resolves
/// to a callee GID; this map recovers the symbol name (for `func.call @name`) and the return type
/// (for the call's result type) without a name→AST walk.
pub type CalleeMap = HashMap<TypeId, Callee>;

/// Resolve an aggregate layout by declaration identity.
/// Complete generic declarations share storage. Other generic instances use generated layout IDs.
/// A missing attached ID permits an unambiguous name lookup. An unknown attached ID does not.
fn resolve_agg_gid(
    ty: &Type,
    aggs: &AggMap,
    agg_names: &HashMap<String, TypeId>,
    identities: &crate::layout::identity::AggregateIdentities,
) -> Option<TypeId> {
    // A closure value (`||->i32`) is the `{ env, func }` pair that the lowerer made.
    if matches!(ty, Type::Closure(..)) {
        let gid = crate::hir::flatten::closure_pair_gid();
        return aggs.contains_key(&gid).then_some(gid);
    }
    // Prefer the lowerer's complete declaration layout, then try generated instance layouts.
    if let Type::GenericInstance(base, args) = ty {
        if matches!(base.as_ref(), Type::Enum(..) | Type::Struct(..)) {
            // Use the same complete declaration layout that the lowerer uses.
            // Generic structs with argument-dependent storage have no complete declaration layout.
            let (_, declaration) = identities.resolve_base(base.as_ref().into())?;
            if aggs.contains_key(&declaration) {
                return Some(declaration);
            }
            let gid = crate::hir::flatten::enum_instance_gid(base.as_ref(), args, identities)?;
            if aggs.contains_key(&gid) {
                return Some(gid);
            }
            // A generic struct instance whose layout the lowerer synthesized (`Array<f32, 10>`).
            let gid = crate::hir::flatten::struct_instance_gid(base.as_ref(), args, identities)?;
            if aggs.contains_key(&gid) {
                return Some(gid);
            }
        }
    }
    let nominal = match ty {
        Type::GenericInstance(base, _) => base.as_ref(),
        other => other,
    };
    match nominal {
        Type::Struct(name, id) | Type::Enum(name, id) => {
            // A data-carrying enum with no generics is the instance with no arguments.
            let bare = crate::hir::flatten::enum_instance_gid(nominal, &[], identities)?;
            if aggs.contains_key(&bare) {
                return Some(bare);
            }
            match id {
                Some(id) => aggs.contains_key(id).then_some(*id),
                None => agg_names.get(name.as_ref()).copied(),
            }
        }
        _ => None,
    }
}

/// Base struct/enum name → modelled layout GID, for resolving a monomorphized cross-module aggregate
/// whose signature carries an unresolved base GID (`Struct("Vec", None)`). Only names that are (a)
/// modelled in `aggs` and (b) unambiguous (a single GID) are listed; an ambiguous name is dropped so
/// a wrong layout is never chosen. (#242)
fn build_agg_names(registry: &ImmutableGlobalRegistry, aggs: &AggMap) -> HashMap<String, TypeId> {
    let mut map: HashMap<String, TypeId> = HashMap::new();
    let mut ambiguous: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (gid, def) in &registry.layouts {
        if !aggs.contains_key(gid) {
            continue;
        }
        match map.get(&def.name) {
            Some(g) if g != gid => {
                ambiguous.insert(def.name.clone());
            }
            _ => {
                map.insert(def.name.clone(), *gid);
            }
        }
    }
    for n in ambiguous {
        map.remove(&n);
    }
    map
}

/// Build the GID→callee map from the frozen registry's function signatures. A callee returning a
/// nominal aggregate resolves its layout GID via `aggs`/`agg_names` (name fallback for a cross-module
/// mono).
pub fn build_callee_map(
    registry: &ImmutableGlobalRegistry,
    aggs: &AggMap,
    agg_names: &HashMap<String, TypeId>,
    sched: crate::config::Schedule,
) -> CalleeMap {
    // A pure map keyed by the callee's GID, so the result does not depend on the order entries are
    // produced -- which is just as well, since it is built from a `HashMap` whose iteration order was
    // never defined to begin with. Parallel because this and `build_agg_map` are the last of the
    // serial codegen prologue (#314): both are folds over the whole frozen registry, on the critical
    // path, ahead of everything else codegen does.
    let one = |(name, sig): (&crate::symbol::Symbol, &crate::registry::FnSig)| {
        (
            sig.gid,
            Callee {
                name: name.to_string(),
                // A `Pinned<i32, ..>` return is the scalar it wraps: the placement is a fact
                // about the value, not its spelling, the same as for a tensor return.
                // A payload-free enum is its `i32` discriminant, as in a signature.
                ret: scalar_of(peel_wrappers(&sig.ret_ty)).or_else(|| {
                    decl_name(peel_wrappers(&sig.ret_ty))
                        .filter(|name| registry.enum_variants.contains_key(*name))
                        .map(|_| ElementType::I32)
                }),
                ret_agg: resolve_agg_gid(
                    &sig.ret_ty,
                    aggs,
                    agg_names,
                    registry.aggregate_identities(),
                ),
                ret_ptr: is_ptr_ty(&sig.ret_ty) && borrowed_tensor_memref(&sig.ret_ty).is_none(),
                ret_pointee: match peel_wrappers(&sig.ret_ty) {
                    Type::Borrow { inner, .. } | Type::Pointer(inner, ..) => {
                        resolve_agg_gid(inner, aggs, agg_names, registry.aggregate_identities())
                    }
                    _ => None,
                },
                ret_void: is_void_ty(&sig.ret_ty),
                ret_tensor: tensor_memref_of_type(&sig.ret_ty)
                    .or_else(|| borrowed_tensor_memref(&sig.ret_ty)),
                ret_vec: match peel_wrappers(&sig.ret_ty) {
                    Type::Simd(e, lanes) => VectorTy::new(e, *lanes),
                    _ => None,
                },
                ret_placed: crate::codegen::generator::written_placement(&sig.ret_ty).is_some(),
                ret_reference: borrowed_tensor_memref(&sig.ret_ty).is_some(),
                param_tensors: sig
                    .params
                    .iter()
                    .map(|t| match peel_wrappers(t) {
                        Type::Borrow { inner, .. } => tensor_memref_of_type(inner),
                        other => tensor_memref_of_type(other),
                    })
                    .collect(),
                ret_valid: match &sig.ret_ty {
                    Type::Pointer(inner, ..) => sig.ret_valid.clone().zip(scalar_bytes(inner)),
                    _ => None,
                },
            },
        )
    };
    if sched == crate::config::Schedule::Sequential {
        registry.fn_sigs.iter().map(one).collect()
    } else {
        registry.fn_sigs.par_iter().map(one).collect()
    }
}

/// The MLIR shape of an aggregate (struct) whose fields are all scalar or pointer: the
/// `!llvm.struct<(...)>` type and each field's MLIR type in declaration order.
/// Field instructions select fields by index.
pub struct AggLayout {
    pub struct_ty: MlirTy,
    /// Each field's MLIR type (`i32`, `!llvm.ptr`, …) in declaration order, index-aligned with
    /// the other field metadata. A field op uses `field_tys[field_idx]`.
    pub field_tys: Vec<MlirTy>,
    /// For each pointer field, the layout GID of the aggregate it points *to*, when that pointee's
    /// layout is instance-independent (`VecIter`'s `vec : *const Vec<T>` -> the `Vec` layout GID, the
    /// same for any `T`). `None` for a scalar field or a pointer to a scalar/unmodelled type. A
    /// `FieldLoad` of such a field tags its result register with this GID, so a *chained* field access
    /// through it (`(*self.vec).len`) can GEP the pointee. (#242)
    pub field_pointee: Vec<Option<TypeId>>,
    /// For each field that is a *by-value nested aggregate* (`VecMap { iter: VecIter, f: Closure1 }`),
    /// the nested aggregate's own layout GID. `None` for a scalar/pointer field. A `FieldLoad` of such
    /// a field loads the whole `!llvm.struct` value (tracked in `agg_val_of`), a `FieldStore` stores it,
    /// and taking its address (`&self.iter` for a method receiver) GEPs to it as an aggregate slot. (#242)
    pub field_agg: Vec<Option<TypeId>>,
    /// Actual payload metadata for each variant, separate from shared storage fields.
    pub variant_payloads: Vec<Vec<crate::layout::GeneratedPayloadLayout>>,
    /// The variant that a null pointer stands for in an enum with no tag.
    pub null_variant: Option<u32>,
}

/// Build an LLVM struct type from the generated fields in declaration order.
pub(crate) fn generated_storage_type(layout: &crate::layout::GeneratedAggregateLayout) -> MlirTy {
    MlirTy::Struct(layout.fields.iter().map(|f| f.mlir_type.clone()).collect())
}

impl AggLayout {
    /// Select a physical field by its encoded index.
    fn field_index(&self, imm: u64) -> Lowered<usize> {
        let index = crate::bytecode::decode_field_index(imm);
        if index >= self.field_tys.len() {
            return Err(Decline::TypeNotModelled {
                what: "a field index outside the aggregate layout",
            });
        }
        Ok(index)
    }

    /// Derive the emitter's storage view from the shared generated layout.
    fn from_generated(layout: &crate::layout::GeneratedAggregateLayout) -> Self {
        Self {
            struct_ty: generated_storage_type(layout),
            field_tys: layout.fields.iter().map(|f| f.mlir_type.clone()).collect(),
            field_pointee: layout.fields.iter().map(|f| f.pointer_target_id).collect(),
            field_agg: layout.fields.iter().map(|f| f.aggregate_id).collect(),
            variant_payloads: layout.variant_payloads.clone(),
            null_variant: layout.null_variant,
        }
    }
}

/// GID → aggregate layout, for the structs a stream constructs/reads. Structs whose fields are all
/// scalar or pointer (`Opaque`) are modelled — a pointer field lowers to `!llvm.ptr`, which is what
/// makes the `Vec<T> { data: *mut T, len, cap }` aggregate emittable (#242). A struct with a
/// by-value nominal (nested-aggregate) field, or an unmodelled (0-align stub) layout, is skipped;
/// an aggregate absent from the map declines, keeping the AST path the oracle.
pub type AggMap = HashMap<TypeId, AggLayout>;

/// Build the GID→aggregate-layout map from the frozen registry's nominal layouts. Skips a struct
/// with any by-value nominal field or an unmodelled (0-align stub) layout; a pointer (`Opaque`)
/// field is modelled as `!llvm.ptr`.
pub fn build_agg_map(registry: &ImmutableGlobalRegistry, sched: crate::config::Schedule) -> AggMap {
    use crate::layout::FieldTy;
    // Pointer targets retain declaration IDs. Names alone cannot distinguish modules.
    let identities = registry.aggregate_identities();
    let layout_of = |(gid, def): (&TypeId, &crate::registry::TypeDefinition)| {
        if def.align_bytes == 0 {
            return None; // an unmodelled stub
        }
        // A declared struct with no fields -- a closure that captures nothing -- is the empty
        // `!llvm.struct<()>`, which its environment slot allocates like any other. An enum has no
        // fields either and no struct body to emit; it is not in `structs`.
        if def.fields.is_empty() {
            if !registry.structs.contains_key(gid) {
                return None;
            }
            return Some((
                *gid,
                AggLayout {
                    struct_ty: MlirTy::Struct(Vec::new()),
                    field_tys: Vec::new(),
                    field_pointee: Vec::new(),
                    field_agg: Vec::new(),
                    variant_payloads: Vec::new(),
                    null_variant: None,
                },
            ));
        }
        // The declared field types (with generic pointees intact) for pointee resolution; the frozen
        // `layouts` erase them to `Opaque`. GID-keyed since #291 — this loop iterates `layouts`, so
        // the definition's own GID is the key.
        let decl_fields = registry.structs.get(gid);
        let mut field_tys = Vec::with_capacity(def.fields.len());
        let mut field_pointee = Vec::with_capacity(def.fields.len());
        let mut field_agg: Vec<Option<TypeId>> = Vec::with_capacity(def.fields.len());
        let mut modelled = true;
        for (fi, f) in def.fields.iter().enumerate() {
            match &f.ty {
                FieldTy::Scalar(e) => match ScalarTy::of(e) {
                    Some(mt) => {
                        field_tys.push(MlirTy::Scalar(mt));
                        field_pointee.push(None);
                        field_agg.push(None);
                    }
                    None => {
                        modelled = false;
                        break;
                    }
                },
                FieldTy::Vector(e, lanes) => match VectorTy::new(e, *lanes) {
                    Some(mt) => {
                        field_tys.push(MlirTy::from(&mt));
                        field_pointee.push(None);
                        field_agg.push(None);
                    }
                    None => {
                        modelled = false;
                        break;
                    }
                },
                // A pointer field (`*mut T`/`&T`, layout-erased to `Opaque`) is an opaque `!llvm.ptr`
                // — the shape of `Vec`'s `data` field (#242). Recover its pointee aggregate (if any)
                // from the declared field type so a chained field access through it resolves.
                FieldTy::Opaque => {
                    field_tys.push(MlirTy::Ptr);
                    let pointee = decl_fields
                        .and_then(|sf| sf.fields.get(fi))
                        .and_then(|(_, ft)| pointer_pointee_layout(ft, registry, identities));
                    field_pointee.push(pointee);
                    field_agg.push(None);
                }
                // A by-value nested-aggregate field (`VecMap { iter: VecIter, .. }`): its MLIR type is
                // the nested aggregate's `!llvm.struct` (recursively resolved), stored/loaded whole. The
                // nested layout must itself be fully modelled (all scalar/pointer/nested fields), else the
                // whole enclosing struct declines. (#242)
                // A tensor field is its memref descriptor by value, one shape per rank.
                FieldTy::Tensor(_, rank) => {
                    field_tys.push(MlirTy::Descriptor(*rank));
                    field_pointee.push(None);
                    field_agg.push(None);
                }
                FieldTy::Nominal(nested_gid) if registry.is_payload_free_enum(*nested_gid) => {
                    field_tys.push(MlirTy::Scalar(ScalarTy::Int(32)));
                    field_pointee.push(None);
                    field_agg.push(None);
                }
                FieldTy::Nominal(nested_gid) => {
                    match agg_struct_ty_of(*nested_gid, registry, &mut Vec::new()) {
                        Ok(nested_ty) => {
                            field_tys.push(nested_ty);
                            field_pointee.push(None);
                            field_agg.push(Some(*nested_gid));
                        }
                        Err(_) => {
                            modelled = false;
                            break;
                        }
                    }
                }
            }
        }
        if !modelled {
            return None;
        }
        Some((
            *gid,
            AggLayout {
                struct_ty: MlirTy::Struct(field_tys.clone()),
                field_tys,
                field_pointee,
                field_agg,
                variant_payloads: Vec::new(),
                null_variant: None,
            },
        ))
    };
    if sched == crate::config::Schedule::Sequential {
        registry.layouts.iter().filter_map(layout_of).collect()
    } else {
        registry.layouts.par_iter().filter_map(layout_of).collect()
    }
}

/// The `!llvm.struct<(...)>` MLIR type of a modelled aggregate layout, resolved recursively so a
/// by-value nested-aggregate field expands to its nested struct type. `None` if the layout is a stub,
/// field-less, or has any unmodelled field (a non-lowerable scalar, or a nested aggregate that itself
/// fails). `visiting` guards against a cyclic layout (which would be infinite-size anyway). (#242)
pub(crate) fn agg_struct_ty_of(
    gid: TypeId,
    registry: &ImmutableGlobalRegistry,
    visiting: &mut Vec<TypeId>,
) -> Lowered<MlirTy> {
    if visiting.contains(&gid) {
        return Err(Decline::TypeNotModelled {
            what: "an aggregate whose layout is cyclic",
        });
    }
    let def = registry.layouts.get(&gid).ok_or(crate::emitter_gap!())?;
    // A field of an empty struct, `PhantomData<T>`, takes no space, as an empty struct does on
    // its own.
    if def.align_bytes != 0 && def.fields.is_empty() && registry.structs.contains_key(&gid) {
        return Ok(MlirTy::Struct(Vec::new()));
    }
    if def.align_bytes == 0 || def.fields.is_empty() {
        return Err(Decline::TypeNotModelled {
            what: "an aggregate with no fields or alignment",
        });
    }
    visiting.push(gid);
    let mut field_tys = Vec::with_capacity(def.fields.len());
    for f in &def.fields {
        let ft = registry_field_storage_type(&f.ty, registry, visiting)?;
        field_tys.push(ft);
    }
    visiting.pop();
    Ok(MlirTy::Struct(field_tys))
}

/// Recover a registry field's storage type without reinterpreting its declared source type.
pub(crate) fn registry_field_storage_type(
    field: &crate::layout::FieldTy,
    registry: &ImmutableGlobalRegistry,
    visiting: &mut Vec<TypeId>,
) -> Lowered<MlirTy> {
    use crate::layout::FieldTy;
    Ok(match field {
        FieldTy::Scalar(e) => MlirTy::Scalar(ScalarTy::of(e).ok_or(crate::emitter_gap!())?),
        FieldTy::Opaque => MlirTy::Ptr,
        FieldTy::Tensor(_, rank) => MlirTy::Descriptor(*rank),
        FieldTy::Nominal(n) if registry.is_payload_free_enum(*n) => {
            MlirTy::Scalar(ScalarTy::Int(32))
        }
        FieldTy::Nominal(n) => agg_struct_ty_of(*n, registry, visiting)?,
        FieldTy::Vector(e, lanes) => {
            MlirTy::from(&VectorTy::new(e, *lanes).ok_or(crate::emitter_gap!())?)
        }
    })
}

/// Resolve a pointer target by declaration identity, including concrete generic arguments.
fn pointer_pointee_layout(
    ty: &Type,
    registry: &ImmutableGlobalRegistry,
    identities: &crate::layout::identity::AggregateIdentities,
) -> Option<TypeId> {
    let inner = match ty {
        Type::Pointer(inner, ..) | Type::Borrow { inner, .. } | Type::Ref(inner, ..) => {
            inner.as_ref()
        }
        _ => return None,
    };
    let (base, args) = match inner {
        Type::GenericInstance(base, args) => (base.as_ref(), args.as_slice()),
        other => (other, &[][..]),
    };
    let (_, declaration) = identities.resolve_base(base.into())?;
    if args.is_empty() {
        return registry
            .layouts
            .get(&declaration)
            .filter(|def| def.align_bytes != 0)
            .map(|_| declaration);
    }
    let instance = crate::hir::flatten::struct_instance_gid(declaration, args, identities)?;
    if registry
        .layouts
        .get(&instance)
        .is_some_and(|def| def.align_bytes != 0)
    {
        return Some(instance);
    }
    // A generic declaration's complete storage can be shared when its fields do not depend on its arguments.
    registry
        .layouts
        .get(&declaration)
        .filter(|def| def.align_bytes != 0)
        .map(|_| declaration)
}

/// A tensor type recovered by GID: its element and shape (dim expressions, numeric or symbolic).
/// The tensor analogue of `AggLayout`, but sourced from the lowerer's side table rather than the
/// registry (tensor types are structural, not nominal).
pub type TensorMap = HashMap<TypeId, (ElementType, Vec<String>)>;

/// The resolution context a flat stream references by GID: callee signatures (for `Call`), aggregate
/// layouts (for struct ops), and tensor types (for tensor ops). Bundling them keeps the emitter
/// signature stable as more non-scalar families land. `Default` is the empty context for streams that
/// reference none (scalar/control-flow-only functions).
#[derive(Default)]
pub struct EmitCtx {
    identities: std::sync::Arc<crate::layout::identity::AggregateIdentities>,
    /// Record the Vx name and type of each parameter of a function that holds a `spawn`, for
    /// `--emit-ptx` to describe the parameters of a GPU kernel.
    pub describe_params: bool,
    /// `-fbounds-checks`: check the index of a row or a range before its offset is computed.
    pub bounds_checks: bool,
    pub callees: CalleeMap,
    pub aggs: AggMap,
    /// Layout GID → the alias `!vx_fields<k>` that a field access writes in place of the whole
    /// struct type. Empty unless `name_struct_types` ran.
    struct_aliases: HashMap<TypeId, (usize, String)>,
    /// The struct type of each alias `!vx_fields<k>`, at index `k`.
    struct_alias_tys: Vec<String>,
    /// Base struct/enum name → modelled layout GID, for resolving a monomorphized cross-module
    /// aggregate whose signature carries an unresolved base GID (`Struct("Vec", None)`). (#242)
    pub agg_names: HashMap<String, TypeId>,
    pub tensors: TensorMap,
    /// Names of payload-free (C-like) enums — an enum-typed value/param/return is a bare `i32`
    /// discriminant, not an aggregate (#227). Mirrors `ImmutableGlobalRegistry::enum_variants`.
    pub enums: std::collections::HashSet<String>,
    /// Function GID → (parameter MLIR types, return MLIR type), for a `FuncConst` that materializes a
    /// pointer to a named function: `func.constant @name : (params)->ret` needs the target's exact
    /// signature. Populated from the module's own function list (`emit_module_mlir`), since the frozen
    /// `fn_sigs` carries only the return type. (#242)
    pub func_sigs: HashMap<TypeId, FunctionTy>,
    /// Memory-space dispatch id → its declared sub-space descriptor, so an `Opcode::Transfer` (whose
    /// `imm` is that dispatch id) can re-attach the scheduling attributes (`space`/`within`/`granule`/
    /// `capacity`/`scope` + the bump-allocated `offset`/`slots`) the AST path emits. The frozen registry
    /// carries no memory decls, so this is threaded in from the per-compilation env. Empty for a program
    /// with no declared sub-spaces.
    pub subspaces: HashMap<u64, SubspaceInfo>,
    /// Declared topology arch by dispatch id, so a `vx.spawn` can carry the arch declared for
    /// the topology (both custom and built-in) and the device pipeline can gate on the
    /// declared architecture attribute.
    pub topo_archs: HashMap<i64, DeclaredArch>,
    /// The program's `const` tables as (global name, memref type), in the registry's order, which
    /// is what a `ConstTable` instruction's `imm` counts in.
    pub const_tables: Vec<(String, MemrefTy)>,
    /// The mangled types, among those that a parameter's `&` points to, that hold a
    /// `SharedCell`. A `&` to one of them is not `llvm.readonly`.
    pub shared_cell_types: std::collections::HashSet<String>,
    /// The start of the name of each function that holds an `mlir!` block.
    pub mlir_wrapper_prefix: String,
}

/// `base`, with `_` added until no name in `names` starts with it. The functions that hold
/// `mlir!` blocks are named from it, so no function of the program can have their names.
pub(crate) fn mlir_wrapper_prefix<'a>(
    base: &str,
    names: impl Iterator<Item = &'a str> + Clone,
) -> String {
    let mut prefix = base.to_string();
    while names.clone().any(|n| n.starts_with(prefix.as_str())) {
        prefix.push('_');
    }
    prefix
}

/// The declared properties of a memory sub-space the flat emitter re-attaches to a `vx.transfer`,
/// keyed in `EmitCtx.subspaces` by the space's dispatch id. Mirrors the fields the AST path reads off
/// `MemoryDecl` ([`src/codegen/lower/tensors.rs`]). The frozen registry has no memory decls, so this is
/// built in `build_flat_module` from the per-compilation env and passed into `emit_module_mlir`.
#[derive(Clone, Debug, Default)]
pub struct SubspaceInfo {
    pub dispatch_id: u64,
    pub name: String,
    pub within: Option<String>,
    pub granule: Option<u64>,
    /// `alignment:`, the least alignment of a tensor in the space, in bytes.
    pub alignment: Option<u64>,
    pub capacity: Option<u64>,
    pub scope: Option<String>,
    /// "explicit" or "cached". Decides whether the host may read this space, and
    /// so whether a kernel that fails to route may fall back to the host at all
    /// -- see `diagnoseUnrunnableSpawns` in src/dialect/VxLowering.cpp. Unlike
    /// every other field here it is not descriptive: dropping it silently turns
    /// a compile error into a segmentation fault on a GPU (#251, #348).
    pub managed: Option<String>,
    /// `node: N` -- the NUMA domain this space's memory lives on, when it is one.
    ///
    /// Unlike every other field here it does not become an attribute. It replaces the
    /// `target_topology` the transfer carries, because that integer is the only thing the
    /// backend receives and `numa_alloc_onnode` needs a node number. See
    /// `arch::numa_dispatch_id`.
    pub numa_node: Option<u64>,
}

/// Runtime helpers the JIT links rather than the module defining: a body that calls one gets a
/// `func.func private` declaration prepended. Order is load-bearing — the emit records which of
/// these a function called as a bitmask over this array's indices, so inserting in the middle
/// renumbers existing entries.
const RUNTIME_HELPERS: [(&str, &str); 36] = [
    ("printMemrefF32", "(memref<*xf32>)"),
    ("printMemrefF64", "(memref<*xf64>)"),
    ("printMemrefI32", "(memref<*xi32>)"),
    ("printMemrefI64", "(memref<*xi64>)"),
    ("printMemrefBF16", "(memref<*xbf16>)"),
    ("vx_print_f32", "(f32) -> i32"),
    ("vx_print_f64", "(f64) -> i32"),
    ("vx_print_i32", "(i32) -> i32"),
    ("vx_print_i64", "(i64) -> i32"),
    ("vx_print_u8", "(i8) -> i32"),
    ("vx_print_u16", "(i16) -> i32"),
    ("vx_print_u32", "(i32) -> i32"),
    ("vx_print_u64", "(i64) -> i32"),
    ("vx_print_i128", "(i64, i64) -> i32"),
    ("vx_print_u128", "(i64, i64) -> i32"),
    ("vx_print_str", "(!llvm.ptr) -> i32"),
    ("vx_print_to_stderr", "(i32) -> i32"),
    ("vx_init_signals", "()"),
    ("vx_print_bool", "(i32) -> i32"),
    ("printMemrefU32", "(memref<*xi32>)"),
    ("printMemrefU64", "(memref<*xi64>)"),
    ("printMemrefI8", "(memref<*xi8>)"),
    ("printMemrefI16", "(memref<*xi16>)"),
    ("printMemrefU8", "(memref<*xi8>)"),
    ("printMemrefU16", "(memref<*xi16>)"),
    ("vx_task_failed", "()"),
    ("vx_cancel_off", "(i64)"),
    ("vx_cancel_on", "()"),
    ("vx_print_f64_fixed", "(f64, i32) -> i32"),
    ("vx_print_i256", "(i64, i64, i64, i64) -> i32"),
    ("vx_print_u256", "(i64, i64, i64, i64) -> i32"),
    // `syntax::PANIC_AT`, quoted because a bare MLIR name cannot start with `$`.
    (
        "\"$vx_panic_at\"",
        "(!llvm.ptr, !llvm.ptr, i32) attributes {passthrough = [\"noreturn\", \"cold\"]}",
    ),
    ("printMemrefI128", "(memref<*xi128>)"),
    ("printMemrefU128", "(memref<*xi128>)"),
    ("printMemrefI256", "(memref<*xi256>)"),
    ("printMemrefU256", "(memref<*xi256>)"),
];

// The helper mask is a `u64`, so the table must not grow past 64 entries.
const _: () = assert!(RUNTIME_HELPERS.len() <= 64);

/// Recover the declared memory sub-spaces from a compilation's env, in the shape
/// [`emit_module_mlir`] wants.
///
/// The frozen registry carries no memory declarations, so the env is the only place a flat compile
/// can get them; without this the `space`/`within`/`granule`/`capacity`/`scope` attributes an
/// `Opcode::Transfer` should carry are silently dropped on the flat path. Shared by `vxc`'s
/// `build_flat_module` and the parallel pipeline's codegen phase, so the two cannot disagree about
/// what a `vx.transfer` is annotated with (#311).
/// `, vx.local_devices = array<i32: ...>`, the pairs of `arch::local_device_aliases` that
/// `vx-to-llvm` sends to the backend at startup, or nothing when there are none.
pub(crate) fn local_devices_attr(pairs: &[(i32, i32)]) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let ids: Vec<String> = pairs
        .iter()
        .flat_map(|(declared, builtin)| [declared.to_string(), builtin.to_string()])
        .collect();
    format!(", vx.local_devices = array<i32: {}>", ids.join(", "))
}

/// The `arch::local_device_aliases` of the topologies declared in a compilation's env.
pub fn local_devices_from_env(env: &crate::hir::GlobalAstEnv) -> Vec<(i32, i32)> {
    crate::arch::local_device_aliases(env.topologies.values().map(|d| (&d.name, &d.descriptor)))
}

/// A declared topology's `arch:`, its `chip:` when it gives one, and its `offload:`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct DeclaredArch {
    pub arch: String,
    pub chip: Option<String>,
    pub offload: Option<bool>,
    /// `crate::arch::shared_memory_capacity`.
    pub shared_bytes: Option<u64>,
}

/// The declared-arch table for `EmitCtx::topo_archs`, from the per-compilation env: one entry per
/// device of each user-declared topology that states an `arch:`. A topology that declines to
/// declare one gets no entry, no `arch` attribute, and therefore no device compilation -- refusing
/// to guess is the same policy `fleet/m4-uma.vx` documents for its own arch field.
pub fn topo_archs_from_env(env: &crate::hir::GlobalAstEnv) -> Vec<(i64, DeclaredArch)> {
    let mut out: Vec<(i64, DeclaredArch)> = env
        .topologies
        .values()
        .filter_map(|decl| {
            let arch = decl.descriptor.arch.as_ref()?;
            let declared = DeclaredArch {
                arch: arch.as_ref().to_string(),
                chip: decl
                    .descriptor
                    .chip
                    .as_ref()
                    .map(|c| c.as_ref().to_string()),
                offload: Some(decl.descriptor.offload),
                shared_bytes: crate::arch::shared_memory_capacity(
                    &decl.descriptor,
                    env.memories.values().copied(),
                ),
            };
            let ids = crate::arch::declared_dispatch_ids(&decl.name, decl.descriptor.count);
            Some(ids.into_iter().map(move |id| (id as i64, declared.clone())))
        })
        .flatten()
        .collect();

    // Sorted, because `env.topologies` is a HashMap and iteration order would otherwise decide
    // which entry wins an id collision -- the coin-flip E6016 refuses upstream, kept impossible
    // here too so the emitted MLIR is byte-reproducible (the freeze protocol depends on that).
    out.sort();
    out
}

pub fn subspaces_from_env(env: &crate::hir::GlobalAstEnv) -> Vec<SubspaceInfo> {
    let mut out: Vec<SubspaceInfo> = env
        .memories
        .values()
        .map(|decl| {
            let space = crate::syntax::MemorySpace::from_name(decl.name.as_ref());
            SubspaceInfo {
                dispatch_id: crate::arch::memory_space_dispatch_id(&space) as u64,
                name: space.name(),
                within: decl.parent.as_ref().map(|p| p.name()),
                granule: decl.granule.as_ref().map(|g| g.0),
                alignment: decl.alignment.as_ref().map(|a| a.0),
                capacity: decl.capacity.as_ref().map(|c| c.0),
                scope: decl.scope.as_ref().map(|s| {
                    match s {
                        crate::syntax::Scope::Device => "device",
                        crate::syntax::Scope::Sm => "sm",
                        crate::syntax::Scope::Cta => "cta",
                        crate::syntax::Scope::Thread => "thread",
                    }
                    .to_string()
                }),
                managed: Some(
                    match decl.managed {
                        crate::syntax::Management::Explicit => "explicit",
                        crate::syntax::Management::Cached => "cached",
                    }
                    .to_string(),
                ),
                numa_node: decl.numa_node,
            }
        })
        .collect();
    // Sorted for the same reason `topo_archs_from_env` is: `env.memories` is a HashMap, so its
    // walk order would otherwise decide which descriptor wins a dispatch-id collision -- and that
    // order varies per process, which made the emitted MLIR differ between runs of the same file.
    // E6016 refuses the collision upstream now; the sort keeps the emit order stable regardless.
    out.sort_by(|a, b| (a.dispatch_id, &a.name).cmp(&(b.dispatch_id, &b.name)));
    out
}

/// The start of the name of each struct type alias that the code generator writes,
/// `!vx_fields<k>`. An `mlir!` block cannot use these names (E8018).
pub(crate) const STRUCT_ALIAS_PREFIX: &str = "!vx_fields";

impl EmitCtx {
    /// Give each struct type in `aggs` an alias `!vx_fields<k>`. A field access writes the alias,
    /// so the text of a wide struct is not written once for each access. The types are numbered in
    /// sorted order, so the same program gets the same names.
    fn name_struct_types(&mut self) {
        // The text of each struct type, printed once.
        let texts: Vec<(TypeId, String)> = self
            .aggs
            .iter()
            .map(|(gid, a)| (*gid, a.struct_ty.to_string()))
            .collect();
        let mut tys: Vec<&str> = texts.iter().map(|(_, t)| t.as_str()).collect();
        tys.sort_unstable();
        tys.dedup();
        let index: HashMap<&str, usize> = tys.iter().enumerate().map(|(k, t)| (*t, k)).collect();
        self.struct_aliases = texts
            .iter()
            .map(|(gid, t)| {
                let k = index[t.as_str()];
                (*gid, (k, format!("{STRUCT_ALIAS_PREFIX}{k}")))
            })
            .collect();
        self.struct_alias_tys = tys.into_iter().map(str::to_string).collect();
    }

    /// The struct type of the layout `gid` as a field access writes it: its alias, or the whole
    /// type when it has no alias.
    pub(crate) fn field_access_ty<'a>(
        &'a self,
        gid: &TypeId,
        agg: &'a AggLayout,
        used_aliases: &mut std::collections::BTreeSet<usize>,
    ) -> std::borrow::Cow<'a, str> {
        match self.struct_aliases.get(gid) {
            Some((k, name)) => {
                used_aliases.insert(*k);
                std::borrow::Cow::Borrowed(name)
            }
            None => std::borrow::Cow::Owned(agg.struct_ty.to_string()),
        }
    }

    pub fn topo_arch(&self, topo: i64) -> Option<DeclaredArch> {
        if let Some(declared) = self.topo_archs.get(&topo) {
            return Some(declared.clone());
        }
        let kind = crate::arch::builtin_kind_from_dispatch_id(topo)?;
        let desc = crate::arch::builtin_descriptors().remove(&kind)?;
        let arch = desc.arch?;
        Some(DeclaredArch {
            arch: arch.to_string(),
            chip: desc.chip.map(|c| c.to_string()),
            offload: None,
            shared_bytes: None,
        })
    }

    fn registry_layout_agrees(
        registry: &ImmutableGlobalRegistry,
        definition: &crate::registry::TypeDefinition,
        generated: &crate::layout::GeneratedAggregateLayout,
    ) -> bool {
        use crate::layout::FieldTy;
        definition.id == generated.type_id
            && definition.size_bytes as u64 == generated.size_bytes
            && definition.align_bytes as u64 == generated.align_bytes
            && definition.fields.len() == generated.fields.len()
            && generated.variant_payloads.is_empty()
            && definition
                .fields
                .iter()
                .zip(&generated.fields)
                .enumerate()
                .all(|(index, (expected, actual))| {
                    let aggregate = match &expected.ty {
                        FieldTy::Nominal(id) if !registry.is_payload_free_enum(*id) => Some(*id),
                        _ => None,
                    };
                    // Enum instances use generated IDs, so their declaration IDs cannot identify pointer targets here.
                    let known_pointee = registry
                        .structs
                        .get(&definition.id)
                        .and_then(|declaration| declaration.fields.get(index))
                        .and_then(|(_, ty)| match ty {
                            Type::Pointer(inner, ..)
                            | Type::Borrow { inner, .. }
                            | Type::Ref(inner, ..) => match inner.as_ref() {
                                Type::Struct(name, id) | Type::Enum(name, id) => registry
                                    .aggregate_identities()
                                    .resolve(name, *id)
                                    .map(|(_, id)| id)
                                    .filter(|id| registry.structs.contains_key(id)),
                                _ => None,
                            },
                            _ => None,
                        });
                    expected == &actual.layout
                        && registry_field_storage_type(&expected.ty, registry, &mut Vec::new())
                            .is_ok_and(|ty| ty == actual.mlir_type)
                        && actual.aggregate_id == aggregate
                        && if matches!(expected.ty, FieldTy::Opaque) {
                            known_pointee.is_none() || actual.pointer_target_id == known_pointee
                        } else {
                            actual.pointer_target_id.is_none()
                        }
                })
    }

    fn install_generated_layouts(
        &mut self,
        registry: &ImmutableGlobalRegistry,
        layouts: &[crate::layout::GeneratedAggregateLayout],
        sched: crate::config::Schedule,
    ) -> Result<(), ModuleEmitError> {
        let mut generated: HashMap<TypeId, &crate::layout::GeneratedAggregateLayout> =
            HashMap::new();
        // Validate every record before changing storage or metadata in the emitter context.
        for layout in layouts {
            if let Some(definition) = registry
                .layouts
                .get(&layout.type_id)
                .filter(|def| def.align_bytes != 0)
            {
                if !Self::registry_layout_agrees(registry, definition, layout) {
                    return Err(ModuleEmitError::RegistryLayoutConflict {
                        registry: Box::new(definition.clone()),
                        generated: Box::new(layout.clone()),
                    });
                }
            }
            if let Some(previous) = generated.get(&layout.type_id) {
                if !previous.semantically_eq(layout, registry.aggregate_identities()) {
                    return Err(ModuleEmitError::ConflictingLayouts {
                        first: Box::new((**previous).clone()),
                        second: Box::new(layout.clone()),
                    });
                }
            } else {
                generated.insert(layout.type_id, layout);
            }
        }
        let mut registry_storage_added = false;
        for (id, layout) in generated {
            registry_storage_added |=
                !self.aggs.contains_key(&id) && registry.layouts.contains_key(&id);
            self.aggs.insert(id, AggLayout::from_generated(layout));
        }
        // Names change only when a registry ID gains usable storage.
        if registry_storage_added {
            self.agg_names = build_agg_names(registry, &self.aggs);
        }
        if !layouts.is_empty() {
            self.callees = build_callee_map(registry, &self.aggs, &self.agg_names, sched);
        }
        Ok(())
    }

    /// Build the callee + struct-layout maps from the registry. The tensor map is *not* in the
    /// registry (tensor types are structural); populate it separately from the lowerer's side table.
    pub fn from_registry(
        registry: &ImmutableGlobalRegistry,
        sched: crate::config::Schedule,
    ) -> Self {
        let aggs = build_agg_map(registry, sched);
        let agg_names = build_agg_names(registry, &aggs);
        let callees = build_callee_map(registry, &aggs, &agg_names, sched);
        Self {
            identities: registry.aggregate_identities().clone(),
            callees,
            aggs,
            agg_names,
            tensors: TensorMap::new(),
            enums: registry
                .enum_variants
                .keys()
                .map(|s| s.as_ref().to_string())
                .collect(),
            func_sigs: HashMap::new(),
            subspaces: HashMap::new(),
            topo_archs: HashMap::new(),
            const_tables: registry
                .const_tables
                .iter()
                .map(|t| (t.symbol(), t.memref_type()))
                .collect(),
            shared_cell_types: std::collections::HashSet::new(),
            describe_params: false,
            bounds_checks: false,
            struct_aliases: HashMap::new(),
            struct_alias_tys: Vec::new(),
            mlir_wrapper_prefix: mlir_wrapper_prefix(
                "vx_flat_mlir_",
                registry.fn_sigs.keys().map(|n| n.as_ref()),
            ),
        }
    }

    /// The modelled layout GID of a nominal type — the attached GID (in `aggs`) or, when a
    /// monomorphized cross-module signature left it unresolved, the base name's GID (`agg_names`).
    /// (#242)
    fn agg_gid(&self, ty: &Type) -> Option<TypeId> {
        resolve_agg_gid(ty, &self.aggs, &self.agg_names, &self.identities)
    }
}

/// The name of the declaration of a struct or an enum type: `Marker` for `Marker` and for
/// `Marker<i32>`. The resolver may spell an enum as `Type::Enum` or `Type::Struct`.
fn decl_name(ty: &Type) -> Option<&str> {
    match ty {
        Type::Enum(name, _) | Type::Struct(name, _) => Some(name.as_ref()),
        Type::GenericInstance(base, _) => decl_name(base),
        _ => None,
    }
}

/// The MLIR scalar type of a payload-free enum (a bare `i32` discriminant), if `ty` names one in
/// `ctx.enums`, with or without type arguments. `None` for anything else.
fn enum_scalar(ty: &Type, ctx: &EmitCtx) -> Option<ScalarTy> {
    let name = decl_name(ty)?;
    if ctx.enums.contains(name) {
        Some(ScalarTy::Int(32))
    } else {
        None
    }
}

/// Byte size of a statically-shaped flat tensor (its shape strings are all integer literals):
/// `element_bytes × Π(dims)`. `None` when the shape is empty or any dim is symbolic — the
/// flat-emitter analogue of the AST codegen's `static_tensor_bytes`, over the lowerer's `Vec<String>`
/// shape, so both paths size a tile identically for the sub-space bump allocator.
fn static_tile_bytes(elem: &ElementType, shape: &[String]) -> Option<u64> {
    if shape.is_empty() {
        return None;
    }
    let mut count: u64 = 1;
    for d in shape {
        count = count.checked_mul(d.parse::<u64>().ok()?)?;
    }
    crate::hir::memory::element_bytes(elem)?.checked_mul(count)
}

/// The MLIR type string for an AST type in a function signature position (a parameter or return): a
/// scalar's element, a payload-free enum's `i32`, an opaque `!llvm.ptr` (pointer / fn-pointer), a
/// tensor's memref, or a by-value aggregate's `!llvm.struct`. `None` for a void / unmodelled type.
/// The single source of truth shared by the `func.func` header and a `FuncConst`'s `func.constant`
/// signature, so a materialized function pointer's type matches its callee's header exactly. (#242)
pub(crate) fn ty_mlir(ty: &Type, ctx: &EmitCtx) -> Lowered<MlirTy> {
    // A token of `transfer_async` is spelled as its tensor, and a token of a lane copy as `i32`.
    if crate::syntax::types::is_copy_token(ty) {
        return Ok(MlirTy::Scalar(ScalarTy::Int(32)));
    }
    if let Some(inner) = crate::syntax::types::transfer_token_inner(ty) {
        return ty_mlir(inner, ctx);
    }
    let ty = runtime_ty(ty);
    if let Some(e) = scalar_of(ty) {
        Ok(MlirTy::Scalar(ScalarTy::of(&e).ok_or(
            Decline::TypeNotModelled {
                what: "a scalar with no MLIR spelling",
            },
        )?))
    } else if let Some(et) = enum_scalar(ty, ctx) {
        Ok(MlirTy::Scalar(et))
    } else if is_ptr_ty(ty) {
        Ok(MlirTy::Ptr)
    } else if let Type::Simd(elem, lanes) = ty {
        let v = VectorTy::new(elem, *lanes).ok_or(Decline::TypeNotModelled {
            what: "a vector element with no MLIR spelling",
        })?;
        Ok(MlirTy::from(&v))
    } else if let Some(gid) = tensor_gid_of(ty) {
        Ok(MlirTy::Memref(signature_memref(ty, gid, ctx)?))
    } else if let Some(gid) = ctx.agg_gid(ty) {
        Ok(ctx
            .aggs
            .get(&gid)
            .ok_or(Decline::TypeNotModelled {
                what: "an aggregate with no struct type",
            })?
            .struct_ty
            .clone())
    } else {
        Err(Decline::TypeNotModelled {
            what: "a type with no MLIR spelling",
        })
    }
}

/// The type that a value of type `ty` has when the program runs: `Verified`, `Ref` and `Pinned`
/// are their inner type, and a borrowed tensor is the tensor. A memref is already a reference,
/// and a call site hands over the memref itself. `!llvm.ptr` gave the signature a type that
/// nothing passes (Vx#417).
pub(crate) fn runtime_ty(ty: &Type) -> &Type {
    match peel_wrappers(ty) {
        Type::Borrow { inner, .. } if tensor_gid_of(inner).is_some() => peel_wrappers(inner),
        other => other,
    }
}

/// The memref type of the tensor `ty`, whose type id is `gid`, in a function signature.
fn signature_memref(ty: &Type, gid: TypeId, ctx: &EmitCtx) -> Lowered<MemrefTy> {
    let (elem, shape) = ctx.tensors.get(&gid).ok_or(Decline::TypeNotModelled {
        what: "a tensor with no recorded shape",
    })?;
    let memty = tensor_memref_ty(elem, shape).ok_or(Decline::TypeNotModelled {
        what: "a tensor with no memref spelling",
    })?;
    // A tensor in a `scope: sm` space is in shared memory, as where it is made, so a function
    // can take it.
    let shared = ty
        .placement()
        .map(|p| crate::arch::memory_space_dispatch_id(&p.space) as u64)
        .and_then(|id| ctx.subspaces.get(&id))
        .and_then(|s| s.scope.as_deref())
        == Some("sm");
    if !shared {
        return Ok(memty);
    }
    let space = crate::arch::address_space_for_arch(None, crate::arch::AddressSpace::Workgroup);
    Ok(memty.in_space(Some(space)))
}

/// The memref type of a tensor in a signature position, as `ty_mlir` spells it. `None` when
/// `ty` is not a tensor.
pub(crate) fn ty_memref(ty: &Type, ctx: &EmitCtx) -> Option<MemrefTy> {
    if crate::syntax::types::is_copy_token(ty) {
        return None;
    }
    if let Some(inner) = crate::syntax::types::transfer_token_inner(ty) {
        return ty_memref(inner, ctx);
    }
    let ty = runtime_ty(ty);
    signature_memref(ty, tensor_gid_of(ty)?, ctx).ok()
}

/// The comment before the wrapper of an `mlir!` block, followed by the block's line and column.
pub(crate) const MLIR_BLOCK_START: &str = "// mlir! block at ";
/// The comment after the wrapper of an `mlir!` block.
pub(crate) const MLIR_BLOCK_END: &str = "// end of the mlir! block";

/// Parses the text that `emit_module_mlir` returned. `Ok(None)` when it does not parse because
/// of an emitter bug: the MLIR errors are printed. `Err` when it does not parse because an
/// `mlir!` block of the program is not valid MLIR: the error names the block.
pub fn parse_emitted_module<'c>(
    context: &'c melior::Context,
    text: &str,
) -> Result<Option<melior::ir::Module<'c>>, String> {
    let errors = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let seen = errors.clone();
    let id = context.attach_diagnostic_handler(move |d| {
        seen.borrow_mut()
            .push((d.location().to_string(), d.to_string()));
        true
    });
    let parsed = melior::ir::Module::parse(context, text);
    context.detach_diagnostic_handler(id);
    if parsed.is_some() {
        return Ok(parsed);
    }
    let errors = errors.borrow();
    if let Some((location, message)) = errors.first() {
        if let Some(why) = mlir_block_error(text, location, message) {
            return Err(why);
        }
    }
    // A function that the generator declines is named in a `declined` line. Name this one too,
    // so that a user can find the cause without reading the MLIR.
    let part = match errors
        .first()
        .and_then(|(location, _)| function_at(text, location))
    {
        Some(function) => format!("function `{function}`"),
        None => "the program".to_string(),
    };
    eprintln!(
        "[flat-codegen] the MLIR of {part} does not parse, so the program uses the AST path. \
         This is a bug in the flat code generator."
    );
    for (_, message) in errors.iter() {
        eprintln!("{message}");
    }
    Ok(None)
}

/// The name of the function whose MLIR holds the error at `location`, such as `loc("-":4:5)`
/// in `text`.
fn function_at<'t>(text: &'t str, location: &str) -> Option<&'t str> {
    let mut parts = location.trim_end_matches(')').rsplit(':');
    let _column = parts.next()?;
    let error_line: usize = parts.next()?.parse().ok()?;
    let lines: Vec<&'t str> = text.lines().take(error_line).collect();
    lines.into_iter().rev().find_map(|l| {
        let l = l.trim_start();
        let after = ["func.func ", "gpu.func ", "llvm.func "]
            .iter()
            .find_map(|start| l.strip_prefix(start))?;
        let name = after.split_once('@')?.1;
        let end = name
            .find(|c: char| c == '(' || c.is_whitespace())
            .unwrap_or(name.len());
        Some(&name[..end])
    })
}

/// The error for an MLIR error at `location`, such as `loc("-":4:5)` in `text`, when it is in
/// the code of an `mlir!` block: its wrapper, or the cast of one of its inputs.
fn mlir_block_error(text: &str, location: &str, message: &str) -> Option<String> {
    let mut parts = location.trim_end_matches(')').rsplit(':');
    let _column = parts.next()?;
    let error_line: usize = parts.next()?.parse().ok()?;
    let before: Vec<&str> = text.lines().take(error_line.checked_sub(1)?).collect();
    for l in before.into_iter().rev() {
        if l.starts_with(MLIR_BLOCK_END) {
            return None;
        }
        let Some(at) = l.strip_prefix(MLIR_BLOCK_START) else {
            continue;
        };
        let (line, rest) = at.split_once(' ')?;
        let (column, input) = rest.split_once(' ').unwrap_or((rest, ""));
        let block = format!("The `mlir!` block at line {line}, column {column}");
        let Some(input) = input.strip_prefix("input ") else {
            // MLIR gives this message for every block without a last instruction, also for
            // the inner region of an operation. The wrapper has a `return` in place of the
            // `macro.yield`. When no `return` follows the line of the error, the block itself
            // has no `macro.yield`.
            let yield_follows = text
                .lines()
                .skip(error_line)
                .take_while(|l| !l.starts_with(MLIR_BLOCK_END))
                .any(|l| l.trim() == "return" || l.trim_start().starts_with("return "));
            if message.starts_with("block with no terminator") && !yield_follows {
                return Some(format!(
                    "{block} does not end with `macro.yield`. A block with no `returns` ends \
                     with a bare `macro.yield`. A block with `returns` ends with `macro.yield` \
                     and the value to return, such as `macro.yield %r : i32`."
                ));
            }
            return Some(format!("{block} is not valid MLIR: {message}"));
        };
        let mut fields = input.split(" | ");
        let (name, actual, declared) = (fields.next()?, fields.next()?, fields.next()?);
        return Some(format!(
            "{block} takes its input `{name}` as `{declared}`, but the value is a `{actual}`: \
             {message}"
        ));
    }
    None
}

/// One function's emitted text, the calls it makes, the runtime-helper bitmask over
/// `RUNTIME_HELPERS`, and the numbers `k` of the aliases `!vx_fields<k>` that the text uses.
type FnEmission = (String, Vec<(String, FunctionTy)>, u64, Vec<usize>);

/// `why`, naming the function it was found in.
///
/// A name with a `$` is one the compiler made (see `GapFunction`), so it is filled in as an
/// instance rather than as a source name.
fn name_the_gap(why: Decline, func: &Function) -> Decline {
    if func.name.contains('$') {
        why.in_instance(func.name.as_ref())
    } else {
        why.in_function(func.name.as_ref())
    }
}

/// Emit one function of the module from its flat HIR, naming the function in any gap the emit
/// raises.
///
/// The naming wraps the whole emit -- signature as well as body -- because a gap found while
/// spelling a parameter or return type belongs to the same function, and the emitter line alone
/// does not say which one.
#[allow(clippy::too_many_arguments)]
fn emit_one(
    func: &Function,
    hir: &[HirInstruction],
    types: &[TypeId],
    ctx: &EmitCtx,
    str_base: usize,
    strings: &[String],
    inline_base: usize,
    inline_blocks: &[crate::hir::flatten::InlineBlock],
    alias_stores: &[(usize, usize, Vec<usize>)],
    distinct_ctr: u32,
    helper_pats: &[String],
) -> Lowered<FnEmission> {
    let mut calls = Vec::new();
    let mut distinct_ctr = distinct_ctr;
    let mut aliases = std::collections::BTreeSet::new();
    let text = emit_function_mlir(
        func,
        hir,
        types,
        ctx,
        &mut calls,
        str_base,
        strings,
        inline_base,
        inline_blocks,
        alias_stores,
        &mut distinct_ctr,
        &mut aliases,
    )
    .map_err(|why| name_the_gap(why, func))?;
    let helpers = helper_pats.iter().enumerate().fold(0u64, |m, (i, pat)| {
        if text.contains(pat.as_str()) {
            m | (1u64 << i)
        } else {
            m
        }
    });
    Ok((text, calls, helpers, aliases.into_iter().collect()))
}

/// Generate MLIR for all functions, wrapped in `module { … }`.
/// Unsupported constructs permit AST fallback. Conflicting layouts stop compilation and report both records.
/// Callees and declared layouts resolve through the frozen registry.
/// `tensor_types` combines each function's `LocalWorkerState::local_tensor_types` table.
#[allow(clippy::too_many_arguments)]
pub fn emit_module_mlir(
    funcs: &[(&Function, &[HirInstruction], &[TypeId])],
    registry: &ImmutableGlobalRegistry,
    tensor_types: &[(TypeId, ElementType, Vec<String>)],
    string_tables: &[&[String]],
    inline_tables: &[&[crate::hir::flatten::InlineBlock]],
    agg_layouts: &[crate::layout::GeneratedAggregateLayout],
    alias_tables: &[&[(usize, usize, Vec<usize>)]],
    subspaces: &[SubspaceInfo],
    topo_archs: &[(i64, DeclaredArch)],
    local_devices: &[(i32, i32)],
    sched: crate::config::Schedule,
    describe_params: bool,
    bounds_checks: bool,
) -> Result<String, ModuleEmitError> {
    let setup = std::time::Instant::now();
    let mut ctx = EmitCtx::from_registry(registry, sched);
    ctx.describe_params = describe_params;
    ctx.bounds_checks = bounds_checks;
    for (func, ..) in funcs {
        for (_, ty) in &func.params {
            if let Type::Borrow { inner, .. } = ty {
                if registry.holds_shared_cell(inner) {
                    ctx.shared_cell_types
                        .insert(crate::syntax::types::Mangle::mangle(&**inner));
                }
            }
        }
    }
    for s in subspaces {
        ctx.subspaces.insert(s.dispatch_id, s.clone());
    }
    for (id, arch) in topo_archs {
        ctx.topo_archs.insert(*id, arch.clone());
    }
    for (gid, elem, shape) in tensor_types {
        ctx.tensors
            .entry(*gid)
            .or_insert_with(|| (elem.clone(), shape.clone()));
    }
    // Generated struct and enum instance layouts are local to the lowerer, outside the frozen registry.
    // Install their storage shapes so aggregate allocation and field access can find them.
    ctx.install_generated_layouts(registry, agg_layouts, sched)?;
    ctx.name_struct_types();
    // Function GID → (param MLIR types, ret MLIR type), for a `FuncConst`'s `func.constant @name : sig`.
    // Built from the module's own functions (each `Function` carries its params); the target must be a
    // function whose whole signature is modelled (else the FuncConst declines at emit). (#242)
    // This is the bulk of the prologue and it was the largest serial section in the whole compile
    // (#314): `ty_mlir` over every slot of every function is ~11,000 calls on a 1,600-function
    // corpus, and it sat ahead of the parallel emit doing work proportional to the whole program.
    //
    // It parallelises because it is a pure map -- `ty_mlir` reads `aggs`/`agg_names`/`enums`/
    // `tensors` and never `func_sigs`, so no function's signature depends on another's. The
    // *insertion* stays serial and in `funcs` order: two functions can resolve to the same GID, and
    // then which one wins is decided by insertion order. Collecting in completion order would make
    // that a race.
    let compute_sig = |(func, _, _): &(&Function, &[HirInstruction], &[TypeId])| {
        let sig = registry.fn_sigs.get(func.name.as_ref())?;
        let params: Option<Vec<MlirTy>> = func
            .params
            .iter()
            .map(|(_, t)| ty_mlir(t, &ctx).ok())
            .collect();
        // A return type with no MLIR spelling is void here.
        let ret = match &func.return_type {
            Type::Scalar(ElementType::Generic(_)) => None,
            t => Some(ty_mlir(t, &ctx).ok()),
        };
        match (params, ret) {
            // As in the function's header: a statically shaped tensor result is a buffer that
            // the caller passes first.
            (Some(mut params), Some(_)) if returns_through_slot(&func.return_type).is_some() => {
                let slot = returns_through_slot(&func.return_type)?;
                params.insert(0, MlirTy::Memref(slot));
                Some((sig.gid, FunctionTy { params, ret: None }))
            }
            (Some(params), Some(ret)) => Some((sig.gid, FunctionTy { params, ret })),
            _ => None,
        }
    };
    let sigs: Vec<(TypeId, FunctionTy)> = if sched == crate::config::Schedule::Sequential {
        funcs.iter().filter_map(compute_sig).collect()
    } else {
        funcs.par_iter().filter_map(compute_sig).collect()
    };
    for (gid, s) in sigs {
        ctx.func_sigs.insert(gid, s);
    }
    // A C function used as a value: its `extern` declaration gives the signature.
    for (name, sig) in &registry.fn_sigs {
        if !sig.is_extern(name) || ctx.func_sigs.contains_key(&sig.gid) {
            continue;
        }
        let params: Option<Vec<MlirTy>> =
            sig.params.iter().map(|t| ty_mlir(t, &ctx).ok()).collect();
        let ret = ty_mlir(&sig.ret_ty, &ctx).ok();
        if let Some(params) = params {
            ctx.func_sigs.insert(sig.gid, FunctionTy { params, ret });
        }
    }
    // Two module-wide numbering schemes are threaded through the per-function emit:
    //
    //  - String literals. Each function's literals are numbered from a running module-wide base, so a
    //    `PrintStr`'s `@".str.<n>"` reference (emitted with the same `str_base`) resolves the global
    //    emitted here.
    //  - Alias scopes (M2b-2). 0 is reserved for the shared alias domain; each function reserves a
    //    contiguous block of `distinct[]` ids for its groups, so scopes stay distinct across functions
    //    even after inlining. (#275, §5.4)
    //
    // Both used to be running `&mut` counters carried through the loop, which forced the per-function
    // emit -- the actual code generation -- to run one function at a time. Neither *needs* to be
    // sequential: a function's literal count is `string_tables[fi].len()` and its alias-group count is
    // `max(group) + 1` over its own alias table, both known before anything is emitted. Turning them
    // into prefix sums makes the emit a `par_iter` and leaves the output byte-identical, because the
    // numbering is a function of position, never of arrival order (#311).
    crate::intern_mode::record(crate::intern_mode::CODEGEN_SETUP, setup.elapsed());
    let emit_start = std::time::Instant::now();
    let mut str_bases: Vec<usize> = Vec::with_capacity(funcs.len());
    let mut distinct_bases: Vec<u32> = Vec::with_capacity(funcs.len());
    {
        let mut str_base = 0usize;
        let mut distinct_ctr: u32 = 1;
        for (fi, (_, hir, _)) in funcs.iter().enumerate() {
            str_bases.push(str_base);
            str_base += string_tables.get(fi).copied().unwrap_or(&[]).len();
            distinct_bases.push(distinct_ctr);
            distinct_ctr += alias_tables
                .get(fi)
                .copied()
                .unwrap_or(&[])
                .iter()
                .map(|(_, g, _)| *g as u32 + 1)
                .max()
                .unwrap_or(0);
            // One access group for each loop hint, which keeps each loop's metadata its own.
            distinct_ctr += hir.iter().filter(|i| i.opcode == Opcode::LoopHint).count() as u32;
        }
    }

    // Which runtime helpers each function calls, as a bitmask over `RUNTIME_HELPERS`.
    //
    // This used to be ten `out.contains(...)` scans over the *whole* concatenated module — on a
    // corpus emitting 5 MB, fifty megabytes of scanning, serial, after the parallel emit had
    // finished. `out` is exactly the concatenation of the per-function texts, so asking each
    // function about its own text gives the identical answer, in parallel, while that text is still
    // hot in cache. The patterns are built once rather than per function per helper.
    let helper_pats: Vec<String> = RUNTIME_HELPERS
        .iter()
        .map(|(name, _)| format!("@{name}("))
        .collect();

    // An inline block's wrapper is named from a module-wide base, so two functions' do not collide.
    let inline_bases: Vec<usize> = {
        let mut bases = Vec::with_capacity(funcs.len());
        let mut base = 0usize;
        for fi in 0..funcs.len() {
            bases.push(base);
            base += inline_tables.get(fi).copied().unwrap_or(&[]).len();
        }
        bases
    };
    let emit_at =
        |(fi, (func, hir, types)): (usize, &(&Function, &[HirInstruction], &[TypeId]))| {
            emit_one(
                func,
                hir,
                types,
                &ctx,
                str_bases[fi],
                string_tables.get(fi).copied().unwrap_or(&[]),
                inline_bases[fi],
                inline_tables.get(fi).copied().unwrap_or(&[]),
                alias_tables.get(fi).copied().unwrap_or(&[]),
                distinct_bases[fi],
                &helper_pats,
            )
        };
    let mut emitted: Vec<Lowered<FnEmission>> = if sched == crate::config::Schedule::Sequential {
        funcs.iter().enumerate().map(emit_at).collect()
    } else {
        funcs.par_iter().enumerate().map(emit_at).collect()
    };
    crate::intern_mode::record(crate::intern_mode::CODEGEN_EMIT, emit_start.elapsed());

    // Reassembly is serial by necessity -- the output is ordered -- so it is the one part of codegen
    // that cannot be parallelised, and it is therefore the one part whose constant factor matters
    // most. Sizing the buffer up front is not a micro-optimisation here: a `String::new()` growing
    // to the several megabytes a real corpus emits reallocates ~20 times, and every reallocation
    // memcpys everything appended so far, so the append loop costs on the order of twice the output
    // size in pure copying. That cost lands entirely on the critical path and grows with the program
    // being compiled, which is exactly the shape that flattens a scaling curve.
    let out_len: usize = emitted
        .iter()
        .filter_map(|e| e.as_ref().ok().map(|(t, ..)| t.len()))
        .sum();
    let mut globals = String::new();
    let mut calls: Vec<(String, FunctionTy)> = Vec::new();
    // First pass gathers only what the *header* needs -- the callee list, the runtime-helper union
    // and the string globals. The bodies are deliberately not touched yet.
    //
    // The declarations depend on `calls`, not on the assembled text, so they can be built before a
    // single byte of body is copied. That is what makes one copy enough: the header is finished
    // first, the final buffer is allocated at its exact size, and the bodies go straight into it.
    // Assembling bodies first forced the old order -- body, then header, then concatenate -- which
    // cost a full copy of a multi-megabyte module per concatenation.
    //
    // A decline is reported for the *first* declining function rather than whichever thread noticed
    // first, so `VX_FLAT_DBG` says the same thing it always did.
    let mut helper_mask = 0u64;
    let mut used_aliases = std::collections::BTreeSet::new();
    for (fi, emission) in emitted.iter_mut().enumerate() {
        let (_, fn_calls, helpers, aliases) = match emission {
            Ok(e) => e,
            Err(why) => {
                if std::env::var("VX_FLAT_DBG").is_ok() {
                    eprintln!(
                        "[flat-dbg] emit declined for fn {}",
                        funcs[fi].0.name.as_ref()
                    );
                }
                return Err(why.clone().into());
            }
        };
        calls.append(fn_calls);
        helper_mask |= *helpers;
        used_aliases.extend(aliases.iter().copied());
        // Only the strings the code takes the address of become globals: an assert message
        // or a spawn's topology name is written into the op itself.
        let strs = string_tables.get(fi).copied().unwrap_or(&[]);
        if strs.is_empty() {
            continue;
        }
        let text = emission.as_ref().map(|(t, ..)| t.as_str()).unwrap_or("");
        // One scan of the text, not one search of it for each string.
        let named = string_globals_named_in(text);
        for (li, s) in strs.iter().enumerate() {
            let n = str_bases[fi] + li;
            if named.contains(&n) {
                globals += &emit_string_global(n, s);
            }
        }
    }
    for table in &registry.const_tables {
        globals += &format!("  {}", table.global_op());
    }
    // Prepend `private` declarations for any runtime print helpers the bodies call (the JIT links
    // their implementations; the AST path declares them the same way). Which ones were determined
    // per function during the parallel emit; this is the union.
    let mut decls = String::new();
    for (i, (name, sig)) in RUNTIME_HELPERS.iter().enumerate() {
        if helper_mask & (1 << i) != 0 {
            decls += &format!("  func.func private @{name}{sig}\n");
        }
    }
    // Declare any *called-but-undefined* callee (an `extern`: no `func.func @name` body emitted in this
    // module) as `func.func private`. The signature comes from the emitted `func.call`, so they match;
    // the JIT links the symbol (libm via `-lm`, `libvx_std_core`, ...). Deduped, in first-seen order.
    let defined: std::collections::HashSet<&str> =
        funcs.iter().map(|(f, _, _)| f.name.as_ref()).collect();
    // Borrows from `calls` rather than cloning each name. The set only needs to answer "seen
    // already", and a corpus with cross-module calls produces one entry here per call site --
    // tens of thousands of `String` allocations to record facts about strings that are already in
    // memory and outlive the loop.
    let mut declared: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for (name, call_sig) in &calls {
        if defined.contains(name.as_str()) || !declared.insert(name.as_str()) {
            continue;
        }
        let sig = registry.fn_sigs.get(name.as_str());
        // A narrow number goes to and from C widened, as `c_widening` says.
        let c_sig = sig.filter(|sig| sig.is_extern(name));
        assert!(
            c_sig.is_none_or(|s| s.params.len() == call_sig.params.len()),
            "each parameter of extern '{name}' is one MLIR parameter"
        );
        let widen = |t: Option<&Type>| t.and_then(crate::codegen::generator::c_widening);
        let params: Vec<String> = (call_sig.params.iter().enumerate())
            .map(|(i, p)| match widen(c_sig.and_then(|s| s.params.get(i))) {
                Some(mark) => format!("{p} {{{mark}}}"),
                None => p.to_string(),
            })
            .collect();
        let ret_sig = match (&call_sig.ret, widen(c_sig.map(|s| &s.ret_ty))) {
            (Some(ret), Some(mark)) => format!(" -> ({ret} {{{mark}}})"),
            (Some(ret), None) => format!(" -> {ret}"),
            (None, _) => String::new(),
        };
        // `vx.c_abi`: `vx-c-abi` passes the arguments and results of an `extern` as the C ABI of
        // the target says.
        let device = sig.is_some_and(|sig| {
            crate::codegen::generator::gets_device_pointer(sig.params.iter().map(peel_wrappers))
        });
        let c_abi = c_sig.is_some();
        let mark = match (device, c_abi) {
            (true, true) => " attributes {vx.c_abi, vx.gets_device_pointer}",
            (true, false) => " attributes {vx.gets_device_pointer}",
            (false, true) => " attributes {vx.c_abi}",
            (false, false) => "",
        };
        decls += &format!(
            "  func.func private {}({}){ret_sig}{mark}\n",
            sym_ref(name),
            params.join(", ")
        );
    }
    // One buffer, one copy of each body, exact capacity, wrapper included.
    //
    // The module text used to be copied three times before anything could parse it: bodies into
    // `out`, then `globals + decls + out` into a result, then a `format!` at each call site to wrap
    // it in `module { … }`. On a 1,000-module corpus that is a 51 MB buffer copied three times and
    // freed twice, and the cost is not the memcpy -- it is faulting in 150 MB of fresh pages, on the
    // critical path, at the end of an otherwise well-parallelised phase.
    //
    // Emitting the wrapper here rather than leaving it to callers is what removes the last of them:
    // a caller that has to wrap the return value cannot avoid copying it.
    // `vx.drops`: the program frees its tensors at its drops (see convert-vx-to-standard).
    let open = format!(
        "module attributes {{vx.drops{}}} {{\n",
        local_devices_attr(local_devices)
    );
    // MLIR wants a type alias defined at the top level, before the module that uses it.
    let mut aliases = String::new();
    // Only field accesses generated by the compiler request these definitions.
    for k in used_aliases {
        if let Some(ty) = ctx.struct_alias_tys.get(k) {
            aliases += &format!("{STRUCT_ALIAS_PREFIX}{k} = {ty}\n");
        }
    }
    const CLOSE: &str = "}\n";
    let mut module = String::with_capacity(
        aliases.len() + open.len() + globals.len() + decls.len() + out_len + CLOSE.len(),
    );
    module.push_str(&aliases);
    module.push_str(&open);
    module.push_str(&globals);
    module.push_str(&decls);
    for emission in emitted.iter().flatten() {
        module.push_str(&emission.0);
    }
    module.push_str(CLOSE);
    // The per-function texts were copied, not consumed, so their allocations are still live. Freeing
    // them here rather than during assembly keeps tens of thousands of frees off the critical path,
    // and every one of them is a *remote* free: built by a worker, released on this thread (#315).
    // `calls` is one entry per emitted call site -- three heap allocations each, all built by
    // workers -- so it is the same remote-free problem in miniature and gets the same treatment.
    // `declared` borrows from it, so this has to come after the declaration loop.
    if sched == crate::config::Schedule::Sequential {
        drop(emitted);
        drop(calls);
    } else {
        emitted.into_par_iter().for_each(drop);
        calls.into_par_iter().for_each(drop);
    }
    Ok(module)
}

/// The numbers `n` of the string globals `@".str.<n>"` that `text` names.
fn string_globals_named_in(text: &str) -> std::collections::HashSet<usize> {
    const PREFIX: &str = "@\".str.";
    let mut named = std::collections::HashSet::new();
    for (at, _) in text.match_indices(PREFIX) {
        let rest = &text[at + PREFIX.len()..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        // A whole name ends with its closing quote.
        if digits > 0 && rest.as_bytes().get(digits) == Some(&b'"') {
            // A number in inline MLIR can be too large for usize.
            if let Ok(n) = rest[..digits].parse() {
                named.insert(n);
            }
        }
    }
    named
}

/// Emit the module-level `llvm.mlir.global` for a string literal: an internal constant array holding
/// the null-terminated bytes, named `@".str.<n>"` to match the `llvm.mlir.addressof` a `PrintStr`
/// emits. The array length is the byte count *including* the terminator.
fn emit_string_global(n: usize, s: &str) -> String {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0); // C-string null terminator (matches the AST path's `format!("{}\0", value)`)
    let escaped = mlir_escape_bytes(&bytes);
    format!(
        "  llvm.mlir.global internal constant @\".str.{n}\"(\"{escaped}\") : !llvm.array<{} x i8>\n",
        bytes.len()
    )
}

/// A function symbol reference for emitted textual MLIR. A name that is a valid bare MLIR symbol
/// (`[A-Za-z_$.][A-Za-z0-9_$.]*` — covers `main`, `add`, `printMemrefF32`, and monomorph names like
/// `f32$sq`) is emitted bare (`@name`), matching the AST path's spelling so FileCheck stays stable.
/// A mangled method name carries `::` (`Vec::with_capacity$i32`), which is MLIR's
/// nested-symbol-reference separator — a bare `@Vec::with_capacity` fails to parse — so such a name
/// is quoted into a single flat symbol (`@"..."`, which links to the same underlying symbol). (#242)
fn sym_ref(name: &str) -> String {
    let bare = !name.is_empty()
        && !name.starts_with(|c: char| c.is_ascii_digit())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '.'));
    if bare {
        format!("@{name}")
    } else {
        format!("@\"{}\"", name.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

/// Escape raw bytes for an MLIR string literal: a printable ASCII byte other than `"` or `\` passes
/// through; everything else (including the null terminator and any non-ASCII byte) becomes a `\XX`
/// two-digit hex escape. Conservative but always valid MLIR.
fn mlir_escape_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if b == b'"' || b == b'\\' || !(0x20..=0x7e).contains(&b) {
            out += &format!("\\{b:02X}");
        } else {
            out.push(b as char);
        }
    }
    out
}

/// ` {alignment = 16 : i64}` when a whole-row vector access is provably 16-byte aligned, else
/// nothing. Without it the memref lowering stamps the element's alignment (4 for f32), NVPTX
/// cannot fuse the access, and a `vector.load` of a row arrives on the device as N scalar
/// `ld.global.b32` -- measured as the per-SM issue bound the vector path exists to fix (Vx#378 R1;
/// with the attribute the same row is four-element `v4` transactions).
///
/// Each access starts at element 0 of a tensor. `off_grid` is the mark of that tensor in
/// `FnEmit::off_grid`: a range such as `v[1..5]` starts 4 bytes into `v`, and an aligned
/// claim there makes x86 stop the program. Without the mark, the tensor starts at a multiple of
/// 16 (`malloc` gives 16 on the host, `cudaMalloc` 256 on the device).
fn vector_align_attr(vecty: &VectorTy, off_grid: bool) -> &'static str {
    use ElementType::*;
    if off_grid {
        return "";
    }
    let esize = match vecty.elem() {
        F32 | I32 | U32 => 4,
        F64 | I64 | U64 | USize => 8,
        F16 | BF16 => 2,
        _ => return "",
    };
    if (vecty.lanes() * esize).is_multiple_of(16) {
        " {alignment = 16 : i64}"
    } else {
        ""
    }
}

/// Coerce a slice-elementwise operand register to a vector of type `want` (matching the AST's
/// `to_vector`): an already-vector operand passes through, a rank-1 memref is `vector.load`ed, and a
/// scalar is `vector.broadcast`ed to the slice width. A half operand widens when `want` is f32.
/// Emits into `body`; returns the vector SSA name. `tag` disambiguates the emitted SSA names.
#[allow(clippy::too_many_arguments)]
fn coerce_vector(
    body: &mut String,
    tag: &str,
    op_reg: u32,
    want: &VectorTy,
    names: &[String],
    mem_of: &[Option<MemrefTy>],
    off_grid: &[bool],
    vec_of: &[Option<VectorTy>],
    etypes: &[Option<ElementType>],
) -> Lowered<String> {
    // Whether a value of element type `have` becomes a `want` lane: it is one already, or it is
    // a half value that widens to f32.
    let widens = |have: &ElementType| {
        if have == want.elem() {
            Ok(false)
        } else if have.is_half() && *want.elem() == ElementType::F32 {
            Ok(true)
        } else {
            Err(crate::emitter_gap!())
        }
    };
    let name = names
        .get(op_reg as usize)
        .ok_or(Decline::TypeNotModelled {
            what: "an operand with no emitted name",
        })?
        .clone();
    if let Some(have) = vec_of
        .get(op_reg as usize)
        .ok_or(Decline::TypeNotModelled {
            what: "an operand with no vector record",
        })?
    {
        // A prior elementwise result. A half one widens when this op computes in f32, as
        // in `(a + b) * x` with f16 `a` and `b` and an f32 `x`.
        if have.lanes() != want.lanes() {
            return Err(crate::emitter_gap!());
        }
        if !widens(have.elem())? {
            return Ok(name);
        }
        let v = format!("%vx{tag}");
        body.push_str(&format!("  {v} = arith.extf {name} : {have} to {want}\n"));
        return Ok(v);
    }
    if let Some(m) = mem_of
        .get(op_reg as usize)
        .ok_or(crate::emitter_gap!())?
        .clone()
    {
        let off = off_grid.get(op_reg as usize).copied().unwrap_or(true);
        let c0 = format!("%vc{tag}");
        let v = format!("%vl{tag}");
        body.push_str(&format!("  {c0} = arith.constant 0 : index\n"));
        let row_elem = m.elem().element();
        // Half-precision STORAGE widens on load (Vx#320): load the narrow vector and
        // `arith.extf` it wide. The narrow row still earns the alignment attribute on its own
        // terms (64 halves are 128 bytes -- v8 packs).
        if widens(&row_elem)? {
            let nvec = want.with_elem(&row_elem).ok_or(crate::emitter_gap!())?;
            let nal = vector_align_attr(&nvec, off);
            let nv = format!("%vn{tag}");
            body.push_str(&format!(
                "  {nv} = vector.load {name}[{c0}]{nal} : {m}, {nvec}\n"
            ));
            body.push_str(&format!("  {v} = arith.extf {nv} : {nvec} to {want}\n"));
            return Ok(v);
        }
        let al = vector_align_attr(want, off);
        body.push_str(&format!(
            "  {v} = vector.load {name}[{c0}]{al} : {m}, {want}\n"
        ));
        return Ok(v);
    }
    if let Some(se) = etypes
        .get(op_reg as usize)
        .ok_or(crate::emitter_gap!())?
        .clone()
    {
        // A half scalar widens before it is broadcast, the same way a half row does
        // (Vx#320). Broadcasting it as if it were already the lane type names the wrong type
        // for the value and the module does not parse.
        let mut name = name;
        let et = mlir_scalar(want.elem()).ok_or(crate::emitter_gap!())?;
        if se != *want.elem() {
            if !se.is_float() {
                return Err(Decline::TypeNotModelled {
                    what: "a non-float scalar operand of an elementwise slice op",
                });
            }
            let se_mlir = mlir_scalar(&se).ok_or(crate::emitter_gap!())?;
            let w = format!("%vw{tag}");
            body.push_str(&format!("  {w} = arith.extf {name} : {se_mlir} to {et}\n"));
            name = w;
        }
        let v = format!("%vb{tag}");
        body.push_str(&format!(
            "  {v} = vector.broadcast {name} : {et} to {want}\n"
        ));
        return Ok(v);
    }
    Err(Decline::TypeNotModelled {
        what: "an operand that cannot be coerced to a vector",
    })
}

/// Comma-join integers (for `sizes: [..]` / `strides: [..]` lists).
fn join_i64(xs: &[i64]) -> String {
    xs.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The static MLIR memref type string for a tensor type, e.g. `(i32, ["4"]) -> "memref<4xi32>"`. A
/// non-numeric dim becomes `?` (dynamic). `None` for a non-scalar element.
/// The LLVM form of a rank-`rank` memref descriptor: the allocated and aligned pointers, an
/// offset, and a size and a stride per rank. `finalize-memref-to-llvm` gives a memref value this
/// shape, so a `builtin.unrealized_conversion_cast` between the two reconciles to nothing.
fn tensor_memref_ty(elem: &ElementType, shape: &[String]) -> Option<MemrefTy> {
    let dims = shape.iter().map(|d| d.parse::<i64>().ok()).collect();
    Some(MemrefTy::new(dims, ScalarTy::of(elem)?))
}

/// The slot of a local: the memory that holds its value. A `Store` writes the value and a
/// `SlotLoad` reads it back, each with the operation that the kind of slot needs.
#[derive(Clone, Debug)]
pub(crate) enum Slot {
    /// A rank-0 memref, `memref<T>`, which `memref.store` and `memref.load` reach.
    Memref(SlotValue),
    /// An `llvm.alloca` of one value, which `llvm.store` and `llvm.load` reach. The slot is a
    /// `!llvm.ptr`, so `&x` can give it out.
    Alloca(SlotValue),
}

/// The type of the value in a slot.
#[derive(Clone, Debug)]
pub(crate) enum SlotValue {
    Scalar(ElementType),
    Vector(VectorTy),
    /// A pointer, `!llvm.ptr`.
    Pointer,
    /// A tensor: its memref type.
    Tensor(MemrefTy),
}

impl SlotValue {
    /// The MLIR type of the value.
    pub(crate) fn mlir(&self) -> Lowered<String> {
        Ok(match self {
            SlotValue::Scalar(e) => mlir_scalar(e).ok_or(crate::emitter_gap!())?.to_string(),
            SlotValue::Vector(v) => v.to_string(),
            SlotValue::Pointer => "!llvm.ptr".to_string(),
            SlotValue::Tensor(mt) => mt.to_string(),
        })
    }
}

/// Everything one function's instruction walk needs: the read-only context, the per-register
/// tables it fills in as it goes, and the MLIR text it appends to. The flat path has no AST to
/// consult, so an instruction that needs an *operand's* type recovers it from the table the
/// producing instruction wrote. Each opcode family lives in its own `impl` block under
/// `codegen/flat/emit/`.
pub(crate) struct FnEmit<'a> {
    pub(crate) func: &'a Function,
    pub(crate) types: &'a [TypeId],
    pub(crate) ctx: &'a EmitCtx,
    /// Base index of this function's slice of the module-level string globals.
    pub(crate) str_base: usize,
    /// This function's string side table, indexed by an instruction's `imm`. `PrintStr` and
    /// `StringConst` reach their bytes through a module-level global; `Abort` needs the text
    /// itself, because `cf.assert` carries its message as an inline attribute.
    pub(crate) strings: &'a [String],
    /// The file the function is written in, which each `spawn` of a task in it names.
    pub(crate) file: Option<&'a str>,
    /// This function's inline `mlir!` blocks and the base their wrappers are numbered from.
    pub(crate) inline_base: usize,
    pub(crate) inline_blocks: &'a [crate::hir::flatten::InlineBlock],
    /// The private wrapper functions the inline blocks became, emitted after this function.
    pub(crate) wrappers: String,
    /// The function's scalar return element, when it has one — a `Ret` of a differently-typed
    /// value converts to this.
    pub(crate) ret_elem: Option<ElementType>,
    /// The caller-allocated return slot, for a function returning a statically shaped tensor:
    /// its SSA name and memref type. The function then returns nothing and writes its result
    /// into this buffer, which the caller owns. `None` for every other return type, which still
    /// returns by value. See `returns_through_slot`.
    pub(crate) ret_slot: Option<(String, MemrefTy)>,
    /// How far the declared parameters are shifted in the MLIR signature. The return slot is the
    /// first parameter when there is one, so `fn f(a, b)` becomes `@f(%ret, %arg1, %arg2)` and a
    /// `Load` of declared parameter `i` names `%arg{i + 1}`.
    pub(crate) arg_offset: u32,
    /// The stream position of the `TensorAlloc` that builds the returned buffer, when the
    /// function has one and it can write straight into the return slot. That allocation then
    /// emits nothing at all and its register *is* the slot. See `nrvo_alloc_of`.
    pub(crate) nrvo_alloc: Option<usize>,
    /// Alias-scope metadata for place-write field stores: each tagged store's stream position ->
    /// its own alias-scope `distinct[]` id and its disjoint-sibling ids. Numbered from the
    /// module-global counter, so scopes stay distinct across functions.
    pub(crate) alias_scope_of: HashMap<usize, (u32, Vec<u32>)>,
    /// The `?n` multiple-of assume marks of each open device region: one `(start, end, arg)`
    /// per parameter assumed, positions into `body`, pushed at `Spawn` and consumed at
    /// `SpawnEnd`, which prunes the marks for parameters the region body never reads.
    pub(crate) mult_of_marks: Vec<Vec<(usize, usize, String)>>,
    /// Callees this function reaches, collected so the module can declare them.
    pub(crate) calls: &'a mut Vec<(String, FunctionTy)>,
    /// Struct aliases written by field accesses, excluding user-written inline MLIR.
    pub(crate) used_struct_aliases: &'a mut std::collections::BTreeSet<usize>,
    /// The SSA name each register carries.
    pub(crate) names: Vec<String>,
    /// The scalar element type each register carries, indexed by register (= instruction position
    /// in the stream) — the type-valued parallel to `names`. As the stream is walked, each
    /// value-producing instruction records its result type here, so any later instruction can
    /// recover the type of a register it *reads*. This is the flat-driven stand-in for reading an
    /// operand's type off the AST: there is no AST node to consult, so types are reconstructed on
    /// the way.
    ///
    /// Why not just read each instruction's own `type_idx`? Most values are self-describing that
    /// way, but two consumers need an *operand's* type, which their own `type_idx` doesn't give:
    ///   - `Cmp`: its own result type is `bool`, but choosing `cmpi`/`cmpf` + the signed/unsigned
    ///     predicate needs the *operands'* type -> `etypes[operand1]`.
    ///   - `Store`: an effect instruction (its `type_idx` is the no-type sentinel), but printing
    ///     `memref<T>` needs the slot's element type -> the `Alloca` records it, `Store` reads it
    ///     back.
    ///
    /// Calls use it too: a `func.call`'s argument types come from `etypes[arg_reg]`.
    ///
    /// Scalar-only today (`ElementType`); widening it to tensor/aggregate types is future work
    /// (#200).
    pub(crate) etypes: Vec<Option<ElementType>>,
    /// The type of the value in each register: the type of the instruction that made it. A
    /// tensor's memref keeps no sign, so a comparison of two tensors reads the sign here.
    pub(crate) reg_type: Vec<Option<TypeId>>,
    /// The aggregate GID for each register that is a struct-slot pointer (from an aggregate
    /// `Alloca`), so a `FieldLoad`/`FieldStore` on that slot recovers the struct's `!llvm.struct`
    /// type and field indices. The aggregate analogue of `etypes` (kept separate: struct slots are
    /// pointers, not scalar values).
    pub(crate) agg_of: Vec<Option<TypeId>>,
    /// The aggregate GID for each register that holds a struct *value* (not a slot pointer): an
    /// aggregate `SlotLoad`, an aggregate-element `PtrIndex` read, or a struct-returning `Call`.
    /// Lets a consumer (a by-value call argument, a `PtrStore` of the value) print the
    /// `!llvm.struct` type. The value analogue of `agg_of` (which tracks struct *slots*).
    pub(crate) agg_val_of: Vec<Option<TypeId>>,
    /// The memref type string for each register that holds a tensor (from `TensorAlloc`), so a
    /// `TensorIndex`/`TensorStore` on it prints the right `memref<...>`.
    pub(crate) mem_of: Vec<Option<MemrefTy>>,
    /// Whether the tensor in each register can start at an address that is not a multiple of 16.
    /// A new tensor starts at a multiple of 16. A range, a view from a pointer and a `&` tensor
    /// parameter can start anywhere. A row starts at a multiple of 16 when its tensor does and the
    /// rows are a multiple of 16 bytes apart. A tensor local keeps the mark on its slot register.
    pub(crate) off_grid: Vec<bool>,
    /// The tensor slots that a load read while their mark in `off_grid` was clear.
    pub(crate) slots_read_on_grid: HashSet<usize>,
    /// For a scalar-element *place* register (a `TensorIndex` with `imm = 1`): the base memref
    /// name, an `index`-typed index SSA name, and the base memref type — everything the following
    /// `TensorStore` needs to emit `memref.store %v, %base[%idx]`.
    pub(crate) place_of: Vec<Option<(String, String, MemrefTy)>>,
    /// For a raw-pointer element *place* register (a `PtrIndex` with `imm = 1`): the pointee
    /// element's MLIR type, so the following `PtrStore` prints
    /// `llvm.store %v, %place : {elem}, !llvm.ptr`. The place register itself already holds the
    /// GEP'd element pointer (in `names`).
    pub(crate) pptr_elem: Vec<Option<MlirTy>>,
    /// The vector type of each register holding an elementwise (slice) result, so a row
    /// `TensorStore` `vector.store`s it and a further elementwise passes it through.
    pub(crate) vec_of: Vec<Option<VectorTy>>,
    /// Whether each register holds an opaque `!llvm.ptr` *value* (a string const, a pointer param,
    /// a pointer-returning call, or a load from a pointer slot) — so a `Call` arg / `func.return`
    /// types it as `!llvm.ptr`. The pointer analogue of `etypes`.
    pub(crate) ptr_of: Vec<bool>,
    /// The slot that each `Alloca` register is, other than the slot of a struct, which
    /// `agg_of` gives.
    pub(crate) slot_of: Vec<Option<Slot>>,
    /// The function body's MLIR text, appended to as the walk proceeds.
    /// The function's entry block, for allocations that must happen once.
    ///
    /// A stack slot emitted where its `let` appears sits inside whatever loop
    /// encloses it, and an `alloca` is only given back when the function
    /// returns -- so a slot in a loop body grows the stack once per iteration.
    /// A nest running a couple of million times then exhausts it and the
    /// program dies with SIGSEGV having compiled cleanly.
    ///
    /// These allocations take no operands, so hoisting them is always valid:
    /// the entry block dominates every use, and each iteration stores its own
    /// value into the slot before reading it.
    pub(crate) entry: String,
    pub(crate) body: String,
    /// Whether the block currently being emitted has a terminator yet (a block must end in one).
    pub(crate) terminated: bool,
    /// Argument value registers accumulated by the `Arg`s that immediately precede a `Call`; the
    /// `Call` consumes its `imm` trailing entries (a nested inner call sits between its own `Arg`s
    /// and the outer ones, so each call's args are exactly the tail — see `flatten::lower_call`).
    pub(crate) pending_args: Vec<u32>,
    /// The open `vx.spawn` regions, innermost last: each is its topology, for `SpawnEnd` to
    /// stamp the `topology` attribute, and where in `body` its op begins, so a region with a
    /// value can be given its result name when the value is known. Empty outside a spawn.
    /// The third field is the spawn's name index, as its `imm` carries it.
    /// The fourth field is max_registers (maxnreg).
    pub(crate) spawn_stack: Vec<(i64, usize, u64, u64)>,
    /// For each open `vx.spawn`, where its stack slots go: the end of the slots in its first
    /// block for a region with `across` loops, and `None` for another region.
    pub(crate) region_slots: Vec<Option<usize>>,
    /// The attributes of the next `cf.br`, from a `LoopHint` just before it.
    pub(crate) loop_hint: Option<String>,
    /// The next `distinct[]` id of this function's block, after its alias scopes.
    pub(crate) next_distinct: u32,
    /// Per-function sub-space bump allocator (space dispatch id -> next free byte), mirroring the
    /// AST path's `MeliorGenerator::subspace_offsets`: each `Transfer` into a granule'd space
    /// claims the next granule-rounded `offset` and advances the cursor, so both paths assign
    /// identical offsets. Reset per function, as in the AST codegen.
    pub(crate) subspace_offsets: HashMap<u64, u64>,
    /// The tensors a `::new()` or `::fill(v)` writes right after they are allocated.
    pub(crate) filled: std::collections::HashSet<usize>,
    /// A filled tensor placed on a device: filled on the host, then copied to this topology.
    pub(crate) copy_after_fill: HashMap<usize, i32>,
    /// The open `affine.for` loops, outermost first.
    pub(crate) affine_loops: Vec<AffineLoop>,
    /// The value of each integer `Const`, so that a loop bound can be a number.
    pub(crate) int_consts: HashMap<usize, i64>,
}

/// An open `affine.for`.
pub(crate) struct AffineLoop {
    /// Where the loop's text starts in `body`.
    pub(crate) at: usize,
    /// The loop's index, of type `index`.
    pub(crate) index: String,
    /// The register of the loop variable.
    pub(crate) var: usize,
    /// The body is in an `scf.execute_region`.
    pub(crate) branches: bool,
}

impl<'a> FnEmit<'a> {
    /// The scalar element type a type-stream index names, if it names one.
    pub(crate) fn ty_at(&self, ti: u32) -> Option<ElementType> {
        elem_of_gid(*self.types.get(ti as usize)?)
    }

    /// The caller's return slot, when the instruction at `idx` is the one whose buffer the
    /// function returns and that buffer has exactly the slot's shape.
    ///
    /// A producer that allocates a fresh buffer of the full result shape calls this first: a
    /// `Some` means it should build into the slot and allocate nothing, which is what turns
    /// `return <a tensor this function computed>` into a write straight to the caller's memory.
    /// The shape check is what keeps a differently shaped intermediate out of the slot.
    pub(crate) fn nrvo_slot(&self, idx: usize, memty: &MemrefTy) -> Option<String> {
        if self.nrvo_alloc != Some(idx) {
            return None;
        }
        let (slot, slot_ty) = self.ret_slot.as_ref()?;
        (slot_ty == memty).then(|| slot.clone())
    }

    /// The scalar element type a register carries, if the producing instruction recorded one.
    pub(crate) fn elem_at(&self, r: u32) -> Option<ElementType> {
        self.etypes.get(r as usize)?.clone()
    }

    /// Store the vector `val` in the tensor `dst`, from element 0. `c0` is the name for the index,
    /// and `off_grid` is the mark of `dst` (see `vector_align_attr`).
    pub(crate) fn emit_vector_store(
        &mut self,
        c0: &str,
        val: &str,
        vecty: &VectorTy,
        dst: &str,
        memty: &MemrefTy,
        off_grid: bool,
    ) {
        let al = vector_align_attr(vecty, off_grid);
        self.body += &format!("  {c0} = arith.constant 0 : index\n");
        self.body += &format!("  vector.store {val}, {dst}[{c0}]{al} : {memty}, {vecty}\n");
    }

    /// Store the vector `val` in a new heap buffer, for an owner that frees the buffer later.
    /// Returns the name and the type of the buffer.
    pub(crate) fn store_vector_in_new_buffer(
        &mut self,
        tag: &str,
        val: &str,
        vecty: &VectorTy,
    ) -> Lowered<(String, MemrefTy)> {
        let lanes = i64::try_from(vecty.lanes()).expect("a row length must fit in i64");
        let elem = ScalarTy::of(vecty.elem()).ok_or(crate::emitter_gap!())?;
        let memty = MemrefTy::new(vec![Some(lanes)], elem);
        let buf = format!("%rowbuf{tag}");
        self.body += &format!("  {buf} = memref.alloc() : {memty}\n");
        self.emit_vector_store(&format!("%rowc{tag}"), val, vecty, &buf, &memty, false);
        Ok((buf, memty))
    }

    /// Whether the register holds a tensor as a vector and not as a buffer, as the sum of two
    /// rows is. A value of a vector type such as `<4 x f32>` is not a tensor.
    pub(crate) fn tensor_in_a_vector(&self, r: usize) -> Option<VectorTy> {
        let gid = self.reg_type.get(r).copied().flatten()?;
        self.ctx.tensors.get(&gid)?;
        self.vec_of.get(r).cloned().flatten()
    }

    /// Emit one instruction into `body`. An opcode outside the flat subset declines, and
    /// the AST path stays the oracle for the whole function.
    /// Where a stack slot's allocation belongs.
    ///
    /// The function's entry block, so a slot inside a loop is taken once rather
    /// than once per iteration -- except inside a `vx.spawn`, where hoisting
    /// past the region boundary would change what the program means. A slot
    /// lifted out of a spawn stops being the region's own and becomes a value
    /// defined above it, which outlining then captures and passes in: a device
    /// kernel would receive a host stack pointer for what should be its own
    /// scratch. So a region keeps its slots, and a `let` in a loop *inside* a
    /// spawn still allocates per iteration.
    pub(crate) fn emit_slot(&mut self, text: &str) {
        // A region with `across` loops keeps its slots in its own first block, which every
        // block of the region is under.
        if let Some(Some(at)) = self.region_slots.last_mut() {
            self.body.insert_str(*at, text);
            *at += text.len();
            return;
        }
        match self.spawn_stack.last() {
            // A device region is outlined into its own function, so a slot
            // lifted out of it stops being the kernel's own scratch and becomes
            // a value defined above it -- which outlining captures and passes
            // in, handing a device kernel a host stack pointer. Those stay.
            Some((t, ..)) if *t != 0 => self.body += text,
            // A host region is inlined where it was written, so its slots
            // belong to the enclosing function like any other.
            _ => self.entry += text,
        }
    }

    pub(crate) fn step(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        match ins.opcode {
            // Parameter materialization: the register *is* the block argument, no op emitted. A
            // scalar param records its element type; a tensor param records its memref type (from the
            // side table) so later index/store ops address it.
            Opcode::Load => self.op_load(idx, ins),
            Opcode::Const => self.op_const(idx, ins),
            // Arithmetic: scalar (a scalar-GID result) or *elementwise* over a rank-1 float slice (a
            // tensor-GID result). The scalar form is `arith.{addi,mulf,…}`; the elementwise form
            // coerces each operand to a `vector<Nxf32>` (`vector.load`/`broadcast`), applies
            // `arith.{addf,subf,mulf,divf}`, and yields a vector that a row `TensorStore` writes back.
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Rem
            | Opcode::BitAnd
            | Opcode::BitOr
            | Opcode::BitXor
            | Opcode::Shl
            | Opcode::Shr => self.op_binary(idx, ins),
            // Scalar comparison → `i1`; the relation is in `imm`, the operand type comes from the
            // first operand's tracked type (this instruction's own type is `bool`, the result).
            Opcode::Cmp => self.op_cmp(idx, ins),
            // Arithmetic negation `-x` (#214). `type_idx` is the result (= operand) scalar type. Float
            // → `arith.negf`; integers have no `negi`, so `0 - x` via `arith.subi`.
            Opcode::Neg => self.op_neg(idx, ins),
            // Logical / bitwise not `!x` (#214): `x ^ all-ones` (`1` for a bool `i1`, `-1` for ints).
            Opcode::Not => self.op_not(idx, ins),
            // Scalar `as` cast (#214): `type_idx` is the *target* type, `operand1` the source value
            // (whose type comes from its tracked `etypes`). The right `arith` conversion is chosen by
            // the source/target kinds + widths; a same-type cast is a no-op that just aliases.
            Opcode::Cast => self.op_cast(idx, ins),
            // A named local's stack slot. A scalar slot is a rank-0 memref (matching the AST codegen's
            // scalar locals); an aggregate (struct) slot is an `llvm.alloca` of the `!llvm.struct`
            // type, its pointer tracked in `agg_of` so field ops can address it.
            Opcode::Alloca => self.op_alloca(idx, ins),
            // Store a value into a slot (no result). A scalar slot is a rank-0 `memref`; an aggregate
            // slot (a struct value spilled from a struct-returning call) is an `llvm.store` (#215).
            Opcode::Store => self.op_store(idx, ins),
            // Load a value back from a slot; the result type is the slot's element (this
            // instruction's own `type_idx`).
            Opcode::SlotLoad => self.op_slot_load(idx, ins),
            // Block markers → MLIR blocks. Block 0 is the func's entry block (implicit; it carries the
            // params), so it gets no label; every other id opens `^bbN:`.
            Opcode::BlockStart => self.op_block_start(idx, ins),
            Opcode::AffineFor => self.op_affine_for(idx, ins),
            Opcode::AffineForEnd => self.op_affine_for_end(idx, ins),
            Opcode::Br => self.op_br(idx, ins),
            // `imm` packs the two targets as `then | (else << 32)` (see `flatten::pack_targets`).
            Opcode::CondBr => self.op_cond_br(idx, ins),
            Opcode::Ret => self.op_ret(idx, ins),
            // One argument of the following `Call`: record its value register (no op emitted).
            Opcode::Arg => self.op_arg(idx, ins),
            // A fixed-arity call. `type_idx` is the callee's GID (resolved to name + return type via
            // `ctx.callees`); `imm` is the arg count, taken from the tail of `pending_args`. Emit
            // `%r = func.call @name(%a, %b) : (Ta, Tb) -> Tret`.
            Opcode::Call => self.op_call(idx, ins),
            // Materialize a function pointer for a named function: `type_idx` is the target's GID
            // (name via `ctx.callees`, signature via `ctx.func_sigs`). Emit `func.constant @name : sig`
            // then cast the `FunctionType` value to an opaque `!llvm.ptr` (the ABI of a fn pointer),
            // tracked in `ptr_of`. (#242)
            Opcode::FuncConst => self.op_func_const(idx, ins),
            // An indirect call through a function pointer. `operand1` is the callee `!llvm.ptr`, `imm`
            // the arg count (the tail of `pending_args`, like `Call`), and this instruction's `type_idx`
            // the scalar return type. Reconstruct the function type `(arg types)->ret` from the actual
            // args, cast the pointer to it, and `func.call_indirect`. (#242)
            Opcode::CallIndirect => self.op_call_indirect(idx, ins),
            Opcode::TensorElementAddress => self.op_tensor_element_address(idx, ins),
            Opcode::AutoDiff => self.op_autodiff(idx, ins),
            Opcode::TensorLoad => self.op_tensor_load(idx, ins),
            Opcode::TensorDim => self.op_tensor_dim(idx, ins),
            Opcode::CheckAggregate => {
                let expected = self.types.get(ins.type_idx.0 as usize).copied();
                let actual = self.agg_of.get(ins.operand1.0 as usize).copied().flatten();
                if expected.is_none() || actual != expected {
                    if std::env::var_os("VX_FLAT_DBG").is_some() {
                        eprintln!(
                            "[flat-dbg] aggregate check expected {expected:?}, actual {actual:?}"
                        );
                    }
                    return Err(Decline::TypeNotModelled {
                        what: "an aggregate base whose layout does not match its declared type",
                    });
                }
                Ok(())
            }
            // Store a field by explicit index, with the stored value in operand2.
            Opcode::FieldStore => self.op_field_store(idx, ins),
            // Load a field by index, or an enum payload by variant and payload position.
            Opcode::FieldLoad | Opcode::EnumPayloadLoad => self.op_field_load(idx, ins),
            // The address of a by-value nested-aggregate field (`&outer.inner`): GEP to the field and
            // yield the pointer, tracked as an aggregate slot (its layout GID from `type_idx`), so a
            // chained field access or a method receiver addresses through it. (#242)
            Opcode::FieldAddr => self.op_field_addr(idx, ins),
            // Allocate a tensor buffer (`Tensor<T>([..])`): a static `memref` of the shape recovered
            // from the side table by GID. Its register is tracked in `mem_of` for later index/store.
            Opcode::TensorAlloc => self.op_tensor_alloc(idx, ins),
            // Zero the buffer a preceding `TensorAlloc` produced (`::new()` rather than
            // `::uninit()`): `linalg.fill`, the same fill a matmul emits before accumulating.
            Opcode::TensorZero => self.op_tensor_zero(idx, ins),
            // Fill the buffer a preceding `TensorAlloc` produced with a value (`::fill(v)`).
            Opcode::TensorFill => self.op_tensor_fill(idx, ins),
            // A rank-2 view over caller-owned memory: a memref descriptor built over the pointer.
            Opcode::TensorView => self.op_tensor_view(idx, ins),
            Opcode::InlineMlir => self.op_inline_mlir(idx, ins),
            Opcode::TensorReshape => self.op_tensor_reshape(idx, ins),
            Opcode::TensorTranspose => self.op_tensor_transpose(idx, ins),
            Opcode::TensorPad => self.op_tensor_pad(idx, ins),
            Opcode::TensorMap => self.op_tensor_map(idx, ins),
            Opcode::TensorCast => self.op_tensor_cast(idx, ins),
            Opcode::TensorReduce => self.op_tensor_reduce(idx, ins),
            Opcode::TensorClone => self.op_tensor_clone(idx, ins),
            Opcode::TensorDataPtr => self.op_tensor_data_ptr(idx, ins),
            // Index a tensor along its outermost dimension. `operand1` is the base tensor (memref),
            // `operand2` the index (`arith.index_cast` to `index`). A scalar-element result
            // (`type_idx` is a scalar GID) is a value read (`imm = 0` → `memref.load`) or an element
            // *place* (`imm = 1` → recorded for the following `TensorStore`). A sub-view result (a
            // tensor GID) rank-reduces the base to a row via `memref.reinterpret_cast` (contiguous
            // base only; a further sub-view of a strided row is deferred).
            Opcode::TensorIndex => self.op_tensor_index(idx, ins),
            // `q[a..b]`: rows `a` to `b - 1` as a window onto `q`'s memory (contiguous base only).
            Opcode::TensorRange => self.op_tensor_range(idx, ins),
            // Reduce a rank-1 float slice to a scalar. `operand1` (and `operand2` for `dot`) are the
            // slices; `imm` the kind (0 = dot, 1 = sum, 2 = max, 3 = min). Each slice is `vector.load`ed
            // to a `vector<Nxf32>`; `dot` fuses the two with `arith.mulf`; then `vector.reduction`.
            // Float only, matching the AST oracle (`vector<Nxf32>` → `f32`).
            // `matmul_into(&mut dst, &a, &b)` (no result): `linalg.fill` + `linalg.matmul` on the
            // three whole-tensor memrefs, the same pair the AST path builds -- and the exact shape
            // `kernelKindOf` classifies, so a spawn whose whole job is this op still routes to
            // cuBLAS. The destination register rides the imm (see `Opcode::MatmulInto`).
            Opcode::Matmul => self.op_matmul(idx, ins),
            Opcode::MatmulInto => self.op_matmul_into(idx, ins),
            Opcode::ElementwiseInto => self.op_elementwise_into(idx, ins),
            Opcode::VectorSplat => self.op_vector_splat(idx, ins),
            Opcode::VectorInsert => self.op_vector_insert(idx, ins),
            // Store into a tensor place (no result). A scalar-element place (an `imm = 1`
            // `TensorIndex`) → `memref.store`; a row/sub-view place (an `imm = 0` `TensorIndex`, a row
            // memref in `mem_of`) takes an elementwise vector value → `vector.store`.
            Opcode::TensorStore => self.op_tensor_store(idx, ins),
            // Move a tensor to a memory space: `operand1` is the source, `imm` the target space's
            // dispatch id, `type_idx` the result tensor (same element + shape). Emits `vx.transfer`
            // (generic form) with `target_topology`; the vx→standard lowering turns it into an
            // alloc + `memref.copy` (it ignores the source's layout suffix, so the result is a plain
            // `memref<NxT>`). When the target space declares a sub-space descriptor, re-attach the
            // scheduling attrs (`space`/`within`/`granule`/`capacity`/`scope` + a bump-allocated
            // `offset`/`slots`) the AST path emits — a device backend needs them to place the tile
            // into VMEM/TMEM, and they are dropped otherwise.
            Opcode::Transfer => self.op_transfer(idx, ins),
            // Print a value (no result). A tensor is `memref.cast`'d to an unranked memref and passed
            // to the `printMemref*` runtime helper; a scalar goes to `vx_print_*`. These are the same
            // helpers the AST path calls; `emit_module_mlir` prepends their `private` declarations.
            Opcode::Print => self.op_print(idx, ins),
            // Open a `vx.spawn` region (generic form). The op is inline in the enclosing block, which
            // continues after it; the instructions up to the matching `SpawnEnd` form the region body.
            // The ops immediately after `Spawn` (a control-flow body's setup, before its first explicit
            // block) go in the region's entry block, so open a label for it. `imm` is the topology
            // dispatch id (the same value the AST path emits as `vx.spawn`'s `topology` attribute).
            Opcode::Spawn => self.op_spawn(idx, ins),
            // Close the `vx.spawn` region: terminate its last block with `vx.yield` (unless a body
            // terminator already ended it), stamp the `topology` attribute, and resume emitting into
            // the enclosing block (which the spawn op did not terminate).
            Opcode::SpawnEnd => self.op_spawn_end(idx, ins),
            Opcode::TaskTakes => self.op_task_takes(ins),
            Opcode::TasksWait => {
                let join = if ins.imm == 1 { " {join}" } else { "" };
                self.body += &format!("  \"vx.tasks_wait\"(){join} : () -> ()\n");
                Ok(())
            }
            Opcode::TaskFailed => {
                self.body += "  func.call @vx_task_failed() : () -> ()\n";
                Ok(())
            }
            Opcode::CancelOff => {
                let limit = self
                    .names
                    .get(ins.operand1.0 as usize)
                    .ok_or(crate::emitter_gap!())?
                    .clone();
                self.body += &format!("  func.call @vx_cancel_off({limit}) : (i64) -> ()\n");
                Ok(())
            }
            Opcode::CancelOn => {
                self.body += "  func.call @vx_cancel_on() : () -> ()\n";
                Ok(())
            }
            // `VxLowering` waits for the task before this use of its value, and erases it.
            Opcode::TaskJoin => {
                let r = ins.operand1.0 as usize;
                let v = self.names.get(r).ok_or(crate::emitter_gap!())?.clone();
                let ty = self.value_mlir_ty(r)?;
                self.body += &format!("  \"vx.task_join\"({v}) : ({ty}) -> ()\n");
                Ok(())
            }
            // A way out of the region before its end. `VxLowering` sends each `vx.yield` of a
            // `tasks` block to the code after the block. An exit from a task gives the value of
            // the task, and the task stores it and ends.
            Opcode::RegionExit => {
                if self.types.get(ins.type_idx.0 as usize).is_some() {
                    self.yield_value(idx, ins.operand1.0 as usize)?;
                } else {
                    self.body += "  \"vx.yield\"() : () -> ()\n";
                }
                self.terminated = true;
                Ok(())
            }
            // Print a string literal (no result): take the address of the module-level global emitted
            // for this string (`@".str.<n>"`, `n = str_base + imm`) and call the `@vx_print_str` runtime
            // helper. `emit_module_mlir` emits the global's bytes and the helper's `private` decl.
            // Conditional abort -- `assert`, and `abort()` with a constant-false condition.
            // `cf.assert` rather than a hand-written branch onto a call, because MLIR lowers it
            // for whichever target the code reaches: `puts` + `abort` + `unreachable` on the
            // host, `__assertfail` inside a kernel. It is also an ORDINARY op, not a
            // terminator, so it needs no block splitting here.
            // Block-level sync (Vx#379). A registered op with no results and no Pure trait, so
            // the greedy folder cannot erase it before the device clone rewrites it to
            // `gpu.barrier`; the host lowering erases it instead (a serial loop IS the barrier).
            Opcode::Barrier => self.op_barrier(idx, ins),
            Opcode::LaunchDim => self.op_launch_dim(idx, ins),
            Opcode::LoopHint => self.op_loop_hint(idx, ins),
            Opcode::LaneCall => self.op_lane_call(idx, ins),
            Opcode::AcrossId => self.op_across_id(idx, ins),
            Opcode::AcrossRegion => self.op_across_region(idx, ins),
            Opcode::TensorDrop => self.op_tensor_drop(idx, ins),
            Opcode::LifetimeStart => self.op_lifetime(ins, "start"),
            Opcode::LifetimeEnd => self.op_lifetime(ins, "end"),
            Opcode::Abort => self.op_abort(idx, ins),
            Opcode::Panic => self.op_panic(ins),
            Opcode::PrintStr => self.op_print_str(idx, ins),
            Opcode::PrintStream => self.op_print_stream(idx, ins),
            // A string literal in value position (#231): take the address of the module-level global
            // (`@".str.<n>"`, `n = str_base + imm`, the same numbering as `PrintStr`) as a first-class
            // `!llvm.ptr` value — what a `let s = "…"` binds or a string argument passes. The global's
            // bytes are emitted by `emit_module_mlir` from the string side table.
            Opcode::StringConst => self.op_string_const(idx, ins),
            Opcode::ConstTable => self.op_const_table(idx, ins),
            // Index a raw pointer `p[i]` (`p : *mut T`): GEP the element, then either load it (a value
            // read) or hand back the element pointer as a store place. `operand1` is the base pointer,
            // `operand2` the (scalar) index, `type_idx` the pointee element type. The GEP's base
            // element type sets the stride, so `p[i]` addresses `base + i * sizeof(T)`. (#242)
            Opcode::PtrIndex => self.op_ptr_index(idx, ins),
            // Store into a raw-pointer place (no result): `operand1` is the `PtrIndex` place (the GEP'd
            // element pointer), `operand2` the value, and the pointee element type comes from the
            // place. (#242)
            Opcode::PtrStore => self.op_ptr_store(idx, ins),
            // Anything else (spawn, matmul, …) is outside this subset.
            _ => Err(Decline::Unsupported {
                what: "an opcode the emitter has no case for",
            }),
        }
    }
}

/// Emit a `func.func` for `func` from its flat HIR body, or a `Decline` naming the first construct
/// outside the current subset (scalar arithmetic + intra-function control flow + fixed-arity scalar
/// calls + all-scalar-field struct construction/field access; the AST path stays the oracle there).
/// `ctx` resolves the callee/struct GIDs the stream references. The returned text is a bare
/// `func.func` op; wrap it in a `module { … }` before parsing.
#[allow(clippy::too_many_arguments)]
pub fn emit_function_mlir(
    func: &Function,
    hir: &[HirInstruction],
    types: &[TypeId],
    ctx: &EmitCtx,
    calls: &mut Vec<(String, FunctionTy)>,
    str_base: usize,
    // This function's string side table, indexed by an instruction's `imm`. `PrintStr` and
    // `StringConst` reach their bytes through a module-level global; `Abort` needs the text
    // itself, because `cf.assert` carries its message as an inline attribute.
    strings: &[String],
    // This function's inline `mlir!` blocks, and the module-wide base their wrappers are
    // numbered from.
    inline_base: usize,
    inline_blocks: &[crate::hir::flatten::InlineBlock],
    alias_stores: &[(usize, usize, Vec<usize>)],
    distinct_ctr: &mut u32,
    used_struct_aliases: &mut std::collections::BTreeSet<usize>,
) -> Lowered<String> {
    // Signature (taken from the resolved AST signature; the *body* is flat-driven). A scalar param is
    // its element type; a tensor param is a memref recovered by GID from the side table (`ctx.tensors`
    // holds it — the param's `Load` recorded it). Anything else declines.
    //
    // A statically shaped tensor return is not a result at all: it is a buffer the caller
    // allocated and passed in as the first parameter, which the body writes into. That is how C++
    // returns a class (`sret`) and how Rust returns an aggregate that misses its register
    // classification, and it is what keeps the callee from having to heap-allocate a buffer nobody
    // frees (#643). The declared parameters shift along by one to make room.
    let ret_slot = returns_through_slot(&func.return_type).map(|mt| ("%arg0".to_string(), mt));
    let arg_offset = u32::from(ret_slot.is_some());
    let mut params = Vec::new();
    if let Some((slot, memty)) = &ret_slot {
        params.push(format!("{slot}: {memty}"));
    }
    // `requires valid(p, n)`: a call in safe code proves it, and the author of `unsafe` code keeps
    // the promise.
    let valid = crate::hir::check::pointer_clauses::valid_params(func);
    for (i, (_, ty)) in func.params.iter().enumerate() {
        // Signature-position MLIR type: scalar, payload-free enum `i32`, `!llvm.ptr` (pointer /
        // fn-pointer), tensor memref, or by-value aggregate `!llvm.struct`; else the function declines.
        let pty = ty_mlir(ty, ctx)?;
        let n = i as u32 + arg_offset;
        let mut attrs = if valid.iter().any(|(p, _)| *p == i) {
            valid_pointer_attrs(ty)
        } else {
            param_alias_attrs(ty, ctx)
        };
        // C passes a narrow number to an `extern fn` widened.
        if let Some(mark) = crate::codegen::generator::c_widening(ty).filter(|_| func.exported) {
            assert!(attrs.is_empty(), "a number has no other mark: {attrs}");
            attrs = format!(" {{{mark}}}");
        }
        params.push(format!("%arg{n}: {pty}{attrs}"));
    }
    // A `Pinned<i32, ..>` return is the scalar it wraps, as at a call site.
    let ret_elem = match peel_wrappers(&func.return_type) {
        Type::Scalar(e) if !matches!(e, ElementType::Generic(_)) => Some(e.clone()),
        Type::Scalar(_) => {
            return Err(Decline::TypeNotModelled {
                what: "a generic scalar return type",
            });
        }
        _ => None, // non-scalar: a struct return is handled below; anything else is void
    };
    // The MLIR return type: a scalar, a payload-free enum's `i32` (#227), an `!llvm.struct` (a
    // by-value struct return, #215), or `None` for void. A struct return whose layout isn't modelled
    // declines the whole function.
    let ret_mlir: Option<MlirTy> = if ret_slot.is_some() {
        None // the result is the caller's buffer, passed in as a parameter above
    } else if let Some(e) = &ret_elem {
        Some(MlirTy::Scalar(
            ScalarTy::of(e).ok_or(crate::emitter_gap!())?,
        ))
    } else if let Some(et) = enum_scalar(&func.return_type, ctx) {
        Some(MlirTy::Scalar(et))
    } else if let Some(mt) = borrowed_tensor_memref(&func.return_type) {
        Some(MlirTy::Memref(mt))
    } else if is_ptr_ty(&func.return_type) {
        Some(MlirTy::Ptr) // a pointer-returning function (#235)
    } else if let Some(gid) = ctx.agg_gid(&func.return_type) {
        Some(
            ctx.aggs
                .get(&gid)
                .ok_or(crate::emitter_gap!())?
                .struct_ty
                .clone(),
        )
    } else if let Type::Simd(elem, lanes) = peel_wrappers(&func.return_type) {
        let v = VectorTy::new(elem, *lanes).ok_or(Decline::TypeNotModelled {
            what: "a vector element with no MLIR spelling",
        })?;
        Some(MlirTy::from(&v))
    } else if let Some(mt) = tensor_memref_of_type(&func.return_type) {
        // A `?`-shaped tensor return, wrappers peeled (Vx#383). The statically shaped ones went
        // through the slot above; this is the case where the caller cannot size a buffer, so the
        // callee allocates one and hands back the descriptor.
        Some(MlirTy::Memref(mt))
    } else if crate::syntax::is_void_ty(&func.return_type) {
        None
    } else {
        // Anything else -- a dynamically shaped tensor return, an unmodelled nominal -- has no
        // spelling here. Treating it as void mis-signed the function: the body's Ret still carried the value,
        // and MLIR rejected the pair ("op has 1 operands, but enclosing function returns 0").
        return Err(Decline::TypeNotModelled {
            what: "a function return type with no MLIR spelling",
        });
    };

    // Alias-scope metadata for place-write field stores (M2b-2): map each tagged store's stream
    // position to its own alias-scope `distinct[]` id and its disjoint-sibling ids. Groups are numbered
    // from the module-global `distinct_ctr` (0 is the shared domain), so scopes stay distinct across
    // functions. The `FieldStore` arm attaches `alias_scopes`/`noalias_scopes` from this. (#275, §5.4)
    let alias_scope_of: HashMap<usize, (u32, Vec<u32>)> = {
        let n_groups = alias_stores
            .iter()
            .map(|(_, g, _)| *g as u32 + 1)
            .max()
            .unwrap_or(0);
        let base = *distinct_ctr;
        *distinct_ctr += n_groups;
        alias_stores
            .iter()
            .map(|(pos, own, sibs)| {
                (
                    *pos,
                    (
                        base + *own as u32,
                        sibs.iter().map(|s| base + *s as u32).collect(),
                    ),
                )
            })
            .collect()
    };

    let mut em = FnEmit {
        func,
        types,
        ctx,
        str_base,
        strings,
        file: func.file.as_deref(),
        inline_base,
        inline_blocks,
        wrappers: String::new(),
        ret_elem,
        nrvo_alloc: ret_slot.as_ref().and_then(|_| nrvo_candidate(hir)),
        ret_slot,
        arg_offset,
        alias_scope_of,
        mult_of_marks: Vec::new(),
        calls,
        used_struct_aliases,
        names: vec![String::new(); hir.len()],
        etypes: vec![None; hir.len()],
        reg_type: hir
            .iter()
            .map(|ins| types.get(ins.type_idx.0 as usize).copied())
            .collect(),
        agg_of: vec![None; hir.len()],
        agg_val_of: vec![None; hir.len()],
        mem_of: vec![None; hir.len()],
        off_grid: vec![false; hir.len()],
        slots_read_on_grid: HashSet::new(),
        place_of: vec![None; hir.len()],
        pptr_elem: vec![None; hir.len()],
        vec_of: vec![None; hir.len()],
        ptr_of: vec![false; hir.len()],
        slot_of: vec![None; hir.len()],
        entry: String::new(),
        body: String::new(),
        terminated: false,
        pending_args: Vec::new(),
        spawn_stack: Vec::new(),
        region_slots: Vec::new(),
        loop_hint: None,
        next_distinct: *distinct_ctr,
        subspace_offsets: HashMap::new(),
        filled: hir
            .iter()
            .filter(|i| matches!(i.opcode, Opcode::TensorZero | Opcode::TensorFill))
            .map(|i| i.operand1.0 as usize)
            .collect(),
        copy_after_fill: HashMap::new(),
        affine_loops: Vec::new(),
        int_consts: HashMap::new(),
    };
    // `main` installs the runtime crash handler first, exactly as the AST codegen does (`is_main` ->
    // `func.call @vx_init_signals`), so a wild memory access is caught + backtraced rather than exiting
    // raw — otherwise a deliberately-crashing program (`tests/backend/fail/*_oob.vx`) diverges from the
    // oracle. Emitted into the entry block (block 0 has no label), before any local. (#242)
    if func.name.as_ref() == "main" {
        em.entry += "  func.call @vx_init_signals() : () -> ()\n";
    }
    em.entry += &valid_pointer_assumes(func, &valid, arg_offset);

    for (idx, ins) in hir.iter().enumerate() {
        // Any gap here is named by `emit_one`, which wraps the whole emit of this function.
        em.step(idx, ins)?;
    }

    // Every block must end in a terminator. A void function falls through to a bare `return`.
    // A value-returning function reaching here has an unreachable trailing block -- an `if` whose
    // branches all returned. It used to decline instead, because the block was *either* unreachable
    // *or* the function simply never returned, and the emitter could not tell which. The checker
    // settles it now: a body that can complete without returning is E3028, and the shape the
    // parser rewrites past it is E3002. Neither reaches codegen, so what is left is unreachable.
    if !em.terminated {
        match &ret_mlir {
            None => em.body += "  func.return\n",
            Some(_) => em.body += "  llvm.unreachable\n",
        }
    }

    // A placed result the callee hands back names the topology the caller frees it on.
    let ret_attr = match crate::codegen::generator::owned_tensor(&func.return_type) {
        Some(Some(p)) if returns_through_slot(&func.return_type).is_none() => {
            format!(" {}", placed_attr(&p, ctx))
        }
        // A returned reference names a tensor that the caller does not own, so it is not freed.
        _ if borrowed_tensor_memref(&func.return_type).is_some() => " {vx.reference}".to_string(),
        // An `extern fn` gives a narrow result back to C widened.
        _ => match crate::codegen::generator::c_widening(&func.return_type) {
            Some(mark) if func.exported => format!(" {{{mark}}}"),
            _ => String::new(),
        },
    };
    let mut ret_sig = match &ret_mlir {
        Some(t) if !ret_attr.is_empty() => format!(" -> ({t}{ret_attr})"),
        Some(t) => format!(" -> {t}"),
        None => String::new(),
    };
    // A function declared `-> !` is `noreturn` to LLVM. A call to it runs at most once, so it is
    // also `cold` and `noinline`: a small function that calls it stays small enough to inline.
    // An `extern fn` stays exported: `vx-hide-program-symbols` skips a function with `vx.pub`.
    // That pass gives a function with `vx.private` or `vx.object_local` internal linkage.
    let mut attrs = Vec::new();
    if crate::syntax::is_never_ty(&func.return_type) {
        attrs.push("passthrough = [\"noreturn\", \"cold\", \"noinline\"]".to_string());
    }
    if func.exported {
        attrs.push("vx.pub".to_string());
        // `vx-c-abi` takes the parameters and result as a C caller passes them.
        attrs.push("vx.c_abi".to_string());
    }
    if crate::codegen::generator::is_file_private(func) {
        attrs.push("vx.private".to_string());
    }
    if crate::codegen::generator::is_object_local(func) {
        attrs.push("vx.object_local".to_string());
    }
    // A function that holds a `spawn` keeps the Vx name and type of each parameter, so the
    // compiler can describe the parameters of a GPU kernel that `--emit-ptx` writes.
    if ctx.describe_params && hir.iter().any(|i| matches!(i.opcode, Opcode::Spawn)) {
        let quoted = |s: String| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
        let names: Vec<String> = func
            .params
            .iter()
            .map(|(n, _)| quoted(n.to_string()))
            .collect();
        let types: Vec<String> = func
            .params
            .iter()
            .map(|(_, t)| quoted(t.to_string()))
            .collect();
        attrs.push(format!("vx.param_names = [{}]", names.join(", ")));
        attrs.push(format!("vx.param_types = [{}]", types.join(", ")));
    }
    if !attrs.is_empty() {
        ret_sig += &format!(" attributes {{{}}}", attrs.join(", "));
    }
    let mut out = format!(
        "func.func {}({}){} {{\n",
        sym_ref(&func.name),
        params.join(", "),
        ret_sig
    );
    out += &em.entry;
    out += &em.body;
    out += "}\n";
    out += &em.wrappers;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::flatten::lower_function_to_hir;
    use crate::session::{GlobalSession, LocalWorkerState};
    use std::sync::Arc;

    /// Only a whole name `@".str.<n>"` counts, with all of its digits and its closing quote.
    /// The scan ignores numbers too large for usize.
    #[test]
    fn string_globals_named_in_reads_whole_names() {
        let text = r#"@".str.99999999999999999999999"
%a = llvm.mlir.addressof @".str.12" : !llvm.ptr
%b = llvm.mlir.addressof @".str.3" : !llvm.ptr
%c = llvm.mlir.addressof @".str.3" : !llvm.ptr
@".str." @".str.x" @".str.7"#;
        let mut named: Vec<usize> = string_globals_named_in(text).into_iter().collect();
        named.sort();
        assert_eq!(named, vec![3, 12]);
    }

    /// An MLIR error is reported for the function that holds the line of the error, not for a
    /// function before or after it.
    #[test]
    fn function_at_names_the_function_that_holds_the_error() {
        let text = "module {
  func.func @add_one(%a: i32) -> i32 {
    return %a : i32
  }
  func.func private @first(%v: !llvm.ptr) -> i8 {
    %c = memref.cast %t : memref<?xf32> to memref<?xi8>
  }
  llvm.func @puts(!llvm.ptr) -> i32
}";
        assert_eq!(function_at(text, "loc(\"-\":3:5)"), Some("add_one"));
        assert_eq!(function_at(text, "loc(\"-\":6:10)"), Some("first"));
        assert_eq!(function_at(text, "loc(\"-\":1:1)"), None);
        assert_eq!(function_at(text, "loc(unknown)"), None);
    }

    /// The prefix for an `mlir!` block's function grows until no function starts with it.
    #[test]
    fn mlir_wrapper_prefix_avoids_every_function_name() {
        let base = "vx_flat_mlir_";
        assert_eq!(mlir_wrapper_prefix(base, ["main"].into_iter()), base);
        let names = ["main", "vx_flat_mlir_0", "vx_flat_mlir__wrap"];
        assert_eq!(
            mlir_wrapper_prefix(base, names.into_iter()),
            "vx_flat_mlir___"
        );
    }

    // These LLVM target-layout functions are not included in mlir-sys's generated bindings.
    unsafe extern "C" {
        fn LLVMCreateTargetData(layout: *const std::ffi::c_char) -> *mut std::ffi::c_void;
        fn LLVMDisposeTargetData(data: *mut std::ffi::c_void);
        fn LLVMABISizeOfType(data: *mut std::ffi::c_void, ty: mlir_sys::LLVMTypeRef) -> u64;
        fn LLVMABIAlignmentOfType(data: *mut std::ffi::c_void, ty: mlir_sys::LLVMTypeRef) -> u32;
        fn LLVMOffsetOfElement(
            data: *mut std::ffi::c_void,
            ty: mlir_sys::LLVMTypeRef,
            field: u32,
        ) -> u64;
    }

    fn llvm_storage_layout(storage: &str, data_layout: &str) -> (u64, u64, Vec<u64>) {
        let registry = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&registry);
        let context = melior::Context::new();
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        melior::utility::register_all_llvm_translations(&context);
        let text = format!("module {{ llvm.func @inspect({storage}) }}");
        let module = melior::ir::Module::parse(&context, &text).expect("storage type parses");
        let data_layout = std::ffi::CString::new(data_layout).unwrap();
        // SAFETY: the parsed module owns valid types. LLVM objects remain live until all queries finish.
        unsafe {
            let llvm_context = mlir_sys::LLVMContextCreate();
            let llvm_module =
                mlir_sys::mlirTranslateModuleToLLVMIR(module.as_operation().to_raw(), llvm_context);
            assert!(!llvm_module.is_null(), "storage translates to LLVM");
            let function = mlir_sys::LLVMGetNamedFunction(llvm_module, c"inspect".as_ptr());
            let ty = mlir_sys::LLVMTypeOf(mlir_sys::LLVMGetParam(function, 0));
            let data = LLVMCreateTargetData(data_layout.as_ptr());
            let offsets = (0..mlir_sys::LLVMCountStructElementTypes(ty))
                .map(|i| LLVMOffsetOfElement(data, ty, i))
                .collect();
            let result = (
                LLVMABISizeOfType(data, ty),
                u64::from(LLVMABIAlignmentOfType(data, ty)),
                offsets,
            );
            LLVMDisposeTargetData(data);
            mlir_sys::LLVMDisposeModule(llvm_module);
            mlir_sys::LLVMContextDispose(llvm_context);
            result
        }
    }

    #[rstest::rstest]
    #[case::byte(1, 1)]
    #[case::two_byte_alignment(4, 2)]
    #[case::four_byte_alignment(8, 4)]
    #[case::eight_byte_alignment(16, 8)]
    #[case::sixteen_byte_alignment(32, 16)]
    fn enum_layout_storage_agrees_with_llvm(
        #[case] size: u64,
        #[case] align: u64,
        #[values(
            "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
            "e-m:e-p270:32:32-p271:32:32-p272:64:64-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128-Fn32"
        )]
        target: &str,
    ) {
        let slot = crate::layout::EnumPayloadSlot {
            offset: 0,
            size,
            align,
        };
        let field = crate::layout::enum_slot_storage(&slot).expect("supported slot");
        let outer = format!("!llvm.struct<(i32, {field}, i8)>");
        let expected = crate::layout::enum_storage_layout(&[vec![(size, align), (1, 1)]]).unwrap();
        assert_eq!(
            llvm_storage_layout(&outer, target),
            (
                expected.size,
                expected.align,
                vec![0, expected.slots[0].offset, expected.slots[1].offset]
            ),
            "LLVM must provide the slot's size, alignment, and offsets for {size}/{align}"
        );
    }

    #[rstest::rstest]
    #[case::larger_first("Big(Wide), Small(Aligned)")]
    #[case::aligned_first("Small(Aligned), Big(Wide)")]
    fn enum_layout_generated_storage_has_both_size_and_alignment(#[case] variants: &str) {
        let source = format!("struct Wide {{ a: i32, b: i32, c: i32 }}
            struct Aligned {{ value: i64 }}
            enum Choice {{ {variants} }}
            fn read(value: Choice) -> i64 {{ match value {{ Choice::Big(v) => {{ return (v.a + v.b + v.c) as i64; }}, Choice::Small(v) => {{ return v.value; }} }} }}
            fn main() -> i32 {{ return read(Choice::Big(Wide {{ a: 1, b: 2, c: 3 }})) as i32; }}");
        emit_module_with_layouts_and_verify(&source, |layouts| {
            let layout = layouts
                .iter()
                .find(|l| l.name == "Choice")
                .expect("Choice layout");
            assert_eq!(
                (
                    layout.size_bytes,
                    layout.align_bytes,
                    layout.field_offsets(),
                    layout.fields[1].layout.size
                ),
                (24, 8, vec![0, 8], 16),
                "generated enum metadata must retain maximum size and maximum alignment"
            );
            assert_eq!(
                llvm_storage_layout(&generated_storage_type(layout).to_string(), "e-i64:64"),
                (24, 8, vec![0, 8]),
                "generated LLVM storage must supply the promised capacity and alignment"
            );
        });
    }

    #[rstest::rstest]
    fn enum_layout_zero_sized_storage_agrees_with_llvm(#[values(1, 2, 4, 8, 16)] align: u64) {
        let slot = crate::layout::EnumPayloadSlot {
            offset: 0,
            size: 0,
            align,
        };
        let field = crate::layout::enum_slot_storage(&slot).unwrap();
        assert_eq!(
            llvm_storage_layout(&format!("!llvm.struct<({field}, i8)>"), "e-i64:64"),
            (align, align, vec![0, 0]),
            "zero-sized integer carriers must retain alignment and field identity"
        );
    }

    fn parse_fn(src: &str) -> Function {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let prog = parser.parse().expect("parse failed");
        let mut f = prog.functions.into_iter().next().expect("expected one fn");
        crate::syntax::locals::number_locals(&mut f);
        f
    }

    /// Lower a function to flat HIR, emit MLIR, and check it parses + verifies in a real MLIR
    /// context — proving the flat stream produces valid MLIR end to end.
    fn emit_and_verify(src: &str) -> String {
        let f = parse_fn(src);
        let mut w = LocalWorkerState::new(Arc::new(GlobalSession::new(1)));
        assert!(lower_function_to_hir(&f, &mut w).is_ok(), "function lowers");
        let mlir = emit_function_mlir(
            &f,
            &w.local_hir_stream,
            &w.local_type_stream,
            &EmitCtx::default(),
            &mut Vec::new(),
            0,
            &w.local_string_table,
            0,
            &w.local_inline_blocks,
            &w.local_place_alias_stores,
            &mut 1,
            &mut Default::default(),
        )
        .expect("emits flat MLIR");

        use melior::ir::operation::OperationLike;
        let registry = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&registry);
        let context = melior::Context::new();
        context.append_dialect_registry(&registry);
        context.load_all_available_dialects();
        let module = melior::ir::Module::parse(&context, &mlir)
            .unwrap_or_else(|| panic!("emitted MLIR failed to parse:\n{mlir}"));
        assert!(
            module.as_operation().verify(),
            "emitted MLIR failed to verify:\n{mlir}"
        );
        mlir
    }

    /// Lower a whole program to flat HIR and emit the module, then check it parses + verifies in a
    /// real MLIR context — proving the module emitter (calls included) produces valid MLIR end to
    /// end. Mirrors the pipeline's registry build so callees resolve through `fn_sigs`.
    fn emit_module_and_verify(src: &str) -> String {
        emit_module_with_layouts_and_verify(src, |_| {})
    }

    fn emit_module_with_layouts_and_verify(
        src: &str,
        change_layouts: impl FnOnce(&mut Vec<crate::layout::GeneratedAggregateLayout>),
    ) -> String {
        let mlir = emit_module_with_layouts(src, change_layouts).expect("emits flat module");

        use melior::ir::operation::OperationLike;
        let dialects = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&dialects);
        let context = melior::Context::new();
        context.append_dialect_registry(&dialects);
        context.load_all_available_dialects();
        crate::codegen::register_vx_dialect(&context); // for `vx.transfer`
        let module = melior::ir::Module::parse(&context, &mlir)
            .unwrap_or_else(|| panic!("emitted MLIR failed to parse:\n{mlir}"));
        assert!(
            module.as_operation().verify(),
            "emitted MLIR failed to verify:\n{mlir}"
        );
        mlir
    }

    /// A gap found while walking a function's instructions names the function it was found in.
    ///
    /// No corpus program reaches a gap: one that did would be an emitter bug, and the corpus
    /// sweep fails if the flat path declines anything. So the only way to check the walk is to
    /// hand it a stream it cannot carry. The stream is a field store whose slot nothing
    /// allocated, which the emitter bails on at its first instruction.
    #[test]
    fn a_gap_names_the_function_it_was_found_in() {
        use crate::bytecode::{Register, TypeIdx};
        let f = parse_fn("fn check_token() -> i32 { return 0; }");
        let code = [
            HirInstruction::new(Opcode::FieldStore, Register(0), Register(0), TypeIdx(0), 0),
            HirInstruction::new(Opcode::Ret, Register(0), Register(0), TypeIdx(0), 0),
        ];
        let types = [crate::hir::flatten::scalar_gid(&ElementType::I32)];
        let decline = emit_one(
            &f,
            &code,
            &types,
            &EmitCtx::default(),
            0,
            &[],
            0,
            &[],
            &[],
            1,
            &[],
        )
        .expect_err("a field store into a slot nothing allocated has no lowering");
        let message = decline.to_string();
        assert!(
            message.ends_with("in function 'check_token'"),
            "the gap must name the function the program has, not only the emitter's line: \
             {message}"
        );
    }

    /// A gap found while spelling a function's signature names the function too.
    ///
    /// A signature a real program can build is one the module's own registry can spell, so the
    /// context here is made by hand: it knows the name `Pair` but holds no layout under the GID
    /// that name maps to. The return type then reaches the signature path's own bail-out. The
    /// function has no instructions, so the gap can only be the signature's -- a body gap cannot
    /// happen in an empty stream.
    #[test]
    fn a_gap_in_the_signature_names_the_function_it_was_found_in() {
        let f = parse_fn("fn check_token() -> Pair { }");
        let missing = TypeId::new(1, 1, 0, 0);
        let mut ctx = EmitCtx {
            identities: Arc::new(crate::layout::identity::AggregateIdentities::new([(
                missing,
                "Pair".into(),
            )])),
            ..EmitCtx::default()
        };
        ctx.agg_names.insert("Pair".into(), missing);
        let decline = emit_one(&f, &[], &[], &ctx, 0, &[], 0, &[], &[], 1, &[])
            .expect_err("a return type with no layout in the context has no MLIR spelling");
        let message = decline.to_string();
        assert!(
            message.starts_with("an emitter gap at src/codegen/flat.rs:"),
            "the gap must be the one the signature path raises, not a body gap: {message}"
        );
        assert!(
            message.ends_with("in function 'check_token'"),
            "a gap found in the signature must name the function as a body gap does: {message}"
        );
    }

    fn emit_module_with_layouts(
        src: &str,
        change_layouts: impl FnOnce(&mut Vec<crate::layout::GeneratedAggregateLayout>),
    ) -> Result<String, ModuleEmitError> {
        emit_module_with_field_instructions(src, change_layouts, |_, _| {})
    }

    fn emit_module_with_field_instructions(
        src: &str,
        change_layouts: impl FnOnce(&mut Vec<crate::layout::GeneratedAggregateLayout>),
        change_instruction: impl Fn(&mut HirInstruction, &ImmutableGlobalRegistry),
    ) -> Result<String, ModuleEmitError> {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut prog = parser.parse().expect("parse failed");
        prog.module_path = "crate::t".into();
        let mut mods = vec![prog];
        let symbol_map = crate::resolver::build_symbol_map(&mods);
        mods[0].resolve_names(&symbol_map, &[]);
        let registry = crate::pipeline::build_frozen_registry(&mods).expect("registry builds");
        let session = Arc::new(GlobalSession::with_registry(1, registry));

        // Type-check so the type checker annotates each `StructInit` with its struct GID (a scratch
        // worker; the annotation lands on the AST, which the per-function lowering below then reads).
        let env_mods = mods.clone();
        let env = crate::hir::GlobalAstEnv::build(&env_mods);
        {
            let mut scratch = LocalWorkerState::new(session.clone());
            let mut checker = crate::hir::TypeChecker::new(&env, &mut scratch);
            for f in &mut mods[0].functions {
                checker.check_function(f);
            }
            assert_eq!(checker.errors.error_count(), 0, "program type-checks");
        }

        let mut lowered = Vec::new();
        for f in &mods[0].functions {
            let mut w = LocalWorkerState::new(session.clone());
            let result = lower_function_to_hir(f, &mut w);
            assert!(result.is_ok(), "function {} lowers: {result:?}", f.name);
            for instruction in &mut w.local_hir_stream {
                change_instruction(instruction, &session.registry);
            }
            lowered.push(w);
        }
        let funcs: Vec<(&Function, &[HirInstruction], &[TypeId])> = mods[0]
            .functions
            .iter()
            .zip(&lowered)
            .map(|(f, w)| {
                (
                    f,
                    w.local_hir_stream.as_slice(),
                    w.local_type_stream.as_slice(),
                )
            })
            .collect();
        let tensor_types: Vec<_> = lowered
            .iter()
            .flat_map(|w| w.local_tensor_types.iter().cloned())
            .collect();
        let string_tables: Vec<&[String]> = lowered
            .iter()
            .map(|w| w.local_string_table.as_slice())
            .collect();
        let inline_tables: Vec<&[crate::hir::flatten::InlineBlock]> = lowered
            .iter()
            .map(|w| w.local_inline_blocks.as_slice())
            .collect();
        let mut agg_layouts: Vec<crate::layout::GeneratedAggregateLayout> = lowered
            .iter()
            .flat_map(|w| w.local_agg_layouts.iter().cloned())
            .collect();
        change_layouts(&mut agg_layouts);
        let alias_tables: Vec<&[(usize, usize, Vec<usize>)]> = lowered
            .iter()
            .map(|w| w.local_place_alias_stores.as_slice())
            .collect();
        emit_module_mlir(
            &funcs,
            &session.registry,
            &tensor_types,
            &string_tables,
            &inline_tables,
            &agg_layouts,
            &alias_tables,
            &subspaces_from_env(&env),
            &[],
            &[],
            crate::config::Schedule::Parallel,
            false,
            false,
        )
    }

    #[rstest::rstest]
    #[case::load("fn inspect(a: &First, b: &Second) -> i32 { return b.value; }")]
    #[case::store("fn inspect(a: &First, b: &mut Second) -> void { b.value = 7; }")]
    #[case::address("fn inspect(a: &First, b: &Second) -> &i32 { return &b.value; }")]
    fn field_access_rejects_a_different_aggregate_with_an_in_bounds_index(#[case] function: &str) {
        let source =
            format!("struct First {{ value: i32 }} struct Second {{ value: i32 }} {function}");
        let result = emit_module_with_field_instructions(
            &source,
            |_| {},
            |instruction, _| {
                if instruction.opcode == Opcode::CheckAggregate {
                    // Register zero is the first parameter, but the access expects Second.
                    instruction.operand1 = crate::bytecode::Register(0);
                }
            },
        );
        assert!(
            matches!(
                result,
                Err(ModuleEmitError::Declined(Decline::TypeNotModelled {
                    what: "an aggregate base whose layout does not match its declared type",
                }))
            ),
            "a different aggregate must decline before field access: {result:?}"
        );
    }

    /// A field load, a field store and the address of a field each name the struct type by an
    /// alias. So the text of the struct type is written once, in the alias, and not once for
    /// each access.
    #[test]
    fn field_accesses_name_their_struct_type_by_an_alias() {
        let source = "struct Wide { a: i32, b: i64, c: i8 } \
             fn load(w: &Wide) -> i64 { let x = w.b; let y = w.b; return x + y; } \
             fn store(w: &mut Wide) -> void { w.b = 7; w.b = 8; } \
             fn address(w: &Wide) -> &i64 { return &w.b; }";
        let text = emit_module_with_field_instructions(source, |_| {}, |_, _| {})
            .expect("the module generates code");
        let (header, body) = text
            .split_once("module attributes")
            .expect("a module header");
        let ty = header
            .lines()
            .filter(|l| l.starts_with("!vx_fields"))
            .find_map(|l| l.split_once(" = "))
            .map(|(_, ty)| ty)
            .expect("an alias before the module");
        let accesses = body.matches("llvm.getelementptr").count();
        assert_eq!(
            accesses, 5,
            "two loads, two stores and one address:\n{text}"
        );
        assert_eq!(
            text.matches(ty).count(),
            1,
            "the struct type outside its alias:\n{text}"
        );
    }

    #[rstest::rstest]
    #[case::normal(crate::config::Schedule::Sequential)]
    #[case::parallel(crate::config::Schedule::Parallel)]
    fn pointer_fields_keep_same_named_declarations_separate(
        #[case] schedule: crate::config::Schedule,
    ) {
        let mut modules = Vec::new();
        for (name, source) in [
            (
                "crate::left",
                "struct Node { count: i32, value: i64 } struct Left { node: *const Node }",
            ),
            (
                "crate::right",
                "struct Node { count: i32, value: i32 } struct Right { node: *const Node }",
            ),
        ] {
            let mut lexer = crate::lexer::Lexer::new(source);
            let tokens = lexer.tokenize();
            let mut parser = crate::parser::Parser::new(&tokens, source);
            let mut module = parser.parse().unwrap();
            module.module_path = name.into();
            modules.push(module);
        }
        let symbols = crate::resolver::build_symbol_map(&modules);
        for module in &mut modules {
            module.resolve_names(&symbols, &[]);
        }
        let registry = crate::pipeline::build_frozen_registry(&modules).unwrap();
        let aggs = build_agg_map(&registry, schedule);
        for module in &modules {
            let node = symbols[&module.module_path][&crate::symbol::Symbol::from("Node")];
            let holder = module
                .structs
                .iter()
                .find(|decl| decl.name.as_ref() != "Node")
                .unwrap();
            let holder_id = symbols[&module.module_path][&holder.name];
            assert_eq!(
                aggs[&holder_id].field_pointee[0],
                Some(node),
                "a pointer must use its own module's Node layout"
            );
        }
        let bare = Type::Pointer(Box::new(Type::Struct("Node".into(), None)), None, false);
        assert_eq!(
            pointer_pointee_layout(&bare, &registry, registry.aggregate_identities()),
            None,
            "an ambiguous name must not select either Node"
        );
        let missing = Type::Pointer(
            Box::new(Type::Struct("Left".into(), Some(TypeId::new(99, 1, 0, 0)))),
            None,
            false,
        );
        assert_eq!(
            pointer_pointee_layout(&missing, &registry, registry.aggregate_identities()),
            None,
            "an unknown attached ID must not fall back to a known name"
        );
    }

    #[test]
    #[should_panic(expected = "a field instruction must carry FIELD_INDEX_FLAG")]
    fn a_raw_field_index_is_a_compiler_error() {
        fields_with_empty_values_and_padding()
            .field_index(0)
            .unwrap();
    }

    fn fields_with_empty_values_and_padding() -> AggLayout {
        let empty = MlirTy::Struct(Vec::new());
        let i8_ty = MlirTy::Scalar(ScalarTy::Int(8));
        let fields = vec![
            empty.clone(),
            empty,
            i8_ty.clone(),
            MlirTy::Array(7, Box::new(i8_ty)),
            MlirTy::Scalar(ScalarTy::Int(64)),
        ];
        AggLayout {
            struct_ty: MlirTy::Struct(fields.clone()),
            field_tys: fields,
            field_pointee: vec![None; 5],
            field_agg: vec![None; 5],
            variant_payloads: vec![],
            null_variant: None,
        }
    }

    #[test]
    fn field_indices_distinguish_empty_fields_and_explicit_padding() {
        let layout = fields_with_empty_values_and_padding();
        for index in 0..5 {
            assert_eq!(
                layout.field_index(crate::bytecode::encode_field_index(index)),
                Ok(index),
                "physical field {index} retains its identity"
            );
        }
        assert!(
            layout
                .field_index(crate::bytecode::encode_field_index(5))
                .is_err(),
            "an index outside the layout must decline"
        );
    }

    #[rstest::rstest]
    #[case::load(
        Opcode::FieldLoad,
        "fn read(fields: &Fields) -> i64 { return fields.number; }"
    )]
    #[case::store(
        Opcode::FieldStore,
        "fn write(fields: &mut Fields) -> void { fields.number = 7; }"
    )]
    #[case::address(
        Opcode::FieldAddr,
        "fn address(fields: &Fields) -> &i64 { return &fields.number; }"
    )]
    fn direct_field_operations_use_indices_after_explicit_padding(
        #[case] opcode: Opcode,
        #[case] source: &str,
    ) {
        use crate::bytecode::{encode_field_index, Register, TypeIdx};
        let gid = TypeId::new(1, 1, 0, 0);
        let mut function = parse_fn(source);
        if let Type::Borrow { inner, .. } = &mut function.params[0].1 {
            **inner = Type::Struct("Fields".into(), Some(gid));
        }
        let mut context = EmitCtx {
            identities: Arc::new(crate::layout::identity::AggregateIdentities::new([(
                gid,
                "Fields".into(),
            )])),
            ..EmitCtx::default()
        };
        context.agg_names.insert("Fields".into(), gid);
        context
            .aggs
            .insert(gid, fields_with_empty_values_and_padding());
        let types = [
            ptr_gid(),
            crate::hir::flatten::scalar_gid(&ElementType::I64),
        ];
        let mut code = vec![HirInstruction::new(
            Opcode::Load,
            Register(0),
            Register(0),
            TypeIdx(0),
            0,
        )];
        if opcode == Opcode::FieldStore {
            code.push(HirInstruction::new(
                Opcode::Const,
                Register(0),
                Register(0),
                TypeIdx(1),
                7,
            ));
        }
        let result = Register(code.len() as u32);
        code.push(HirInstruction::new(
            opcode,
            Register(0),
            if opcode == Opcode::FieldStore {
                Register(1)
            } else {
                Register(0)
            },
            TypeIdx(1),
            encode_field_index(4),
        ));
        code.push(HirInstruction::new(
            Opcode::Ret,
            result,
            Register(0),
            TypeIdx(match opcode {
                Opcode::FieldStore => u32::MAX,
                Opcode::FieldAddr => 0,
                _ => 1,
            }),
            0,
        ));
        let mlir = emit_function_mlir(
            &function,
            &code,
            &types,
            &context,
            &mut Vec::new(),
            0,
            &[],
            0,
            &[],
            &[],
            &mut 1,
            &mut Default::default(),
        )
        .expect("direct field operation emits MLIR");
        assert!(
            mlir.lines()
                .any(|line| line.contains("llvm.getelementptr") && line.contains("[0, 4]")),
            "the number follows explicit padding at physical field 4: {mlir}"
        );
        use melior::ir::operation::OperationLike;
        let dialects = melior::dialect::DialectRegistry::new();
        melior::utility::register_all_dialects(&dialects);
        let mlir_context = melior::Context::new();
        mlir_context.append_dialect_registry(&dialects);
        mlir_context.load_all_available_dialects();
        let module = melior::ir::Module::parse(&mlir_context, &mlir)
            .unwrap_or_else(|| panic!("padded field access parses: {mlir}"));
        assert!(
            module.as_operation().verify(),
            "padded field access verifies: {mlir}"
        );
    }

    // Empty fields share the number's offset. Nonempty fields provide a control with distinct offsets.
    #[rstest::rstest]
    #[case::load("fn read(fields: &Fields) -> i32 { return fields.number; }")]
    #[case::store("fn write(fields: &mut Fields) -> void { fields.number = 7; }")]
    #[case::address("fn address(fields: &Fields) -> &i32 { return &fields.number; }")]
    fn field_access_after_empty_fields_keeps_its_field_index(
        #[case] function: &str,
        #[values("Empty", "i8")] preceding_type: &str,
    ) {
        let source = format!(
            "struct Empty {{}}\nstruct Fields {{ first: {preceding_type}, second: {preceding_type}, number: i32 }}\n{function}"
        );
        let mlir = emit_module_with_layouts(&source, |_| {}).expect("field access emits MLIR");
        let accesses: Vec<_> = mlir
            .lines()
            .filter(|line| line.contains("llvm.getelementptr"))
            .collect();
        assert_eq!(accesses.len(), 1, "the function accesses exactly one field");
        assert!(
            accesses[0].contains("[0, 2]"),
            "access to number must select field 2, even when empty fields share its offset:\n{mlir}"
        );
    }

    #[rstest::rstest]
    #[case::load("fn read(fields: &Fields) -> *const i32 { return fields.pointer; }")]
    fn pointer_field_after_empty_fields_lowers(
        #[case] function: &str,
        #[values("Empty", "i8")] preceding_type: &str,
    ) {
        let source = format!(
            "struct Empty {{}}\nstruct Fields {{ first: {preceding_type}, second: {preceding_type}, pointer: *const i32 }}\n{function}"
        );
        emit_module_and_verify(&source);
    }

    #[rstest::rstest]
    #[case::load("fn read(fields: &Fields) -> Second { return fields.second; }")]
    #[case::store("fn write(fields: &mut Fields) -> void { fields.second = Second {}; }")]
    #[case::address("fn address(fields: &Fields) -> &Second { return &fields.second; }")]
    fn second_empty_field_keeps_its_identity(#[case] function: &str) {
        let source = format!(
            "struct First {{}}\nstruct Second {{}}\nstruct Fields {{ first: First, second: Second, number: i32 }}\n{function}"
        );
        let mlir = emit_module_with_layouts_and_verify(&source, |_| {});
        let accesses: Vec<_> = mlir
            .lines()
            .filter(|line| line.contains("llvm.getelementptr"))
            .collect();
        assert_eq!(accesses.len(), 1, "one empty field is accessed");
        assert!(
            accesses[0].contains("[0, 1]"),
            "the second empty field must retain index 1: {mlir}"
        );
    }

    #[test]
    fn enum_payload_with_an_empty_field_before_a_pointer_lowers() {
        emit_module_and_verify(
            "struct Empty {}\n\
             struct Fields { marker: Empty, pointer: *const i32 }\n\
             enum Value { Wrapped(Fields), Direct(*const i32) }\n\
             fn read(value: Value, fallback: *const i32) -> *const i32 {\n\
               match value {\n\
                 Value::Wrapped(fields) => { return fields.pointer; },\n\
                 Value::Direct(pointer) => { return pointer; }\n\
               }\n\
               return fallback;\n\
             }",
        );
    }

    #[test]
    fn repeated_enum_layouts_compile() {
        emit_module_with_layouts_and_verify(
            "enum Value { Number(i64), Empty }\n\
             fn main() -> i32 { let value = Value::Number(5); return 0; }",
            |layouts| layouts.push(layouts[0].clone()),
        );
    }

    #[test]
    fn equivalent_enum_layout_metadata_is_accepted() {
        let result = emit_module_with_layouts(
            "struct Node { value: i32 } enum Choice<T> { Some(T), None } \
             fn read(x: Choice<&Node>) -> i32 { match x { \
               Choice::Some(node) => { return node.value; }, Choice::None => { return 0; } } }",
            |layouts| {
                let original = layouts
                    .iter()
                    .find(|l| l.name == "Choice")
                    .expect("Choice layout");
                let mut equivalent = original.clone();
                equivalent.name = "module::Choice".into();
                let Type::Borrow {
                    inner, region_id, ..
                } = &mut equivalent.variant_payloads[0][0].ty
                else {
                    panic!("Choice retains its borrowed payload");
                };
                *region_id = 99;
                let Type::Struct(_, Some(id)) = inner.as_ref() else {
                    panic!("Node has an attached declaration ID");
                };
                **inner = Type::Enum("module::Node".into(), Some(*id));
                layouts.push(equivalent);
            },
        );
        assert!(
            result.is_ok(),
            "semantically equivalent records must emit a module: {result:?}"
        );
    }

    #[test]
    fn conflicting_enum_layouts_return_both_records_without_panicking() {
        let result = std::panic::catch_unwind(|| {
            emit_module_with_layouts(
                "struct Node { value: i64 }\n\
                 enum Value { Number(i64), Pointer(*const Node) }\n\
                 fn main() -> i32 { let value = Value::Number(5); return 0; }",
                |layouts| {
                    let mut conflicting = layouts
                        .iter()
                        .find(|layout| layout.name == "Value")
                        .expect("the enum has a generated layout")
                        .clone();
                    // Keep the same storage and ID, but describe a different pointer target.
                    conflicting.variant_payloads[1][0].ty = Type::Pointer(
                        Box::new(Type::Struct("OtherNode".into(), None)),
                        None,
                        false,
                    );
                    layouts.push(conflicting);
                },
            )
        });
        assert!(
            result.is_ok(),
            "conflicting layouts must return an error without panicking"
        );
        let error = result
            .unwrap()
            .expect_err("conflicting layouts stop code generation");
        let ModuleEmitError::ConflictingLayouts { first, second } = &error else {
            panic!("expected a layout conflict, got {error:?}");
        };
        let message = error.to_string();
        assert!(
            message.contains("Internal compiler error: generated layouts disagree"),
            "the message must identify a compiler error: {message}"
        );
        assert!(
            message.contains(&format!("First layout:\n{first:#?}")),
            "the message must include the first complete layout: {message}"
        );
        assert!(
            message.contains(&format!("Second layout:\n{second:#?}")),
            "the message must include the second complete layout: {message}"
        );
    }

    fn registry_overlap_fixture() -> (
        ImmutableGlobalRegistry,
        crate::layout::GeneratedAggregateLayout,
    ) {
        let source = "struct Node { value: i32 } struct Holder { number: i32, pointer: *const Node, nested: Node } fn make() -> Holder { return Holder { number: 5, pointer: 0 as *const Node, nested: Node { value: 3 } }; }";
        let mut lexer = crate::lexer::Lexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, source);
        let mut modules = vec![parser.parse().expect("program parses")];
        modules[0].module_path = "crate::overlap".into();
        let symbols = crate::resolver::build_symbol_map(&modules);
        modules[0].resolve_names(&symbols, &[]);
        let registry = crate::pipeline::build_frozen_registry(&modules).expect("registry builds");
        let definition = registry
            .layouts
            .values()
            .find(|d| d.name == "Holder")
            .unwrap();
        let ctx = EmitCtx::from_registry(&registry, crate::config::Schedule::Sequential);
        let storage = &ctx.aggs[&definition.id];
        let layout = crate::layout::GeneratedAggregateLayout {
            type_id: definition.id,
            name: definition.name.clone(),
            size_bytes: definition.size_bytes as u64,
            align_bytes: definition.align_bytes as u64,
            fields: definition
                .fields
                .iter()
                .enumerate()
                .map(|(index, field)| crate::layout::GeneratedFieldLayout {
                    layout: field.clone(),
                    mlir_type: storage.field_tys[index].clone(),
                    aggregate_id: storage.field_agg[index],
                    pointer_target_id: storage.field_pointee[index],
                })
                .collect(),
            variant_payloads: vec![],
            null_variant: None,
        };
        (registry, layout)
    }

    #[rstest::rstest]
    #[case("size")]
    #[case("alignment")]
    #[case("field_count")]
    #[case("field_name")]
    #[case("field_offset")]
    #[case("field_size")]
    #[case("field_kind")]
    #[case("llvm_type")]
    #[case("missing_aggregate")]
    #[case("different_aggregate")]
    #[case("unexpected_aggregate")]
    #[case("missing_pointer_target")]
    #[case("different_pointer_target")]
    #[case("unexpected_pointer_target")]
    #[case("variants")]
    #[case("definition_id")]
    #[case("unsupported_storage")]
    #[case("attached_pointer_id")]
    fn registry_overlap_conflicts_stop_installation(#[case] difference: &str) {
        let (mut registry, mut layout) = registry_overlap_fixture();
        match difference {
            "size" => layout.size_bytes += 8,
            "alignment" => layout.align_bytes *= 2,
            "field_count" => {
                layout.fields.pop();
            }
            "field_name" => layout.fields[0].layout.name = "other".into(),
            "field_offset" => layout.fields[1].layout.offset += 8,
            "field_size" => layout.fields[1].layout.size += 8,
            "field_kind" => layout.fields[0].layout.ty = crate::layout::FieldTy::Opaque,
            "llvm_type" => layout.fields[1].mlir_type = MlirTy::Scalar(ScalarTy::Int(64)),
            "missing_aggregate" => layout.fields[2].aggregate_id = None,
            "different_aggregate" => layout.fields[2].aggregate_id = Some(layout.type_id),
            "unexpected_aggregate" => layout.fields[0].aggregate_id = Some(layout.type_id),
            "missing_pointer_target" => layout.fields[1].pointer_target_id = None,
            "different_pointer_target" => layout.fields[1].pointer_target_id = Some(layout.type_id),
            "unexpected_pointer_target" => {
                layout.fields[0].pointer_target_id = Some(layout.type_id)
            }
            "variants" => layout.variant_payloads.push(vec![]),
            "definition_id" => {
                registry.layouts.get_mut(&layout.type_id).unwrap().id = TypeId::new(99, 1, 0, 0)
            }
            "attached_pointer_id" => {
                let node = layout.fields[1].pointer_target_id.unwrap();
                registry.structs.get_mut(&layout.type_id).unwrap().fields[1].1 = Type::Pointer(
                    Box::new(Type::Struct("module::Node".into(), Some(node))),
                    None,
                    false,
                );
                layout.fields[1].pointer_target_id = Some(layout.type_id);
            }
            "unsupported_storage" => {
                let field = &mut registry.layouts.get_mut(&layout.type_id).unwrap().fields[0];
                field.ty = crate::layout::FieldTy::Scalar(ElementType::Generic("T".into()));
                layout.fields[0].layout = field.clone();
            }
            _ => unreachable!(),
        }
        let mut ctx = EmitCtx::from_registry(&registry, crate::config::Schedule::Sequential);
        let result = ctx.install_generated_layouts(
            &registry,
            &[layout],
            crate::config::Schedule::Sequential,
        );
        assert!(
            matches!(result, Err(ModuleEmitError::RegistryLayoutConflict { .. })),
            "registry overlap must report a storage or metadata conflict: {difference}"
        );
    }

    #[rstest::rstest]
    #[case("display_name")]
    #[case("registry_stub")]
    #[case("missing_registry_record")]
    #[case("unknown_pointer_target")]
    fn compatible_registry_overlap_allows_installation(#[case] condition: &str) {
        let (mut registry, mut layout) = registry_overlap_fixture();
        match condition {
            "display_name" => layout.name = "module::Holder".into(),
            "registry_stub" => {
                let def = registry.layouts.get_mut(&layout.type_id).unwrap();
                def.align_bytes = 0;
                def.fields.clear();
            }
            "missing_registry_record" => layout.type_id = TypeId::new(99, 1, 0, 0),
            "unknown_pointer_target" => {
                registry.structs.remove(&layout.type_id);
            }
            _ => unreachable!(),
        }
        let mut ctx = EmitCtx::from_registry(&registry, crate::config::Schedule::Sequential);
        let result = ctx.install_generated_layouts(
            &registry,
            std::slice::from_ref(&layout),
            crate::config::Schedule::Sequential,
        );
        assert!(
            result.is_ok(),
            "compatible storage must permit generated metadata: {condition}: {result:?}"
        );
        assert_eq!(
            ctx.aggs[&layout.type_id].field_pointee,
            layout
                .fields
                .iter()
                .map(|field| field.pointer_target_id)
                .collect::<Vec<_>>(),
            "accepted records install their pointer metadata: {condition}"
        );
    }

    #[rstest::rstest]
    #[case(false)]
    #[case(true)]
    fn layout_conflicts_leave_the_emitter_context_unchanged(#[case] registry_conflict: bool) {
        let (registry, layout) = registry_overlap_fixture();
        let mut ctx = EmitCtx::from_registry(&registry, crate::config::Schedule::Sequential);
        let snapshot = |ctx: &EmitCtx| {
            (
                ctx.aggs
                    .iter()
                    .map(|(id, record)| {
                        (
                            *id,
                            (
                                record.struct_ty.clone(),
                                record.field_tys.clone(),
                                record.field_agg.clone(),
                                record.field_pointee.clone(),
                                record.variant_payloads.clone(),
                            ),
                        )
                    })
                    .collect::<HashMap<_, _>>(),
                ctx.agg_names.clone(),
                ctx.callees
                    .iter()
                    .map(|(id, callee)| {
                        (
                            *id,
                            (callee.name.clone(), callee.ret_agg, callee.ret_pointee),
                        )
                    })
                    .collect::<HashMap<_, _>>(),
            )
        };
        let before = snapshot(&ctx);
        let mut first = layout.clone();
        first.type_id = TypeId::new(99, 1, 0, 0);
        let mut bad = if registry_conflict {
            layout
        } else {
            first.clone()
        };
        bad.size_bytes += 8;
        let result = ctx.install_generated_layouts(
            &registry,
            &[first, bad],
            crate::config::Schedule::Sequential,
        );
        assert!(result.is_err(), "the batch contains a conflict");
        assert_eq!(
            snapshot(&ctx),
            before,
            "a failed batch must preserve all existing emitter storage and metadata"
        );
    }

    #[test]
    fn registry_overlap_error_retains_both_complete_records() {
        let (registry, mut layout) = registry_overlap_fixture();
        layout.size_bytes += 8;
        let mut ctx = EmitCtx::from_registry(&registry, crate::config::Schedule::Sequential);
        let result = ctx.install_generated_layouts(
            &registry,
            std::slice::from_ref(&layout),
            crate::config::Schedule::Sequential,
        );
        let error = result.expect_err("a registry disagreement stops code generation");
        let ModuleEmitError::RegistryLayoutConflict {
            registry: original,
            generated,
        } = &error
        else {
            panic!("expected a registry overlap error");
        };
        assert_eq!(
            format!("{original:#?}"),
            format!("{:#?}", registry.layouts[&layout.type_id]),
            "the diagnostic preserves the complete registry record"
        );
        assert_eq!(
            **generated, layout,
            "the diagnostic preserves the complete generated record"
        );
        let message = error.to_string();
        assert!(
            message.contains("Internal compiler error: registry and generated layouts disagree"),
            "the diagnostic identifies the registry overlap error"
        );
        assert!(
            message.contains(&format!("Registry layout:\n{original:#?}")),
            "the diagnostic prints the complete registry record"
        );
        assert!(
            message.contains(&format!("Generated layout:\n{generated:#?}")),
            "the diagnostic prints the complete generated record"
        );
    }

    #[test]
    fn registry_overlap_rejects_pointer_sized_tensor_descriptors() {
        let result = emit_module_with_layouts(
            "struct Holder<T> { value: T, tensor: &Tensor<f32,[4]>, tail: i64 } \
             struct Outer { inner: Holder<i32> } \
             fn make(tensor: &Tensor<f32,[4]>) -> i32 { \
               let holder = Holder<i32> { value: 5, tensor: tensor, tail: 41 }; return holder.value; }",
            |layouts| {
                let layout = layouts
                    .iter_mut()
                    .find(|layout| layout.name == "Holder")
                    .expect("Holder layout");
                // Reproduce the former descriptor-as-pointer record while keeping its registry ID.
                layout.size_bytes = 24;
                layout.fields[1].layout.size = 8;
                layout.fields[1].layout.ty = crate::layout::FieldTy::Opaque;
                layout.fields[1].mlir_type = MlirTy::Ptr;
                layout.fields[2].layout.offset = 16;
            },
        );
        assert!(
            matches!(result, Err(ModuleEmitError::RegistryLayoutConflict { .. })),
            "a pointer-sized tensor descriptor must conflict with registry storage"
        );
    }

    #[test]
    fn generated_layout_metadata_survives_emission() {
        emit_module_with_layouts_and_verify(
            "struct Item { value: i32 }\n\
             struct Holder<T> { value: T, pointer: *const Item }\n\
             fn main() -> i32 { let item = Item { value: 7 }; let target = Item { value: 9 }; \
               let h: Holder<Item> = Holder<Item> { value: item, pointer: &target }; return h.value.value + unsafe { (*h.pointer).value }; }",
            |layouts| {
                let layout = layouts
                    .iter()
                    .find(|l| l.name == "Holder")
                    .expect("Holder layout");
                let emitter = AggLayout::from_generated(layout);
                let item = layout.fields[0].aggregate_id.expect("Item aggregate ID");
                assert_eq!(
                    emitter.field_agg[0],
                    Some(item),
                    "nested aggregate metadata survives"
                );
                assert_eq!(
                    emitter.field_pointee[1],
                    Some(item),
                    "pointer target metadata survives"
                );
            },
        );
    }

    #[rstest::rstest]
    fn existing_registry_storage_keeps_the_name_map(
        #[values(crate::config::Schedule::Sequential, crate::config::Schedule::Parallel)]
        schedule: crate::config::Schedule,
    ) {
        let (registry, layout) = registry_overlap_fixture();
        let mut ctx = EmitCtx::from_registry(&registry, schedule);
        let names = ctx.agg_names.clone();
        let name_buffer = ctx.agg_names.get_key_value("Holder").unwrap().0.as_ptr();
        ctx.install_generated_layouts(&registry, &[layout], schedule)
            .unwrap();
        assert_eq!(
            ctx.agg_names, names,
            "existing registry storage keeps name resolution"
        );
        assert_eq!(
            ctx.agg_names.get_key_value("Holder").unwrap().0.as_ptr(),
            name_buffer,
            "existing registry storage must not rebuild names"
        );
    }

    #[rstest::rstest]
    fn new_enum_storage_refreshes_callees_without_rebuilding_names(
        #[values(crate::config::Schedule::Sequential, crate::config::Schedule::Parallel)]
        schedule: crate::config::Schedule,
    ) {
        let source = "struct Item { value: i32 } enum Choice<T> { Some(T), None } \
            fn make() -> Choice<i32> { return Choice<i32>::Some(7); } \
            fn address(p: *const Choice<i32>) -> *const Choice<i32> { return p; }";
        let mut lexer = crate::lexer::Lexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, source);
        let mut modules = vec![parser.parse().unwrap()];
        modules[0].module_path = "crate::names".into();
        let symbols = crate::resolver::build_symbol_map(&modules);
        modules[0].resolve_names(&symbols, &[]);
        let registry = crate::pipeline::build_frozen_registry(&modules).unwrap();
        let session = Arc::new(GlobalSession::with_registry(1, registry));
        let registry = &session.registry;
        let env_modules = modules.clone();
        let env = crate::hir::GlobalAstEnv::build(&env_modules);
        {
            let mut scratch = LocalWorkerState::new(session.clone());
            let mut checker = crate::hir::TypeChecker::new(&env, &mut scratch);
            for function in &mut modules[0].functions {
                checker.check_function(function);
            }
            assert_eq!(checker.errors.error_count(), 0, "enum program type-checks");
        }
        let make = modules[0]
            .functions
            .iter()
            .find(|function| function.name.as_ref() == "make")
            .unwrap();
        let mut worker = LocalWorkerState::new(session.clone());
        lower_function_to_hir(make, &mut worker).expect("enum construction lowers");
        let enum_id = worker
            .local_agg_layouts
            .iter()
            .find(|layout| layout.name == "Choice")
            .unwrap()
            .type_id;
        let mut ctx = EmitCtx::from_registry(registry, schedule);
        let names = ctx.agg_names.clone();
        let name_buffer = ctx.agg_names.get_key_value("Item").unwrap().0.as_ptr();
        let return_metadata = |ctx: &EmitCtx| {
            let make = ctx
                .callees
                .values()
                .find(|callee| callee.name == "make")
                .unwrap();
            let address = ctx
                .callees
                .values()
                .find(|callee| callee.name == "address")
                .unwrap();
            (make.ret_agg, address.ret_pointee)
        };
        assert_eq!(
            return_metadata(&ctx),
            (None, None),
            "callee metadata starts without enum storage"
        );
        ctx.install_generated_layouts(registry, &worker.local_agg_layouts, schedule)
            .unwrap();
        assert_eq!(
            ctx.agg_names, names,
            "new enum storage keeps nominal names unchanged"
        );
        assert_eq!(
            ctx.agg_names.get_key_value("Item").unwrap().0.as_ptr(),
            name_buffer,
            "new enum storage must not rebuild names"
        );
        assert_eq!(
            return_metadata(&ctx),
            (Some(enum_id), Some(enum_id)),
            "callee results and pointer targets must use new enum storage"
        );
    }

    #[rstest::rstest]
    fn newly_completed_registry_storage_can_make_a_name_ambiguous(
        #[values(crate::config::Schedule::Sequential, crate::config::Schedule::Parallel)]
        schedule: crate::config::Schedule,
    ) {
        let (mut registry, layout) = registry_overlap_fixture();
        let definitions = registry
            .layouts
            .values()
            .cloned()
            .map(|mut definition| {
                if definition.id == layout.type_id {
                    definition.name = "Node".into();
                    definition.align_bytes = 0;
                    definition.fields.clear();
                }
                definition
            })
            .collect();
        let mut rebuilt = ImmutableGlobalRegistry::build_and_validate(definitions).unwrap();
        rebuilt.structs = std::mem::take(&mut registry.structs);
        rebuilt.fn_sigs = std::mem::take(&mut registry.fn_sigs);
        let registry = rebuilt;
        let mut ctx = EmitCtx::from_registry(&registry, schedule);
        assert!(
            ctx.agg_names.contains_key("Node"),
            "one usable Node layout starts with a name"
        );
        ctx.install_generated_layouts(&registry, &[layout], schedule)
            .unwrap();
        assert!(
            !ctx.agg_names.contains_key("Node"),
            "two usable Node layouts must remove the ambiguous name"
        );
    }

    #[test]
    fn generated_layout_rebuilds_names_before_callee_signatures() {
        let src = "struct Item { value: i32 } fn make() -> Item { return Item { value: 7 }; }";
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut modules = vec![parser.parse().expect("program parses")];
        modules[0].module_path = "crate::t".into();
        let symbols = crate::resolver::build_symbol_map(&modules);
        modules[0].resolve_names(&symbols, &[]);
        let mut registry =
            crate::pipeline::build_frozen_registry(&modules).expect("registry builds");
        // An imported signature can name a nominal type without an attached declaration ID.
        for signature in registry.fn_sigs.values_mut() {
            signature.ret_ty = Type::Struct("Item".into(), None);
        }
        let def = registry
            .layouts
            .values()
            .find(|d| d.name == "Item")
            .expect("Item layout");
        let layout = crate::layout::GeneratedAggregateLayout {
            type_id: def.id,
            name: def.name.clone(),
            size_bytes: 4,
            align_bytes: 4,
            fields: vec![crate::layout::GeneratedFieldLayout {
                layout: def.fields[0].clone(),
                mlir_type: MlirTy::Scalar(ScalarTy::Int(32)),
                aggregate_id: None,
                pointer_target_id: None,
            }],
            variant_payloads: vec![],
            null_variant: None,
        };
        let mut ctx = EmitCtx::from_registry(&registry, crate::config::Schedule::Sequential);
        // Model a nominal layout that becomes complete only during function lowering.
        ctx.aggs.remove(&def.id);
        ctx.agg_names = build_agg_names(&registry, &ctx.aggs);
        ctx.callees = build_callee_map(
            &registry,
            &ctx.aggs,
            &ctx.agg_names,
            crate::config::Schedule::Sequential,
        );
        assert!(!ctx.agg_names.contains_key("Item"));
        assert!(
            ctx.callees.values().all(|c| c.ret_agg.is_none()),
            "callee starts without a layout"
        );
        ctx.install_generated_layouts(&registry, &[layout], crate::config::Schedule::Sequential)
            .expect("the generated layout is consistent");
        assert_eq!(
            ctx.agg_names.get("Item"),
            Some(&def.id),
            "completed nominal name is available"
        );
        assert!(
            ctx.callees.values().any(|c| c.ret_agg == Some(def.id)),
            "callee signatures use the completed layout"
        );
    }

    #[test]
    fn generated_layout_variant_aggregate_ids_survive_emission() {
        emit_module_with_layouts_and_verify(
            "struct First { value: i32 }\n\
             struct Second { prefix: i32, value: i32 }\n\
             enum Choice { First(First), Second(Second) }\n\
             fn read(c: Choice) -> i32 { match c { \
               Choice::First(v) => { return v.value; } \
               Choice::Second(v) => { return v.value; } } return 0; }\n\
             fn main() -> i32 { return read(Choice::First(First { value: 17 })) \
               + read(Choice::Second(Second { prefix: 99, value: 25 })); }",
            |layouts| {
                let layout = layouts
                    .iter()
                    .find(|l| l.name == "Choice")
                    .expect("Choice layout");
                let emitter = AggLayout::from_generated(layout);
                for variant in 0..2 {
                    let expected = layout.variant_payloads[variant][0].aggregate_id;
                    assert!(expected.is_some(), "variant has an aggregate ID");
                    assert_eq!(
                        emitter.variant_payloads[variant][0].aggregate_id, expected,
                        "each variant retains its own aggregate ID"
                    );
                }
            },
        );
    }

    #[test]
    fn generated_layout_equal_duplicates_are_accepted() {
        emit_module_with_layouts_and_verify(
            "struct Holder<T> { value: T }\n\
             fn main() -> i32 { let h = Holder<i32> { value: 7 }; return h.value; }",
            |layouts| {
                layouts.push(layouts[0].clone());
            },
        );
    }

    #[test]
    fn conflicting_struct_alignment_returns_an_error() {
        let result = emit_module_with_layouts(
            "struct Holder<T> { value: T }\n\
             fn main() -> i32 { let h = Holder<i32> { value: 7 }; return h.value; }",
            |layouts| {
                let mut conflict = layouts[0].clone();
                conflict.align_bytes *= 2;
                layouts.push(conflict);
            },
        );
        assert!(
            matches!(&result, Err(ModuleEmitError::ConflictingLayouts { .. })),
            "different alignments must return a layout conflict: {result:?}"
        );
    }

    #[test]
    fn conflicting_struct_pointer_targets_return_an_error() {
        let result = emit_module_with_layouts(
            "struct Item { value: i32 }\n\
             struct Holder<T> { value: T, pointer: *const Item }\n\
             fn main() -> i32 { let target = Item { value: 9 }; \
               let h = Holder<i32> { value: 7, pointer: &target }; return h.value; }",
            |layouts| {
                let mut conflict = layouts
                    .iter()
                    .find(|l| l.name == "Holder")
                    .expect("Holder layout")
                    .clone();
                assert!(conflict.fields[1].pointer_target_id.take().is_some());
                layouts.push(conflict);
            },
        );
        assert!(
            matches!(&result, Err(ModuleEmitError::ConflictingLayouts { .. })),
            "different pointer targets must return a layout conflict: {result:?}"
        );
    }

    #[test]
    fn generated_layout_variant_pointer_targets_survive_emission() {
        emit_module_with_layouts_and_verify(
            "struct First { value: i32 }\n\
             struct Second { prefix: i32, value: i32 }\n\
             enum Choice { First(*const First), Second(*const Second) }\n\
             fn read(c: Choice) -> i32 { match c { \
               Choice::First(p) => { return unsafe { (*p).value }; } \
               Choice::Second(p) => { return unsafe { (*p).value }; } } return 0; }\n\
             fn main() -> i32 { let a = First { value: 17 }; \
               let b = Second { prefix: 99, value: 25 }; \
               return read(Choice::First(&a)) + read(Choice::Second(&b)); }",
            |layouts| {
                let layout = layouts
                    .iter()
                    .find(|l| l.name == "Choice")
                    .expect("Choice layout");
                let emitter = AggLayout::from_generated(layout);
                for variant in 0..2 {
                    let expected = layout.variant_payloads[variant][0].pointer_target_id;
                    assert!(expected.is_some(), "variant has a pointer target");
                    assert_eq!(
                        emitter.variant_payloads[variant][0].pointer_target_id, expected,
                        "each variant retains its own pointer target"
                    );
                }
            },
        );
    }

    #[test]
    fn emits_verifiable_integer_add() {
        let mlir = emit_and_verify("fn add(a: i32, b: i32) -> i32 { return a + b; }");
        assert!(mlir.contains("arith.addi %arg0, %arg1 : i32"), "{mlir}");
        assert!(mlir.contains("func.return"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_scalar_call() {
        // The module emitter emits both `func.func`s; the call site resolves `add` through the
        // registry's `fn_sigs` and prints a matching call signature.
        let mlir = emit_module_and_verify(
            "fn add(a: i32, b: i32) -> i32 { return a + b; }\n\
             fn main() -> i32 { return add(3, 4); }",
        );
        assert!(mlir.contains("func.call @add("), "{mlir}");
        assert!(mlir.contains("(i32, i32) -> i32"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_struct_construct_and_field_read() {
        // A struct built in place (`llvm.alloca` + field stores) then read back (GEP + `llvm.load`).
        let mlir = emit_module_and_verify(
            "struct Point { x: i32, y: i32 }\n\
             fn main() -> i32 { let p = Point { x: 3, y: 4 }; return p.x + p.y; }",
        );
        assert!(mlir.contains("llvm.alloca"), "{mlir}");
        assert!(mlir.contains("llvm.getelementptr"), "{mlir}");
        assert!(mlir.contains("llvm.store"), "{mlir}");
        assert!(mlir.contains("llvm.load"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_pointer_field_struct() {
        // A struct with a raw-pointer field (`Buf { data: *mut i32, len: i32 }`, the shape of `Vec`):
        // constructed with a pointer initializer (`llvm.store … : !llvm.ptr`), its pointer field read
        // back (`llvm.load … -> !llvm.ptr`) and its scalar field read — all through the `!llvm.struct`
        // whose first element is `!llvm.ptr`. (#242)
        let mlir = emit_module_and_verify(
            "struct Buf { data: *mut i32, len: i32 }\n\
             fn make(p: *mut i32) -> Buf { return Buf { data: p, len: 0 }; }\n\
             fn getlen(b: &Buf) -> i32 { return b.len; }\n\
             fn getdata(b: &Buf) -> *const i32 { return b.data; }",
        );
        assert!(mlir.contains("!llvm.struct<(!llvm.ptr, i32)>"), "{mlir}");
        assert!(mlir.contains("llvm.store %arg0"), "{mlir}"); // the pointer field initializer
        assert!(
            mlir.contains("llvm.load") && mlir.contains("-> !llvm.ptr"),
            "{mlir}"
        );
    }

    #[test]
    fn emits_verifiable_raw_pointer_index() {
        // Raw-pointer indexing (`Vec`'s `self.data[i]`, #242): a read `p[i]` GEPs the element and
        // `llvm.load`s it; a write `p[i] = v` GEPs and `llvm.store`s. The GEP's base element type
        // (`i32`) sets the stride.
        let read = emit_module_and_verify(
            "fn idx(p: *mut i32, i: i32) -> i32 { return unsafe { p[i] }; }",
        );
        assert!(read.contains("llvm.getelementptr"), "{read}");
        assert!(read.contains("-> !llvm.ptr, i32"), "{read}");
        assert!(read.contains("llvm.load"), "{read}");
        let write = emit_module_and_verify(
            "fn set(p: *mut i32, i: i32, v: i32) -> i32 { unsafe { p[i] = v; } return 0; }",
        );
        assert!(write.contains("llvm.getelementptr"), "{write}");
        assert!(write.contains("llvm.store %arg2"), "{write}");
    }

    #[test]
    fn emits_verifiable_field_access_through_self_pointer() {
        // Field access through a `&mut self` pointer (`Vec::push`'s `self.len`): the pointer param is
        // GEP'd + loaded/stored directly (no aggregate slot), and a raw-pointer element store writes
        // `self.data[0]`. Exercises the emitter's `agg_of` tracking for a pointer-to-aggregate param.
        let mlir = emit_module_and_verify(
            "struct Buf { data: *mut i32, len: i32 }\n\
             fn bump(b: &mut Buf, v: i32) -> i32 { unsafe { b.data[0] = v; } b.len = b.len + 1; return 0; }",
        );
        assert!(mlir.contains("llvm.getelementptr %arg0"), "{mlir}"); // field GEP off the self pointer
        assert!(mlir.contains("llvm.store"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_aggregate_element_pointer_index() {
        // A raw pointer to an *aggregate* (`Vec<Vec<T>>`'s `*mut Vec`, #242): a by-value struct param
        // (`v: Inner` -> an `!llvm.struct` arg spilled to a slot), a whole-struct store through the
        // pointer (`dst[i] = v` -> GEP with the struct as the stride type + `llvm.store` of the struct
        // value), and a whole-struct load back (`src[i]` -> `llvm.load … -> !llvm.struct`, returned by
        // value).
        let store = emit_module_and_verify(
            "struct Inner { a: i32, b: i32 }\n\
             fn store_it(dst: *mut Inner, i: i32, v: Inner) -> i32 { unsafe { dst[i] = v; } return 0; }",
        );
        assert!(
            store.contains("(%arg0: !llvm.ptr, %arg1: i32, %arg2: !llvm.struct<(i32, i32)>)"),
            "{store}"
        );
        assert!(
            store.contains("-> !llvm.ptr, !llvm.struct<(i32, i32)>"),
            "{store}"
        ); // GEP stride = struct
        assert!(
            store.contains("llvm.store") && store.contains(": !llvm.struct<(i32, i32)>, !llvm.ptr"),
            "{store}"
        );
        let load = emit_module_and_verify(
            "struct Inner { a: i32, b: i32 }\n\
             fn load_it(src: *mut Inner, i: i32) -> Inner { return unsafe { src[i] }; }",
        );
        assert!(load.contains("-> !llvm.struct<(i32, i32)>"), "{load}"); // load of the struct
        assert!(
            load.contains("func.return") && load.contains(": !llvm.struct<(i32, i32)>"),
            "{load}"
        );
    }

    #[test]
    fn emits_verifiable_tensor_alloc_store_read() {
        // A tensor allocated as a static memref, filled by scalar-element stores, then read back:
        // `memref.alloc` + `arith.index_cast` + `memref.store`/`memref.load`.
        let mlir = emit_module_and_verify(
            "fn main() -> i32 { let mut q = Tensor<i32>([4]); q[0] = 5; q[1] = 6; q[2] = 7; \
             q[3] = 8; return q[2]; }",
        );
        assert!(mlir.contains("memref.alloc() : memref<4xi32>"), "{mlir}");
        assert!(mlir.contains("arith.index_cast"), "{mlir}");
        assert!(mlir.contains("memref.store"), "{mlir}");
        assert!(mlir.contains("memref.load"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_tensor_row_subview_read() {
        // A rank-2 tensor: `q[i]` rank-reduces to a strided row via `memref.reinterpret_cast`, and the
        // final scalar index loads through that row.
        let mlir = emit_module_and_verify(
            "fn main() -> i32 { let mut q = Tensor<i32>([2, 3]); q[0][0] = 1; q[0][1] = 2; \
             q[0][2] = 3; q[1][0] = 4; q[1][1] = 5; q[1][2] = 6; return q[1][2]; }",
        );
        assert!(mlir.contains("memref.reinterpret_cast"), "{mlir}");
        assert!(mlir.contains("strided<[1], offset: ?>"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_tensor_param_and_call() {
        // A helper taking a tensor param (a `memref` in the signature) called with a tensor argument.
        let mlir = emit_module_and_verify(
            "fn get(q: Tensor<i32, [4]>, i: i32) -> i32 { return q[i]; }\n\
             fn main() -> i32 { let mut q = Tensor<i32>([4]); q[0] = 5; q[1] = 6; q[2] = 7; \
             q[3] = 8; return get(q, 2); }",
        );
        assert!(mlir.contains("@get(%arg0: memref<4xi32>"), "{mlir}");
        assert!(mlir.contains("func.call @get("), "{mlir}");
        assert!(mlir.contains("(memref<4xi32>, i32) -> i32"), "{mlir}");
    }

    /// The line of `mlir` that calls through a function value.
    fn indirect_call(mlir: &str) -> &str {
        mlir.lines()
            .find(|line| line.contains("func.call_indirect"))
            .unwrap_or_else(|| panic!("no call through a function value:\n{mlir}"))
    }

    /// A row has an offset in its tensor, and the called function reads from offset 0. So the
    /// call moves the data pointer to the row and gives the function a plain memref.
    #[test]
    fn a_row_passed_through_a_function_value_starts_at_its_first_element() {
        let mlir = emit_module_and_verify(
            "fn call_it(f : fn(&Tensor<f32, [2]>) -> f32, m : &Tensor<f32, [2, 2]>) -> f32 \
             { return f(&m[1]); }",
        );
        assert!(mlir.contains("llvm.getelementptr"), "{mlir}");
        let call = indirect_call(&mlir);
        assert!(call.ends_with(" : (memref<2xf32>) -> f32"), "{call}");
    }

    #[test]
    fn a_range_of_rows_passed_through_a_function_value_starts_at_its_first_row() {
        let mlir = emit_module_and_verify(
            "fn call_it(f : fn(&Tensor<f32, [2, 2]>) -> f32, m : &Tensor<f32, [3, 2]>) -> f32 \
             { return f(&m[1..3]); }",
        );
        assert!(mlir.contains("llvm.getelementptr"), "{mlir}");
        let call = indirect_call(&mlir);
        assert!(call.ends_with(" : (memref<2x2xf32>) -> f32"), "{call}");
    }

    /// Declares `Memory::SMEM` as the memory that the threads of a GPU block share, which is
    /// address space 3, before the functions in `src`.
    fn with_shared_memory(src: &str) -> String {
        format!(
            "Memory CPU_DRAM {{}}\n\
             Memory SMEM {{ within: Memory::CPU_DRAM, capacity: 48 KiB, scope: sm }}\n{src}"
        )
    }

    /// A whole tensor in shared GPU memory (address space 3) stays in that memory.
    #[test]
    fn a_shared_tensor_passed_through_a_function_value_keeps_its_memory_space() {
        let mlir = emit_module_and_verify(&with_shared_memory(
            "fn call_it(f : fn(&Tensor<f32, [4], Memory::SMEM>) -> f32, \
             t : &Tensor<f32, [4], Memory::SMEM>) on Topology::Device -> f32 { return f(t); }",
        ));
        let call = indirect_call(&mlir);
        assert!(call.ends_with(" : (memref<4xf32, 3>) -> f32"), "{call}");
        assert!(!mlir.contains("memref.memory_space_cast"), "{mlir}");
    }

    /// The code that moves a data pointer to a row works only for a pointer to host memory. For a
    /// row in shared GPU memory, the flat code generator refuses the call. It must not drop the
    /// memory space, and it must not pass a view that the function reads from row 0.
    #[test]
    fn a_row_in_shared_memory_passed_through_a_function_value_does_not_compile() {
        let result = emit_module_with_layouts(
            &with_shared_memory(
                "fn call_it(f : fn(&Tensor<f32, [4], Memory::SMEM>) -> f32, \
                 t : &Tensor<f32, [2, 4], Memory::SMEM>) on Topology::Device -> f32 \
                 { return f(&t[1]); }",
            ),
            |_| {},
        );
        let message = result.expect_err("the call must not compile").to_string();
        assert!(
            message.contains("an emitter gap at src/codegen/flat/emit/tensor.rs:")
                && message.ends_with("in function 'call_it'"),
            "{message}"
        );
    }

    /// A returned tensor reference can point to an unaligned row, so a vector load through it must
    /// not claim 16-byte alignment.
    #[test]
    fn a_returned_tensor_reference_from_a_function_value_is_not_aligned() {
        let mlir = emit_module_and_verify(
            "fn same(t : &Tensor<f32, [5]>) -> &Tensor<f32, [5]> { return t; }\n\
             fn main() -> i32 { let f : fn(&Tensor<f32, [5]>) -> &Tensor<f32, [5]> = same; \
             let m = Tensor<f32, [2, 5]>::fill(1.0); let mut out = Tensor<f32, [1, 4]>::new(); \
             let r = f(&m[1]); out[0] = r[0..4] + 2.0; return 0; }",
        );
        let load = mlir
            .lines()
            .find(|line| line.contains("vector.load"))
            .unwrap_or_else(|| panic!("no vector.load:\n{mlir}"));
        assert!(!load.contains("alignment = 16"), "{load}");
    }

    #[test]
    fn emits_verifiable_tensor_elementwise_and_row_store() {
        // `o[0] = q[0] * 2.0`: an elementwise scalar-broadcast multiply over a row, stored back into a
        // row via `vector.store`.
        let mlir = emit_module_and_verify(
            "fn main() -> i32 { let mut q = Tensor<f32>([2, 4]); q[0][0] = 1.0; q[0][1] = 2.0; \
             q[0][2] = 3.0; q[0][3] = 4.0; let mut o = Tensor<f32>([2, 4]); o[0] = q[0] * 2.0; \
             let mut r = 0; if o[0][1] > 3.5 { r = 1; } return r; }",
        );
        assert!(mlir.contains("vector.broadcast"), "{mlir}");
        assert!(mlir.contains("arith.mulf"), "{mlir}");
        assert!(mlir.contains("vector.store"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_tensor_transfer() {
        // `transfer(q, Memory::NPU_HBM)` -> a `vx.transfer` carrying the target topology dispatch id.
        let mlir = emit_module_and_verify(
            "fn main() -> i32 { let mut q = Tensor<f32>([2, 4]); q[0][0] = 1.0; q[0][1] = 2.0; \
             q[0][2] = 3.0; q[0][3] = 4.0; let o = transfer(q, Memory::NPU_HBM); let mut r = 0; \
             if o[0][2] > 2.5 { r = 1; } return r; }",
        );
        assert!(mlir.contains("\"vx.transfer\""), "{mlir}");
        assert!(mlir.contains("target_topology ="), "{mlir}");
    }

    #[test]
    fn emits_verifiable_spawn_region() {
        // `spawn on(<topology>) { <control-flow body> }` -> a `vx.spawn` op whose nested region holds
        // the body (here a `for` loop writing a tensor) and is terminated by `vx.yield` (#226). The
        // region's blocks are self-contained; the enclosing function continues after the op. This is
        // the structural bug class (an ill-formed region) that a parse + verify catches.
        let mlir = emit_module_and_verify(
            "fn main() -> i32 { let mut c = Tensor<f32>([4]); \
             spawn on(Topology::CPU) { for i in 0..4 { c[i] = 1.0; } } return 0; }",
        );
        assert!(mlir.contains("\"vx.spawn\""), "{mlir}");
        assert!(mlir.contains("topology ="), "{mlir}");
        assert!(mlir.contains("\"vx.yield\""), "{mlir}");
    }

    #[test]
    fn emits_verifiable_tensor_print() {
        // `print(q)` -> memref.cast to an unranked memref + a call to the printMemrefF32 runtime
        // helper, whose `private` declaration the module emitter prepends.
        let mlir = emit_module_and_verify(
            "fn main() -> i32 { let mut q = Tensor<f32>([2, 2]); q[0][0] = 1.0; q[0][1] = 2.0; \
             q[1][0] = 3.0; q[1][1] = 4.0; print(q); return 0; }",
        );
        assert!(
            mlir.contains("func.func private @printMemrefF32(memref<*xf32>)"),
            "{mlir}"
        );
        assert!(mlir.contains("memref.cast"), "{mlir}");
        assert!(mlir.contains("func.call @printMemrefF32("), "{mlir}");
    }

    #[test]
    fn emits_verifiable_float_arithmetic() {
        let mlir = emit_and_verify("fn f(a: f64, b: f64) -> f64 { return a * b + b; }");
        assert!(mlir.contains("arith.mulf"), "{mlir}");
        assert!(mlir.contains("arith.addf"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_unary_neg_and_not() {
        // Scalar unary ops now emit + verify (#214): float `-x` -> `arith.negf`, integer `-x` -> a
        // zeroed `arith.subi`, and `!b` -> `arith.xori` with all-ones.
        let fneg = emit_and_verify("fn f(a: f32) -> f32 { return -a; }");
        assert!(fneg.contains("arith.negf"), "{fneg}");
        let ineg = emit_and_verify("fn f(a: i32) -> i32 { return -a; }");
        assert!(ineg.contains("arith.subi"), "{ineg}");
        let lnot = emit_and_verify("fn f(a: bool) -> bool { return !a; }");
        assert!(lnot.contains("arith.xori"), "{lnot}");
    }

    #[test]
    fn emits_verifiable_constant_and_signed_div() {
        let mlir = emit_and_verify("fn g(a: i32) -> i32 { return a / 2; }");
        assert!(mlir.contains("arith.constant 2 : i32"), "{mlir}");
        assert!(mlir.contains("arith.divsi"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_if_else() {
        // Control flow: the memory model (alloca/store/load'd locals) + a `cf` diamond. The compare
        // drives the conditional branch; both branches reconverge at the merge block.
        let mlir = emit_and_verify(
            "fn c(a: i32) -> i32 { let mut x = a; if a < 0 { x = 0; } else { x = 1; } return x; }",
        );
        assert!(mlir.contains("memref.alloca() : memref<i32>"), "{mlir}");
        assert!(mlir.contains("arith.cmpi slt, "), "{mlir}");
        assert!(mlir.contains("cf.cond_br "), "{mlir}");
        assert!(mlir.contains("cf.br ^bb"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_for_loop() {
        // A `for` range loop: header (compare + cond_br), body, increment latch, exit — all wired
        // through slots for the induction variable and accumulator. An unsigned range is not an
        // affine loop, so it keeps this form.
        let mlir = emit_and_verify(
            "fn sum(n: u32) -> u32 { let mut s = 0u32; for i in 0u32..n { s = s + i; } return s; }",
        );
        assert!(mlir.contains("arith.cmpi ult, "), "{mlir}");
        assert!(mlir.contains("memref.load "), "{mlir}");
        assert!(mlir.contains("memref.store "), "{mlir}");
        assert!(mlir.contains("cf.cond_br "), "{mlir}");
        assert!(!mlir.contains("affine.for"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_affine_for_loop() {
        // A signed range that nothing leaves is an `affine.for`. The bound `n` is cast to `index`
        // before the loop, and the loop variable becomes an i32 without signed overflow.
        let mlir = emit_and_verify(
            "fn sum(n: i32) -> i32 { let mut s = 0; for i in 0..n { s = s + i; } return s; }",
        );
        assert!(
            mlir.contains("arith.index_cast %arg0 : i32 to index"),
            "{mlir}"
        );
        assert!(mlir.contains("affine.for "), "{mlir}");
        assert!(mlir.contains("overflow<nsw> : i64 to i32"), "{mlir}");
        assert!(!mlir.contains("cf.cond_br "), "{mlir}");
        assert!(!mlir.contains("scf.execute_region"), "{mlir}");
    }

    #[test]
    fn emits_verifiable_scalar_casts() {
        // Scalar `as` casts now emit + verify (#214): the right `arith` conversion per source/target
        // kind + width — widen/narrow ints, int<->float, float widen/narrow.
        let widen = emit_and_verify("fn c(a: i32) -> i64 { return a as i64; }");
        assert!(widen.contains("arith.extsi"), "{widen}");
        let narrow = emit_and_verify("fn c(a: i64) -> i32 { return a as i32; }");
        assert!(narrow.contains("arith.trunci"), "{narrow}");
        let i2f = emit_and_verify("fn c(a: i32) -> f32 { return a as f32; }");
        assert!(i2f.contains("arith.sitofp"), "{i2f}");
        let f2i = emit_and_verify("fn c(a: f32) -> i32 { return a as i32; }");
        assert!(f2i.contains("arith.fptosi"), "{f2i}");
        let f2f = emit_and_verify("fn c(a: f32) -> f64 { return a as f64; }");
        assert!(f2f.contains("arith.extf"), "{f2f}");
    }

    /// Every float the emitter writes has to survive a round trip through MLIR's parser.
    /// Rust's `{:?}` prints the shortest form that round-trips in Rust, which for small
    /// magnitudes drops the decimal point entirely: `0.00001` becomes `1e-5`. MLIR reads the
    /// `1`, then tries to parse `e-5` as the next operation and reports `custom op 'e' is
    /// unknown`, so the module the emitter just claimed will not parse (Vx#384).
    #[test]
    fn float_literals_keep_a_decimal_point_before_the_exponent() {
        // The exact case that broke `struct_codegen.vx`.
        assert_eq!(
            super::mlir_float_literal(1e-5, &crate::syntax::ElementType::F64),
            "1.0e-5"
        );

        // The property, over a spread of magnitudes: whatever Rust chooses to print, the
        // mantissa always carries a point.
        for value in [1e-5, 1e-7, 2.5e-9, 288.0, 0.5, -0.25, 1.0, 3.4e38] {
            let text = super::mlir_float_literal(value, &crate::syntax::ElementType::F64);
            let mantissa = text.split(['e', 'E']).next().unwrap();
            assert!(
                mantissa.contains('.'),
                "{value} formatted as {text}, whose mantissa has no decimal point"
            );
        }
    }

    /// MLIR rejects `inf` / `-inf` / `NaN` as float attribute text. Non-finite constants must
    /// be the bit pattern in hex, at the width of the type (Vx#2081).
    #[test]
    fn float_literals_write_non_finite_as_hex_bits() {
        use crate::syntax::ElementType::{BF16, F16, F32, F64};
        assert_eq!(
            super::mlir_float_literal(f64::INFINITY, &F64),
            "0x7FF0000000000000"
        );
        assert_eq!(
            super::mlir_float_literal(f64::NEG_INFINITY, &F64),
            "0xFFF0000000000000"
        );
        assert_eq!(
            super::mlir_float_literal(f64::NAN, &F64),
            "0x7FF8000000000000"
        );
        assert_eq!(super::mlir_float_literal(f64::INFINITY, &F32), "0x7F800000");
        assert_eq!(
            super::mlir_float_literal(f64::NEG_INFINITY, &F32),
            "0xFF800000"
        );
        assert_eq!(super::mlir_float_literal(f64::NAN, &F32), "0x7FC00000");
        assert_eq!(super::mlir_float_literal(f64::INFINITY, &F16), "0x7C00");
        assert_eq!(super::mlir_float_literal(f64::NEG_INFINITY, &F16), "0xFC00");
        assert_eq!(super::mlir_float_literal(f64::NAN, &F16), "0x7E00");
        assert_eq!(super::mlir_float_literal(f64::INFINITY, &BF16), "0x7F80");
        assert_eq!(
            super::mlir_float_literal(f64::NEG_INFINITY, &BF16),
            "0xFF80"
        );
        assert_eq!(super::mlir_float_literal(f64::NAN, &BF16), "0x7FC0");
    }
}
