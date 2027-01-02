//===- lower.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Lowering logic translating Vx AST into MLIR operations using the Melior API.
//
//===----------------------------------------------------------------------===//

use super::*;
use melior::ir::{
    attribute::{
        ArrayAttribute, Attribute, DenseI32ArrayAttribute, FlatSymbolRefAttribute, FloatAttribute,
        IntegerAttribute, StringAttribute, TypeAttribute,
    },
    operation::OperationBuilder,
    r#type::{DimSize, MemRefType, ShapedTypeLike, TypeLike},
    Identifier,
};

use crate::syntax;
pub(crate) mod across;
mod control_flow;
pub(crate) mod expr;
mod seam_cert;
mod stmt;
mod tensors;

/// The dims of the tensor inside a type, or `None` when the type is not one. The check-level
/// wrappers (`&T`, `Pinned<T, ..>`, ..) are transparent.
pub(crate) fn tensor_dims_of(ty: &syntax::Type) -> Option<&Vec<syntax::Dim>> {
    match ty {
        syntax::Type::Tensor(_, dims, _) => Some(dims),
        syntax::Type::Verified(inner)
        | syntax::Type::Distinct(inner)
        | syntax::Type::DisjointRanges(inner)
        | syntax::Type::Ref(inner, _)
        | syntax::Type::Pinned(inner, _) => tensor_dims_of(inner),
        syntax::Type::Borrow { inner, .. } | syntax::Type::Pointer(inner, ..) => {
            tensor_dims_of(inner)
        }
        _ => None,
    }
}

/// The `name % N == 0` of a `requires` clause, for the extent named `name`, with N a power of
/// two above one. An `a && b` of clauses looks in both halves; any other clause gives nothing.
pub(crate) fn requires_mult_of(expr: &syntax::Expr, name: &str) -> Option<u64> {
    match expr {
        syntax::Expr::LogicalOp(logic) if logic.op == syntax::LogicalOp::And => {
            requires_mult_of(&logic.lhs, name).or_else(|| requires_mult_of(&logic.rhs, name))
        }
        syntax::Expr::RelationalOp(rel) if rel.op == syntax::RelationalOp::Eq => {
            // `.. == 0`, where the left side is the remainder.
            if !matches!(
                rel.rhs.as_ref(),
                syntax::Expr::Number(n) if n.value.trim().parse::<u64>().ok() == Some(0)
            ) {
                return None;
            }
            let syntax::Expr::BinaryOp(rem) = rel.lhs.as_ref() else {
                return None;
            };
            if rem.op != syntax::BinaryOp::Rem {
                return None;
            }
            let syntax::Expr::Identifier(id) = rem.lhs.as_ref() else {
                return None;
            };
            if id.name.as_ref() != name {
                return None;
            }
            let syntax::Expr::Number(divisor) = rem.rhs.as_ref() else {
                return None;
            };
            let n = divisor.value.trim().parse::<u64>().ok()?;
            (n > 1 && n.is_power_of_two()).then_some(n)
        }
        _ => None,
    }
}

/// One `(param, axis, N)` for each run-time extent of a parameter that a `requires` of the
/// function states is a multiple of a power of two. The extent is named by
/// `?n` in the parameter's type, and the clause says `n % N == 0`.
///
/// A kernel that comes from a `.vxlib` has no `requires`, so its facts are empty and
/// it gets no assume: the promise is only safe where the compiler can read it.
pub(crate) fn extent_mult_facts(func: &syntax::Function) -> Vec<(usize, usize, u64)> {
    let mut facts = Vec::new();
    for (p, (_, ty)) in func.params.iter().enumerate() {
        let Some(dims) = tensor_dims_of(ty) else {
            continue;
        };
        for (axis, dim) in dims.iter().enumerate() {
            let syntax::Dim::Dyn(Some(name)) = dim else {
                continue;
            };
            for req in &func.requires {
                if let Some(n) = requires_mult_of(req, name.as_ref()) {
                    facts.push((p, axis, n));
                }
            }
        }
    }
    facts
}

/// An `index` constant, the type `memref.dim` speaks.
fn index_constant<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    v: i64,
    index_ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    Ok(block
        .append_operation(
            OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[index_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(index_ty, v).into(),
                )])
                .build()?,
        )
        .result(0)?
        .into())
}

/// One `llvm.intr.assume` per fact: `(extent & (N - 1)) == 0` says what the caller proved at
/// the call, so LLVM folds on it. The op goes where `block` puts it; callers append at the
/// entry of the code the fact covers, so the assume dominates the accesses that rely on it.
pub(crate) fn assume_extents_are_multiples<'c>(
    gen: &MeliorGenerator<'c>,
    val: Value<'c, 'c>,
    mlir_ty: Type<'c>,
    mults: &[(usize, u64)],
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(), LowerError> {
    if mults.is_empty() {
        return Ok(());
    }
    // A reference to a tensor is a slot, `memref<memref<...>>`, and `memref.dim` reads the
    // tensor in it.
    let mut mlir_ty = mlir_ty;
    let val = expr::load_tensor_slot(gen, &block, val, &mut mlir_ty)?;
    if !crate::codegen::generator::is_any_memref(mlir_ty) {
        return Ok(());
    }
    let index_ty = melior::ir::r#type::Type::index(gen.context);
    // The empty `op_bundle_sizes` the verifier asks of an assume with no bundle.
    let empty_bundle_sizes = Attribute::parse(gen.context, "array<i32>")
        .ok_or_else(|| LowerError::from("failed to parse array<i32> for assume".to_string()))?;
    for &(axis, n) in mults {
        if n <= 1 || !n.is_power_of_two() {
            continue;
        }
        let extent: Value = block
            .append_operation(
                OperationBuilder::new("memref.dim", gen.loc())
                    .add_operands(&[val, index_constant(gen, block, axis as i64, index_ty)?])
                    .add_results(&[index_ty])
                    .build()?,
            )
            .result(0)?
            .into();
        let low_bits: Value = block
            .append_operation(
                OperationBuilder::new("arith.andi", gen.loc())
                    .add_operands(&[
                        extent,
                        index_constant(gen, block, (n - 1) as i64, index_ty)?,
                    ])
                    .add_results(&[index_ty])
                    .build()?,
            )
            .result(0)?
            .into();
        let eq: Value = block
            .append_operation(
                OperationBuilder::new("arith.cmpi", gen.loc())
                    .add_operands(&[low_bits, index_constant(gen, block, 0, index_ty)?])
                    .add_results(&[gen.i1_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "predicate"),
                        IntegerAttribute::new(
                            gen.i64_ty,
                            melior::dialect::arith::CmpiPredicate::Eq as i64,
                        )
                        .into(),
                    )])
                    .build()?,
            )
            .result(0)?
            .into();
        block.append_operation(
            OperationBuilder::new("llvm.intr.assume", gen.loc())
                .add_operands(&[eq])
                .add_attributes(&[(
                    melior::ir::Identifier::new(gen.context, "op_bundle_sizes"),
                    empty_bundle_sizes,
                )])
                .build()?,
        );
    }
    Ok(())
}

pub trait LowerToMelior<'c> {
    type Output;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output;
}

pub trait MeliorOpInfo {
    fn get_op_name(&self, is_float: bool, is_unsigned: bool) -> &'static str;
    fn get_predicate(&self, is_float: bool, is_unsigned: bool) -> Option<i64>;
}

/// The operator of a `BinaryOp`, as the table of operations names it. `@` on numbers multiplies.
pub(crate) fn operator_of(op: &BinaryOp) -> crate::codegen::element_op::Operator {
    use crate::codegen::element_op::Operator;
    match op {
        BinaryOp::Add => Operator::Add,
        BinaryOp::Sub => Operator::Sub,
        BinaryOp::Mul | BinaryOp::MatMul => Operator::Mul,
        BinaryOp::Div => Operator::Div,
        BinaryOp::Rem => Operator::Rem,
        BinaryOp::BitAnd => Operator::BitAnd,
        BinaryOp::BitOr => Operator::BitOr,
        BinaryOp::BitXor => Operator::BitXor,
        BinaryOp::Shl => Operator::Shl,
        BinaryOp::Shr => Operator::Shr,
    }
}

impl MeliorOpInfo for BinaryOp {
    /// The `arith` operation, from the table that both code generators read.
    fn get_op_name(&self, is_float: bool, is_unsigned: bool) -> &'static str {
        use crate::codegen::element_op::{element_op, NumberKind};
        element_op(
            operator_of(self),
            NumberKind::from_flags(is_float, is_unsigned),
        )
        .expect("the checker refuses a bitwise operator or a shift on floats (E3030)")
        .arith
    }

    fn get_predicate(&self, _is_float: bool, _is_unsigned: bool) -> Option<i64> {
        None
    }
}

impl MeliorOpInfo for RelationalOp {
    fn get_op_name(&self, is_float: bool, is_unsigned: bool) -> &'static str {
        comparison_of(self, is_float, is_unsigned).op
    }

    fn get_predicate(&self, is_float: bool, is_unsigned: bool) -> Option<i64> {
        Some(comparison_of(self, is_float, is_unsigned).code)
    }
}

/// The comparison for a `RelationalOp`, from the table that both code generators read.
fn comparison_of(
    op: &RelationalOp,
    is_float: bool,
    is_unsigned: bool,
) -> crate::codegen::element_op::Comparison {
    use crate::codegen::element_op::{comparison, NumberKind, Relation};
    let rel = match op {
        RelationalOp::Eq => Relation::Eq,
        RelationalOp::NotEq => Relation::Ne,
        RelationalOp::Lt => Relation::Lt,
        RelationalOp::Gt => Relation::Gt,
        RelationalOp::Le => Relation::Le,
        RelationalOp::Ge => Relation::Ge,
    };
    comparison(rel, NumberKind::from_flags(is_float, is_unsigned))
}

impl MeliorOpInfo for LogicalOp {
    fn get_op_name(&self, _is_float: bool, _is_unsigned: bool) -> &'static str {
        match self {
            LogicalOp::And => "arith.andi",
            LogicalOp::Or => "arith.ori",
        }
    }

    fn get_predicate(&self, _is_float: bool, _is_unsigned: bool) -> Option<i64> {
        None
    }
}

/// A block to keep appending to after a statement closed the current one.
///
/// `return`, `break` and `continue` terminate their block, and MLIR admits no
/// operation after a terminator. Whatever follows them in the source is
/// unreachable rather than illegal, so it gets a block of its own: the verifier
/// checks dominance only for blocks reachable from the entry, and a block with
/// no predecessors is not one. The alternative -- piling the rest of the
/// function on after a `func.return` -- does not compile at all.
pub(crate) fn dead_continuation<'c>(
    block: melior::ir::BlockRef<'c, 'c>,
) -> melior::ir::BlockRef<'c, 'c> {
    block
        .parent_region()
        .expect("a block being lowered into always sits in a region")
        .append_block(melior::ir::Block::new(&[]))
}

/// Runtime dispatch id for a topology. Thin delegate to the single source of truth in
/// `arch`, which co-locates this with the memory-space mapping so the two cannot diverge.
pub(crate) fn topology_to_i32(top: &syntax::Topology) -> i32 {
    crate::arch::topology_dispatch_id(top)
}

/// The MLIR spelling of the element type of a memref or a tensor, such as `f32` for
/// `memref<4xf32>`. An error for any other type, and for an element this list does not name.
pub(crate) fn extract_mlir_element_type(ty: Type<'_>) -> Result<&'static str, String> {
    let unsupported = || format!("Unsupported MLIR element type in: {ty}");
    if !(crate::codegen::generator::is_any_memref(ty) || ty.is_tensor()) {
        return Err(unsupported());
    }
    let elem = crate::codegen::generator::shaped_element(ty).ok_or_else(unsupported)?;
    if let Ok(int) = melior::ir::r#type::IntegerType::try_from(elem) {
        return match (int.is_signless(), int.width()) {
            (true, 1) => Ok("i1"),
            (true, 8) => Ok("i8"),
            (true, 16) => Ok("i16"),
            (true, 32) => Ok("i32"),
            (true, 64) => Ok("i64"),
            (true, 128) => Ok("i128"),
            (true, 256) => Ok("i256"),
            _ => Err(unsupported()),
        };
    }
    [
        (elem.is_float_4_e_2_m_1_fn(), "f4E2M1FN"),
        (elem.is_float8e4m3fn(), "f8E4M3FN"),
        (elem.is_float8e5m2(), "f8E5M2"),
        (elem.is_float8e8m0fnu(), "f8E8M0FNU"),
        (elem.is_bf16(), "bf16"),
        (elem.is_f16(), "f16"),
        (elem.is_f32(), "f32"),
        (elem.is_f64(), "f64"),
    ]
    .into_iter()
    .find_map(|(is, name)| is.then_some(name))
    .ok_or_else(unsupported)
}

pub(crate) fn emit_enzyme_decl<'c>(
    gen: &mut MeliorGenerator<'c>,
    base_name: &str,
    target_fn: &str,
    arg_tys: &[Type<'c>],
    ret_ty: Type<'c>,
) -> String {
    let enzyme_name = crate::codegen::enzyme_wrapper_name(base_name == "fwddiff", target_fn);
    if !gen.functions.contains_key(&*enzyme_name) && gen.enzyme_decls.insert(enzyme_name.clone()) {
        let func_type = melior::ir::r#type::FunctionType::new(gen.context, arg_tys, &[ret_ty]);
        let _name_attr = StringAttribute::new(gen.context, &enzyme_name);
        let _type_attr = TypeAttribute::new(func_type.into());

        let region = melior::ir::Region::new();
        let func_op = OperationBuilder::new("func.func", gen.loc())
            .add_attributes(&[
                (
                    Identifier::new(gen.context, "sym_name"),
                    StringAttribute::new(gen.context, &enzyme_name).into(),
                ),
                (
                    Identifier::new(gen.context, "function_type"),
                    TypeAttribute::new(func_type.into()).into(),
                ),
                (
                    Identifier::new(gen.context, "sym_visibility"),
                    StringAttribute::new(gen.context, "private").into(),
                ),
            ])
            .add_regions([region])
            .build()
            .expect("Failed to build enzyme decl");

        gen.module.body().append_operation(func_op);
    }
    enzyme_name
}

/// Lower one arm's body into `b` and branch to the merge block, carrying the arm's tail value
/// when the match is in value position.
///
/// `value_ty` is `Some` exactly when the merge block takes an argument. An arm that diverges
/// (its body ends in `return`) branches nowhere and contributes no value, which is what lets a
/// match whose arms all return type-check and lower.
fn lower_match_arm_body<'c>(
    gen: &mut MeliorGenerator<'c>,
    body: &[syntax::Statement],
    mut b: melior::ir::BlockRef<'c, 'c>,
    merge_block: melior::ir::BlockRef<'c, 'c>,
    value_ty: Option<melior::ir::Type<'c>>,
) -> Result<(), LowerError> {
    let mut terminated = false;
    let mut tail = None;
    for (i, stmt) in body.iter().enumerate() {
        let is_last = i == body.len() - 1;
        if is_last && value_ty.is_some() {
            if let syntax::Statement::ExprStmt(syntax::stmt::ExprStmtStmt {
                expr,
                has_semi: false,
                ..
            }) = stmt
            {
                let (val, ty, nb) = gen.generate_block_value(expr, b)?;
                b = nb;
                tail = Some((val, ty));
                continue;
            }
        }
        match gen.generate_statement(stmt, b)? {
            Some(nb) => b = nb,
            None => {
                terminated = true;
                break;
            }
        }
    }
    if terminated {
        return Ok(());
    }

    let mut operands = Vec::new();
    if let Some(want) = value_ty {
        // Refuse rather than emit a branch whose operands do not match the block's arguments.
        // This used to be a hard-coded `arith.constant 0` returned in place of the match, so a
        // value-producing match silently evaluated to zero.
        let Some((val, got)) = tail else {
            return Err(LowerError::ParseType(
                "a `match` arm in value position ends in a statement, so it produces no value"
                    .to_string(),
            ));
        };
        let val = if got != want {
            // A static and a dynamic memref of one element type and rank are the same
            // buffer; the arm's value only needs a cast. `Tensor::fill` gives the dynamic
            // form, while the merge block takes its type from the annotation.
            if gen.is_memref(&got) && gen.is_memref(&want) {
                gen.coerce_type(&b, val, got, want)?
            } else {
                return Err(LowerError::ParseType(format!(
                    "`match` arms disagree on value type: expected {want}, this arm yields {got}"
                )));
            }
        } else {
            val
        };
        operands.push(val);
    }
    b.append_operation(
        OperationBuilder::new("cf.br", gen.loc())
            .add_operands(&operands)
            .add_successors(&[&*merge_block])
            .build()?,
    );
    Ok(())
}

/// The tag of `variant` in the enum that a pattern names. Two enums can have a variant of
/// the same name at different positions, so the enum's own name decides.
fn variant_tag(
    gen: &MeliorGenerator<'_>,
    enum_name: &str,
    variant: &str,
) -> Result<i64, LowerError> {
    let position = |def: &[(crate::symbol::Symbol, Option<Vec<syntax::Type>>)]| {
        def.iter().position(|(v, _)| v.as_ref() == variant)
    };
    let short = enum_name.rsplit("::").next().unwrap_or(enum_name);
    for name in [enum_name, short] {
        if let Some(i) = gen
            .enums
            .get(&crate::symbol::Symbol::from(name))
            .and_then(|d| position(d))
        {
            return Ok(i as i64);
        }
    }
    // The pattern did not name an enum this generator knows. Search by the variant, but only
    // when every enum that has it puts it at the same position.
    let mut tags: Vec<usize> = gen.enums.values().filter_map(|d| position(d)).collect();
    tags.sort_unstable();
    tags.dedup();
    match tags.as_slice() {
        [i] => Ok(*i as i64),
        _ => Err(LowerError::from(format!(
            "cannot find the tag of {enum_name}::{variant}: the enum is unknown, and {} enums \
             have that variant at different positions",
            tags.len()
        ))),
    }
}

/// An `i1` that is true when `value`, an enum of type `ty`, holds the variant `ordinal`. An enum
/// with no tag holds the variant that its null pointer stands for when its pointer is null.
pub(crate) fn emit_variant_test<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::Block<'c>,
    value: Value<'c, 'c>,
    ty: melior::ir::Type<'c>,
    ordinal: i64,
) -> Result<Value<'c, 'c>, LowerError> {
    let extract = |position: &[i64],
                   result: melior::ir::Type<'c>|
     -> Result<Value<'c, 'c>, LowerError> {
        let op = OperationBuilder::new("llvm.extractvalue", gen.loc())
            .add_operands(&[value])
            .add_results(&[result])
            .add_attributes(&[(
                Identifier::new(gen.context, "position"),
                melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, position).into(),
            )])
            .build()?;
        Ok(block.append_operation(op).result(0)?.into())
    };
    let (stored, expected, predicate) = match gen.tagless_null_variant(ty) {
        Some(null) => {
            // The slot is the pointer, or a `Box` or a `NonNull` that holds it.
            let slots = crate::codegen::lower::expr::enum_payload_slots(ty);
            let position: &[i64] = if slots.first() == Some(&gen.ptr_ty) {
                &[0]
            } else {
                &[0, 0]
            };
            let pointer = extract(position, gen.ptr_ty)?;
            let zero = block
                .append_operation(
                    OperationBuilder::new("llvm.mlir.zero", gen.loc())
                        .add_results(&[gen.ptr_ty])
                        .build()?,
                )
                .result(0)?
                .into();
            // `eq` is 0 and `ne` is 1, for `llvm.icmp` as for `arith.cmpi`.
            let predicate = if ordinal == null as i64 { 0 } else { 1 };
            let cmp = OperationBuilder::new("llvm.icmp", gen.loc())
                .add_operands(&[pointer, zero])
                .add_results(&[gen.i1_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "predicate"),
                    IntegerAttribute::new(gen.i64_ty, predicate).into(),
                )])
                .build()?;
            return Ok(block.append_operation(cmp).result(0)?.into());
        }
        None if ty == gen.i32_ty => (value, ordinal, 0),
        None => (extract(&[0], gen.i32_ty)?, ordinal, 0),
    };
    let expected = block
        .append_operation(
            OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[gen.i32_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(gen.i32_ty, expected).into(),
                )])
                .build()?,
        )
        .result(0)?
        .into();
    let cmp = OperationBuilder::new("arith.cmpi", gen.loc())
        .add_operands(&[stored, expected])
        .add_results(&[gen.i1_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "predicate"),
            IntegerAttribute::new(gen.i64_ty, predicate).into(),
        )])
        .build()?;
    Ok(block.append_operation(cmp).result(0)?.into())
}

/// The field of an enum's payload at `position`: after the tag, in an enum that has one.
pub(crate) fn enum_payload_field<'c>(
    gen: &MeliorGenerator<'c>,
    enum_ty: Type<'c>,
    position: usize,
) -> usize {
    position + usize::from(gen.tagless_null_variant(enum_ty).is_none())
}

/// Check the original value before a cast to usize can discard any bits.
pub(crate) fn check_usize_cast<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    value: melior::ir::Value<'c, 'c>,
    from: &ElementType,
) -> Result<(), LowerError> {
    if *from == ElementType::USize || from.int_bits().is_none() {
        return Ok(());
    }
    let ty = value.r#type();
    let checks = [
        (from.is_signed_int(), 0, 5),
        (
            from.int_bits().is_some_and(|bits| bits > 63),
            i64::MAX,
            if from.is_signed_int() { 3 } else { 7 },
        ),
    ];
    for (needed, bound, predicate) in checks {
        if !needed {
            continue;
        }
        let bound = block.append_operation(
            OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(ty, bound).into(),
                )])
                .build()?,
        );
        let fits = block.append_operation(
            OperationBuilder::new("arith.cmpi", gen.loc())
                .add_operands(&[value, bound.result(0)?.into()])
                .add_results(&[gen.i1_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "predicate"),
                    IntegerAttribute::new(gen.i64_ty, predicate).into(),
                )])
                .build()?,
        );
        block.append_operation(
            OperationBuilder::new("cf.assert", gen.loc())
                .add_operands(&[fits.result(0)?.into()])
                .add_attributes(&[(
                    Identifier::new(gen.context, "msg"),
                    StringAttribute::new(gen.context, "cast to usize is out of range").into(),
                )])
                .build()?,
        );
    }
    Ok(())
}

/// `x as T` from a float to an integer type, as `cast_float_to_integer` of the flat generator
/// does: a cast to `usize` stops the program for NaN and for a value outside 0 to `i64::MAX`, and
/// any other cast saturates, with NaN giving 0. `arith.fptosi` alone gives poison there.
pub(crate) fn cast_float_to_integer<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    value: melior::ir::Value<'c, 'c>,
    to: &ElementType,
    to_ty: melior::ir::Type<'c>,
) -> Result<melior::ir::Value<'c, 'c>, LowerError> {
    type Value<'c> = melior::ir::Value<'c, 'c>;
    // The predicates of `arith.cmpf`.
    const OGE: i64 = 3;
    const OLT: i64 = 4;
    const UNO: i64 = 14;
    let (ctx, loc, i1_ty, i64_ty) = (gen.context, gen.loc(), gen.i1_ty, gen.i64_ty);
    let (f32_ty, f64_ty) = (gen.f32_ty, gen.f64_ty);
    let append = |op: melior::ir::Operation<'c>| -> Result<Value<'c>, LowerError> {
        Ok(block.append_operation(op).result(0)?.into())
    };
    let op = |name: &str, operands: &[Value<'c>], ty| -> Result<Value<'c>, LowerError> {
        append(
            OperationBuilder::new(name, loc)
                .add_operands(operands)
                .add_results(&[ty])
                .build()?,
        )
    };
    let constant = |ty, value: Attribute<'c>| -> Result<Value<'c>, LowerError> {
        append(
            OperationBuilder::new("arith.constant", loc)
                .add_results(&[ty])
                .add_attributes(&[(Identifier::new(ctx, "value"), value)])
                .build()?,
        )
    };
    let compare = |predicate: i64, a: Value<'c>, b: Value<'c>| -> Result<Value<'c>, LowerError> {
        append(
            OperationBuilder::new("arith.cmpf", loc)
                .add_operands(&[a, b])
                .add_results(&[i1_ty])
                .add_attributes(&[(
                    Identifier::new(ctx, "predicate"),
                    IntegerAttribute::new(i64_ty, predicate).into(),
                )])
                .build()?,
        )
    };
    // The compares are in f32, which holds each value of the narrower floats and each bound below
    // up to 2^64. An f64 source, or a target wider than 64 bits, needs f64. A GPU such as Apple's
    // has no f64.
    let bits = to.int_bits().expect("a cast to an integer type") as i32;
    let w = if value.r#type() == f64_ty || bits > 64 {
        f64_ty
    } else {
        f32_ty
    };
    let mut x = value;
    if x.r#type() != f32_ty && x.r#type() != f64_ty {
        x = op("arith.extf", &[x], f32_ty)?;
    }
    if x.r#type() != w {
        x = op("arith.extf", &[x], w)?;
    }
    // Each bound is a power of two, so f32 holds it exactly too.
    let float = |v: f64| constant(w, FloatAttribute::new(ctx, w, v).into());
    if *to == ElementType::USize {
        let nonnegative = compare(OGE, x, float(0.0)?)?;
        let below = compare(OLT, x, float(2f64.powi(63))?)?;
        let fits = op("arith.andi", &[nonnegative, below], i1_ty)?;
        block.append_operation(
            OperationBuilder::new("cf.assert", loc)
                .add_operands(&[fits])
                .add_attributes(&[(
                    Identifier::new(ctx, "msg"),
                    StringAttribute::new(ctx, "cast to usize is out of range").into(),
                )])
                .build()?,
        );
        return op("arith.fptoui", &[x], to_ty);
    }
    let signed = to.is_signed_int();
    let (low, high, convert) = if signed {
        let end = 2f64.powi(bits - 1);
        (-end, end, "arith.fptosi")
    } else {
        (0.0, 2f64.powi(bits), "arith.fptoui")
    };
    let nan = compare(UNO, x, x)?;
    let under = compare(OLT, x, float(low)?)?;
    let over = compare(OGE, x, float(high)?)?;
    let inside = op(convert, &[x], to_ty)?;
    let int = |v: i64| constant(to_ty, IntegerAttribute::new(to_ty, v).into());
    let (zero, ones) = (int(0)?, int(-1)?);
    // The ends of `T`: all ones, and for a signed type all ones shifted right by one.
    let (min, max) = if signed {
        let max = op("arith.shrui", &[ones, int(1)?], to_ty)?;
        (op("arith.xori", &[max, ones], to_ty)?, max)
    } else {
        (zero, ones)
    };
    let top = op("arith.select", &[over, max, inside], to_ty)?;
    let ends = op("arith.select", &[under, min, top], to_ty)?;
    op("arith.select", &[nan, zero, ends], to_ty)
}

/// The amount `n` of a shift of an `elem` value, modulo the width of `elem`, as Rust's release
/// builds do. LLVM gives poison for an amount at or past the width. Each integer width is a
/// power of two, so an `and` with `width - 1` is the remainder, also for a negative amount.
pub(crate) fn shift_amount_modulo_width<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    elem: &syntax::ElementType,
    n: melior::ir::Value<'c, 'c>,
) -> Result<melior::ir::Value<'c, 'c>, LowerError> {
    let width = elem.int_bits().expect("a shift of an integer");
    assert!(
        width.is_power_of_two(),
        "a shift of `{elem}`: the amount needs `arith.remui` by {width}, not an `and`"
    );
    let ty = n.r#type();
    let mask = int_constant(gen, block, ty, i64::from(width - 1))?;
    let amount = block.append_operation(
        OperationBuilder::new("arith.andi", gen.loc())
            .add_operands(&[n, mask])
            .add_results(&[ty])
            .build()?,
    );
    Ok(amount.result(0)?.into())
}

/// The integer `value` as a constant of type `ty`. A vector type gets it in every lane.
pub(crate) fn int_constant<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    ty: Type<'c>,
    value: i64,
) -> Result<melior::ir::Value<'c, 'c>, LowerError> {
    let elem = if ty.is_vector() {
        expr::VectorType(ty).element()
    } else {
        ty
    };
    let scalar: melior::ir::Value = block
        .append_operation(
            OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[elem])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(elem, value).into(),
                )])
                .build()?,
        )
        .result(0)?
        .into();
    if !ty.is_vector() {
        return Ok(scalar);
    }
    let lanes = OperationBuilder::new("vector.broadcast", gen.loc())
        .add_operands(&[scalar])
        .add_results(&[ty])
        .build()?;
    Ok(block.append_operation(lanes).result(0)?.into())
}

/// The ops that tell whether `a op b` on `usize` fits in the range of `usize`, for `+`, `-`, `*`
/// and `<<`, added to `block`. Gives the bit, or one bit for each lane of a vector, and the
/// message of a failure. `None` for any other operator.
pub(crate) fn usize_fits<'c: 'a, 'a>(
    gen: &MeliorGenerator<'c>,
    block: &impl melior::ir::BlockLike<'c, 'a>,
    op: &BinaryOp,
    a: melior::ir::Value<'c, 'a>,
    b: melior::ir::Value<'c, 'a>,
) -> Result<Option<(melior::ir::Value<'c, 'a>, &'static str)>, LowerError> {
    let failure = match op {
        BinaryOp::Add => "usize addition overflowed",
        BinaryOp::Sub => "usize subtraction went below zero",
        BinaryOp::Mul => "usize multiplication overflowed",
        BinaryOp::Shl => "usize left shift overflowed",
        _ => return Ok(None),
    };
    let ty = a.r#type();
    let i64_ty = gen.i64_ty;
    let bit_ty = if ty.is_vector() {
        let v = expr::VectorType(ty);
        let lanes: Vec<u64> = (0..v.rank())
            .map(|d| match v.dim_size(d) {
                Ok(DimSize::Static(n)) => Ok(n),
                _ => Err(LowerError::from(format!("a vector of unknown size: {ty}"))),
            })
            .collect::<Result<_, _>>()?;
        Type::vector(&lanes, gen.i1_ty)
    } else {
        gen.i1_ty
    };
    let ctx = gen.context;
    let loc = gen.loc();
    let append = |op: melior::ir::Operation<'c>| -> Result<melior::ir::Value<'c, 'a>, LowerError> {
        Ok(block.append_operation(op).result(0)?.into())
    };
    let constant = |v: i64| -> Result<melior::ir::Value<'c, 'a>, LowerError> {
        let value = if ty.is_vector() {
            Attribute::parse(ctx, &format!("dense<{v}> : {ty}"))
                .ok_or_else(|| LowerError::from(format!("a constant of {ty} did not parse")))?
        } else {
            IntegerAttribute::new(i64_ty, v).into()
        };
        append(
            OperationBuilder::new("arith.constant", loc)
                .add_results(&[ty])
                .add_attributes(&[(Identifier::new(ctx, "value"), value)])
                .build()?,
        )
    };
    let binary = |name: &str,
                  x: melior::ir::Value<'c, 'a>,
                  y: melior::ir::Value<'c, 'a>,
                  ty: melior::ir::Type<'c>|
     -> Result<melior::ir::Value<'c, 'a>, LowerError> {
        append(
            OperationBuilder::new(name, loc)
                .add_operands(&[x, y])
                .add_results(&[ty])
                .build()?,
        )
    };
    // `arith.cmpi` predicates: eq = 0, sge = 5, ult = 6, ule = 7, uge = 9.
    let compare = |pred: i64,
                   x: melior::ir::Value<'c, 'a>,
                   y: melior::ir::Value<'c, 'a>|
     -> Result<melior::ir::Value<'c, 'a>, LowerError> {
        append(
            OperationBuilder::new("arith.cmpi", loc)
                .add_operands(&[x, y])
                .add_results(&[bit_ty])
                .add_attributes(&[(
                    Identifier::new(ctx, "predicate"),
                    IntegerAttribute::new(i64_ty, pred).into(),
                )])
                .build()?,
        )
    };
    let fits = match op {
        // a + b fits when a <= MAX - b.
        BinaryOp::Add => {
            let room = binary("arith.subi", constant(i64::MAX)?, b, ty)?;
            compare(7, a, room)?
        }
        BinaryOp::Sub => compare(9, a, b)?,
        // The full product has no high word, and its low word has the top bit clear.
        BinaryOp::Mul => {
            let product = block.append_operation(
                OperationBuilder::new("arith.mului_extended", loc)
                    .add_operands(&[a, b])
                    .add_results(&[ty, ty])
                    .build()?,
            );
            let (low, high) = (product.result(0)?.into(), product.result(1)?.into());
            let zero = constant(0)?;
            let no_high = compare(0, high, zero)?;
            let low_fits = compare(5, low, zero)?;
            binary("arith.andi", no_high, low_fits, bit_ty)?
        }
        // a << b fits when b < 63 and a >> (63 - b) is 0. The shift used for the check is
        // clamped to 63, so the check itself never shifts by the width or more.
        _ => {
            let width = constant(63)?;
            let shift_fits = compare(6, b, width)?;
            let clamped = binary("arith.minui", b, width, ty)?;
            let back = binary("arith.subi", width, clamped, ty)?;
            let lost = binary("arith.shrui", a, back, ty)?;
            let nothing_lost = compare(0, lost, constant(0)?)?;
            binary("arith.andi", shift_fits, nothing_lost, bit_ty)?
        }
    };
    Ok(Some((fits, failure)))
}

/// `cf.assert` on `ok`, with `message`.
fn assert_with<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    ok: melior::ir::Value<'c, 'c>,
    message: &str,
) -> Result<(), LowerError> {
    block.append_operation(
        OperationBuilder::new("cf.assert", gen.loc())
            .add_operands(&[ok])
            .add_attributes(&[(
                Identifier::new(gen.context, "msg"),
                StringAttribute::new(gen.context, message).into(),
            )])
            .build()?,
    );
    Ok(())
}

/// `a op b` on `usize`, for the operators that can leave its range: `+`, `-`, `*` and `<<`.
/// The operands are checked first and a failed check traps through `cf.assert`; the operation
/// itself then never wraps and carries `overflow<nsw, nuw>`. Checking the result instead would
/// not work: an overflowing flagged operation gives poison, and LLVM may delete a branch on it.
/// On a vector, each lane is checked, and one `cf.assert` stops the program when any lane does
/// not fit. `None` for any other operator, which cannot leave the range.
pub(crate) fn lower_usize_checked<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    op: &BinaryOp,
    a: melior::ir::Value<'c, 'c>,
    b: melior::ir::Value<'c, 'c>,
) -> Result<Option<melior::ir::Value<'c, 'c>>, LowerError> {
    if !matches!(
        op,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Shl
    ) {
        return Ok(None);
    }
    let name = op.get_op_name(false, true);
    let Some((fits, failure)) = usize_fits(gen, block, op, a, b)? else {
        return Ok(None);
    };
    let ctx = gen.context;
    let loc = gen.loc();
    let ty = a.r#type();
    let fits = if ty.is_vector() {
        let kind = Attribute::parse(ctx, "#vector.kind<and>")
            .ok_or_else(|| LowerError::from("the reduction kind did not parse".to_string()))?;
        let all = OperationBuilder::new("vector.reduction", loc)
            .add_operands(&[fits])
            .add_results(&[gen.i1_ty])
            .add_attributes(&[(Identifier::new(ctx, "kind"), kind)])
            .build()?;
        block.append_operation(all).result(0)?.into()
    } else {
        fits
    };
    assert_with(gen, block, fits, failure)?;
    let flags = Attribute::parse(ctx, "#arith.overflow<nsw, nuw>")
        .ok_or_else(|| LowerError::from("the overflow flags did not parse".to_string()))?;
    let result = block.append_operation(
        OperationBuilder::new(name, loc)
            .add_operands(&[a, b])
            .add_results(&[ty])
            .add_attributes(&[(Identifier::new(ctx, "overflowFlags"), flags)])
            .build()?,
    );
    Ok(Some(result.result(0)?.into()))
}

/// Before `a + b`, `a - b` or `a * b` on two tensors of `usize` of rank `rank`, trap through
/// `cf.assert` unless every element of the result fits. A `linalg.generic` of its own reduces
/// the check of each element to one bit, so the loop of the operation keeps a body with no side
/// effects.
pub(crate) fn check_usize_elements<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    op: &BinaryOp,
    a: melior::ir::Value<'c, 'c>,
    b: melior::ir::Value<'c, 'c>,
    rank: usize,
) -> Result<(), LowerError> {
    let ctx = gen.context;
    let loc = gen.loc();
    let (i1_ty, i64_ty) = (gen.i1_ty, gen.i64_ty);
    let each = melior::ir::Block::new(&[(i64_ty, loc), (i64_ty, loc), (i1_ty, loc)]);
    let (x, y, so_far) = (each.argument(0)?, each.argument(1)?, each.argument(2)?);
    let Some((fits, failure)) = usize_fits(gen, &each, op, x.into(), y.into())? else {
        return Ok(());
    };
    let and = each.append_operation(
        OperationBuilder::new("arith.andi", loc)
            .add_operands(&[so_far.into(), fits])
            .add_results(&[i1_ty])
            .build()?,
    );
    let all_so_far = and.result(0)?.into();
    each.append_operation(
        OperationBuilder::new("linalg.yield", loc)
            .add_operands(&[all_so_far])
            .build()?,
    );
    let region = melior::ir::Region::new();
    region.append_block(each);

    let acc_ty: Type = MemRefType::new(i1_ty, &[], None, None).into();
    let acc: melior::ir::Value = block
        .append_operation(
            OperationBuilder::new("memref.alloc", loc)
                .add_attributes(&[(
                    Identifier::new(ctx, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(ctx, &[0, 0]).into(),
                )])
                .add_results(&[acc_ty])
                .build()?,
        )
        .result(0)?
        .into();
    let yes: melior::ir::Value = block
        .append_operation(
            OperationBuilder::new("arith.constant", loc)
                .add_results(&[i1_ty])
                .add_attributes(&[(
                    Identifier::new(ctx, "value"),
                    IntegerAttribute::new(i1_ty, 1).into(),
                )])
                .build()?,
        )
        .result(0)?
        .into();
    block.append_operation(
        OperationBuilder::new("memref.store", loc)
            .add_operands(&[yes, acc])
            .build()?,
    );
    let dims = (0..rank)
        .map(|d| format!("d{d}"))
        .collect::<Vec<_>>()
        .join(", ");
    let map = |results: &str| -> Result<Attribute<'c>, LowerError> {
        Attribute::parse(ctx, &format!("affine_map<({dims}) -> ({results})>"))
            .ok_or_else(|| LowerError::from(format!("an affine map of rank {rank} did not parse")))
    };
    let (whole, one) = (map(&dims)?, map("")?);
    let reduction = Attribute::parse(ctx, "#linalg.iterator_type<reduction>")
        .ok_or_else(|| LowerError::from("the iterator type did not parse".to_string()))?;
    block.append_operation(
        OperationBuilder::new("linalg.generic", loc)
            .add_operands(&[a, b, acc])
            .add_attributes(&[
                (
                    Identifier::new(ctx, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(ctx, &[2, 1]).into(),
                ),
                (
                    Identifier::new(ctx, "indexing_maps"),
                    ArrayAttribute::new(ctx, &[whole, whole, one]).into(),
                ),
                (
                    Identifier::new(ctx, "iterator_types"),
                    ArrayAttribute::new(ctx, &vec![reduction; rank]).into(),
                ),
            ])
            .add_regions([region])
            .build()?,
    );
    let all = block
        .append_operation(
            OperationBuilder::new("memref.load", loc)
                .add_operands(&[acc])
                .add_results(&[i1_ty])
                .build()?,
        )
        .result(0)?
        .into();
    block.append_operation(
        OperationBuilder::new("memref.dealloc", loc)
            .add_operands(&[acc])
            .build()?,
    );
    assert_with(gen, block, all, failure)
}

/// The value of an integer constant of type `ty`, from its decimal text. MLIR reads the text at
/// the width of `ty`: a `u64` above `i64::MAX` keeps its 64 bits, and an `i128` keeps its value.
/// The checker refuses a value that `ty` cannot hold, so such a value is a compiler bug.
pub(crate) fn integer_constant<'c>(
    context: &'c Context,
    ty: melior::ir::Type<'c>,
    text: &str,
) -> Attribute<'c> {
    // A loop counter is an `index`.
    assert!(
        melior::ir::TypeLike::is_integer(&ty) || melior::ir::TypeLike::is_index(&ty),
        "an integer constant of the type {ty}: {text}"
    );
    // MLIR fills the upper bits of a type wider than 64 bits with zeroes, so -5 would turn
    // into 2^64 - 5 in an `i128`.
    let wide = melior::ir::r#type::IntegerType::try_from(ty).is_ok_and(|t| t.width() > 64);
    if let (false, Ok(value)) = (wide, text.parse::<i64>()) {
        return IntegerAttribute::new(ty, value).into();
    }
    Attribute::parse(context, &format!("{text} : {ty}"))
        .unwrap_or_else(|| panic!("integer literal out of range for {ty}: {text}"))
}

/// The address of the matched enum and the enum's type, for a `match` that binds references.
pub type MatchedReference<'c> = (melior::ir::Value<'c, 'c>, syntax::Type);

/// Bind a lowered enum payload or one of its tuple fields. A void payload may have no value.
fn bind_payload_pattern<'c>(
    gen: &mut MeliorGenerator<'c>,
    pattern: &Pattern,
    value: Option<melior::ir::Value<'c, 'c>>,
    ty: Option<&syntax::Type>,
    is_tensor: bool,
    block: melior::ir::BlockRef<'c, 'c>,
    tensors: &mut Vec<syntax::LocalId>,
) -> Result<(), LowerError> {
    match pattern {
        Pattern::Wildcard => {}
        Pattern::Identifier(name, local) => {
            let local = gen.declare(name, *local);
            if let Some(ty) = ty {
                gen.ast_env.insert(local, ty.clone());
            } else {
                gen.ast_env.remove(&local);
            }
            if let Some(value) = value {
                gen.env.insert(local, (value, value.r#type()));
                if is_tensor {
                    tensors.push(local);
                }
            }
        }
        Pattern::Tuple(parts) => {
            let value =
                value.ok_or_else(|| LowerError::from("no tuple payload value".to_string()))?;
            let ty = ty.ok_or_else(|| LowerError::from("no tuple payload type".to_string()))?;
            let tuple_ty = gen.lower_type(ty.behind_refs())?;
            let mut base = value;
            let mut current = ty;
            // A borrow of a borrow points at the slot that holds the next pointer.
            while let syntax::Type::Borrow { inner, .. } = current {
                if !matches!(**inner, syntax::Type::Borrow { .. }) {
                    break;
                }
                let load = OperationBuilder::new("llvm.load", gen.loc())
                    .add_operands(&[base])
                    .add_results(&[gen.lower_type(inner)?])
                    .build()?;
                base = block.append_operation(load).result(0)?.into();
                current = inner;
            }
            let borrowed = matches!(ty, syntax::Type::Borrow { .. });
            for (i, part) in parts.iter().enumerate() {
                if matches!(part, Pattern::Wildcard) {
                    continue;
                }
                let field_ast = ty
                    .tuple_element_binding_type(i, 0)
                    .ok_or_else(|| LowerError::from("wrong tuple pattern arity".to_string()))?;
                let mut field = if borrowed {
                    let gep = OperationBuilder::new("llvm.getelementptr", gen.loc())
                        .add_operands(&[base])
                        .add_results(&[base.r#type()])
                        .add_attributes(&[
                            (
                                Identifier::new(gen.context, "rawConstantIndices"),
                                melior::ir::attribute::DenseI32ArrayAttribute::new(
                                    gen.context,
                                    &[0, i as i32],
                                )
                                .into(),
                            ),
                            (
                                Identifier::new(gen.context, "elem_type"),
                                melior::ir::attribute::TypeAttribute::new(tuple_ty).into(),
                            ),
                        ])
                        .build()?;
                    block.append_operation(gep).result(0)?.into()
                } else {
                    let storage_ty = gen.field_type(&field_ast)?;
                    let extract = OperationBuilder::new("llvm.extractvalue", gen.loc())
                        .add_operands(&[value])
                        .add_results(&[storage_ty])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "position"),
                            melior::ir::attribute::DenseI64ArrayAttribute::new(
                                gen.context,
                                &[i as i64],
                            )
                            .into(),
                        )])
                        .build()?;
                    block.append_operation(extract).result(0)?.into()
                };
                let tensor_ty = crate::codegen::generator::tensor_payload_of(&field_ast);
                if let Some(tensor_ty) = tensor_ty {
                    // Tuple fields store tensor descriptors, including for borrowed tensors.
                    // When the tuple itself is borrowed, read the descriptor from its slot.
                    if borrowed {
                        let load = OperationBuilder::new("llvm.load", gen.loc())
                            .add_operands(&[field])
                            .add_results(&[gen.field_type(tensor_ty)?])
                            .build()?;
                        field = block.append_operation(load).result(0)?.into();
                    }
                    let memref = crate::codegen::generator::memref_without_extents(
                        gen.lower_type(tensor_ty)?,
                    );
                    field = crate::codegen::lower::expr::memref_of(gen, &block, field, memref)?;
                }
                bind_payload_pattern(
                    gen,
                    part,
                    Some(field),
                    Some(&field_ast),
                    tensor_ty.is_some(),
                    block,
                    tensors,
                )?;
            }
        }
        _ => return Err(LowerError::from("a refutable payload pattern".to_string())),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn generate_match_chain<'c>(
    gen: &mut MeliorGenerator<'c>,
    arms: &[MatchArm],
    match_val: melior::ir::Value<'c, 'c>,
    _match_ty: melior::ir::Type<'c>,
    matched_reference: Option<&MatchedReference<'c>>,
    scrutinee_address: Option<melior::ir::Value<'c, 'c>>,
    scrutinee_ty: Option<&syntax::Type>,
    block: melior::ir::BlockRef<'c, 'c>,
    merge_block: melior::ir::BlockRef<'c, 'c>,
    value_ty: Option<melior::ir::Type<'c>>,
) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
    if arms.is_empty() {
        // The chain always ends in a fall-through block. In value position the checker has
        // already established that some arm matches (a wildcard, or every variant of the
        // scrutinee's enum), so this edge is unreachable -- but it still has to satisfy the
        // merge block's argument, and an undef says "unreachable" where a zero would be
        // indistinguishable from a real result.
        //
        // `llvm.mlir.undef` only accepts LLVM dialect types, and a tensor is a `memref`,
        // which is not one. This edge carries no value, so an `llvm.unreachable`
        // says the same thing for every type.
        if value_ty.is_some_and(crate::codegen::generator::is_any_memref) {
            block.append_operation(OperationBuilder::new("llvm.unreachable", gen.loc()).build()?);
            return Ok(block);
        }
        let mut operands = Vec::new();
        if let Some(ty) = value_ty {
            let undef = block.append_operation(
                OperationBuilder::new("llvm.mlir.undef", gen.loc())
                    .add_results(&[ty])
                    .build()?,
            );
            operands.push(undef.result(0)?.into());
        }
        block.append_operation(
            OperationBuilder::new("cf.br", gen.loc())
                .add_operands(&operands)
                .add_successors(&[&*merge_block])
                .build()?,
        );
        return Ok(block);
    }

    let arm = &arms[0];

    // Each arm is a block: its pattern's names and its `let`s end with it.
    let depth = gen.open_block();
    if let Pattern::Wildcard = arm.pattern {
        lower_match_arm_body(gen, &arm.body, block, merge_block, value_ty)?;
        gen.close_blocks_to(depth);
        return Ok(block);
    }
    // A name arm (`other => ..`) matches every value, like `_`, and gives the value that name.
    // Through a reference, the name is the reference, as in Rust, not the value it points at.
    if let Pattern::Identifier(name, local) = &arm.pattern {
        let local = gen.declare(name, *local);
        match (scrutinee_address, scrutinee_ty) {
            (Some(address), Some(ty @ syntax::Type::Borrow { .. })) => {
                gen.env.insert(local, (address, gen.ptr_ty));
                gen.ast_env.insert(local, ty.clone());
            }
            _ => {
                gen.env.insert(local, (match_val, _match_ty));
            }
        }
        lower_match_arm_body(gen, &arm.body, block, merge_block, value_ty)?;
        gen.close_blocks_to(depth);
        return Ok(block);
    }

    let parent_region = block.parent_region().unwrap();
    let then_block = parent_region.append_block(melior::ir::Block::new(&[]));
    let else_block = parent_region.append_block(melior::ir::Block::new(&[]));

    let cond_val = match &arm.pattern {
        Pattern::EnumVariant {
            enum_name,
            variant_name,
            ..
        } => {
            let tag_val = variant_tag(gen, enum_name, variant_name)?;
            emit_variant_test(gen, &block, match_val, _match_ty, tag_val)?
        }
        // A scalar literal arm (`0 => …`, `1 => …`) over a number scrutinee: compare the
        // scrutinee against the literal with the same `arith.cmpi eq` shape as the enum-tag path,
        // but against `match_val` directly (no tag extraction). Without this, an integer `match`
        // ICE'd here — `Unsupported pattern in codegen` (#263).
        Pattern::Literal(lit) => {
            let float = _match_ty.is_float();
            let lit_val = match &**lit {
                // A number arm of a float `match`, `2` or `0.1`, is a float of that type.
                Expr::Number(n) if float => {
                    let v = n.value.as_ref();
                    let v = v
                        .parse::<f64>()
                        .unwrap_or_else(|_| panic!("float match arm that does not parse: {v}"));
                    melior::ir::attribute::FloatAttribute::new(gen.context, _match_ty, v).into()
                }
                // E3019 refuses an arm that the type of the match cannot hold.
                Expr::Number(n) => integer_constant(gen.context, _match_ty, n.value.as_ref()),
                Expr::Identifier(id) if id.name.as_ref() == "true" => {
                    IntegerAttribute::new(_match_ty, 1).into()
                }
                Expr::Identifier(id) if id.name.as_ref() == "false" => {
                    IntegerAttribute::new(_match_ty, 0).into()
                }
                other => panic!("Unsupported literal pattern in codegen: {:?}", other),
            };
            let const_op = block.append_operation(
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[_match_ty])
                    .add_attributes(&[(Identifier::new(gen.context, "value"), lit_val)])
                    .build()?,
            );
            let const_val = const_op.result(0)?.into();
            // `oeq` for a float and `eq` for an integer: each has the number 1 and 0.
            let (cmp, predicate) = if float {
                ("arith.cmpf", 1)
            } else {
                ("arith.cmpi", 0)
            };
            let cmp_op = block.append_operation(
                OperationBuilder::new(cmp, gen.loc())
                    .add_operands(&[match_val, const_val])
                    .add_results(&[melior::ir::r#type::IntegerType::new(gen.context, 1).into()])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "predicate"),
                        IntegerAttribute::new(
                            melior::ir::r#type::IntegerType::new(gen.context, 64).into(),
                            predicate,
                        )
                        .into(),
                    )])
                    .build()?,
            );
            cmp_op.result(0)?.into()
        }
        Pattern::Tuple(_) => {
            return Err(LowerError::from(
                "a tuple subject match must be lowered before code generation".to_string(),
            ));
        }
        _ => panic!("Unsupported pattern in codegen"),
    };

    block.append_operation(
        OperationBuilder::new("cf.cond_br", gen.loc())
            .add_operands(&[cond_val])
            .add_successors(&[&*then_block, &*else_block])
            .add_attributes(&[(
                Identifier::new(gen.context, "operandSegmentSizes"),
                melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0]).into(),
            )])
            .build()?,
    );

    // Each name in the pattern is bound to the payload value at its position, read from that
    // position's slot. `_` binds nothing.
    let mut payload_tensors = Vec::new();
    if let Pattern::EnumVariant {
        enum_name: en,
        type_args,
        variant_name: vn,
        payload: Some(payloads),
    } = &arm.pattern
    {
        let slots = crate::codegen::lower::expr::enum_payload_slots(_match_ty);
        for (position, pattern) in payloads.iter().enumerate() {
            if matches!(pattern, Pattern::Wildcard) {
                continue;
            }
            // A borrowed payload is the address of its slot.
            if let Some((
                address,
                syntax::Type::Borrow {
                    inner: enum_ty,
                    is_mut,
                    ..
                },
            )) = matched_reference
            {
                let payload = crate::codegen::lower::expr::variant_payload_type(
                    gen,
                    en,
                    type_args.as_deref(),
                    vn,
                    position,
                    Some(enum_ty),
                )
                .ok_or_else(|| {
                    LowerError::from(format!("no payload type for {en}::{vn} at {position}"))
                })?;
                let gep = OperationBuilder::new("llvm.getelementptr", gen.loc())
                    .add_attributes(&[
                        (
                            Identifier::new(gen.context, "rawConstantIndices"),
                            melior::ir::attribute::DenseI32ArrayAttribute::new(
                                gen.context,
                                &[0, enum_payload_field(gen, _match_ty, position) as i32],
                            )
                            .into(),
                        ),
                        (
                            Identifier::new(gen.context, "elem_type"),
                            melior::ir::attribute::TypeAttribute::new(_match_ty).into(),
                        ),
                    ])
                    .add_operands(&[*address])
                    .add_results(&[gen.ptr_ty])
                    .build()?;
                let slot = then_block.append_operation(gep).result(0)?.into();
                let ty = syntax::Type::Borrow {
                    inner: Box::new(payload),
                    mem_space: None,
                    is_mut: *is_mut,
                    region_id: 0,
                };
                bind_payload_pattern(
                    gen,
                    pattern,
                    Some(slot),
                    Some(&ty),
                    false,
                    then_block,
                    &mut payload_tensors,
                )?;
                continue;
            }
            // The Vx type of the name, so a later `transfer` of it knows where its data is, and a
            // call of a closure knows its signature. `Option::Some(g)` names no type arguments,
            // so they come from the scrutinee.
            let matched_ty = match scrutinee_ty {
                Some(syntax::Type::Borrow { inner, .. }) => Some(inner.as_ref()),
                other => other,
            };
            let payload_ast = crate::codegen::lower::expr::variant_payload_type(
                gen,
                en,
                type_args.as_deref(),
                vn,
                position,
                matched_ty,
            );
            let Some(&payload_ty) = slots.get(position) else {
                bind_payload_pattern(
                    gen,
                    pattern,
                    None,
                    payload_ast.as_ref(),
                    false,
                    then_block,
                    &mut payload_tensors,
                )?;
                continue;
            };
            let extract_payload_op = OperationBuilder::new("llvm.extractvalue", gen.loc())
                .add_operands(&[match_val])
                .add_results(&[payload_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "position"),
                    melior::ir::attribute::DenseI64ArrayAttribute::new(
                        gen.context,
                        &[enum_payload_field(gen, _match_ty, position) as i64],
                    )
                    .into(),
                )])
                .build()?;
            let payload_val: melior::ir::Value = then_block
                .append_operation(extract_payload_op)
                .result(0)?
                .into();

            // The type this variant declares, as the generator recorded it when it laid out
            // the enum.
            let struct_name =
                crate::codegen::generator::llvm_struct_name(_match_ty).unwrap_or_default();
            let recorded = gen
                .enum_payloads
                .borrow()
                .get(&struct_name)
                .and_then(|m| m.get(&(vn.to_string(), position)))
                .copied();
            // A tensor payload is its descriptor, which becomes the memref again.
            let tensor = gen
                .enum_tensor_payloads
                .borrow()
                .get(&struct_name)
                .and_then(|m| m.get(&(vn.to_string(), position)))
                .copied();
            // A byte slot holds payloads of different kinds. Read it back as this variant's.
            let (payload_val, payload_ty) = if gen.is_llvm_array(payload_ty) {
                let ty = recorded.ok_or_else(|| {
                    LowerError::from(format!(
                        "no payload type recorded for {en}::{vn} in the byte slot of \
                         {struct_name}"
                    ))
                })?;
                let val = crate::codegen::lower::expr::reinterpret_through_memory(
                    gen,
                    then_block,
                    payload_val,
                    ty,
                    payload_ty,
                )?;
                (val, ty)
            } else {
                (payload_val, payload_ty)
            };

            // The declared type of this variant's payload, when the generator knows it.
            let declared_ty = recorded;
            let int_bits = |t: Type<'c>| {
                melior::ir::r#type::IntegerType::try_from(t)
                    .ok()
                    .filter(|int| int.is_signless())
                    .map(|int| int.width())
            };
            // The slot may be wider than this variant declares, so cut the value back
            // to its own type before the arm body sees it. Floats are left out: reinterpreting
            // one is the denormal hazard `enum_payload_per_variant.vx` records.
            let narrower = declared_ty.filter(|&want| {
                matches!((int_bits(payload_ty), int_bits(want)), (Some(s), Some(w)) if w < s)
            });
            let (payload_val, payload_ty) = match narrower {
                Some(ty) => {
                    let trunc = OperationBuilder::new("arith.trunci", gen.loc())
                        .add_operands(&[payload_val])
                        .add_results(&[ty])
                        .build()?;
                    (then_block.append_operation(trunc).result(0)?.into(), ty)
                }
                None => (payload_val, payload_ty),
            };
            // A float kept in an integer slot comes back out from its bits.
            let slot_is_int = payload_ty.is_integer();
            let declared_float = declared_ty.filter(|want| want.is_float() && slot_is_int);
            let payload_val = match declared_float {
                Some(ty) => {
                    let bits = crate::codegen::generator::scalar_bits(ty)
                        .ok_or_else(|| LowerError::from(format!("a float of no width: {ty}")))?;
                    let mut val = payload_val;
                    let as_int: Type =
                        melior::ir::r#type::IntegerType::new(gen.context, bits).into();
                    if payload_ty != as_int {
                        let trunc = OperationBuilder::new("arith.trunci", gen.loc())
                            .add_operands(&[val])
                            .add_results(&[as_int])
                            .build()?;
                        val = then_block.append_operation(trunc).result(0)?.into();
                    }
                    let cast = OperationBuilder::new("arith.bitcast", gen.loc())
                        .add_operands(&[val])
                        .add_results(&[ty])
                        .build()?;
                    then_block.append_operation(cast).result(0)?.into()
                }
                None => payload_val,
            };
            let payload_val = match tensor {
                Some(memref) => {
                    crate::codegen::lower::expr::memref_of(gen, &then_block, payload_val, memref)?
                }
                None => payload_val,
            };
            bind_payload_pattern(
                gen,
                pattern,
                Some(payload_val),
                payload_ast.as_ref(),
                tensor.is_some(),
                then_block,
                &mut payload_tensors,
            )?;
        }
    }

    let outer = gen.payload_tensors.clone();
    gen.payload_tensors.extend(payload_tensors);
    lower_match_arm_body(gen, &arm.body, then_block, merge_block, value_ty)?;
    gen.payload_tensors = outer;
    gen.close_blocks_to(depth);

    generate_match_chain(
        gen,
        &arms[1..],
        match_val,
        _match_ty,
        matched_reference,
        scrutinee_address,
        scrutinee_ty,
        else_block,
        merge_block,
        value_ty,
    )?;

    Ok(block)
}

/// The function that `t.map(f)` or `v.map(f)` calls for each element, and the argument that
/// goes before the element. A closure's adapter takes a pointer to the closure, which this
/// stores on the stack. A named function takes the element alone.
fn map_callee<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    f: &Expr,
) -> Result<(String, Option<Value<'c, 'c>>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    if let Expr::Identifier(id) = f {
        if gen.value_of(id).is_none() && gen.functions.contains_key(&id.name) {
            return Ok((id.name.to_string(), None, block));
        }
    }
    let (closure_val, closure_ty, block) = gen.generate_expr(f, block)?;
    let i32_ty = gen.i32_ty;
    let c1_op = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[i32_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(i32_ty, 1).into(),
        )])
        .build()?;
    let c1 = block.append_operation(c1_op).result(0)?.into();
    let alloca_op = OperationBuilder::new("llvm.alloca", gen.loc())
        .add_operands(&[c1])
        .add_results(&[gen.ptr_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "elem_type"),
            TypeAttribute::new(closure_ty).into(),
        )])
        .build()?;
    let alloca_ptr = block.append_operation(alloca_op).result(0)?.into();
    let store_op = OperationBuilder::new("llvm.store", gen.loc())
        .add_operands(&[closure_val, alloca_ptr])
        .build()?;
    block.append_operation(store_op);
    let struct_name = crate::codegen::generator::llvm_struct_name(closure_ty)
        .ok_or_else(|| LowerError::from(format!("map takes a closure, not a {closure_ty}")))?;
    Ok((format!("{struct_name}_call"), Some(alloca_ptr), block))
}

/// A call of the function of a `map` on one element `x`, in `block`.
fn map_call<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::Block<'c>,
    callee: &str,
    env: Option<Value<'c, 'c>>,
    x: Value<'c, 'c>,
    out_el: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let operands: Vec<Value> = env.into_iter().chain([x]).collect();
    let call_op = OperationBuilder::new("func.call", gen.loc())
        .add_operands(&operands)
        .add_attributes(&[(
            Identifier::new(gen.context, "callee"),
            FlatSymbolRefAttribute::new(gen.context, callee).into(),
        )])
        .add_results(&[out_el])
        .build()?;
    Ok(block.append_operation(call_op).result(0)?.into())
}

/// `t.map(f)` on a tensor is a `linalg.generic` whose body calls `f`. `v.map(f)` on a vector
/// calls `f` once for each lane. The result has the source's shape and `f`'s result type.
pub(crate) fn lower_map_call<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    args: &[Expr],
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (tensor_val, tensor_ty, block) = gen.generate_expr(&args[0], block)?;
    let (callee, env, block) = map_callee(gen, block, &args[1])?;
    let returns = gen.functions.get(callee.as_str()).map(|(ret, _)| *ret);
    if tensor_ty.is_vector() {
        let vector = expr::VectorType(tensor_ty);
        let (Ok(DimSize::Static(lanes)), Some(out_el)) = (vector.dim_size(0), returns) else {
            return Err(LowerError::from(format!(
                "map on the vector type {tensor_ty} has no lowering on the AST code generator"
            )));
        };
        let lane_ty = vector.element();
        let out_ty = Type::vector(&[lanes], out_el);
        let mut result: Option<Value> = None;
        for k in 0..lanes {
            let position = Attribute::parse(gen.context, &format!("array<i64: {k}>"))
                .ok_or_else(|| LowerError::from("a lane position".to_string()))?;
            let lane = OperationBuilder::new("vector.extract", gen.loc())
                .add_operands(&[tensor_val])
                .add_results(&[lane_ty])
                .add_attributes(&[(Identifier::new(gen.context, "static_position"), position)])
                .build()?;
            let lane: Value = block.append_operation(lane).result(0)?.into();
            let y = map_call(gen, &block, &callee, env, lane, out_el)?;
            let next = match result {
                None => OperationBuilder::new("vector.broadcast", gen.loc())
                    .add_operands(&[y])
                    .add_results(&[out_ty])
                    .build()?,
                Some(v) => OperationBuilder::new("vector.insert", gen.loc())
                    .add_operands(&[y, v])
                    .add_results(&[out_ty])
                    .add_attributes(&[(Identifier::new(gen.context, "static_position"), position)])
                    .build()?,
            };
            result = Some(block.append_operation(next).result(0)?.into());
        }
        let result =
            result.ok_or_else(|| LowerError::from("a vector with no lanes".to_string()))?;
        return Ok((result, out_ty, block));
    }
    if let Ok(memref) = MemRefType::try_from(tensor_ty) {
        let el_ty = memref.element();
        let rank = memref.rank();
        // The result has the tensor's shape and the function's result type.
        let out_el = returns.unwrap_or(el_ty);
        let out_ty: Type = if out_el == el_ty {
            tensor_ty
        } else {
            MemRefType::new(
                out_el,
                &crate::codegen::generator::memref_shape(tensor_ty),
                None,
                memref.memory_space(),
            )
            .into()
        };

        // 1. Allocate output memref
        let mut alloc_operands = Vec::new();
        let index_ty = gen.index_ty;
        for i in 0..rank {
            if matches!(memref.dim_size(i), Ok(DimSize::Dynamic)) {
                let idx_attr = IntegerAttribute::new(Type::index(gen.context), i as i64).into();
                let cst_op = OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[index_ty])
                    .add_attributes(&[(Identifier::new(gen.context, "value"), idx_attr)])
                    .build()?;
                let idx_val = block.append_operation(cst_op).result(0)?.into();

                let dim_op = OperationBuilder::new("memref.dim", gen.loc())
                    .add_operands(&[tensor_val, idx_val])
                    .add_results(&[index_ty])
                    .build()?;
                alloc_operands.push(block.append_operation(dim_op).result(0)?.into());
            }
        }

        let alloc_op = OperationBuilder::new("memref.alloc", gen.loc())
            .add_operands(&alloc_operands)
            .add_attributes(&[(
                Identifier::new(gen.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(gen.context, &[alloc_operands.len() as i32, 0]).into(),
            )])
            .add_results(&[out_ty])
            .build()?;
        let out_val = block.append_operation(alloc_op).result(0)?.into();

        // 2. Generate linalg.generic
        let region = Region::new();
        let block_generic = melior::ir::Block::new(&[(el_ty, gen.loc()), (out_el, gen.loc())]);

        let element: Value = block_generic
            .argument(0)
            .map_err(|_| LowerError::from("a block with no element argument".to_string()))?
            .into();
        let call_res = map_call(gen, &block_generic, &callee, env, element, out_el)?;

        let yield_op = OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[call_res])
            .build()?;
        block_generic.append_operation(yield_op);
        region.append_block(block_generic);

        // Affine maps: both input and output are identity maps
        let affine_map = format!(
            "affine_map<(d0{}) -> (d0{})>",
            (1..rank).map(|i| format!(", d{}", i)).collect::<String>(),
            (1..rank).map(|i| format!(", d{}", i)).collect::<String>()
        );
        // For rank 0 it's affine_map<() -> ()>
        let affine_map_attr = if rank == 0 {
            Attribute::parse(gen.context, "affine_map<() -> ()>").unwrap()
        } else {
            Attribute::parse(gen.context, &affine_map).unwrap()
        };

        let linalg_generic = OperationBuilder::new("linalg.generic", gen.loc())
            .add_operands(&[tensor_val, out_val])
            .add_attributes(&[
                (
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(gen.context, &[1, 1]).into(),
                ),
                (
                    Identifier::new(gen.context, "indexing_maps"),
                    ArrayAttribute::new(gen.context, &[affine_map_attr, affine_map_attr]).into(),
                ),
                (
                    Identifier::new(gen.context, "iterator_types"),
                    ArrayAttribute::new(
                        gen.context,
                        &vec![
                            Attribute::parse(gen.context, "#linalg.iterator_type<parallel>")
                                .unwrap();
                            rank
                        ],
                    )
                    .into(),
                ),
            ])
            .add_regions([region])
            .build()?;
        block.append_operation(linalg_generic);

        return Ok((out_val, out_ty, block));
    }
    panic!("map called on unsupported tensor type: {tensor_ty}");
}

/// `t.reduce(init, |acc, x| ..)`: `args` is `[t, init, closure]`. A rank-0 accumulator holds
/// `init`, and a `linalg.generic` with every dimension a reduction folds each element into it
/// by calling the closure, as `lower_map_call` does. `vx.reassoc` marks it for
/// `vx-reorderable-reductions`.
pub(crate) fn lower_reduce_call<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    args: &[Expr],
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (tensor_val, tensor_ty, block) = gen.generate_expr(&args[0], block)?;
    let Ok(memref) = MemRefType::try_from(tensor_ty) else {
        panic!("reduce called on unsupported tensor type: {tensor_ty}");
    };
    let el_ty = memref.element();
    let rank = memref.rank();
    let acc_ty = crate::codegen::generator::cell_of(el_ty);

    let (init_val, _, block) = gen.generate_expr(&args[1], block)?;
    let alloca_acc = OperationBuilder::new("memref.alloca", gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
        )])
        .add_results(&[acc_ty])
        .build()?;
    let acc_val = block.append_operation(alloca_acc).result(0)?.into();
    let store_init = OperationBuilder::new("memref.store", gen.loc())
        .add_operands(&[init_val, acc_val])
        .build()?;
    block.append_operation(store_init);

    // The closure's environment, spilled to the stack for its adapter, as in `lower_map_call`.
    let (closure_val, closure_ty, block) = gen.generate_expr(&args[2], block)?;
    let i32_ty = gen.i32_ty;
    let c1_op = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[i32_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(i32_ty, 1).into(),
        )])
        .build()?;
    let c1 = block.append_operation(c1_op).result(0)?.into();
    let alloca_op = OperationBuilder::new("llvm.alloca", gen.loc())
        .add_operands(&[c1])
        .add_results(&[gen.ptr_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "elem_type"),
            TypeAttribute::new(closure_ty).into(),
        )])
        .build()?;
    let env_ptr = block.append_operation(alloca_op).result(0)?.into();
    let store_op = OperationBuilder::new("llvm.store", gen.loc())
        .add_operands(&[closure_val, env_ptr])
        .build()?;
    block.append_operation(store_op);
    let struct_name = crate::codegen::generator::llvm_struct_name(closure_ty)
        .ok_or_else(|| LowerError::from(format!("reduce takes a closure, not a {closure_ty}")))?;
    let invoke_method = format!("{}_call", struct_name);

    // The body: `acc = closure(env, acc, x)` for each element `x`.
    let region = Region::new();
    let body = melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc())]);
    let element = body
        .argument(0)
        .map_err(|_| LowerError::from("missing reduce element".to_string()))?;
    let running = body
        .argument(1)
        .map_err(|_| LowerError::from("missing reduce accumulator".to_string()))?;
    let call_op = OperationBuilder::new("func.call", gen.loc())
        .add_operands(&[env_ptr, running.into(), element.into()])
        .add_attributes(&[(
            Identifier::new(gen.context, "callee"),
            FlatSymbolRefAttribute::new(gen.context, &invoke_method).into(),
        )])
        .add_results(&[el_ty])
        .build()?;
    let call_res = body.append_operation(call_op).result(0)?.into();
    let yield_op = OperationBuilder::new("linalg.yield", gen.loc())
        .add_operands(&[call_res])
        .build()?;
    body.append_operation(yield_op);
    region.append_block(body);

    let dims = (0..rank)
        .map(|i| format!("d{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let in_map = Attribute::parse(gen.context, &format!("affine_map<({dims}) -> ({dims})>"))
        .ok_or_else(|| LowerError::from("could not parse the reduce input map".to_string()))?;
    let out_map = Attribute::parse(gen.context, &format!("affine_map<({dims}) -> ()>"))
        .ok_or_else(|| LowerError::from("could not parse the reduce output map".to_string()))?;
    let reduction =
        Attribute::parse(gen.context, "#linalg.iterator_type<reduction>").ok_or_else(|| {
            LowerError::from("could not parse the reduction iterator type".to_string())
        })?;
    let unit = Attribute::parse(gen.context, "unit")
        .ok_or_else(|| LowerError::from("could not parse a unit attribute".to_string()))?;
    let linalg_generic = OperationBuilder::new("linalg.generic", gen.loc())
        .add_operands(&[tensor_val, acc_val])
        .add_attributes(&[
            (
                Identifier::new(gen.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(gen.context, &[1, 1]).into(),
            ),
            (
                Identifier::new(gen.context, "indexing_maps"),
                ArrayAttribute::new(gen.context, &[in_map, out_map]).into(),
            ),
            (
                Identifier::new(gen.context, "iterator_types"),
                ArrayAttribute::new(gen.context, &vec![reduction; rank]).into(),
            ),
            (Identifier::new(gen.context, "vx.reassoc"), unit),
        ])
        .add_regions([region])
        .build()?;
    block.append_operation(linalg_generic);

    let load_op = OperationBuilder::new("memref.load", gen.loc())
        .add_operands(&[acc_val])
        .add_results(&[el_ty])
        .build()?;
    let result = block.append_operation(load_op).result(0)?.into();
    Ok((result, el_ty, block))
}

#[derive(Debug)]
pub enum LowerError {
    UnsupportedElementType(String),
    Melior(melior::Error),
    ParseType(String),
}

impl From<melior::Error> for LowerError {
    fn from(e: melior::Error) -> Self {
        LowerError::Melior(e)
    }
}

impl From<String> for LowerError {
    fn from(s: String) -> Self {
        LowerError::ParseType(s)
    }
}

pub(crate) fn lower_print_call<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    args: &[Expr],
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let mut print_arg = &args[0];
    if let Expr::Borrow(borrow) = print_arg {
        print_arg = &borrow.expr;
    }
    // The checker marks a tensor of an unsigned type with a cast to its own type: MLIR
    // integers carry no sign, and its runtime printer reads them signed.
    let mut unsigned_tensor = false;
    if let Expr::AsCast(cast) = print_arg {
        if let Some(e) = cast.target_ty.peel_tensor_element() {
            unsigned_tensor = matches!(
                e,
                syntax::types::ElementType::U8
                    | syntax::types::ElementType::U16
                    | syntax::types::ElementType::U32
                    | syntax::types::ElementType::U64
                    | syntax::types::ElementType::U128
                    | syntax::types::ElementType::U256
            );
            print_arg = &cast.expr;
        }
    }

    // A `print(..);` statement expects no value, but the argument gives one. Without this
    // reset, an `if` or a `match` argument takes the `none` type of the statement.
    let prev_expected = gen.expected_type.take();
    let lowered = gen.generate_expr(print_arg, block);
    gen.expected_type = prev_expected;
    let (mut arg_val, arg_ty, block) = lowered?;

    // Scalar fast-path (#185): `printMemref*` only accepts ranked memrefs/tensors, so a
    // bare scalar must route through the scalar `vx_print_*` runtime helpers instead.
    if let Some((fn_name, arg_val, arg_ty)) =
        pick_scalar_print(gen, block, print_arg, arg_val, arg_ty)?
    {
        let result = call_scalar_print(gen, block, fn_name, arg_val, arg_ty)?;
        return Ok((result, gen.none_ty, block));
    }

    // A string is a pointer to its bytes: the `vx_print_str` helper, as `print!` uses.
    if arg_ty == gen.ptr_ty {
        let result = call_scalar_print(gen, block, "vx_print_str", arg_val, gen.ptr_ty)?;
        return Ok((result, gen.none_ty, block));
    }

    let el_ty_str = extract_mlir_element_type(arg_ty)?;

    let print_fn_name = match (el_ty_str, unsigned_tensor) {
        ("f32", _) => "printMemrefF32",
        ("f64", _) => "printMemrefF64",
        ("i32", true) => "printMemrefU32",
        ("i64", true) => "printMemrefU64",
        ("i128", true) => "printMemrefU128",
        ("i256", true) => "printMemrefU256",
        ("i32", false) => "printMemrefI32",
        ("i64", false) => "printMemrefI64",
        ("i128", false) => "printMemrefI128",
        ("i256", false) => "printMemrefI256",
        ("bf16", _) => "printMemrefBF16",
        ("i8", true) => "printMemrefU8",
        ("i16", true) => "printMemrefU16",
        ("i8", false) => "printMemrefI8",
        ("i16", false) => "printMemrefI16",
        _ => return Err(LowerError::UnsupportedElementType(el_ty_str.to_string())),
    };

    let placed = MemRefType::try_from(arg_ty).is_ok_and(|m| {
        m.memory_space().is_some() || !crate::codegen::generator::has_default_layout(arg_ty)
    });
    if placed {
        // Strip the space and nothing else -- `memref.memory_space_cast` cannot change the shape,
        // so naming a dynamic one here made the cast invalid for any statically shaped placed
        // tensor (Vx#429). Falls back to the old spelling where there is no space to strip.
        use crate::codegen::generator::{memory_space, memref_in_space, shaped_element};
        let stripped_ty = match memory_space(arg_ty).and(memref_in_space(arg_ty, None)) {
            Some(ty) => ty,
            None => {
                let el_ty = shaped_element(arg_ty).expect("a memref has an element type");
                MemRefType::new(el_ty, &[i64::MIN, i64::MIN], None, None).into()
            }
        };
        let mcast_op = block.append_operation(
            OperationBuilder::new("memref.memory_space_cast", gen.loc())
                .add_operands(&[arg_val])
                .add_results(&[stripped_ty])
                .build()?,
        );
        arg_val = mcast_op.result(0)?.into();
    }

    let element = crate::codegen::generator::shaped_element(arg_ty)
        .ok_or_else(|| LowerError::from(format!("a tensor to print, not {arg_ty}")))?;
    let unranked_memref_ty = crate::codegen::generator::unranked_memref(element);
    // Declared the first time a tensor of this element type is printed.
    if gen.declared_tensor_prints.insert(print_fn_name) {
        let func_ty: Type =
            melior::ir::r#type::FunctionType::new(gen.context, &[unranked_memref_ty], &[]).into();
        let decl = OperationBuilder::new("func.func", gen.loc())
            .add_attributes(&[
                (
                    Identifier::new(gen.context, "sym_name"),
                    StringAttribute::new(gen.context, print_fn_name).into(),
                ),
                (
                    Identifier::new(gen.context, "function_type"),
                    TypeAttribute::new(func_ty).into(),
                ),
                (
                    Identifier::new(gen.context, "sym_visibility"),
                    StringAttribute::new(gen.context, "private").into(),
                ),
            ])
            .add_regions([melior::ir::Region::new()])
            .build()?;
        gen.module.body().append_operation(decl);
    }
    let cast_op = block.append_operation(
        OperationBuilder::new("memref.cast", gen.loc())
            .add_operands(&[arg_val])
            .add_results(&[unranked_memref_ty])
            .build()?,
    );
    let cast_val: Value = cast_op.result(0)?.into();

    block.append_operation(
        OperationBuilder::new("func.call", gen.loc())
            .add_operands(&[cast_val])
            .add_attributes(&[(
                Identifier::new(gen.context, "callee"),
                FlatSymbolRefAttribute::new(gen.context, print_fn_name).into(),
            )])
            .build()?,
    );

    Ok((
        cast_val, // Dummy return value, caller ignores it
        Some(gen.none_ty).ok_or_else(|| LowerError::ParseType("none".to_string()))?,
        block,
    ))
}

/// Picks the runtime `vx_print_*` function for a scalar and returns it with the value to pass
/// and that value's MLIR type. MLIR integers carry no sign, so an unsigned value is known by
/// the `x as u64` cast the checker wraps it in. Narrow signed integers and `f16`/`bf16` have
/// no helper of their own and are widened (#320). `None` for anything that is not a scalar.
pub(crate) fn pick_scalar_print<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    arg: &Expr,
    arg_val: Value<'c, 'c>,
    arg_ty: Type<'c>,
) -> Result<Option<(&'static str, Value<'c, 'c>, Type<'c>)>, LowerError> {
    use crate::syntax::types::{ElementType, Type as VxType};
    let arg = match arg {
        Expr::Borrow(b) => &*b.expr,
        other => other,
    };
    let unsigned = match arg {
        // A rank-0 tensor of an unsigned type is marked with a cast to its own type.
        Expr::AsCast(c) => match &c.target_ty {
            VxType::Scalar(e) | VxType::Tensor(e, _, _) => matches!(
                e,
                ElementType::U8
                    | ElementType::U16
                    | ElementType::U32
                    | ElementType::U64
                    | ElementType::U128
                    | ElementType::U256
            ),
            _ => false,
        },
        _ => false,
    };
    let int_width = melior::ir::r#type::IntegerType::try_from(arg_ty)
        .ok()
        .filter(|int| int.is_signless())
        .map(|int| int.width());
    let narrow_float = arg_ty.is_float_4_e_2_m_1_fn()
        || arg_ty.is_float8e4m3fn()
        || arg_ty.is_float8e5m2()
        || arg_ty.is_float8e8m0fnu()
        || arg_ty.is_f16()
        || arg_ty.is_bf16();
    let (fn_name, widen): (&'static str, Option<(&str, Type<'c>)>) = match (int_width, unsigned) {
        (Some(8), true) => ("vx_print_u8", None),
        (Some(16), true) => ("vx_print_u16", None),
        (Some(32), true) => ("vx_print_u32", None),
        (Some(64), true) => ("vx_print_u64", None),
        (Some(1), _) => ("vx_print_bool", Some(("arith.extui", gen.i32_ty))),
        (Some(8 | 16), false) => ("vx_print_i32", Some(("arith.extsi", gen.i32_ty))),
        (Some(32), false) => ("vx_print_i32", None),
        (Some(64), false) => ("vx_print_i64", None),
        (Some(128), true) => ("vx_print_u128", None),
        (Some(128), false) => ("vx_print_i128", None),
        (Some(256), true) => ("vx_print_u256", None),
        (Some(256), false) => ("vx_print_i256", None),
        (Some(_), _) => return Ok(None),
        // A `for` variable over a range is an `index` here.
        (None, _) if arg_ty.is_index() => ("vx_print_i64", Some(("arith.index_cast", gen.i64_ty))),
        (None, _) if narrow_float => ("vx_print_f32", Some(("arith.extf", gen.f32_ty))),
        (None, _) if arg_ty.is_f32() => ("vx_print_f32", None),
        (None, _) if arg_ty.is_f64() => ("vx_print_f64", None),
        (None, _) => return Ok(None),
    };
    let Some((op_name, wide_ty)) = widen else {
        return Ok(Some((fn_name, arg_val, arg_ty)));
    };
    let cast_op = OperationBuilder::new(op_name, gen.loc())
        .add_operands(&[arg_val])
        .add_results(&[wide_ty])
        .build()?;
    let wide_val = block.append_operation(cast_op).result(0)?.into();
    Ok(Some((fn_name, wide_val, wide_ty)))
}

/// Declares the runtime print helper `fn_name` on first use and calls it with `arg_val`.
pub(crate) fn call_scalar_print<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    fn_name: &str,
    arg_val: Value<'c, 'c>,
    arg_ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let wide = melior::ir::r#type::IntegerType::try_from(arg_ty)
        .ok()
        .map(|int| int.width())
        .filter(|width| *width == 128 || *width == 256);
    if let Some(width) = wide {
        // The helper takes the value as 64-bit parts, lowest first, each an `i64`.
        let i64_ty = gen.i64_ty;
        let op = |name: &str, operands: &[Value<'c, 'c>], ty: Type<'c>| {
            OperationBuilder::new(name, gen.loc())
                .add_operands(operands)
                .add_results(&[ty])
                .build()
        };
        let mut parts = Vec::new();
        for k in 0..width / 64 {
            let shift_by = OperationBuilder::new("arith.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(arg_ty, 64 * i64::from(k)).into(),
                )])
                .add_results(&[arg_ty])
                .build()?;
            let shift_by = block.append_operation(shift_by).result(0)?.into();
            let shifted = op("arith.shrui", &[arg_val, shift_by], arg_ty)?;
            let shifted = block.append_operation(shifted).result(0)?.into();
            let part = op("arith.trunci", &[shifted], i64_ty)?;
            parts.push((block.append_operation(part).result(0)?.into(), i64_ty));
        }
        return call_runtime_fn(gen, block, fn_name, &parts, gen.i32_ty);
    }
    call_runtime_fn(gen, block, fn_name, &[(arg_val, arg_ty)], gen.i32_ty)
}

/// Call a runtime function, declaring it first if the module does not have it yet. The
/// declaration takes the given argument types, not the types of the values passed, so a later
/// call is checked against the signature the declaration really has.
pub(crate) fn call_runtime_fn<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    fn_name: &str,
    args: &[(Value<'c, 'c>, Type<'c>)],
    ret_ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    if !gen.functions.contains_key(fn_name) {
        let recorded_tys: Vec<Type<'c>> = args.iter().map(|(_, ty)| *ty).collect();
        let func_ty: Type =
            melior::ir::r#type::FunctionType::new(gen.context, &recorded_tys, &[ret_ty]).into();
        let func_decl = OperationBuilder::new("func.func", gen.loc())
            .add_attributes(&[
                (
                    Identifier::new(gen.context, "sym_name"),
                    StringAttribute::new(gen.context, fn_name).into(),
                ),
                (
                    Identifier::new(gen.context, "function_type"),
                    TypeAttribute::new(func_ty).into(),
                ),
                (
                    Identifier::new(gen.context, "sym_visibility"),
                    StringAttribute::new(gen.context, "private").into(),
                ),
            ])
            .add_regions([melior::ir::Region::new()])
            .build()?;
        gen.module.body().append_operation(func_decl);
        gen.functions
            .insert(fn_name.to_string().into(), (ret_ty, recorded_tys));
    }
    let operands: Vec<Value<'c, 'c>> = args.iter().map(|(v, _)| *v).collect();
    let call_op = block.append_operation(
        OperationBuilder::new("func.call", gen.loc())
            .add_operands(&operands)
            .add_results(&[ret_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "callee"),
                FlatSymbolRefAttribute::new(gen.context, fn_name).into(),
            )])
            .build()?,
    );
    Ok(call_op.result(0)?.into())
}

/// A call of the runtime function `fn_name`, which takes nothing and returns nothing.
pub(crate) fn call_runtime_void<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    fn_name: &str,
) -> Result<(), LowerError> {
    call_runtime_void_with(gen, block, fn_name, &[])
}

/// `call_runtime_void` with arguments, each with its MLIR type.
pub(crate) fn call_runtime_void_with<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    fn_name: &str,
    args: &[(Value<'c, 'c>, Type<'c>)],
) -> Result<(), LowerError> {
    let arg_tys: Vec<Type<'c>> = args.iter().map(|(_, ty)| *ty).collect();
    declare_runtime_void(gen, fn_name, &arg_tys, &[])?;
    let operands: Vec<Value> = args.iter().map(|(v, _)| *v).collect();
    block.append_operation(
        OperationBuilder::new("func.call", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "callee"),
                FlatSymbolRefAttribute::new(gen.context, fn_name).into(),
            )])
            .add_operands(&operands)
            .build()?,
    );
    Ok(())
}

/// Declares the runtime function `fn_name`, which returns nothing, unless the module has it
/// already. `extra` holds more attributes for the declaration, such as `passthrough`.
pub(crate) fn declare_runtime_void<'c>(
    gen: &mut MeliorGenerator<'c>,
    fn_name: &str,
    arg_tys: &[Type<'c>],
    extra: &[(Identifier<'c>, melior::ir::Attribute<'c>)],
) -> Result<(), LowerError> {
    if gen.functions.contains_key(fn_name) {
        return Ok(());
    }
    let func_ty: Type = melior::ir::r#type::FunctionType::new(gen.context, arg_tys, &[]).into();
    let mut attrs = vec![
        (
            Identifier::new(gen.context, "sym_name"),
            StringAttribute::new(gen.context, fn_name).into(),
        ),
        (
            Identifier::new(gen.context, "function_type"),
            TypeAttribute::new(func_ty).into(),
        ),
        (
            Identifier::new(gen.context, "sym_visibility"),
            StringAttribute::new(gen.context, "private").into(),
        ),
    ];
    attrs.extend_from_slice(extra);
    let func_decl = OperationBuilder::new("func.func", gen.loc())
        .add_attributes(&attrs)
        .add_regions([melior::ir::Region::new()])
        .build()?;
    gen.module.body().append_operation(func_decl);
    gen.functions
        .insert(fn_name.to_string().into(), (gen.none_ty, Vec::new()));
    Ok(())
}

/// The eight `raw::` transfer-lowering primitives (#353), emitted in place.
///
/// These are reachable only from an `impl transfer` body inlined at a transfer
/// site -- the checker refuses `raw::` anywhere else (E6017) and discharges the
/// bounds, barrier-shape, and async obligations before codegen ever runs. The
/// lowering here is deliberately direct: loads and stores against the tile
/// memrefs, `gpu.barrier` for the fence, thread identity for the work split --
/// never a `func.call`, which would silently cost the enclosing kernel its
/// device twin (`isDeviceLowerableDialect` excludes func).
///
/// Tiles are FLAT-indexed at the surface (`raw::load(t, i)` with
/// `i < raw::extent(t)`) while the memrefs are rank-N, so a linear index is
/// delinearized here with the tile's static dims (row-major div/mod chain).
/// Static dims are a checked fact: the prover obligations only close for
/// statically shaped tiles, and the device path refuses dynamic shared tiles.
///
/// `raw::async_copy` lowers to its synchronous fallback (an element load+store)
/// and `raw::async_wait` to nothing: the copy-engine capability is declared and
/// gated (E6020), but the engine itself is not driven until the nvgpu route
/// lands -- the fallback preserves the contract's semantics exactly, one
/// element per call, ordered before the wait.
pub(crate) fn lower_raw_primitive<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    prim: &str,
    args: &[Expr],
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let index_ty = Type::index(gen.context);
    let i64_ty = gen.i64_ty;

    // The tile's static dims, read off the AST type the checker validated.
    let tile_dims = |gen: &MeliorGenerator<'c>, e: &Expr| -> Result<Vec<u64>, LowerError> {
        let ty = gen
            .infer_ast_type(e)
            .ok_or_else(|| LowerError::from("raw:: tile has no inferable type".to_string()))?;
        let mut inner = &ty;
        loop {
            match inner {
                syntax::Type::Tensor(_, dims, _) => {
                    let mut out = Vec::new();
                    for d in dims {
                        let Some(n) = d.literal() else {
                            return Err(LowerError::from(
                                "raw:: tile has a non-static dim; the device path \
                                 refuses dynamic shared tiles (#353)"
                                    .to_string(),
                            ));
                        };
                        out.push(n.parse::<u64>().map_err(|_| {
                            LowerError::from("raw:: tile dim is not an integer".to_string())
                        })?);
                    }
                    return Ok(out);
                }
                syntax::Type::Borrow { inner: b, .. }
                | syntax::Type::Pointer(b, _, _)
                | syntax::Type::Pinned(b, _)
                | syntax::Type::Ref(b, _) => inner = b,
                _ => {
                    return Err(LowerError::from(
                        "raw:: tile argument is not tensor-typed".to_string(),
                    ))
                }
            }
        }
    };
    let elem_mlir = |gen: &MeliorGenerator<'c>, e: &Expr| -> Result<Type<'c>, LowerError> {
        let ty = gen
            .infer_ast_type(e)
            .ok_or_else(|| LowerError::from("raw:: tile has no inferable type".to_string()))?;
        let mut inner = &ty;
        loop {
            match inner {
                syntax::Type::Tensor(el, _, _) => {
                    return gen.movable_element_type(el).ok_or_else(|| {
                        LowerError::from(format!("raw:: has no lowering for {el:?} tiles"))
                    });
                }
                syntax::Type::Borrow { inner: b, .. }
                | syntax::Type::Pointer(b, _, _)
                | syntax::Type::Pinned(b, _)
                | syntax::Type::Ref(b, _) => inner = b,
                _ => {
                    return Err(LowerError::from(
                        "raw:: tile argument is not tensor-typed".to_string(),
                    ))
                }
            }
        }
    };
    // A zero-result primitive still returns a value to the expression walk: the
    // same index-0 dummy the block-expression lowering uses.
    let unit = |gen: &MeliorGenerator<'c>,
                b: melior::ir::BlockRef<'c, 'c>|
     -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
        let dummy = OperationBuilder::new("arith.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(Type::index(gen.context), 0).into(),
            )])
            .add_results(&[Type::index(gen.context)])
            .build()?;
        let r = b.append_operation(dummy);
        Ok((r.result(0)?.into(), gen.none_ty, b))
    };
    let const_index = |gen: &MeliorGenerator<'c>,
                       b: melior::ir::BlockRef<'c, 'c>,
                       v: u64|
     -> Result<Value<'c, 'c>, LowerError> {
        let op = OperationBuilder::new("arith.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(index_ty, v as i64).into(),
            )])
            .add_results(&[index_ty])
            .build()?;
        Ok(b.append_operation(op).result(0)?.into())
    };
    // Flat i64 index -> per-dim index values, row-major: idx_k = (i / stride_k) % d_k.
    let delinearize = |gen: &mut MeliorGenerator<'c>,
                       b: melior::ir::BlockRef<'c, 'c>,
                       lin_in: Value<'c, 'c>,
                       lin_ty: Type<'c>,
                       dims: &[u64]|
     -> Result<Vec<Value<'c, 'c>>, LowerError> {
        // The index expression arrives as i64 from raw::extent/lane arithmetic,
        // but a for-loop induction variable is already `index` on this path --
        // an index->index cast is invalid IR, so cast only when needed.
        let lin: Value = if lin_ty == index_ty {
            lin_in
        } else {
            let cast = OperationBuilder::new("arith.index_cast", gen.loc())
                .add_operands(&[lin_in])
                .add_results(&[index_ty])
                .build()?;
            b.append_operation(cast).result(0)?.into()
        };
        if dims.len() <= 1 {
            return Ok(vec![lin]);
        }
        let mut out = Vec::new();
        let mut stride: u64 = dims.iter().product();
        for (k, d) in dims.iter().enumerate() {
            stride /= d;
            let sv = const_index(gen, b, stride)?;
            let div = OperationBuilder::new("arith.divui", gen.loc())
                .add_operands(&[lin, sv])
                .add_results(&[index_ty])
                .build()?;
            let q: Value = b.append_operation(div).result(0)?.into();
            let idx = if k == 0 {
                // The leading digit needs no mod: the checked bound i < extent
                // already caps it below dims[0].
                q
            } else {
                let dv = const_index(gen, b, *d)?;
                let rem = OperationBuilder::new("arith.remui", gen.loc())
                    .add_operands(&[q, dv])
                    .add_results(&[index_ty])
                    .build()?;
                b.append_operation(rem).result(0)?.into()
            };
            out.push(idx);
        }
        Ok(out)
    };

    match prim {
        "extent" => {
            let dims = tile_dims(gen, &args[0])?;
            let n: u64 = dims.iter().product();
            let op = OperationBuilder::new("arith.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(i64_ty, n as i64).into(),
                )])
                .add_results(&[i64_ty])
                .build()?;
            let r = block.append_operation(op);
            Ok((r.result(0)?.into(), i64_ty, block))
        }
        "lane" | "lanes" => {
            // Thread identity, not a constant: correct under any launch geometry,
            // and the 1x1x1 launches of today read 0 and 1 (#251). The host clone
            // of the kernel body gets the same ops; the vx-to-llvm stage folds
            // them to 0/1 there, because the CPU fallback runs one thread.
            let op_name = if prim == "lane" {
                "gpu.thread_id"
            } else {
                "gpu.block_dim"
            };
            let dim_attr = melior::ir::Attribute::parse(gen.context, "#gpu<dim x>")
                .ok_or_else(|| LowerError::from("cannot parse #gpu<dim x>".to_string()))?;
            let op = OperationBuilder::new(op_name, gen.loc())
                .add_attributes(&[(Identifier::new(gen.context, "dimension"), dim_attr)])
                .add_results(&[index_ty])
                .build()?;
            let idx: Value = block.append_operation(op).result(0)?.into();
            let cast = OperationBuilder::new("arith.index_cast", gen.loc())
                .add_operands(&[idx])
                .add_results(&[i64_ty])
                .build()?;
            let r = block.append_operation(cast);
            Ok((r.result(0)?.into(), i64_ty, block))
        }
        "load" => {
            let (tile, _tty, block) = gen.generate_expr(&args[0], block)?;
            let (lin, lin_ty, block) = gen.generate_expr(&args[1], block)?;
            let dims = tile_dims(gen, &args[0])?;
            let idx = delinearize(gen, block, lin, lin_ty, &dims)?;
            let elem = elem_mlir(gen, &args[0])?;
            let mut operands = vec![tile];
            operands.extend(idx);
            let op = OperationBuilder::new("memref.load", gen.loc())
                .add_operands(&operands)
                .add_results(&[elem])
                .build()?;
            let r = block.append_operation(op);
            Ok((r.result(0)?.into(), elem, block))
        }
        "store" => {
            let (tile, _tty, block) = gen.generate_expr(&args[0], block)?;
            let (lin, lin_ty, block) = gen.generate_expr(&args[1], block)?;
            let (val, _vty, block) = gen.generate_expr(&args[2], block)?;
            let dims = tile_dims(gen, &args[0])?;
            let idx = delinearize(gen, block, lin, lin_ty, &dims)?;
            let mut operands = vec![val, tile];
            operands.extend(idx);
            let op = OperationBuilder::new("memref.store", gen.loc())
                .add_operands(&operands)
                .build()?;
            block.append_operation(op);
            unit(gen, block)
        }
        "barrier" => {
            let op = OperationBuilder::new("gpu.barrier", gen.loc()).build()?;
            block.append_operation(op);
            unit(gen, block)
        }
        "async_copy" => {
            // Synchronous fallback: dst[i] = src[i]. The capability is declared
            // (E6020 checked it); the engine is not driven yet -- when the nvgpu
            // route lands this becomes nvgpu.device_async_copy.
            let (dst, _dty, block) = gen.generate_expr(&args[0], block)?;
            let (src, _sty, block) = gen.generate_expr(&args[1], block)?;
            let (lin, lin_ty, block) = gen.generate_expr(&args[2], block)?;
            let sdims = tile_dims(gen, &args[1])?;
            let ddims = tile_dims(gen, &args[0])?;
            let elem = elem_mlir(gen, &args[1])?;
            let sidx = delinearize(gen, block, lin, lin_ty, &sdims)?;
            let mut load_ops = vec![src];
            load_ops.extend(sidx);
            let load = OperationBuilder::new("memref.load", gen.loc())
                .add_operands(&load_ops)
                .add_results(&[elem])
                .build()?;
            let v: Value = block.append_operation(load).result(0)?.into();
            let didx = delinearize(gen, block, lin, lin_ty, &ddims)?;
            let mut store_ops = vec![v, dst];
            store_ops.extend(didx);
            let store = OperationBuilder::new("memref.store", gen.loc())
                .add_operands(&store_ops)
                .build()?;
            block.append_operation(store);
            unit(gen, block)
        }
        "async_wait" => unit(gen, block),
        other => Err(LowerError::from(format!(
            "raw::{other} has no lowering; the checker should have refused it"
        ))),
    }
}

/// `memref.cast` from `from` to `to`, through a `memref.memory_space_cast` when the two are in
/// different memory spaces: a placed tensor in a type with its address space, and the same
/// buffer where a plain memref is wanted. A plain cast cannot change the space.
///
/// A row (`memref<4xf32, strided<[1], offset: ?>>`) given a plain memref type first has its data
/// pointer moved to the row. A plain memref's offset is 0 by its type, so the code that uses it
/// never reads the offset, and a cast alone would give it row 0.
pub(crate) fn cast_memref<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: melior::ir::Value<'c, 'c>,
    from: melior::ir::Type<'c>,
    to: melior::ir::Type<'c>,
) -> Result<melior::ir::Value<'c, 'c>, LowerError> {
    use crate::codegen::generator::{memory_space, memref_in_space};
    use melior::ir::attribute::AttributeLike;
    let strided =
        |t: Type<'c>| MemRefType::try_from(t).is_ok_and(|m| m.layout().is_strided_layout());
    let mut val = val;
    let mut current = from;
    if strided(from) && !strided(to) {
        let plain_ty = expr::contiguous_view_as_plain(from)
            .ok_or_else(|| LowerError::from(format!("cannot use a {from} view as a {to}")))?;
        val = expr::move_view_pointer(gen, block, val, current, plain_ty)?;
        current = plain_ty;
    }
    if memory_space(current) != memory_space(to) {
        let spaced_ty = memref_in_space(current, memory_space(to))
            .ok_or_else(|| LowerError::from(format!("not a memref: {current}")))?;
        val = block
            .append_operation(
                OperationBuilder::new("memref.memory_space_cast", gen.loc())
                    .add_operands(&[val])
                    .add_results(&[spaced_ty])
                    .build()?,
            )
            .result(0)?
            .into();
        current = spaced_ty;
    }
    if current != to {
        val = block
            .append_operation(
                OperationBuilder::new("memref.cast", gen.loc())
                    .add_operands(&[val])
                    .add_results(&[to])
                    .build()?,
            )
            .result(0)?
            .into();
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;
    use syntax::{Expr, NumberExpr, Span, Topology};

    fn make_num_expr(val: &str) -> Box<Expr> {
        Box::new(Expr::Number(NumberExpr::new(
            val.to_string(),
            None,
            Span::default(),
        )))
    }

    #[test]
    fn test_topology_to_i32_all_variants() {
        assert_eq!(topology_to_i32(&Topology::CPU), 0);
        assert_eq!(topology_to_i32(&Topology::NPU(make_num_expr("0"))), 100);
        assert_eq!(topology_to_i32(&Topology::NPU(make_num_expr("3"))), 103);
        assert_eq!(topology_to_i32(&Topology::AccCore(make_num_expr("0"))), 200);
        assert_eq!(topology_to_i32(&Topology::AccCore(make_num_expr("5"))), 205);
        assert_eq!(topology_to_i32(&Topology::AMX), 300);
        assert_eq!(topology_to_i32(&Topology::ANE), 400);
        assert_eq!(topology_to_i32(&Topology::gpu(0)), 500);
        assert_eq!(topology_to_i32(&Topology::CpuAvx512), 600);
        assert_eq!(topology_to_i32(&Topology::CpuNeon), 700);
        assert_eq!(topology_to_i32(&Topology::Current), 0);
    }

    #[test]
    fn test_topology_to_i32_slice() {
        // #253: a slice's id derives from (base, start, end) in the dedicated 2000..2999
        // band — stable across calls, distinct for a different extent or base, no longer the
        // single constant every slice used to collapse onto.
        let slice = |base: &str, start: &str, end: &str| {
            Topology::Slice(
                Box::new(Topology::NPU(make_num_expr(base))),
                make_num_expr(start),
                make_num_expr(end),
            )
        };
        let nvl144 = topology_to_i32(&slice("0", "0", "144"));
        let nvl72 = topology_to_i32(&slice("0", "0", "72"));
        let other_base = topology_to_i32(&slice("1", "0", "144"));
        assert!((2000..3000).contains(&nvl144), "banded: {nvl144}");
        assert!((2000..3000).contains(&nvl72), "banded: {nvl72}");
        assert_ne!(nvl144, nvl72, "distinct extents get distinct ids");
        assert_ne!(nvl144, other_base, "distinct bases get distinct ids");
        assert_eq!(
            nvl144,
            topology_to_i32(&slice("0", "0", "144")),
            "stable across calls"
        );
    }

    #[test]
    fn test_topology_to_i32_npu_non_numeric_falls_back() {
        // NPU with a non-numeric expr should fall back to 100
        let ident_expr = Box::new(Expr::Identifier(syntax::IdentifierExpr {
            local: None,
            name: "i".into(),
            span: Span::default(),
        }));
        assert_eq!(topology_to_i32(&Topology::NPU(ident_expr)), 100);
    }
}
