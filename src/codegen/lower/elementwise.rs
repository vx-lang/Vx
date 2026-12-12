//===- elementwise.rs - Vx Compiler --------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A call of an `elementwise fn` on a vector or a tensor: `t.exp()` runs `f32::exp` on each element.
// The checker made it a call of the method with the vector or the tensor as its receiver, and
// the type of the result as its type argument. A tensor call is a `linalg.generic` whose body
// calls the method. A vector call calls it once for each lane.
//
//===----------------------------------------------------------------------===//

use super::*;
use crate::syntax;
use melior::ir::{
    attribute::{ArrayAttribute, Attribute, DenseI32ArrayAttribute, FlatSymbolRefAttribute},
    operation::OperationBuilder,
    r#type::{MemRefType, ShapedTypeLike},
    BlockLike, Identifier, Region, RegionLike, Type, Value,
};

/// `call`, a call on each element that gives `result`.
pub(crate) fn lower_elementwise_call<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    call: &syntax::FunctionCallExpr,
    result: &syntax::Type,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (ret_ty, param_tys) = gen.functions.get(&call.name).cloned().ok_or_else(|| {
        LowerError::from(format!(
            "a call on each element of `{}`, which is not a function",
            call.name
        ))
    })?;
    let mut block = block;
    let mut operands = Vec::new();
    for arg in &call.args {
        let (v, mut ty, b) = gen.generate_expr(arg, block)?;
        block = b;
        // A borrowed tensor arrives as the slot that holds it.
        let v = expr::load_tensor_slot(gen, &block, v, &mut ty)?;
        operands.push((v, ty));
    }
    let name = FlatSymbolRefAttribute::new(gen.context, call.name.as_ref());
    if let syntax::Type::Simd(_, lanes) = result {
        let vector_ty = gen.lower_type(result)?;
        let value = each_lane(
            gen,
            &block,
            (name, ret_ty, &param_tys),
            &operands,
            *lanes,
            vector_ty,
        )?;
        return Ok((value, vector_ty, block));
    }
    let (out, out_ty) = each_element(gen, &block, (name, ret_ty), &operands)?;
    Ok((out, out_ty, block))
}

/// A vector of `lanes` lanes, each the result of the call on that lane of each vector operand.
fn each_lane<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    (name, ret_ty, param_tys): (FlatSymbolRefAttribute<'c>, Type<'c>, &[Type<'c>]),
    operands: &[(Value<'c, 'c>, Type<'c>)],
    lanes: usize,
    vector_ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let position = |k: usize| {
        Attribute::parse(gen.context, &format!("array<i64: {k}>"))
            .ok_or_else(|| LowerError::from("a lane position".to_string()))
    };
    let mut result: Option<Value> = None;
    for k in 0..lanes {
        let mut args = Vec::new();
        for ((v, ty), param_ty) in operands.iter().zip(param_tys) {
            if !ty.is_vector() {
                args.push(*v);
                continue;
            }
            let lane = OperationBuilder::new("vector.extract", gen.loc())
                .add_operands(&[*v])
                .add_results(&[*param_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "static_position"),
                    position(k)?,
                )])
                .build()?;
            args.push(block.append_operation(lane).result(0)?.into());
        }
        let call = OperationBuilder::new("func.call", gen.loc())
            .add_operands(&args)
            .add_attributes(&[(Identifier::new(gen.context, "callee"), name.into())])
            .add_results(&[ret_ty])
            .build()?;
        let value: Value = block.append_operation(call).result(0)?.into();
        let next = match result {
            None => OperationBuilder::new("vector.broadcast", gen.loc())
                .add_operands(&[value])
                .add_results(&[vector_ty])
                .build()?,
            Some(acc) => OperationBuilder::new("vector.insert", gen.loc())
                .add_operands(&[value, acc])
                .add_results(&[vector_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "static_position"),
                    position(k)?,
                )])
                .build()?,
        };
        result = Some(block.append_operation(next).result(0)?.into());
    }
    result.ok_or_else(|| LowerError::from("a vector with no lanes".to_string()))
}

/// A new tensor of the receiver's shape, each element the result of the call on the elements at
/// that place of each tensor operand. A number operand is passed as it is.
fn each_element<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    (name, ret_ty): (FlatSymbolRefAttribute<'c>, Type<'c>),
    operands: &[(Value<'c, 'c>, Type<'c>)],
) -> Result<(Value<'c, 'c>, Type<'c>), LowerError> {
    let (receiver, receiver_ty) = operands[0];
    let (out, out_ty, rank, _) =
        expr::alloc_like(gen, *block, receiver, receiver_ty, Some(ret_ty))?;
    let tensors: Vec<(Value, Type)> = operands
        .iter()
        .filter(|(_, ty)| ty.is_mem_ref())
        .copied()
        .collect();
    let mut arg_types: Vec<(Type, melior::ir::Location)> = Vec::new();
    for (_, ty) in &tensors {
        let elem = MemRefType::try_from(*ty)
            .map_err(|_| LowerError::from("a tensor operand that is not a memref".to_string()))?
            .element();
        arg_types.push((elem, gen.loc()));
    }
    arg_types.push((ret_ty, gen.loc()));
    let region = Region::new();
    let body = region.append_block(melior::ir::Block::new(&arg_types));
    let mut next_tensor = 0;
    let mut args = Vec::new();
    for (v, ty) in operands {
        if ty.is_mem_ref() {
            args.push(body.argument(next_tensor)?.into());
            next_tensor += 1;
        } else {
            args.push(*v);
        }
    }
    let call = OperationBuilder::new("func.call", gen.loc())
        .add_operands(&args)
        .add_attributes(&[(Identifier::new(gen.context, "callee"), name.into())])
        .add_results(&[ret_ty])
        .build()?;
    let value: Value = body.append_operation(call).result(0)?.into();
    body.append_operation(
        OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[value])
            .build()?,
    );
    let dims: Vec<String> = (0..rank).map(|k| format!("d{k}")).collect();
    let map = Attribute::parse(
        gen.context,
        &format!("affine_map<({0}) -> ({0})>", dims.join(", ")),
    )
    .ok_or_else(|| LowerError::from("an affine map that does not parse".to_string()))?;
    let parallel = Attribute::parse(gen.context, "#linalg.iterator_type<parallel>")
        .ok_or_else(|| LowerError::from("an iterator type that does not parse".to_string()))?;
    let mut generic_operands: Vec<Value> = tensors.iter().map(|(v, _)| *v).collect();
    generic_operands.push(out);
    let generic = OperationBuilder::new("linalg.generic", gen.loc())
        .add_operands(&generic_operands)
        .add_attributes(&[
            (
                Identifier::new(gen.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(gen.context, &[tensors.len() as i32, 1]).into(),
            ),
            (
                Identifier::new(gen.context, "indexing_maps"),
                ArrayAttribute::new(gen.context, &vec![map; generic_operands.len()]).into(),
            ),
            (
                Identifier::new(gen.context, "iterator_types"),
                ArrayAttribute::new(gen.context, &vec![parallel; rank]).into(),
            ),
        ])
        .add_regions([region])
        .build()?;
    block.append_operation(generic);
    Ok((out, out_ty))
}
