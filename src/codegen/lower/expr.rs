use super::*;
use crate::codegen::generator::{
    cell_of, dynamic_memref, is_any_memref, memref_dims, memref_in_cell, memref_shape,
    memref_without_extents, one_value_memref_element, shaped_element, strided_layout,
};
use crate::syntax;
use crate::syntax::*;
use melior::ir::{
    attribute::{
        DenseI32ArrayAttribute, DenseI64ArrayAttribute, FlatSymbolRefAttribute, FloatAttribute,
        IntegerAttribute, StringAttribute, TypeAttribute,
    },
    operation::OperationBuilder,
    r#type::{DimSize, MemRefType, ShapedTypeLike, TypeLike},
    Attribute, AttributeLike, Identifier, Region, Type, Value,
};

/// The type of `local`, when it is a local with a known type.
fn ast_type_of_local<'g>(
    gen: &'g MeliorGenerator<'_>,
    local: Option<LocalId>,
) -> Option<&'g syntax::Type> {
    gen.ast_env.get(&local?)
}

/// Whether this local holds a reference rather than a value of its own.
///
/// A local bound to `&mut x` carries `x`'s scalar-`memref` descriptor, which is the same shape
/// as the slot a mutable scalar local is stored in. The two are told apart by what reading them
/// means: reading a slot loads the value out of it, and reading a reference hands the reference
/// back. Without this, `let p : *mut i32 = &mut cell;` loaded `cell` and passed the integer
/// where a pointer was wanted, which reached LLVM translation as a cast from `i32` to a pointer.
fn holds_a_reference(gen: &MeliorGenerator<'_>, local: Option<LocalId>) -> bool {
    matches!(
        ast_type_of_local(gen, local),
        Some(syntax::Type::Pointer(..) | syntax::Type::Borrow { .. } | syntax::Type::Ref(..))
    )
}

/// Whether this local holds a reference to a reference, such as `rr` in `let rr = &mut r`.
/// Its value is the address of `r`'s slot, so reading `rr` does not load from it.
fn holds_a_reference_to_a_reference(gen: &MeliorGenerator<'_>, local: Option<LocalId>) -> bool {
    matches!(
        ast_type_of_local(gen, local),
        Some(syntax::Type::Borrow { inner, .. } | syntax::Type::Ref(inner, _))
            if matches!(**inner, syntax::Type::Borrow { .. } | syntax::Type::Ref(..))
    )
}

/// The one value of a rank-0 tensor, for an operation on scalars; any other value as it is.
fn load_rank_zero<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    ty: Type<'c>,
) -> Result<(Value<'c, 'c>, Type<'c>), LowerError> {
    let Some(elem) = one_value_memref_element(ty).filter(|e| !is_any_memref(*e)) else {
        return Ok((val, ty));
    };
    let load = OperationBuilder::new("memref.load", gen.loc())
        .add_operands(&[val])
        .add_results(&[elem])
        .build()?;
    Ok((block.append_operation(load).result(0)?.into(), elem))
}

/// `value` in a new rank-0 tensor: the buffer of one value that `let t : Tensor<T, []> = value`
/// makes.
fn in_rank_zero_tensor<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    value: Value<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>), LowerError> {
    let buffer_ty = crate::codegen::generator::cell_of(value.r#type());
    let alloc = OperationBuilder::new("memref.alloc", gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
        )])
        .add_results(&[buffer_ty])
        .build()?;
    let buffer: Value = block.append_operation(alloc).result(0)?.into();
    let store = OperationBuilder::new("memref.store", gen.loc())
        .add_operands(&[value, buffer])
        .build()?;
    block.append_operation(store);
    Ok((buffer, buffer_ty))
}

/// A `Tensor<T, []>` local: its `memref<T>` is the tensor, not a cell holding a scalar.
fn is_rank_zero_tensor(gen: &MeliorGenerator<'_>, local: Option<LocalId>) -> bool {
    matches!(ast_type_of_local(gen, local), Some(syntax::Type::Tensor(_, dims, _)) if dims.is_empty())
}

impl<'c> LowerToMelior<'c> for IdentifierExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let IdentifierExpr {
            local: _,
            name,
            span: _,
        } = self;
        let local = gen.local_of(self);
        if name.as_ref() == "true" || **name == *"false" {
            let i1_ty = gen.i1_ty;
            let val = if name.as_ref() == "true" { 1 } else { 0 };
            let const_op = OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[i1_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(i1_ty, val).into(),
                )])
                .build()?;
            let const_ref = block.append_operation(const_op);
            return Ok((const_ref.result(0)?.into(), i1_ty, block));
        }
        if let Some((val, ty)) = local.and_then(|l| gen.env.get(&l)) {
            // The one value a memref slot holds, and of that, a reference: the descriptor of a
            // tensor, in the cell of a `&Tensor`.
            let element = one_value_memref_element(*ty);
            let reference = memref_in_cell(*ty);
            if gen.in_a_slot(local) {
                if is_any_memref(*ty) {
                    let inner_ty = element.unwrap_or_else(|| {
                        panic!("the slot of {name:?} holds more than one value: {ty}")
                    });
                    let load_op = OperationBuilder::new("memref.load", gen.loc())
                        .add_operands(&[*val])
                        .add_results(&[inner_ty])
                        .build()?;
                    let load_ref = block.append_operation(load_op);
                    return Ok((load_ref.result(0)?.into(), inner_ty, block));
                } else if ty.is_llvm_pointer_type()
                    || ty.is_llvm_struct_type()
                    || ty.is_integer()
                    || ty.is_index()
                    || ty.is_float()
                {
                    if gen.is_lvalue_context {
                        let ptr_ty = gen.ptr_ty;
                        return Ok((*val, ptr_ty, block));
                    }
                    let elem_ty = *ty;
                    let load_op = OperationBuilder::new("llvm.load", gen.loc())
                        .add_operands(&[*val])
                        .add_results(&[elem_ty])
                        .build()?;
                    let load_ref = block.append_operation(load_op);
                    return Ok((load_ref.result(0)?.into(), elem_ty, block));
                }
            }
            if reference.is_some() && holds_a_reference_to_a_reference(gen, local) {
                Ok((*val, *ty, block))
            } else if let Some(inner_ty) = reference {
                let load_op = OperationBuilder::new("memref.load", gen.loc())
                    .add_operands(&[*val])
                    .add_results(&[inner_ty])
                    .build()?;
                let load_ref = block.append_operation(load_op);
                Ok((load_ref.result(0)?.into(), inner_ty, block))
            } else if let Some(inner_ty) = element
                .filter(|e| !e.is_vector())
                .filter(|_| !holds_a_reference(gen, local) && !is_rank_zero_tensor(gen, local))
            {
                let load_op = OperationBuilder::new("memref.load", gen.loc())
                    .add_operands(&[*val])
                    .add_results(&[inner_ty])
                    .build()?;
                let load_ref = block.append_operation(load_op);
                Ok((load_ref.result(0)?.into(), inner_ty, block))
            } else {
                Ok((*val, *ty, block))
            }
        } else if gen.functions.contains_key(name) {
            let (ret_ty, arg_tys) = gen.functions.get(name).unwrap();
            // The address of a function has to name the signature it was emitted with, return
            // slot and all, or an indirect call through it disagrees with the body.
            let (abi_ret, abi_args) = gen.abi_signature(name, *ret_ty, arg_tys);
            let abi_rets: Vec<_> = abi_ret.into_iter().collect();
            let func_ty = melior::ir::r#type::FunctionType::new(gen.context, &abi_args, &abi_rets);
            let const_op = OperationBuilder::new("func.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    FlatSymbolRefAttribute::new(gen.context, name).into(),
                )])
                .add_results(&[func_ty.into()])
                .build()?;
            let const_ref = block.append_operation(const_op);

            let ptr_ty = gen.ptr_ty;
            let cast_op = OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
                .add_operands(&[const_ref.result(0)?.into()])
                .add_results(&[ptr_ty])
                .build()?;
            let cast_ref = block.append_operation(cast_op);

            Ok((cast_ref.result(0)?.into(), ptr_ty, block))
        } else if let Some(table) = gen.const_tables.get(name) {
            // A `const` table: its read-only global, which `generate_module` added.
            let memty = gen.table_type(table)?;
            let get = OperationBuilder::new("memref.get_global", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "name"),
                    FlatSymbolRefAttribute::new(gen.context, &table.symbol()).into(),
                )])
                .add_results(&[memty])
                .build()?;
            let get_ref = block.append_operation(get);
            Ok((get_ref.result(0)?.into(), memty, block))
        } else {
            panic!("Undefined variable: {}", name);
        }
    }
}

/// The aligned data pointer of a scalar memref, as a bare `!llvm.ptr`.
/// A `memref<memref<..>>` whose storage is the slot `slot` points at: the rank-0 descriptor
/// `{allocated, aligned, offset}` with both pointers set to `slot` and offset 0.
fn field_borrow<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    slot: Value<'c, 'c>,
    box_ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let desc_ty = Type::parse(gen.context, "!llvm.struct<(ptr, ptr, i64)>")
        .ok_or_else(|| LowerError::from("a rank-0 memref descriptor".to_string()))?;
    let op = |name: &str| OperationBuilder::new(name, gen.loc());
    let mut desc: Value = block
        .append_operation(op("llvm.mlir.undef").add_results(&[desc_ty]).build()?)
        .result(0)?
        .into();
    let zero: Value = block
        .append_operation(
            op("llvm.mlir.constant")
                .add_results(&[gen.i64_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(gen.i64_ty, 0).into(),
                )])
                .build()?,
        )
        .result(0)?
        .into();
    for (pos, part) in [(0, slot), (1, slot), (2, zero)] {
        desc = block
            .append_operation(
                op("llvm.insertvalue")
                    .add_operands(&[desc, part])
                    .add_results(&[desc_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "position"),
                        Attribute::parse(gen.context, &format!("array<i64: {pos}>")).ok_or_else(
                            || LowerError::from("an insertvalue position".to_string()),
                        )?,
                    )])
                    .build()?,
            )
            .result(0)?
            .into();
    }
    Ok(block
        .append_operation(
            op("builtin.unrealized_conversion_cast")
                .add_operands(&[desc])
                .add_results(&[box_ty])
                .build()?,
        )
        .result(0)?
        .into())
}

fn memref_data_pointer<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let idx_ty = Type::index(gen.context);
    let raw_idx = block
        .append_operation(
            OperationBuilder::new("memref.extract_aligned_pointer_as_index", gen.loc())
                .add_operands(&[val])
                .add_results(&[idx_ty])
                .build()?,
        )
        .result(0)?
        .into();
    let raw_i64 = block
        .append_operation(
            OperationBuilder::new("arith.index_cast", gen.loc())
                .add_operands(&[raw_idx])
                .add_results(&[gen.i64_ty])
                .build()?,
        )
        .result(0)?
        .into();
    Ok(block
        .append_operation(
            OperationBuilder::new("llvm.inttoptr", gen.loc())
                .add_operands(&[raw_i64])
                .add_results(&[gen.ptr_ty])
                .build()?,
        )
        .result(0)?
        .into())
}

/// The address of one element of a tensor, as a bare `!llvm.ptr`: the buffer's aligned pointer
/// plus `(offset + Σ index·stride) · element size`, read from the descriptor. `base` is the
/// tensor's memref and `indices` one `index` value per dimension.
fn tensor_element_pointer<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    base: Value<'c, 'c>,
    base_ty: Type<'c>,
    indices: &[Value<'c, 'c>],
) -> Result<Value<'c, 'c>, LowerError> {
    let memref = MemRefType::try_from(base_ty)
        .map_err(|_| format!("an element address of something that is not a tensor: {base_ty}"))?;
    let elem = memref.element();
    let bits = crate::codegen::generator::scalar_bits(elem)
        .ok_or_else(|| format!("an element address of a tensor of {elem}"))?;
    if memref.memory_space().is_some() {
        return Err(LowerError::from(format!(
            "an element address of a tensor in another memory space: {base_ty}"
        )));
    }
    let index_ty = Type::index(gen.context);
    let buf_ty = cell_of(elem);
    let rank = indices.len();
    let mut result_tys = vec![buf_ty];
    result_tys.extend(std::iter::repeat_n(index_ty, 1 + 2 * rank));
    let meta = block.append_operation(
        OperationBuilder::new("memref.extract_strided_metadata", gen.loc())
            .add_operands(&[base])
            .add_results(&result_tys)
            .build()?,
    );
    let arith =
        |name: &str, a: Value<'c, 'c>, b: Value<'c, 'c>| -> Result<Value<'c, 'c>, LowerError> {
            Ok(block
                .append_operation(
                    OperationBuilder::new(name, gen.loc())
                        .add_operands(&[a, b])
                        .add_results(&[index_ty])
                        .build()?,
                )
                .result(0)?
                .into())
        };
    let mut linear: Value = meta.result(1)?.into();
    for (k, idx) in indices.iter().enumerate() {
        let stride: Value = meta.result(2 + rank + k)?.into();
        let step = arith("arith.muli", *idx, stride)?;
        linear = arith("arith.addi", linear, step)?;
    }
    let aligned: Value = block
        .append_operation(
            OperationBuilder::new("memref.extract_aligned_pointer_as_index", gen.loc())
                .add_operands(&[base])
                .add_results(&[index_ty])
                .build()?,
        )
        .result(0)?
        .into();
    let size: Value = block
        .append_operation(
            OperationBuilder::new("arith.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(index_ty, (bits as i64 + 7) / 8).into(),
                )])
                .add_results(&[index_ty])
                .build()?,
        )
        .result(0)?
        .into();
    let bytes = arith("arith.muli", linear, size)?;
    let addr = arith("arith.addi", aligned, bytes)?;
    let addr_i64: Value = block
        .append_operation(
            OperationBuilder::new("arith.index_cast", gen.loc())
                .add_operands(&[addr])
                .add_results(&[gen.i64_ty])
                .build()?,
        )
        .result(0)?
        .into();
    Ok(block
        .append_operation(
            OperationBuilder::new("llvm.inttoptr", gen.loc())
                .add_operands(&[addr_i64])
                .add_results(&[gen.ptr_ty])
                .build()?,
        )
        .result(0)?
        .into())
}

impl<'c> LowerToMelior<'c> for BorrowExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let BorrowExpr { expr, .. } = self;
        if let Expr::Identifier(id) = &**expr {
            let local = gen.local_of(id);
            // `&add_one`, a function by its name: a slot holds the function's address, so that
            // `*f` gives the function as for a `fn` variable.
            if gen.value_of(id).is_none() && gen.functions.contains_key(&*id.name) {
                let (fn_ptr, ptr_ty, block) = gen.generate_expr(expr, block)?;
                let i32_ty = gen.i32_ty;
                let c1 = block
                    .append_operation(
                        OperationBuilder::new("llvm.mlir.constant", gen.loc())
                            .add_results(&[i32_ty])
                            .add_attributes(&[(
                                Identifier::new(gen.context, "value"),
                                IntegerAttribute::new(i32_ty, 1).into(),
                            )])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                let slot = block
                    .append_operation(
                        OperationBuilder::new("llvm.alloca", gen.loc())
                            .add_operands(&[c1])
                            .add_results(&[ptr_ty])
                            .add_attributes(&[(
                                Identifier::new(gen.context, "elem_type"),
                                TypeAttribute::new(ptr_ty).into(),
                            )])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                block.append_operation(
                    OperationBuilder::new("llvm.store", gen.loc())
                        .add_operands(&[fn_ptr, slot])
                        .build()?,
                );
                return Ok((slot, ptr_ty, block));
            }
            if gen.in_a_slot(local) {
                if let Some((val, val_ty)) = gen.value_of(id) {
                    let ptr_ty = gen.ptr_ty;
                    if gen.is_memref(&val_ty) {
                        return Ok((val, val_ty, block));
                    } else {
                        // The slot's address. Typing it as the slot's contents made `(*p).f`
                        // in a place context extract from a pointer as if it were a struct.
                        return Ok((val, ptr_ty, block));
                    }
                }
            } else if let Some((val, val_ty)) = gen.value_of(id) {
                // A rank-0 tensor is its `memref<T>`, as any tensor is. It is not a reference to a
                // number, so `&a` is the tensor itself.
                if is_rank_zero_tensor(gen, local) {
                    return Ok((val, val_ty, block));
                }
                // `&r` where `r` is a non-`mut` reference *local* (not in `allocs`): it was bound to a
                // reference value with no backing storage of its own, so there is no address to hand
                // back. Materialize a slot holding a bare pointer to what `r` refers to, and return the
                // slot — a real `&&T`. Otherwise `&r` would alias `r`'s pointee and `**rr` reads garbage
                // / segfaults (#278). Two shapes of reference local reach here:
                //   - an immutable `let r = &x`, bound to a bare SSA `!llvm.ptr` (Defect 1): store it;
                //   - a mutable `let r = &mut x`, bound to `x`'s `memref<T>` *descriptor* (Defect 2):
                //     extract the memref's aligned data pointer as a bare `!llvm.ptr` and store that.
                //     Only the raw pointer is kept, so the nested deref chain stays llvm-pointer-based
                //     (matching `DereferenceExpr`, which llvm-loads and cannot chase a memref).
                // A non-pointer rvalue (`let x = 5`) or a ranked/tensor memref falls through to the
                // general materialization below.
                let ptr_ty = gen.ptr_ty;
                let is_bare_ptr = val.r#type() == ptr_ty;
                let is_scalar_memref = gen.is_scalar_memref(&val_ty);
                if is_bare_ptr || is_scalar_memref {
                    // The bare `!llvm.ptr` to store: `r`'s value directly, or the memref's data pointer.
                    let ptr_val = if is_bare_ptr {
                        val
                    } else {
                        memref_data_pointer(gen, block, val)?
                    };
                    let i32_ty = gen.i32_ty;
                    let c1 = block
                        .append_operation(
                            OperationBuilder::new("llvm.mlir.constant", gen.loc())
                                .add_results(&[i32_ty])
                                .add_attributes(&[(
                                    Identifier::new(gen.context, "value"),
                                    IntegerAttribute::new(i32_ty, 1).into(),
                                )])
                                .build()?,
                        )
                        .result(0)?
                        .into();
                    let slot = block
                        .append_operation(
                            OperationBuilder::new("llvm.alloca", gen.loc())
                                .add_operands(&[c1])
                                .add_results(&[ptr_ty])
                                .add_attributes(&[(
                                    Identifier::new(gen.context, "elem_type"),
                                    TypeAttribute::new(ptr_ty).into(),
                                )])
                                .build()?,
                        )
                        .result(0)?
                        .into();
                    block.append_operation(
                        OperationBuilder::new("llvm.store", gen.loc())
                            .add_operands(&[ptr_val, slot])
                            .build()?,
                    );
                    return Ok((slot, ptr_ty, block));
                }
            }
        }
        // `&mut c[i][j]`, an element of a tensor variable: the element's address in the tensor.
        // Lowered as a value, the element would be loaded and the borrow would point at a copy,
        // so a write through it would be lost.
        {
            let mut root = &**expr;
            let mut indices = 0;
            let mut a_range = false;
            while let Expr::IndexAccess(ix) = root {
                root = &ix.base;
                indices += 1;
                a_range |= matches!(&*ix.index, Expr::Range(_));
            }
            // `&a[0..3]` has one index for each dimension of `a`, but it is a view, not an element.
            let element_of_a_tensor = indices > 0
                && !a_range
                && matches!(root, Expr::Identifier(_))
                && match gen.infer_ast_type(root) {
                    Some(syntax::Type::Tensor(_, dims, _)) => dims.len() == indices,
                    Some(syntax::Type::Borrow { inner, .. }) => {
                        matches!(&*inner, syntax::Type::Tensor(_, dims, _) if dims.len() == indices)
                    }
                    // A `let` bound to a row has no inferred type here; its slot's memref type
                    // says the rank.
                    None => match root {
                        Expr::Identifier(id) => gen
                            .value_of(id)
                            .and_then(|(_, t)| memref_in_cell(t))
                            .and_then(|row| MemRefType::try_from(row).ok())
                            .is_some_and(|row| row.rank() == indices),
                        _ => false,
                    },
                    _ => false,
                };
            if element_of_a_tensor {
                let prev_lvalue = gen.is_lvalue_context;
                gen.is_lvalue_context = false;
                let flat = gen.flatten_indices(expr, block);
                gen.is_lvalue_context = prev_lvalue;
                let (base, mut base_ty, idx_vals, block) = flat.ok_or_else(|| {
                    LowerError::from("the indices of a borrowed tensor element".to_string())
                })?;
                let base = load_tensor_slot(gen, &block, base, &mut base_ty)?;
                let ptr = tensor_element_pointer(gen, block, base, base_ty, &idx_vals)?;
                return Ok((ptr, gen.ptr_ty, block));
            }
        }
        // Only a place is lowered to its address. Anything else, `&(*p / 2)`, is a value that
        // gets a slot below, and inside it `*p` is a load like any other.
        let is_place = matches!(
            &**expr,
            Expr::Identifier(_)
                | Expr::MemberAccess(_)
                | Expr::IndexAccess(_)
                | Expr::Dereference(_)
        );
        let prev_lvalue = gen.is_lvalue_context;
        gen.is_lvalue_context = is_place;
        let (val, ty, block) = gen.generate_expr(expr, block)?;
        gen.is_lvalue_context = prev_lvalue;
        let ptr_ty = gen.ptr_ty;
        // `&mut s.t`, a struct's tensor field: a borrowed tensor is a `memref<memref<..>>`, whose
        // descriptor is `{ptr, ptr, offset}`. Pointing both at the field makes it a borrow of the
        // field itself, so a callee that writes the tensor writes the struct's. A tensor behind a
        // raw pointer, `&self.data[i]` in `Vec::get_ref`, is stored the same way.
        let stored_tensor = match &**expr {
            Expr::MemberAccess(_) => gen.infer_ast_type(expr),
            Expr::IndexAccess(ix) => match gen.infer_ast_type(&ix.base) {
                Some(syntax::Type::Pointer(inner, ..)) => Some(*inner),
                _ => None,
            },
            _ => None,
        };
        if ty == ptr_ty {
            if let Some(field_ty @ syntax::Type::Tensor(..)) = stored_tensor {
                let box_ty = cell_of(gen.lower_type(&field_ty)?);
                return Ok((field_borrow(gen, block, val, box_ty)?, box_ty, block));
            }
        }
        // A place lowered to its address. A value that is itself a pointer, `&a` in `&(&a)`,
        // gets a slot below like any other value, or the outer `&` would be lost.
        if ty == ptr_ty && is_place {
            return Ok((val, ptr_ty, block));
        }
        if memref_in_cell(ty).is_some() {
            return Ok((val, ty, block));
        }
        // `&(&mut b)`: the inner `&mut` of a local is that local's scalar memref. Keep only its
        // data pointer, as `&r` does above, so `**` reads through plain pointers.
        let (val, ty) =
            if matches!(&**expr, Expr::Borrow(_)) && one_value_memref_element(ty).is_some() {
                (memref_data_pointer(gen, block, val)?, ptr_ty)
            } else {
                (val, ty)
            };
        if gen.is_memref(&ty) {
            // Allocate a pointer to the memref
            let cell_ty = cell_of(ty);
            let alloca_op = block.append_operation(
                OperationBuilder::new("memref.alloca", gen.loc())
                    .add_results(&[cell_ty])
                    .build()?,
            );
            let ptr = alloca_op.result(0)?.into();

            block.append_operation(
                OperationBuilder::new("memref.store", gen.loc())
                    .add_operands(&[val, ptr])
                    .build()?,
            );
            return Ok((ptr, cell_ty, block));
        }

        let i32_ty = gen.i32_ty;
        let c1_op = block.append_operation(
            OperationBuilder::new("llvm.mlir.constant", gen.loc())
                .add_results(&[i32_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(i32_ty, 1).into(),
                )])
                .build()?,
        );
        let c1 = c1_op.result(0)?.into();

        let alloca_op = block.append_operation(
            OperationBuilder::new("llvm.alloca", gen.loc())
                .add_operands(&[c1])
                .add_results(&[ptr_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "elem_type"),
                    TypeAttribute::new(ty).into(),
                )])
                .build()?,
        );
        let ptr = alloca_op.result(0)?.into();
        // In a statement of a drop, the slot lives only for the statement.
        if !gen.statement_slots.is_empty() {
            gen.emit_lifetime_marker("llvm.intr.lifetime.start", ptr, block)?;
            let slots = gen.statement_slots.last_mut().expect("checked above");
            slots.push(ptr);
        }

        block.append_operation(
            OperationBuilder::new("llvm.store", gen.loc())
                .add_operands(&[val, ptr])
                .build()?,
        );

        Ok((ptr, ptr_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for StringLiteralExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let str_val = format!("{}\0", self.value);
        let str_name = format!(".str.{}", gen.string_counter);
        gen.string_counter += 1;

        let module_body = gen.module.body();
        let array_ty = gen.llvm_array(
            melior::ir::r#type::IntegerType::new(gen.context, 8).into(),
            str_val.len() as u32,
        );
        let ptr_ty = gen.ptr_ty;

        let global_op = OperationBuilder::new("llvm.mlir.global", gen.loc())
            .add_attributes(&[
                (
                    Identifier::new(gen.context, "sym_name"),
                    StringAttribute::new(gen.context, &str_name).into(),
                ),
                (
                    Identifier::new(gen.context, "global_type"),
                    TypeAttribute::new(array_ty).into(),
                ),
                (
                    Identifier::new(gen.context, "constant"),
                    Attribute::parse(gen.context, "unit").unwrap(),
                ),
                (
                    Identifier::new(gen.context, "linkage"),
                    Attribute::parse(gen.context, "#llvm.linkage<internal>").unwrap(),
                ),
                (
                    Identifier::new(gen.context, "value"),
                    StringAttribute::new(gen.context, &str_val).into(),
                ),
            ])
            .add_regions([Region::new()])
            .build()?;
        module_body.append_operation(global_op);

        let addressof_op = OperationBuilder::new("llvm.mlir.addressof", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "global_name"),
                FlatSymbolRefAttribute::new(gen.context, &str_name).into(),
            )])
            .add_results(&[ptr_ty])
            .build()?;
        let addressof_ref = block.append_operation(addressof_op);

        Ok((addressof_ref.result(0)?.into(), ptr_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for ComptimeBlockExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    /// A block: a `let` in it hides an outer variable of the same name only until it ends.
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let depth = gen.open_block();
        let lowered = lower_comptime_block(self, gen, block);
        gen.close_blocks_to(depth);
        lowered
    }
}

fn lower_comptime_block<'c>(
    this: &ComptimeBlockExpr,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    // Same rule as everywhere else a block of statements is spliced inline:
    // the block a statement hands back is the one the next statement goes
    // in. Dropping it left `comptime { for ... }` appending past the loop's
    // own branch, which the verifier rejects outright.
    let mut cur = block;
    for stmt in &this.stmts {
        match gen.generate_statement(stmt, cur)? {
            Some(b) => cur = b,
            None => {
                cur = super::dead_continuation(cur);
                break;
            }
        }
    }
    if let Some(ret_expr) = &this.ret {
        let (val, ty, cur) = gen.generate_expr(ret_expr, cur)?;
        let cur = gen.run_queued_drops(cur)?;
        Ok((val, ty, cur))
    } else {
        let none_ty = gen.none_ty;
        let dummy_val = OperationBuilder::new("arith.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(Type::index(gen.context), 0).into(),
            )])
            .add_results(&[Type::index(gen.context)])
            .build()?;
        let dummy_ref = cur.append_operation(dummy_val);
        Ok((dummy_ref.result(0)?.into(), none_ty, cur))
    }
}

/// The pointee AST type of a pointer/borrow/ref (`*mut i32` -> `i32`), for recovering a dereference's
/// loaded type. `None` for a non-pointer. (#242)
fn deref_pointee_type(ty: &syntax::Type) -> Option<syntax::Type> {
    match ty {
        syntax::Type::Pointer(inner, ..)
        | syntax::Type::Borrow { inner, .. }
        | syntax::Type::Ref(inner, ..) => Some((**inner).clone()),
        _ => None,
    }
}

/// What `*r` reads or writes through. A reference local, `let r = &mut x`, is bound to `x`'s own
/// slot, a scalar memref, and has no slot of its own (it is not in `allocs`). Lowered as a value,
/// `r` would be loaded from `x`'s slot, and `*r` would then use `x`'s value as an address.
pub(crate) fn deref_target<'c>(
    gen: &mut MeliorGenerator<'c>,
    expr: &Expr,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    if let Expr::Identifier(id) = expr {
        if let Some((val, ty)) = gen.value_of(id) {
            if !gen.in_a_slot(gen.local_of(id)) && gen.is_scalar_memref(&ty) {
                return Ok((val, ty, block));
            }
        }
        return gen.generate_expr(expr, block);
    }
    // The pointer is a value, also when `*p` is a place: in `&*b.ptr`, the place is what
    // `b.ptr` points to, not the field `ptr`.
    let prev_lvalue = gen.is_lvalue_context;
    gen.is_lvalue_context = false;
    let target = gen.generate_expr(expr, block);
    gen.is_lvalue_context = prev_lvalue;
    target
}

impl<'c> LowerToMelior<'c> for DereferenceExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let (ptr_val, ptr_ty, block) = deref_target(gen, &self.expr, block)?;

        // The pointee (loaded) type: the checker-set `self.ty` when present; else the pointee recovered
        // from the pointer expression's AST type (`p : *mut i32` -> `i32`) — MLIR opaque pointers carry
        // no pointee, so the old `!llvm.ptr<…>` string-parse never fired and fell through to a wrong
        // `f32` default (a bare `*p` on an i32 pointer returned garbage). Only if inference fails too do
        // we fall back to `f32`. (#242)
        let inner_ty = if let Some(t) = &self.ty {
            gen.lower_type(t)?
        } else if let Some(inner) = gen
            .infer_ast_type(&self.expr)
            .and_then(|t| deref_pointee_type(&t))
        {
            gen.lower_type(&inner)?
        } else {
            gen.f32_ty
        };

        if gen.is_lvalue_context {
            return Ok((ptr_val, ptr_ty, block));
        }

        // A `&mut` to a mutable local holds that local's scalar memref, not a bare pointer. A
        // reference to a rank-0 tensor has the same type, but its pointee is the memref itself.
        if let Some(elem) = one_value_memref_element(ptr_ty)
            .filter(|elem| elem.is_mem_ref() || !inner_ty.is_mem_ref())
        {
            // A slot of a reference variable holds that reference's memref.
            let inner_ty = if elem.is_mem_ref() { elem } else { inner_ty };
            let load_op = OperationBuilder::new("memref.load", gen.loc())
                .add_operands(&[ptr_val])
                .add_results(&[inner_ty])
                .build()?;
            return Ok((
                block.append_operation(load_op).result(0)?.into(),
                inner_ty,
                block,
            ));
        }

        // A reference to a tensor is the tensor's descriptor, so `*r` is the tensor itself.
        if ptr_ty.is_mem_ref() {
            let plain = !crate::codegen::generator::is_strided_memref(ptr_ty);
            if plain && inner_ty.is_mem_ref() && inner_ty != ptr_ty {
                let cast = super::cast_memref(gen, &block, ptr_val, ptr_ty, inner_ty)?;
                return Ok((cast, inner_ty, block));
            }
            return Ok((ptr_val, ptr_ty, block));
        }

        let load_op = OperationBuilder::new("llvm.load", gen.loc())
            .add_operands(&[ptr_val])
            .add_results(&[inner_ty])
            .build()?;
        let load_ref = block.append_operation(load_op);
        Ok((load_ref.result(0)?.into(), inner_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for syntax::IndexAccessExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        // `t.extent(k)`, which the checker rewrote to this indexed-member form: the runtime
        // extent of dimension k of a tensor -- `memref.dim`. The bare member has no
        // materialization; only the indexed form is a value, so it is one construct here.
        if let syntax::Expr::MemberAccess(ma) = self.base.as_ref() {
            if ma.member.as_ref() == "$extent" {
                let (t_val, mut t_ty, block) = gen.generate_expr(&ma.base, block)?;
                // A call that returns `&Tensor` gives the slot that holds the tensor.
                let t_val = load_tensor_slot(gen, &block, t_val, &mut t_ty)?;
                if is_any_memref(t_ty) {
                    let (i_val, i_ty, block) = gen.generate_expr(&self.index, block)?;
                    let index_ty = Type::index(gen.context);
                    let idx_val = if i_ty == index_ty {
                        i_val
                    } else {
                        let cast_op =
                            OperationBuilder::new(gen.index_cast_of(&self.index), gen.loc())
                                .add_operands(&[i_val])
                                .add_results(&[index_ty])
                                .build()?;
                        block.append_operation(cast_op).result(0)?.into()
                    };
                    let dim_op = OperationBuilder::new("memref.dim", gen.loc())
                        .add_operands(&[t_val, idx_val])
                        .add_results(&[index_ty])
                        .build()?;
                    let dim_val: Value<'c, 'c> = block.append_operation(dim_op).result(0)?.into();
                    let i32_ty = gen.i32_ty;
                    let out_op = OperationBuilder::new("arith.index_cast", gen.loc())
                        .add_operands(&[dim_val])
                        .add_results(&[i32_ty])
                        .build()?;
                    let out = block.append_operation(out_op).result(0)?.into();
                    return Ok((out, i32_ty, block));
                }
            }
        }
        if let syntax::Expr::Range(_) = self.index.as_ref() {
            return Err(LowerError::from(
                "the legacy code generator (`--legacy-codegen`) does not support a range index \
                 `q[a..b]`"
                    .to_string(),
            ));
        }
        let (base_val, base_ty, indices, block) = gen
            .flatten_indices(&syntax::Expr::IndexAccess(self.clone()), block)
            .expect("Failed to flatten indices for IndexAccess");

        let base_memref = base_ty;
        let is_ptr = base_ty.is_llvm_pointer_type();

        // A lane of a vector, `v[2]`. The checker made sure that the index is a number below the
        // lane count, so it is the static position of a `vector.extract`.
        if base_ty.is_vector() {
            let lane = match self.index.as_ref() {
                syntax::Expr::Number(n) => n.value.as_ref().parse::<i64>().ok(),
                _ => None,
            }
            .ok_or_else(|| LowerError::from("a lane index that is not a number".to_string()))?;
            let el_ty = VectorType(base_ty).element();
            let op = OperationBuilder::new("vector.extract", gen.loc())
                .add_operands(&[base_val])
                .add_results(&[el_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "static_position"),
                    Attribute::parse(gen.context, &format!("array<i64: {lane}>"))
                        .ok_or_else(|| LowerError::from("a lane position".to_string()))?,
                )])
                .build()?;
            let lane_val = block.append_operation(op).result(0)?.into();
            let _ = indices;
            return Ok((lane_val, el_ty, block));
        }

        if is_ptr {
            let mut inferred_el_ty = None;
            // A buffer of tensors, or of references to tensors, holds the descriptor of each one.
            let mut tensor = None;
            if let Some(
                syntax::Type::Pointer(inner, _, _)
                | syntax::Type::Borrow { inner, .. }
                | syntax::Type::Ref(inner, _),
            ) = gen.infer_ast_type(self.base.as_ref())
            {
                let el = gen.lower_type(&inner)?;
                let referred = match &*inner {
                    syntax::Type::Borrow { inner: t, .. } => Some(&**t),
                    _ => None,
                };
                if let syntax::Type::Tensor(_, dims, _) = &*inner {
                    tensor = Some(el);
                    inferred_el_ty = Some(gen.tensor_descriptor_ty(dims.len()));
                } else if let Some(t @ syntax::Type::Tensor(_, dims, _)) = referred {
                    tensor = Some(gen.lower_type(t)?);
                    inferred_el_ty = Some(gen.tensor_descriptor_ty(dims.len()));
                } else {
                    inferred_el_ty = Some(el);
                }
            }

            // An LLVM pointer has no element type, so it comes from the Vx type.
            let inner_ty = inferred_el_ty.ok_or_else(|| {
                LowerError::from(
                    "internal compiler error: cannot determine the pointer element type for indexing"
                        .to_string(),
                )
            })?;

            let i64_ty = gen.i64_ty;
            let cast_op = OperationBuilder::new("arith.index_cast", gen.loc())
                .add_operands(&[indices[0]])
                .add_results(&[i64_ty])
                .build()?;
            let idx_i64 = block.append_operation(cast_op).result(0)?.into();

            let gep_op = OperationBuilder::new("llvm.getelementptr", gen.loc())
                .add_attributes(&[
                    (
                        Identifier::new(gen.context, "rawConstantIndices"),
                        DenseI32ArrayAttribute::new(gen.context, &[-2147483648]).into(),
                    ),
                    (
                        Identifier::new(gen.context, "elem_type"),
                        TypeAttribute::new(inner_ty).into(),
                    ),
                ])
                .add_operands(&[base_val, idx_i64])
                .add_results(&[base_ty])
                .build()?;

            let gep_ref = block.append_operation(gep_op);
            let ptr_val = gep_ref.result(0)?.into();

            if gen.is_lvalue_context {
                let ptr_ty = gen.ptr_ty;
                return Ok((ptr_val, ptr_ty, block));
            }

            let load_op = OperationBuilder::new("llvm.load", gen.loc())
                .add_operands(&[ptr_val])
                .add_results(&[inner_ty])
                .build()?;

            let load_ref = block.append_operation(load_op);
            let loaded: Value = load_ref.result(0)?.into();
            if let Some(memref) = tensor {
                return Ok((memref_of(gen, &block, loaded, memref)?, memref, block));
            }
            Ok((loaded, inner_ty, block))
        } else {
            let inner_ty = MemRefType::try_from(base_ty).map_or(gen.f32_ty, |m| m.element());
            let memref_extents = memref_dims(base_ty);

            // Slice indexing (S1): fewer indices than the tensor's rank -> a rank-reduced view
            // of the remaining dimensions (e.g. `q[i]` on Tensor<f32,[N,D]> is row i, a
            // Tensor<f32,[D]>). The memref lowers to `?x?` but the Vx type carries the static
            // shape, so we emit a `memref.reinterpret_cast` with a static row size at the flat
            // offset `sum_m idx_m * stride_m`. This is what lets a row be used as a tensor of its own.
            // The tensor the indices count from: `a` in `a[1][2]`, where `self.base` is `a[1]`.
            let mut root = self.base.as_ref();
            while let syntax::Expr::IndexAccess(inner) = root {
                root = inner.base.as_ref();
            }
            let base_ty = gen.infer_ast_type(root);
            let base_ty = match &base_ty {
                Some(syntax::Type::Borrow { inner, .. }) => Some(&**inner),
                other => other.as_ref(),
            };
            // Each extent, or `None` for one only known when the program runs.
            let base_dims: Vec<Option<i64>> = match base_ty {
                Some(syntax::Type::Tensor(_, dims, _)) => dims
                    .iter()
                    .map(|d| d.literal().and_then(|v| v.parse::<i64>().ok()))
                    .collect(),
                _ => Vec::new(),
            };
            // A local made from `v + w` has no type in the checker's table. Its memref type has
            // the rank, and the extents known while compiling.
            let base_dims = if base_dims.is_empty() {
                memref_extents
            } else {
                base_dims
            };
            let rank = base_dims.len();
            if rank >= 2 && indices.len() < rank {
                let index_ty = Type::index(gen.context);
                let constant = |block: &melior::ir::BlockRef<'c, 'c>,
                                v: i64|
                 -> Result<Value<'c, 'c>, LowerError> {
                    let op = OperationBuilder::new("arith.constant", gen.loc())
                        .add_attributes(&[(
                            Identifier::new(gen.context, "value"),
                            IntegerAttribute::new(index_ty, v).into(),
                        )])
                        .add_results(&[index_ty])
                        .build()?;
                    Ok(block.append_operation(op).result(0)?.into())
                };
                let multiply = |block: &melior::ir::BlockRef<'c, 'c>,
                                a: Value<'c, 'c>,
                                b: Value<'c, 'c>|
                 -> Result<Value<'c, 'c>, LowerError> {
                    let op = OperationBuilder::new("arith.muli", gen.loc())
                        .add_operands(&[a, b])
                        .add_results(&[index_ty])
                        .build()?;
                    Ok(block.append_operation(op).result(0)?.into())
                };
                // The stride of dimension d, in elements: the product of the extents after it.
                // Known while compiling when all of those are; otherwise built at run time, with
                // each unknown extent read from the buffer itself.
                let mut strides: Vec<(Option<i64>, Option<Value<'c, 'c>>)> =
                    vec![(Some(1), None); rank];
                for d in (0..rank - 1).rev() {
                    strides[d] = match (strides[d + 1], base_dims[d + 1]) {
                        ((Some(a), _), Some(b)) => (Some(a * b), None),
                        ((next_static, next_val), extent) => {
                            let next = match next_val {
                                Some(v) => v,
                                None => constant(&block, next_static.expect("a stride"))?,
                            };
                            let extent = match extent {
                                Some(n) => constant(&block, n)?,
                                None => {
                                    let axis = constant(&block, d as i64 + 1)?;
                                    let op = OperationBuilder::new("memref.dim", gen.loc())
                                        .add_operands(&[base_val, axis])
                                        .add_results(&[index_ty])
                                        .build()?;
                                    block.append_operation(op).result(0)?.into()
                                }
                            };
                            (None, Some(multiply(&block, next, extent)?))
                        }
                    };
                }
                // With `-fbounds-checks`, each index must be less than its extent. The check comes
                // before the offset `idx_m * stride_m`, which can wrap to the offset of another
                // row. It compares without a sign, so a negative index fails too.
                if gen.bounds_checks {
                    for (m, idx) in indices.iter().enumerate() {
                        let axis = constant(&block, m as i64)?;
                        let extent: Value = block
                            .append_operation(
                                OperationBuilder::new("memref.dim", gen.loc())
                                    .add_operands(&[base_val, axis])
                                    .add_results(&[index_ty])
                                    .build()?,
                            )
                            .result(0)?
                            .into();
                        // Predicate 6 is `ult`.
                        let inside: Value = block
                            .append_operation(
                                OperationBuilder::new("arith.cmpi", gen.loc())
                                    .add_operands(&[*idx, extent])
                                    .add_attributes(&[(
                                        Identifier::new(gen.context, "predicate"),
                                        IntegerAttribute::new(gen.i64_ty, 6).into(),
                                    )])
                                    .add_results(&[gen.i1_ty])
                                    .build()?,
                            )
                            .result(0)?
                            .into();
                        block.append_operation(
                            OperationBuilder::new("cf.assert", gen.loc())
                                .add_operands(&[inside])
                                .add_attributes(&[
                                    (
                                        Identifier::new(gen.context, "msg"),
                                        StringAttribute::new(
                                            gen.context,
                                            crate::codegen::INDEX_OUT_OF_BOUNDS,
                                        )
                                        .into(),
                                    ),
                                    (
                                        Identifier::new(gen.context, "vx.bounds_check"),
                                        Attribute::unit(gen.context),
                                    ),
                                ])
                                .build()?,
                        );
                    }
                }
                // Flat offset = sum over each leading index of idx_m * stride_m.
                let mut offset_val: Option<Value<'c, 'c>> = None;
                for (m, idx) in indices.iter().enumerate() {
                    let term = match strides[m] {
                        (Some(1), _) => *idx,
                        (Some(k), _) => {
                            let k = constant(&block, k)?;
                            multiply(&block, *idx, k)?
                        }
                        (None, Some(v)) => multiply(&block, *idx, v)?,
                        (None, None) => unreachable!("a run-time stride has a value"),
                    };
                    offset_val = Some(match offset_val {
                        None => term,
                        Some(acc) => {
                            let add_op = OperationBuilder::new("arith.addi", gen.loc())
                                .add_operands(&[acc, term])
                                .add_results(&[index_ty])
                                .build()?;
                            block.append_operation(add_op).result(0)?.into()
                        }
                    });
                }
                let offset_val = offset_val.expect("partial index has >= 1 index");

                let kept = indices.len()..rank;
                let dynamic = i64::MIN; // ShapedType::kDynamic marker
                let static_sizes: Vec<i64> = kept
                    .clone()
                    .map(|d| base_dims[d].unwrap_or(dynamic))
                    .collect();
                let static_strides: Vec<i64> = kept
                    .clone()
                    .map(|d| strides[d].0.unwrap_or(dynamic))
                    .collect();
                // The offset of the row is known only when the program runs. A row of a tile in
                // shared memory is in shared memory too.
                let result_ty: Type = MemRefType::new(
                    inner_ty,
                    &static_sizes,
                    Some(strided_layout(gen.context, dynamic, &static_strides)),
                    crate::codegen::generator::memory_space(base_memref),
                )
                .into();
                let mut dynamic_sizes: Vec<Value<'c, 'c>> = Vec::new();
                for d in kept.clone().filter(|d| base_dims[*d].is_none()) {
                    let axis = constant(&block, d as i64)?;
                    let op = OperationBuilder::new("memref.dim", gen.loc())
                        .add_operands(&[base_val, axis])
                        .add_results(&[index_ty])
                        .build()?;
                    dynamic_sizes.push(block.append_operation(op).result(0)?.into());
                }
                let dynamic_strides: Vec<Value<'c, 'c>> =
                    kept.clone().filter_map(|d| strides[d].1).collect();
                let mut operands = vec![base_val, offset_val];
                operands.extend(&dynamic_sizes);
                operands.extend(&dynamic_strides);
                let reinterp = OperationBuilder::new("memref.reinterpret_cast", gen.loc())
                    .add_operands(&operands)
                    .add_attributes(&[
                        (
                            Identifier::new(gen.context, "operandSegmentSizes"),
                            DenseI32ArrayAttribute::new(
                                gen.context,
                                &[
                                    1,
                                    1,
                                    dynamic_sizes.len() as i32,
                                    dynamic_strides.len() as i32,
                                ],
                            )
                            .into(),
                        ),
                        (
                            Identifier::new(gen.context, "static_offsets"),
                            DenseI64ArrayAttribute::new(gen.context, &[dynamic]).into(),
                        ),
                        (
                            Identifier::new(gen.context, "static_sizes"),
                            DenseI64ArrayAttribute::new(gen.context, &static_sizes).into(),
                        ),
                        (
                            Identifier::new(gen.context, "static_strides"),
                            DenseI64ArrayAttribute::new(gen.context, &static_strides).into(),
                        ),
                    ])
                    .add_results(&[result_ty])
                    .build()?;
                let r = block.append_operation(reinterp).result(0)?.into();
                return Ok((r, result_ty, block));
            }

            // docs/lane_reductions.md: a read of an element of this lane alone.
            let mut load_builder = OperationBuilder::new("memref.load", gen.loc())
                .add_operands(&[base_val])
                .add_attributes(&super::across::lane_own_attrs(gen, self));

            for idx in indices {
                load_builder = load_builder.add_operands(&[idx]);
            }

            let load_op = load_builder.add_results(&[inner_ty]).build()?;

            let load_ref = block.append_operation(load_op);
            Ok((load_ref.result(0)?.into(), inner_ty, block))
        }
    }
}

impl<'c> LowerToMelior<'c> for BinaryOpExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let BinaryOpExpr {
            lhs,
            op,
            rhs,
            span: _,
            operand_ty,
        } = self;
        // Claim the return slot before lowering the operands, so a nested operator inside them
        // does not take it and build its intermediate in the caller's buffer.
        let nrvo_slot = gen.nrvo_slot.take();
        // `h as f32` on a half tensor: the operation reads `h` and converts each element in its
        // loop, so the cast makes no copy of `h`.
        let (lhs, lhs_widened) = syntax::expr::binary_operand(lhs, op);
        let (rhs, rhs_widened) = syntax::expr::binary_operand(rhs, op);
        let widened = lhs_widened || rhs_widened;
        let (mut lhs_val, mut lhs_ty, block) = gen.generate_expr(lhs, block)?;
        let prev_expected = gen.expected_type;
        gen.expected_type = Some(lhs_ty);
        let (mut rhs_val, mut rhs_ty, block) = gen.generate_expr(rhs, block)?;
        gen.expected_type = prev_expected;
        // A borrowed tensor arrives as the slot that holds it, `memref<memref<?x?xf32>>`. `&a @ &b`
        // and `&a + &b` are the spellings of `a @ b` and `a + b` that do not consume (#335), so
        // load the descriptor out of the slot.
        lhs_val = load_tensor_slot(gen, &block, lhs_val, &mut lhs_ty)?;
        rhs_val = load_tensor_slot(gen, &block, rhs_val, &mut rhs_ty)?;
        // `%`, the bitwise operators and the shifts have no `linalg` form. A rank-0 tensor takes
        // them as the one value it holds, and the result goes in a new rank-0 tensor.
        let rank_zero_result = matches!(
            op,
            BinaryOp::Rem
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::Shr
        ) && one_value_memref_element(lhs_ty).is_some();
        if rank_zero_result {
            (lhs_val, lhs_ty) = load_rank_zero(gen, &block, lhs_val, lhs_ty)?;
            (rhs_val, rhs_ty) = load_rank_zero(gen, &block, rhs_val, rhs_ty)?;
        }

        // Slice elementwise (S3): if either operand is a rank-1 f32 slice/vector, lower to
        // `vector.load`/`vector.broadcast` + `arith.{mulf,addf,subf,divf}` -> `vector<Dxf32>`
        // (SIMD). The result flows to a `vector.store` at the assignment site (see stmt.rs).
        if matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
        ) {
            // A vector load needs a stride of 1 in the last axis, which a broadcast view may not
            // have. Such a view takes the loop below.
            let loads = |t: Type<'c>| {
                !is_any_memref(t) || crate::codegen::generator::last_stride(t) == Some(1)
            };
            let is_slice = (is_slice_operand(lhs_ty) || is_slice_operand(rhs_ty))
                && loads(lhs_ty)
                && loads(rhs_ty);
            if let Some(d) = is_slice
                .then(|| slice_vec_len(lhs_ty).or_else(|| slice_vec_len(rhs_ty)))
                .flatten()
            {
                // Two operands of one element type compute in it. An operand read for `h as f32`
                // computes in f32.
                let (le, re) = (slice_operand_elem(lhs_ty), slice_operand_elem(rhs_ty));
                let elem = if le == re && !widened {
                    le
                } else {
                    Type::float32(gen.context)
                };
                let va = to_vector(gen, lhs_val, lhs_ty, d, elem, block)?;
                let vb = to_vector(gen, rhs_val, rhs_ty, d, elem, block)?;
                let vec_ty = Type::vector(&[d], elem);
                // The `matches!` guard above lets only `+`, `-`, `*` and `/` reach here, on floats.
                assert!(
                    matches!(
                        op,
                        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
                    ),
                    "a slice of floats takes only `+`, `-`, `*` and `/`, not {op:?}"
                );
                let op_name = op.get_op_name(true, false);
                let arith_op = OperationBuilder::new(op_name, gen.loc())
                    .add_operands(&[va, vb])
                    .add_results(&[vec_ty])
                    .build()?;
                let res: Value = block.append_operation(arith_op).result(0)?.into();
                return Ok((res, vec_ty, block));
            }
        }

        // A tensor and a scalar, or a tensor read for `h as f32`.
        if *op != BinaryOp::MatMul {
            let float = |t: Type<'c>| float_bits(t).is_some();
            let number = |t: Type<'c>| {
                float(t)
                    || melior::ir::r#type::IntegerType::try_from(t).is_ok_and(|i| i.is_signless())
            };
            let same_or_floats = |a: Type<'c>, b: Type<'c>| a == b || float(a) && float(b);
            let mixed = match (tensor_elem(lhs_ty), tensor_elem(rhs_ty)) {
                (Some(e), None) => number(rhs_ty) && same_or_floats(e, rhs_ty),
                (None, Some(e)) => number(lhs_ty) && same_or_floats(lhs_ty, e),
                (Some(a), Some(b)) => a != b && float(a) && float(b),
                (None, None) => false,
            };
            if mixed || widened {
                return lower_mixed_tensor_operation(
                    gen,
                    block,
                    (op, operand_ty.as_ref(), widened),
                    (lhs_val, lhs_ty),
                    (rhs_val, rhs_ty),
                    nrvo_slot,
                );
            }
        }

        let mut final_ty = lhs_ty;
        // A row of a larger tensor, such as `acc[w]`, is a strided view. An element operation
        // reads it as it is, so two operands that differ only in that layout need no cast.
        let same_but_layout = gen.is_memref(&lhs_ty)
            && gen.is_memref(&rhs_ty)
            && without_strided_layout(lhs_ty) == without_strided_layout(rhs_ty);

        if lhs_ty != rhs_ty && op != &BinaryOp::MatMul && !same_but_layout {
            // Priority coercion: f64 > f32 > i64 > i32
            // To simplify, we'll cast rhs to lhs for now.
            // `t + b` with `memref<?xf32>` and `memref<4xf32>` operands needs a `memref.cast`.
            rhs_val = if gen.is_memref(&lhs_ty) && gen.is_memref(&rhs_ty) {
                crate::codegen::lower::cast_memref(gen, &block, rhs_val, rhs_ty, lhs_ty)?
            } else {
                gen.coerce_type(&block, rhs_val, rhs_ty, lhs_ty)?
            };
            rhs_ty = lhs_ty;
            final_ty = lhs_ty;
        }

        let is_memref = gen.is_memref(&lhs_ty) && gen.is_memref(&rhs_ty);
        // Each extent of each operand, `None` for one only known when the program runs.
        let (lhs_dims, rhs_dims) = (memref_dims(lhs_ty), memref_dims(rhs_ty));
        let is_matmul = op == &BinaryOp::MatMul
            && is_memref
            && lhs_dims.len() == 2
            && rhs_dims.len() == 2
            && (lhs_dims[1] == rhs_dims[0] || lhs_dims[1].is_none() || rhs_dims[0].is_none());
        // The element type of both tensor operands.
        let el_ty = shaped_element(lhs_ty).unwrap_or(lhs_ty);

        if is_matmul {
            let (m, n) = (lhs_dims[0], rhs_dims[1]);
            let out_ty: Type = MemRefType::new(
                el_ty,
                &[m.unwrap_or(i64::MIN), n.unwrap_or(i64::MIN)],
                None,
                None,
            )
            .into();

            // Determine dynamic dimensions for alloc
            let mut alloc_operands = Vec::new();
            let index_ty = gen.index_ty;

            if m.is_none() {
                let m_idx_attr = IntegerAttribute::new(Type::index(gen.context), 0).into();
                let cst_op = OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[index_ty])
                    .add_attributes(&[(Identifier::new(gen.context, "value"), m_idx_attr)])
                    .build()?;
                let idx_val = block.append_operation(cst_op).result(0)?.into();

                let dim_m_op = OperationBuilder::new("memref.dim", gen.loc())
                    .add_operands(&[lhs_val, idx_val])
                    .add_results(&[index_ty])
                    .build()?;
                alloc_operands.push(block.append_operation(dim_m_op).result(0)?.into());
            }

            if n.is_none() {
                let n_idx_attr = IntegerAttribute::new(Type::index(gen.context), 1).into();
                let cst_op = OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[index_ty])
                    .add_attributes(&[(Identifier::new(gen.context, "value"), n_idx_attr)])
                    .build()?;
                let idx_val = block.append_operation(cst_op).result(0)?.into();

                let dim_n_op = OperationBuilder::new("memref.dim", gen.loc())
                    .add_operands(&[rhs_val, idx_val])
                    .add_results(&[index_ty])
                    .build()?;
                alloc_operands.push(block.append_operation(dim_n_op).result(0)?.into());
            }

            // The output buffer: the caller's when this product is what the function returns,
            // otherwise one of our own.
            let out_val = match nrvo_slot.filter(|s| s.r#type() == out_ty) {
                Some(slot) => slot,
                None => {
                    let alloc_op = OperationBuilder::new("memref.alloc", gen.loc())
                        .add_operands(&alloc_operands)
                        .add_attributes(&[(
                            Identifier::new(gen.context, "operandSegmentSizes"),
                            DenseI32ArrayAttribute::new(
                                gen.context,
                                &[alloc_operands.len() as i32, 0],
                            )
                            .into(),
                        )])
                        .add_results(&[out_ty])
                        .build()?;
                    block.append_operation(alloc_op).result(0)?.into()
                }
            };

            // Zero initialize the output buffer since matmul accumulates!
            let zero_attr = if el_ty.is_integer() || el_ty.is_index() {
                IntegerAttribute::new(el_ty, 0).into()
            } else {
                FloatAttribute::new(gen.context, el_ty, 0.0).into()
            };

            let zero_op = OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[el_ty])
                .add_attributes(&[(Identifier::new(gen.context, "value"), zero_attr)])
                .build()?;
            let zero_val = block.append_operation(zero_op).result(0)?.into();

            let region_fill = Region::new();
            let block_fill = melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc())]);
            let yield_fill = OperationBuilder::new("linalg.yield", gen.loc())
                .add_operands(&[block_fill
                    .argument(0)
                    .map_err(|_| {
                        crate::codegen::lower::LowerError::from(format!(
                            "Missing argument {} block",
                            0
                        ))
                    })?
                    .into()])
                .build()?;
            block_fill.append_operation(yield_fill);
            region_fill.append_block(block_fill);

            let linalg_fill = OperationBuilder::new("linalg.fill", gen.loc())
                .add_operands(&[zero_val, out_val])
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(gen.context, &[1, 1]).into(),
                )])
                .add_regions([region_fill])
                .build()?;
            block.append_operation(linalg_fill);

            // Execute linalg.matmul
            let region_matmul = Region::new();
            let block_matmul = melior::ir::Block::new(&[
                (el_ty, gen.loc()),
                (el_ty, gen.loc()),
                (el_ty, gen.loc()),
            ]);

            let is_float = is_float_arith(el_ty);
            let mul_op_name = if is_float { "arith.mulf" } else { "arith.muli" };
            let add_op_name = if is_float { "arith.addf" } else { "arith.addi" };

            let mul_op = OperationBuilder::new(mul_op_name, gen.loc())
                .add_operands(&[
                    block_matmul
                        .argument(0)
                        .map_err(|_| {
                            crate::codegen::lower::LowerError::from(format!(
                                "Missing argument {} block",
                                0
                            ))
                        })?
                        .into(),
                    block_matmul
                        .argument(1)
                        .map_err(|_| {
                            crate::codegen::lower::LowerError::from(format!(
                                "Missing argument {} block",
                                1
                            ))
                        })?
                        .into(),
                ])
                .add_results(&[el_ty])
                .build()?;
            let mul_val = block_matmul.append_operation(mul_op).result(0)?.into();

            let add_op = OperationBuilder::new(add_op_name, gen.loc())
                .add_operands(&[
                    block_matmul
                        .argument(2)
                        .map_err(|_| {
                            crate::codegen::lower::LowerError::from(format!(
                                "Missing argument {} block",
                                2
                            ))
                        })?
                        .into(),
                    mul_val,
                ])
                .add_results(&[el_ty])
                .build()?;
            let add_val = block_matmul.append_operation(add_op).result(0)?.into();

            let yield_matmul = OperationBuilder::new("linalg.yield", gen.loc())
                .add_operands(&[add_val])
                .build()?;
            block_matmul.append_operation(yield_matmul);
            region_matmul.append_block(block_matmul);

            let matmul_op = OperationBuilder::new("linalg.matmul", gen.loc())
                .add_operands(&[lhs_val, rhs_val, out_val])
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(gen.context, &[2, 1]).into(),
                )])
                .add_regions([region_matmul])
                .build()?;
            block.append_operation(matmul_op);

            return Ok((out_val, out_ty, block));
        } else if is_memref {
            // Element-wise Linalg Lowering (Add, Sub, Mul, Div)
            let out_ty = without_strided_layout(lhs_ty);

            let mut alloc_operands = Vec::new();
            let index_ty = gen.index_ty;

            for (i, dim) in lhs_dims.iter().enumerate() {
                if dim.is_none() {
                    let idx_attr = IntegerAttribute::new(Type::index(gen.context), i as i64).into();
                    let cst_op = OperationBuilder::new("arith.constant", gen.loc())
                        .add_results(&[index_ty])
                        .add_attributes(&[(Identifier::new(gen.context, "value"), idx_attr)])
                        .build()?;
                    let idx_val = block.append_operation(cst_op).result(0)?.into();

                    let dim_op = OperationBuilder::new("memref.dim", gen.loc())
                        .add_operands(&[lhs_val, idx_val])
                        .add_results(&[index_ty])
                        .build()?;
                    alloc_operands.push(block.append_operation(dim_op).result(0)?.into());
                }
            }

            // The output buffer: the caller's when this result is what the function returns,
            // otherwise one of our own.
            let out_val = match nrvo_slot.filter(|s| s.r#type() == out_ty) {
                Some(slot) => slot,
                None => {
                    let alloc_op = OperationBuilder::new("memref.alloc", gen.loc())
                        .add_operands(&alloc_operands)
                        .add_attributes(&[(
                            Identifier::new(gen.context, "operandSegmentSizes"),
                            DenseI32ArrayAttribute::new(
                                gen.context,
                                &[alloc_operands.len() as i32, 0],
                            )
                            .into(),
                        )])
                        .add_results(&[out_ty])
                        .build()?;
                    block.append_operation(alloc_op).result(0)?.into()
                }
            };

            let op_name = match op {
                BinaryOp::Add => "linalg.add",
                BinaryOp::Sub => "linalg.sub",
                BinaryOp::Mul => "linalg.mul",
                BinaryOp::MatMul => panic!("MatMul must have been handled by is_matmul branch"),
                BinaryOp::Div => "linalg.div",
                // No named `linalg` op: a loop that does the operation on each element.
                BinaryOp::Rem
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::Shr => {
                    let elem = operand_ty
                        .as_ref()
                        .expect("the checker records the element type of a tensor operand");
                    let body = element_operation(gen, op, elem, el_ty)?;
                    each_element(
                        gen,
                        block,
                        &[lhs_val, rhs_val],
                        out_val,
                        lhs_dims.len(),
                        body,
                    )?;
                    return Ok((out_val, out_ty, block));
                }
            };

            let is_float = is_float_arith(el_ty);
            // The checker recorded the element type, because an MLIR integer has no sign.
            let unsigned_elements =
                matches!(operand_ty, Some(e) if !e.is_float() && !e.is_signed_int());
            let arith_op_name = op.get_op_name(is_float, unsigned_elements);

            let region = Region::new();
            let block_inner = melior::ir::Block::new(&[
                (el_ty, gen.loc()),
                (el_ty, gen.loc()),
                (el_ty, gen.loc()),
            ]);

            let arith_op = OperationBuilder::new(arith_op_name, gen.loc())
                .add_operands(&[
                    block_inner
                        .argument(0)
                        .map_err(|_| {
                            crate::codegen::lower::LowerError::from(format!(
                                "Missing argument {} block",
                                0
                            ))
                        })?
                        .into(),
                    block_inner
                        .argument(1)
                        .map_err(|_| {
                            crate::codegen::lower::LowerError::from(format!(
                                "Missing argument {} block",
                                1
                            ))
                        })?
                        .into(),
                ])
                .add_results(&[el_ty])
                .build()?;

            let arith_val = block_inner.append_operation(arith_op).result(0)?.into();

            let yield_op = OperationBuilder::new("linalg.yield", gen.loc())
                .add_operands(&[arith_val])
                .build()?;

            block_inner.append_operation(yield_op);
            region.append_block(block_inner);

            if *operand_ty == Some(syntax::ElementType::USize) {
                crate::codegen::lower::check_usize_elements(
                    gen,
                    &block,
                    op,
                    lhs_val,
                    rhs_val,
                    lhs_dims.len(),
                )?;
            }
            let linalg_op = OperationBuilder::new(op_name, gen.loc())
                .add_operands(&[lhs_val, rhs_val, out_val])
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(gen.context, &[2, 1]).into(),
                )])
                .add_regions([region])
                .build()?;
            block.append_operation(linalg_op);

            return Ok((out_val, out_ty, block));
        }

        let i32_ty = gen.i32_ty;
        if (lhs_ty.is_index() && rhs_ty == i32_ty) || (lhs_ty == i32_ty && rhs_ty.is_index()) {
            if lhs_ty.is_index() {
                let cast_op = OperationBuilder::new("arith.index_cast", gen.loc())
                    .add_operands(&[rhs_val])
                    .add_results(&[lhs_ty])
                    .build()?;
                rhs_val = block.append_operation(cast_op).result(0)?.into();
            } else {
                let cast_op = OperationBuilder::new("arith.index_cast", gen.loc())
                    .add_operands(&[lhs_val])
                    .add_results(&[rhs_ty])
                    .build()?;
                lhs_val = block.append_operation(cast_op).result(0)?.into();
                final_ty = rhs_ty;
            }
        }

        let is_float = is_float_arith(final_ty);

        // The checker recorded the operands' element type. An MLIR integer has no
        // sign, so this is the only thing that tells `/`, `%` and `>>` which form to use.
        let is_unsigned = matches!(operand_ty, Some(e) if !e.is_float() && !e.is_signed_int());
        if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
            let elem = operand_ty
                .as_ref()
                .expect("the checker records the type of a shift");
            rhs_val = crate::codegen::lower::shift_amount_modulo_width(gen, &block, elem, rhs_val)?;
        }
        if *operand_ty == Some(syntax::ElementType::USize) {
            if let Some(v) =
                crate::codegen::lower::lower_usize_checked(gen, &block, op, lhs_val, rhs_val)?
            {
                if rank_zero_result {
                    let (tensor, tensor_ty) = in_rank_zero_tensor(gen, &block, v)?;
                    return Ok((tensor, tensor_ty, block));
                }
                return Ok((v, final_ty, block));
            }
        }
        let mut builder = OperationBuilder::new(op.get_op_name(is_float, is_unsigned), gen.loc());
        builder = builder.add_operands(&[lhs_val, rhs_val]);

        let ret_ty = if let Some(pred_val) = op.get_predicate(is_float, is_unsigned) {
            let i1_ty = gen.i1_ty;
            let i64_ty = gen.i64_ty;
            builder = builder.add_results(&[i1_ty]).add_attributes(&[(
                Identifier::new(gen.context, "predicate"),
                IntegerAttribute::new(i64_ty, pred_val).into(),
            )]);
            i1_ty
        } else {
            builder = builder.add_results(&[final_ty]);
            final_ty
        };

        let bin_op = builder.build()?;
        let result = block.append_operation(bin_op).result(0)?.into();
        if rank_zero_result {
            let (tensor, tensor_ty) = in_rank_zero_tensor(gen, &block, result)?;
            return Ok((tensor, tensor_ty, block));
        }
        Ok((result, ret_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for RelationalOpExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let RelationalOpExpr {
            lhs,
            op,
            rhs,
            span: _,
            operand_ty,
        } = self;
        let (lhs_val, lhs_ty, block) = gen.generate_expr(lhs, block)?;
        let (lhs_val, lhs_ty) = load_rank_zero(gen, &block, lhs_val, lhs_ty)?;
        let prev_expected = gen.expected_type;
        gen.expected_type = Some(lhs_ty);
        let (rhs_val, rhs_ty, block) = gen.generate_expr(rhs, block)?;
        let (mut rhs_val, rhs_ty) = load_rank_zero(gen, &block, rhs_val, rhs_ty)?;
        gen.expected_type = prev_expected;
        // Two tensors compare element by element, and give a tensor of `bool`. A borrowed
        // tensor arrives as the slot that holds it.
        let (mut l, mut r) = (lhs_ty, rhs_ty);
        let (a, b) = (
            load_tensor_slot(gen, &block, lhs_val, &mut l)?,
            load_tensor_slot(gen, &block, rhs_val, &mut r)?,
        );
        if tensor_elem(l).is_some() && tensor_elem(r).is_some() {
            let elem = operand_ty
                .as_ref()
                .expect("the checker records the element type of a tensor comparison");
            return lower_tensor_compare(gen, block, op, elem, (a, l), b);
        }

        let mut final_ty = lhs_ty;

        if lhs_ty != rhs_ty {
            // Prioritize standard coercion depending on which type is more generic (e.g. f64 > f32 > i64 > i32)
            // For simplicity, just cast rhs to lhs for now.
            rhs_val = gen.coerce_type(&block, rhs_val, rhs_ty, lhs_ty)?;
            _ = lhs_ty;
            final_ty = lhs_ty;
        }

        let is_float = is_float_arith(final_ty);

        // `arith.cmpi` takes only integers. Two raw pointers compare their addresses, as
        // unsigned numbers.
        if final_ty == gen.ptr_ty {
            let pred = op
                .get_predicate(false, true)
                .expect("every relational operator has a predicate");
            let i1_ty = gen.i1_ty;
            let cmp = OperationBuilder::new("llvm.icmp", gen.loc())
                .add_operands(&[lhs_val, rhs_val])
                .add_results(&[i1_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "predicate"),
                    IntegerAttribute::new(gen.i64_ty, pred).into(),
                )])
                .build()?;
            let cmp_ref = block.append_operation(cmp);
            return Ok((cmp_ref.result(0)?.into(), i1_ty, block));
        }

        let is_unsigned = matches!(operand_ty, Some(e) if !e.is_float() && !e.is_signed_int());
        let mut builder = OperationBuilder::new(op.get_op_name(is_float, false), gen.loc());
        builder = builder.add_operands(&[lhs_val, rhs_val]);

        let ret_ty = if let Some(pred_val) = op.get_predicate(is_float, is_unsigned) {
            // Two vectors compare lane by lane, so the result is a vector of `i1`.
            let i1_ty = match final_ty.is_vector().then_some(VectorType(final_ty)) {
                Some(v) => {
                    let lanes: Vec<u64> = (0..v.rank())
                        .map(|d| match v.dim_size(d) {
                            Ok(DimSize::Static(n)) => Ok(n),
                            _ => Err(LowerError::from(format!(
                                "a vector of unknown size: {final_ty}"
                            ))),
                        })
                        .collect::<Result<_, _>>()?;
                    Type::vector(&lanes, gen.i1_ty)
                }
                None => gen.i1_ty,
            };
            let i64_ty = gen.i64_ty;
            builder = builder.add_results(&[i1_ty]).add_attributes(&[(
                Identifier::new(gen.context, "predicate"),
                IntegerAttribute::new(i64_ty, pred_val).into(),
            )]);
            i1_ty
        } else {
            builder = builder.add_results(&[final_ty]);
            final_ty
        };

        let bin_op = builder.build()?;
        let bin_ref = block.append_operation(bin_op);
        Ok((bin_ref.result(0)?.into(), ret_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for LogicalOpExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let LogicalOpExpr {
            lhs,
            op,
            rhs,
            span: _,
        } = self;
        // The right side runs only when the left side does not decide the result, so a guard
        // like `i > 0 && v.get(i - 1) == 0` never reads index -1.
        let (lhs_val, _lhs_ty, block) = gen.generate_expr(lhs, block)?;
        let final_ty = gen.i1_ty;
        let parent_region = block.parent_region().unwrap();
        let rhs_block = parent_region.append_block(melior::ir::Block::new(&[]));
        let merge_block =
            parent_region.append_block(melior::ir::Block::new(&[(final_ty, gen.loc())]));

        // `a && b` is `a` when `a` is false; `a || b` is `a` when `a` is true.
        let (true_dest, false_dest, true_args, false_args): (_, _, &[Value], &[Value]) = match op {
            syntax::LogicalOp::And => (&*rhs_block, &*merge_block, &[], &[lhs_val]),
            syntax::LogicalOp::Or => (&*merge_block, &*rhs_block, &[lhs_val], &[]),
        };
        let operands: Vec<Value> = std::iter::once(lhs_val)
            .chain(true_args.iter().copied())
            .chain(false_args.iter().copied())
            .collect();
        block.append_operation(
            OperationBuilder::new("cf.cond_br", gen.loc())
                .add_operands(&operands)
                .add_successors(&[true_dest, false_dest])
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    melior::ir::attribute::DenseI32ArrayAttribute::new(
                        gen.context,
                        &[1, true_args.len() as i32, false_args.len() as i32],
                    )
                    .into(),
                )])
                .build()?,
        );

        let (rhs_val, _rhs_ty, rhs_end) = gen.generate_expr(rhs, rhs_block)?;
        rhs_end.append_operation(
            OperationBuilder::new("cf.br", gen.loc())
                .add_operands(&[rhs_val])
                .add_successors(&[&*merge_block])
                .build()?,
        );

        Ok((merge_block.argument(0)?.into(), final_ty, merge_block))
    }
}

impl<'c> LowerToMelior<'c> for syntax::UnaryOpExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let syntax::UnaryOpExpr { op, expr, span: _ } = self;
        let (val, ty, block) = gen.generate_expr(expr, block)?;
        match op {
            syntax::UnaryOp::Try => unreachable!("the checker turns `?` into a match"),
            syntax::UnaryOp::Not if gen.is_memref(&ty) => lower_tensor_not(gen, block, val, ty),
            syntax::UnaryOp::Not => {
                // All ones at the operand's width: `true` for a `bool`, the bitwise
                // complement for an integer. `1` is all ones only at one bit.
                let ones = crate::codegen::lower::int_constant(gen, &block, ty, -1)?;
                let not_op = OperationBuilder::new("arith.xori", gen.loc())
                    .add_operands(&[val, ones])
                    .add_results(&[ty])
                    .build()?;

                let not_ref = block.append_operation(not_op);
                Ok((not_ref.result(0)?.into(), ty, block))
            }
            syntax::UnaryOp::Neg if gen.is_memref(&ty) => lower_tensor_negate(gen, block, val, ty),
            syntax::UnaryOp::Neg => {
                let is_float = is_float_arith(ty);
                if is_float {
                    let neg_op = OperationBuilder::new("arith.negf", gen.loc())
                        .add_operands(&[val])
                        .add_results(&[ty])
                        .build()?;
                    let neg_ref = block.append_operation(neg_op);
                    Ok((neg_ref.result(0)?.into(), ty, block))
                } else {
                    let zero = crate::codegen::lower::int_constant(gen, &block, ty, 0)?;
                    let neg_op = OperationBuilder::new("arith.subi", gen.loc())
                        .add_operands(&[zero, val])
                        .add_results(&[ty])
                        .build()?;
                    let neg_ref = block.append_operation(neg_op);
                    Ok((neg_ref.result(0)?.into(), ty, block))
                }
            }
        }
    }
}

impl<'c> LowerToMelior<'c> for StructInitExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let StructInitExpr {
            name,
            type_args,
            fields,
            type_id: _,
            made_by_the_compiler: _,
            span: _,
        } = self;
        let struct_decl = gen
            .structs
            .get(name.as_ref())
            .unwrap_or_else(|| {
                panic!(
                    "Struct {} not found in gen.structs! Available: {:?}",
                    name,
                    gen.structs.keys().collect::<Vec<_>>()
                )
            })
            .clone();
        let mapping = super::stmt::generic_arg_mapping(type_args, &struct_decl.generics);
        let struct_ty = gen.lower_type(&self.ty())?;

        let undef_op = OperationBuilder::new("llvm.mlir.undef", gen.loc())
            .add_results(&[struct_ty])
            .build()?;
        let mut current_struct = block.append_operation(undef_op).result(0)?.into();

        // A field such as `a && b` ends in a new block, and the next field goes there.
        let mut block = block;
        for (field_name, f_expr) in fields {
            let field_idx = struct_decl
                .fields
                .iter()
                .position(|(n, _)| n == field_name)
                .unwrap();
            let sub_ty = struct_decl.fields[field_idx].1.substitute(&mapping);

            let field_ty = gen.lower_type(&sub_ty)?;
            let prev_expected = gen.expected_type;
            gen.expected_type = Some(field_ty);
            let (mut field_val, expr_ty, next) = gen.generate_expr(f_expr, block)?;
            block = next;
            gen.expected_type = prev_expected;

            if (expr_ty.is_index() && field_ty == gen.i32_ty)
                || (expr_ty == gen.i32_ty && field_ty.is_index())
            {
                let cast_op = OperationBuilder::new("arith.index_cast", gen.loc())
                    .add_operands(&[field_val])
                    .add_results(&[field_ty])
                    .build()?;
                field_val = block.append_operation(cast_op).result(0)?.into();
            } else if expr_ty != field_ty
                && field_ty == gen.ptr_ty
                && melior::ir::r#type::MemRefType::try_from(expr_ty).is_ok()
            {
                // A reference field holds the address that `&x` gives as a scalar memref.
                field_val = memref_data_pointer(gen, block, field_val)?;
            } else if expr_ty != field_ty {
                // A closure literal given to a `ClosureK` field: build the `{env, func}` pair,
                // as a function argument of that type already gets.
                if let Some(adapted) =
                    gen.adapt_closure_to_nominal(&block, field_val, expr_ty, field_ty)?
                {
                    field_val = adapted;
                }
            }

            if let Some(rank) = crate::codegen::generator::tensor_field_rank(&sub_ty) {
                let stored_ty = field_storage_ty(gen, &sub_ty, field_ty)?;
                field_val = tensor_into_field(gen, &block, field_val, expr_ty, stored_ty, rank)?;
            }

            let pos_attr = melior::ir::attribute::DenseI64ArrayAttribute::new(
                gen.context,
                &[field_idx as i64],
            );

            let insert_op = OperationBuilder::new("llvm.insertvalue", gen.loc())
                .add_operands(&[current_struct, field_val])
                .add_attributes(&[(Identifier::new(gen.context, "position"), pos_attr.into())])
                .add_results(&[struct_ty])
                .build()?;
            current_struct = block.append_operation(insert_op).result(0)?.into();
        }
        Ok((current_struct, struct_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for UnsafeBlockExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    /// A block: a `let` in it hides an outer variable of the same name only until it ends.
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let depth = gen.open_block();
        let lowered = match self.task {
            Some(kind) => lower_task_block(self, kind, gen, block),
            None => lower_unsafe_block(self, gen, block),
        };
        gen.close_blocks_to(depth);
        lowered
    }
}

/// A `tasks` block or a task body. It becomes a `vx.spawn` region with the topology of its kind,
/// as on the flat code generator, and `VxLowering` runs each task on a thread of its own.
/// A `tasks` block that can fail, or that an exit leaves, still runs its tasks one after another
/// at their `spawn`s when `region_value_slot` cannot keep its values in slots.
fn lower_task_block<'c>(
    this: &UnsafeBlockExpr,
    kind: syntax::TaskBlockKind,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (region, outer_inline) = match kind {
        syntax::TaskBlockKind::Tasks => {
            // A trailing `if` is the value of the block, so look at the value too.
            let tail: Vec<syntax::Statement> = this
                .ret
                .iter()
                .map(|e| {
                    syntax::Statement::ExprStmt(syntax::ExprStmtStmt::new(
                        (**e).clone(),
                        false,
                        this.span,
                    ))
                })
                .collect();
            let exits = crate::hir::flatten::has_tasks_exit(&this.stmts, this.ret.as_deref())
                || leaves_the_block(&this.stmts, false)
                || leaves_the_block(&tail, false);
            let needs_exits = exits || this.fails_as.is_some();
            let slot = if needs_exits {
                region_value_slot(this, gen)
            } else {
                Some(ValueSlot::No)
            };
            match slot {
                Some(slot) => (Some(slot), std::mem::replace(&mut gen.tasks_inline, false)),
                None => (None, std::mem::replace(&mut gen.tasks_inline, true)),
            }
        }
        syntax::TaskBlockKind::Spawn => (
            (!gen.tasks_inline).then_some(ValueSlot::No),
            gen.tasks_inline,
        ),
    };
    let lowered = match region {
        None if kind == syntax::TaskBlockKind::Spawn && task_has_exit(this) => {
            lower_task_in_place_with_exits(this, gen, block)
        }
        None => lower_unsafe_block(this, gen, block),
        Some(slot) if kind == syntax::TaskBlockKind::Tasks => {
            lower_tasks_block_with_exits(this, gen, block, slot)
        }
        Some(_) => lower_task_region(this, kind, gen, block, None),
    };
    gen.tasks_inline = outer_inline;
    lowered
}

/// A task body that a `return` or a `?` can leave. The exit gives the value of the task. The
/// flat code generator does the same.
pub(crate) struct TaskBody<'c> {
    /// `tasks_exits.len()` and `tasks_leaves.len()` at the task. A `tasks` block inside the task
    /// takes the exits in it.
    tasks_exits: usize,
    tasks_leaves: usize,
    /// For a task that runs in place: the block after it, which takes the value.
    after: Option<melior::ir::BlockRef<'c, 'c>>,
    /// The type of the value of the task, when the code after it reads one.
    value: Option<Type<'c>>,
    /// The `Result` type of a task that can fail. An exit with an `Err` cancels its block.
    fails: Option<syntax::Type>,
}

impl TaskBody<'_> {
    /// The `Result` type of a task that can fail.
    pub(crate) fn fails(&self) -> Option<syntax::Type> {
        self.fails.clone()
    }
}

/// Whether a `return`, or a `?` that leaves the task, is in the body of the task `this`, also
/// in its last value.
fn task_has_exit(this: &UnsafeBlockExpr) -> bool {
    leaves_the_block(&this.stmts, true) || this.ret.as_deref().is_some_and(|r| expr_leaves(r, true))
}

/// Whether a `return` or a `?` here leaves a task.
pub(crate) fn leaving_task(gen: &MeliorGenerator) -> bool {
    gen.task_bodies.last().is_some_and(|t| {
        t.tasks_exits == gen.tasks_exits.len() && t.tasks_leaves == gen.tasks_leaves.len()
    })
}

/// Leaves the innermost task with `val`. A task with a handle and no result gives `false`, as
/// its last value does.
pub(crate) fn emit_task_exit<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    val: Option<Value<'c, 'c>>,
) -> Result<(), LowerError> {
    let t = gen.task_bodies.last().expect("an exit leaves an open task");
    let (after, value, fails) = (t.after, t.value, t.fails.is_some());
    let val = match (val, value) {
        // A task whose value is a reference gives the tensor's descriptor or the number, and a
        // `return` gives the cell or the address that holds it.
        (Some(v), Some(ty)) if v.r#type() != ty => {
            Some(value_a_task_gives(gen, &block, v, v.r#type(), ty)?)
        }
        (Some(v), Some(_)) => Some(v),
        (None, Some(ty)) => {
            let op = OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(ty, 0).into(),
                )])
                .build()?;
            Some(block.append_operation(op).result(0)?.into())
        }
        (_, None) => None,
    };
    let block = match val {
        Some(v) if fails => cancel_on_err(gen, block, v)?,
        _ => block,
    };
    let exit = match after {
        Some(after) => OperationBuilder::new("cf.br", gen.loc())
            .add_operands(val.as_slice())
            .add_successors(&[&after])
            .build()?,
        None => OperationBuilder::new("vx.yield", gen.loc())
            .add_operands(val.as_slice())
            .build()?,
    };
    block.append_operation(exit);
    Ok(())
}

/// The `TaskBody` of the task `this`, which gives a value of type `value`.
fn task_body<'c>(
    this: &UnsafeBlockExpr,
    gen: &MeliorGenerator<'c>,
    after: Option<melior::ir::BlockRef<'c, 'c>>,
    value: Option<Type<'c>>,
) -> TaskBody<'c> {
    TaskBody {
        tasks_exits: gen.tasks_exits.len(),
        tasks_leaves: gen.tasks_leaves.len(),
        after,
        value,
        fails: this.cancels_on_err.clone(),
    }
}

/// A task that runs in place, with a `return` or a `?` in it. Each exit, and the end of the
/// body, goes to the block after the task with the value.
fn lower_task_in_place_with_exits<'c>(
    this: &UnsafeBlockExpr,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let wants_value = this.ret.is_some() && gen.expected_type != Some(gen.none_ty);
    let value = match &this.value_ty {
        Some(ty) if wants_value => Some(gen.lower_type(ty)?),
        _ => None,
    };
    let after = block
        .parent_region()
        .expect("a block being lowered into always sits in a region")
        .append_block(melior::ir::Block::new(
            &value.iter().map(|&ty| (ty, gen.loc())).collect::<Vec<_>>(),
        ));
    gen.task_bodies
        .push(task_body(this, gen, Some(after), value));
    let lowered = lower_task_in_place_body(this, gen, block);
    gen.task_bodies.pop();
    lowered?;
    match value {
        Some(ty) => Ok((after.argument(0)?.into(), ty, after)),
        None => {
            let zero = constant_i32(gen, after, 0)?;
            Ok((zero, gen.i32_ty, after))
        }
    }
}

/// The statements and the last value of a task that runs in place. The last value leaves the
/// task as an exit does.
fn lower_task_in_place_body<'c>(
    this: &UnsafeBlockExpr,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(), LowerError> {
    let mut current = block;
    for stmt in &this.stmts {
        match gen.generate_statement(stmt, current)? {
            Some(b) => current = b,
            None => return Ok(()),
        }
    }
    let wants_value = gen.task_bodies.last().is_some_and(|t| t.value.is_some());
    let val = match &this.ret {
        Some(ret) => {
            let (val, _, cur) = gen.generate_block_value(ret, current)?;
            current = cur;
            wants_value.then_some(val)
        }
        None => None,
    };
    emit_task_exit(gen, current, val)
}

/// What an exit from a `tasks` block does after the block ends.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum TasksExitKind {
    Return,
    Break,
    Continue,
    /// The join of a task that failed leaves the block. The code after the block goes on.
    Leave,
}

/// A `tasks` block that runs on threads. An exit from it writes its number to `code` and leaves
/// the region. After the region, the code reads `code` and does what the exit does. It is 0 when
/// the region ends at its end. The flat code generator does the same.
pub(crate) struct TasksExits<'c> {
    /// `break_blocks.len()` at the block: a `break` of one of these loops leaves the block.
    loops: usize,
    /// A `memref<i32>`.
    code: Value<'c, 'c>,
    /// A slot for the value of a `return`, in a function that returns one.
    ret: Option<Value<'c, 'c>>,
    /// For a block that can fail: an `!llvm.ptr` slot for its value, and its type `Result<U, E>`.
    failure: Option<(Value<'c, 'c>, syntax::Type)>,
    /// `tasks_leaves.len()` at the block. A block that can fail and runs in place pushes there.
    leaves: usize,
    /// Each exit, in the order of their numbers, from 1.
    exits: Vec<TasksExitKind>,
}

/// For a `tasks` block with an exit, or with a task that can fail: `None` when the block must
/// run its tasks in place. Otherwise the type of the slot for the value of the block, if it has
/// one. A `return` from the block keeps a value of the function in a slot too.
fn region_value_slot<'c>(
    this: &UnsafeBlockExpr,
    gen: &mut MeliorGenerator<'c>,
) -> Option<ValueSlot<'c>> {
    if gen.in_spawn {
        return None;
    }
    let wants_value = this.ret.is_some() && gen.expected_type != Some(gen.none_ty);
    if !wants_value {
        // The value of a block that can fail is the first failure, so it always has one.
        return this.fails_as.is_none().then_some(ValueSlot::No);
    }
    let ty = this.fails_as.as_ref().or(this.value_ty.as_ref())?;
    Some(ValueSlot::Typed(gen.lower_type(ty).ok()?))
}

/// Where a `tasks` block that runs on threads keeps its value, when an exit can leave it.
pub(crate) enum ValueSlot<'c> {
    /// The block has no value.
    No,
    /// A slot of this type, made before the region. A failed join writes to it too.
    Typed(Type<'c>),
}

/// Whether a `return` (`loop_exit` false), or a `break` or `continue` of the innermost loop
/// (true), here leaves the region of a `tasks` block.
pub(crate) fn leaving_tasks(gen: &MeliorGenerator, loop_exit: bool) -> bool {
    gen.tasks_exits
        .last()
        .is_some_and(|t| !loop_exit || gen.break_blocks.len() <= t.loops)
}

fn constant_i32<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    value: i64,
) -> Result<Value<'c, 'c>, LowerError> {
    let op = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[gen.i32_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(gen.i32_ty, value).into(),
        )])
        .build()?;
    Ok(block.append_operation(op).result(0)?.into())
}

/// For the `Err` arm of a failed join: the value slot and the type `Result<U, E>` of the
/// innermost block that can fail, when that block runs on threads.
pub(crate) fn region_failure_slot<'c>(
    gen: &MeliorGenerator<'c>,
) -> Option<(Value<'c, 'c>, syntax::Type)> {
    gen.tasks_exits
        .last()
        .filter(|t| t.leaves == gen.tasks_leaves.len())
        .and_then(|t| t.failure.clone())
}

/// An `!llvm.ptr` slot for one value of type `ty`.
fn llvm_slot<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let one = block.append_operation(
        OperationBuilder::new("llvm.mlir.constant", gen.loc())
            .add_results(&[gen.i32_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(gen.i32_ty, 1).into(),
            )])
            .build()?,
    );
    let op = OperationBuilder::new("llvm.alloca", gen.loc())
        .add_operands(&[one.result(0)?.into()])
        .add_results(&[gen.ptr_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "elem_type"),
            TypeAttribute::new(ty).into(),
        )])
        .build()?;
    Ok(block.append_operation(op).result(0)?.into())
}

/// The slot for the value of a `tasks` block. A tensor goes in a `memref<memref<..>>` cell, as
/// on the flat code generator, so that the lowering can follow the buffer to its drop.
fn make_value_slot<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    if !gen.is_memref(&ty) {
        return llvm_slot(gen, block, ty);
    }
    let op = OperationBuilder::new("memref.alloca", gen.loc())
        .add_results(&[cell_of(ty)])
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
        )])
        .build()?;
    Ok(block.append_operation(op).result(0)?.into())
}

/// Stores `val`, of type `ty`, in a slot from `make_value_slot`.
fn store_to_value_slot<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    ty: Type<'c>,
    slot: Value<'c, 'c>,
) -> Result<(), LowerError> {
    if !gen.is_memref(&ty) {
        block.append_operation(
            OperationBuilder::new("llvm.store", gen.loc())
                .add_operands(&[val, slot])
                .build()?,
        );
        return Ok(());
    }
    // The cell has the type of the block. The value can have a shape with fewer known extents,
    // as a `memref<?xi64>` for a `Tensor<i64, [2]>`.
    let cell: melior::ir::r#type::MemRefType = slot.r#type().try_into()?;
    let want = melior::ir::r#type::ShapedTypeLike::element(&cell);
    let val = if val.r#type() == want {
        val
    } else {
        block
            .append_operation(
                OperationBuilder::new("memref.cast", gen.loc())
                    .add_operands(&[val])
                    .add_results(&[want])
                    .build()?,
            )
            .result(0)?
            .into()
    };
    block.append_operation(
        OperationBuilder::new("memref.store", gen.loc())
            .add_operands(&[val, slot])
            .build()?,
    );
    Ok(())
}

/// Loads the value of type `ty` from a slot from `make_value_slot`.
fn load_from_value_slot<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    slot: Value<'c, 'c>,
    ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let name = if gen.is_memref(&ty) {
        "memref.load"
    } else {
        "llvm.load"
    };
    Ok(block
        .append_operation(
            OperationBuilder::new(name, gen.loc())
                .add_operands(&[slot])
                .add_results(&[ty])
                .build()?,
        )
        .result(0)?
        .into())
}

/// Leaves the region of the innermost `tasks` block by the exit `kind`.
pub(crate) fn emit_tasks_exit<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    kind: TasksExitKind,
) -> Result<(), LowerError> {
    let t = gen
        .tasks_exits
        .last_mut()
        .expect("an exit leaves an open tasks block");
    t.exits.push(kind);
    let (slot, number) = (t.code, t.exits.len() as i64);
    let number = constant_i32(gen, block, number)?;
    block.append_operation(
        OperationBuilder::new("memref.store", gen.loc())
            .add_operands(&[number, slot])
            .build()?,
    );
    block.append_operation(OperationBuilder::new("vx.yield", gen.loc()).build()?);
    Ok(())
}

/// The function returns `val`. In the region of a `tasks` block, `val` waits in a slot until the
/// block ends.
pub(crate) fn emit_func_return<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    val: Option<Value<'c, 'c>>,
) -> Result<(), LowerError> {
    if !leaving_tasks(gen, false) {
        let ret = OperationBuilder::new("func.return", gen.loc())
            .add_operands(val.as_slice())
            .build()?;
        block.append_operation(ret);
        return Ok(());
    }
    let slot = gen.tasks_exits.last().and_then(|t| t.ret);
    match (val, slot) {
        (Some(val), Some(slot)) => {
            let val = match buffer_rank(val.r#type()) {
                Some(rank) => {
                    let ty = gen
                        .current_return_type
                        .expect("a function that returns a buffer");
                    tensor_into_field(gen, &block, val, val.r#type(), ty, rank)?
                }
                None => val,
            };
            block.append_operation(
                OperationBuilder::new("llvm.store", gen.loc())
                    .add_operands(&[val, slot])
                    .build()?,
            );
        }
        (None, _) => {}
        (Some(_), None) => panic!("a tasks block with a return of a value has a slot for it"),
    }
    emit_tasks_exit(gen, block, TasksExitKind::Return)
}

/// At the end of a task that can fail: when its value `val`, a `Result`, is an `Err`, call
/// `vx_task_failed`, which cancels the task's `tasks` block (F3).
fn cancel_on_err<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
    // `Result` declares `Ok` first and `Err` second.
    let cond = super::emit_variant_test(gen, &block, val, val.r#type(), 1)?;
    let region = block
        .parent_region()
        .expect("a block being lowered into always sits in a region");
    let failed_b = region.append_block(melior::ir::Block::new(&[]));
    let next_b = region.append_block(melior::ir::Block::new(&[]));
    block.append_operation(
        OperationBuilder::new("cf.cond_br", gen.loc())
            .add_operands(&[cond])
            .add_successors(&[&failed_b, &next_b])
            .add_attributes(&[(
                Identifier::new(gen.context, "operandSegmentSizes"),
                melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0]).into(),
            )])
            .build()?,
    );
    super::call_runtime_void(gen, failed_b, "vx_task_failed")?;
    failed_b.append_operation(
        OperationBuilder::new("cf.br", gen.loc())
            .add_successors(&[&next_b])
            .build()?,
    );
    Ok(next_b)
}

/// A `tasks` block that runs on threads, with the slots and the code after the region that its
/// exits need.
fn lower_tasks_block_with_exits<'c>(
    this: &UnsafeBlockExpr,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    value_slot: ValueSlot<'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let alloca = |gen: &MeliorGenerator<'c>, ty: Type<'c>| -> Result<Value<'c, 'c>, LowerError> {
        let op = OperationBuilder::new("memref.alloca", gen.loc())
            .add_results(&[cell_of(ty)])
            .build()?;
        Ok(block.append_operation(op).result(0)?.into())
    };
    let code = alloca(gen, gen.i32_ty)?;
    let zero = constant_i32(gen, block, 0)?;
    block.append_operation(
        OperationBuilder::new("memref.store", gen.loc())
            .add_operands(&[zero, code])
            .build()?,
    );
    // A buffer waits in the slot as its descriptor, as in a struct field. A function that
    // returns through the caller's buffer has written it already.
    let ret = match gen.current_return_type {
        Some(t) if t != gen.none_ty && gen.current_return_slot.is_none() => {
            let stored = buffer_rank(t).map_or(t, |rank| gen.tensor_descriptor_ty(rank));
            Some((llvm_slot(gen, block, stored)?, stored))
        }
        _ => None,
    };
    let value = match value_slot {
        ValueSlot::Typed(ty) => Some((make_value_slot(gen, block, ty)?, ty)),
        ValueSlot::No => None,
    };
    gen.tasks_exits.push(TasksExits {
        loops: gen.break_blocks.len(),
        code,
        ret: ret.map(|(slot, _)| slot),
        failure: this.fails_as.clone().and_then(|f| Some((value?.0, f))),
        leaves: gen.tasks_leaves.len(),
        exits: Vec::new(),
    });
    let lowered = lower_task_region(
        this,
        syntax::TaskBlockKind::Tasks,
        gen,
        block,
        value.map(|(slot, _)| slot),
    );
    let exits = gen.tasks_exits.pop().expect("pushed above").exits;
    let (mut val, mut ty, mut block) = lowered?;
    // The tasks ended. Each exit that left the region goes on here.
    for (i, kind) in exits.into_iter().enumerate() {
        let taken = block.append_operation(
            OperationBuilder::new("memref.load", gen.loc())
                .add_operands(&[code])
                .add_results(&[gen.i32_ty])
                .build()?,
        );
        let number = constant_i32(gen, block, i as i64 + 1)?;
        let cond = block.append_operation(
            OperationBuilder::new("arith.cmpi", gen.loc())
                .add_operands(&[taken.result(0)?.into(), number])
                .add_attributes(&[(
                    Identifier::new(gen.context, "predicate"),
                    IntegerAttribute::new(gen.i64_ty, 0).into(),
                )])
                .add_results(&[gen.i1_ty])
                .build()?,
        );
        let region = block
            .parent_region()
            .expect("a block being lowered into always sits in a region");
        let exit_b = region.append_block(melior::ir::Block::new(&[]));
        let next_b = region.append_block(melior::ir::Block::new(&[]));
        block.append_operation(
            OperationBuilder::new("cf.cond_br", gen.loc())
                .add_operands(&[cond.result(0)?.into()])
                .add_successors(&[&exit_b, &next_b])
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0])
                        .into(),
                )])
                .build()?,
        );
        match kind {
            TasksExitKind::Return => {
                let v = match ret {
                    Some((slot, stored)) => {
                        let loaded = exit_b
                            .append_operation(
                                OperationBuilder::new("llvm.load", gen.loc())
                                    .add_operands(&[slot])
                                    .add_results(&[stored])
                                    .build()?,
                            )
                            .result(0)?
                            .into();
                        let ty = gen.current_return_type.expect("a slot");
                        Some(tensor_from_field(gen, &exit_b, loaded, stored, ty, false)?.0)
                    }
                    None => None,
                };
                emit_func_return(gen, exit_b, v)?;
            }
            // The failure is in the value slot, and the code after the block reads it.
            TasksExitKind::Leave => {
                exit_b.append_operation(
                    OperationBuilder::new("cf.br", gen.loc())
                        .add_successors(&[&next_b])
                        .build()?,
                );
            }
            TasksExitKind::Break | TasksExitKind::Continue => {
                if leaving_tasks(gen, true) {
                    emit_tasks_exit(gen, exit_b, kind)?;
                } else {
                    let targets = match kind {
                        TasksExitKind::Break => &gen.break_blocks,
                        _ => &gen.continue_blocks,
                    };
                    let target: &melior::ir::Block<'c> =
                        unsafe { &**targets.last().expect("an exit of a loop is in a loop") };
                    exit_b.append_operation(
                        OperationBuilder::new("cf.br", gen.loc())
                            .add_successors(&[target])
                            .build()?,
                    );
                }
            }
        }
        block = next_b;
    }
    if let Some((slot, slot_ty)) = value {
        val = load_from_value_slot(gen, block, slot, slot_ty)?;
        ty = slot_ty;
    }
    Ok((val, ty, block))
}

/// Whether `stmts` hold a `return`, or a `break` or `continue` that is not in a loop of their
/// own (`in_loop`). A task body and a closure are not part of the block, so the walk skips them.
fn leaves_the_block(stmts: &[syntax::Statement], in_loop: bool) -> bool {
    use syntax::Statement as S;
    stmts.iter().any(|s| match s {
        S::Return(_) => true,
        // A `?` that leaves the task or the `tasks` block.
        S::Break(b) if b.tasks_value.is_some() => true,
        S::Break(_) | S::Continue(_) => !in_loop,
        S::Loop(l) => leaves_the_block(&l.body, true),
        S::ForLoop(l) => expr_leaves(&l.iterable, in_loop) || leaves_the_block(&l.body, true),
        S::LetDecl(l) => expr_leaves(&l.expr, in_loop),
        S::ExprStmt(e) => expr_leaves(&e.expr, in_loop),
        S::Assign(a) => expr_leaves(&a.lhs, in_loop) || expr_leaves(&a.rhs, in_loop),
        S::CompoundAssign(a) => expr_leaves(&a.lhs, in_loop) || expr_leaves(&a.rhs, in_loop),
        S::Assert(a) => expr_leaves(&a.expr, in_loop),
        S::MacroCall(_) | S::Drop(_) | S::Error(_) => false,
    })
}

/// [`leaves_the_block`] for one expression.
fn expr_leaves(e: &Expr, in_loop: bool) -> bool {
    let any = |es: &[Expr]| es.iter().any(|e| expr_leaves(e, in_loop));
    let block = |stmts: &[syntax::Statement], ret: &Option<Box<Expr>>| {
        leaves_the_block(stmts, in_loop) || ret.as_deref().is_some_and(|r| expr_leaves(r, in_loop))
    };
    match e {
        // A task body: a `return` in it ends only the task.
        Expr::UnsafeBlock(u) if u.task == Some(syntax::TaskBlockKind::Spawn) => false,
        Expr::SpawnOn(_) | Expr::Closure(_) => false,
        // A `return` in an inner `tasks` block leaves this one too.
        Expr::UnsafeBlock(u) => block(&u.stmts, &u.ret),
        Expr::TaskBlock(b) => b.kind != syntax::TaskBlockKind::Spawn && block(&b.stmts, &b.ret),
        Expr::ComptimeBlock(b) => block(&b.stmts, &b.ret),
        Expr::If(i) => {
            expr_leaves(&i.cond, in_loop)
                || leaves_the_block(&i.then_block, in_loop)
                || i.else_block
                    .as_deref()
                    .is_some_and(|b| leaves_the_block(b, in_loop))
        }
        Expr::Match(m) => {
            expr_leaves(&m.expr, in_loop)
                || m.arms.iter().any(|a| leaves_the_block(&a.body, in_loop))
        }
        Expr::Identifier(_)
        | Expr::Number(_)
        | Expr::StringLiteral(_)
        | Expr::TransferPredicate(_)
        | Expr::MemorySpace(_)
        | Expr::Topology(_)
        | Expr::MacroCall(_)
        | Expr::SizeOf(_)
        | Expr::InlineMlir(_) => false,
        Expr::EnumVariant(v) => v.payload.as_deref().is_some_and(any),
        Expr::Transfer(t) => expr_leaves(&t.expr, in_loop),
        Expr::FunctionCall(c) => any(&c.args),
        Expr::IndirectCall(c) => expr_leaves(&c.callee, in_loop) || any(&c.args),
        Expr::Array(a) => any(&a.elements),
        Expr::MemberAccess(m) => expr_leaves(&m.base, in_loop),
        Expr::IndexAccess(i) => expr_leaves(&i.base, in_loop) || expr_leaves(&i.index, in_loop),
        Expr::MethodCall(m) => expr_leaves(&m.base, in_loop) || any(&m.args),
        Expr::BinaryOp(b) => expr_leaves(&b.lhs, in_loop) || expr_leaves(&b.rhs, in_loop),
        Expr::RelationalOp(r) => expr_leaves(&r.lhs, in_loop) || expr_leaves(&r.rhs, in_loop),
        Expr::LogicalOp(l) => expr_leaves(&l.lhs, in_loop) || expr_leaves(&l.rhs, in_loop),
        Expr::UnaryOp(u) => expr_leaves(&u.expr, in_loop),
        Expr::Borrow(b) => expr_leaves(&b.expr, in_loop),
        Expr::Dereference(d) => expr_leaves(&d.expr, in_loop),
        Expr::StructInit(s) => s.fields.iter().any(|(_, e)| expr_leaves(e, in_loop)),
        Expr::Range(r) => expr_leaves(&r.start, in_loop) || expr_leaves(&r.end, in_loop),
        Expr::Grad(g) => any(&g.args),
        Expr::Vjp(v) => any(&v.args) || expr_leaves(&v.cotangent, in_loop),
        Expr::Jvp(j) => any(&j.args) || expr_leaves(&j.tangent, in_loop),
        Expr::VecMacro(v) => any(&v.elements),
        Expr::AsCast(c) => expr_leaves(&c.expr, in_loop),
        Expr::Print(p) => any(&p.args),
        Expr::Println(p) => any(&p.args),
    }
}

/// `value_slot`: the region stores its last value there and yields nothing.
fn lower_task_region<'c>(
    this: &UnsafeBlockExpr,
    kind: syntax::TaskBlockKind,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    value_slot: Option<Value<'c, 'c>>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let location = gen.loc();
    let wants_value = this.ret.is_some() && gen.expected_type != Some(gen.none_ty);
    let region = melior::ir::Region::new();
    let mut body = region.append_block(melior::ir::Block::new(&[]));
    let mut reached_end = true;
    let task = kind == syntax::TaskBlockKind::Spawn;
    let mut task_value = match &this.value_ty {
        Some(ty) if task && wants_value && value_slot.is_none() => Some(gen.lower_type(ty)?),
        _ => None,
    };
    // A reference to a tensor is a cell that holds the tensor's descriptor. A cell on the task's
    // stack is gone once the task ends, so the task gives the descriptor, as a function does, and
    // the code after the `spawn` puts it in a cell of its own.
    let reference_cell = task_value.filter(|_| {
        this.value_ty
            .as_ref()
            .is_some_and(|ty| crate::codegen::flat::borrowed_tensor_memref(ty).is_some())
    });
    if let Some(cell_ty) = reference_cell {
        task_value = Some(gen.reference_result_ty(cell_ty));
    }
    // `&s.b` of a struct that is a value, not in memory, points at a copy of the field on the
    // task's stack. So a task that gives `&n`, a shared reference to a number, gives the number,
    // and the code after the `spawn` puts it in a slot of its own. Nothing can write the number
    // while the reference lives, so the copy has its value. `&mut n` keeps its address.
    let number_slot = match &this.value_ty {
        Some(syntax::Type::Borrow {
            inner,
            is_mut: false,
            ..
        }) if task_value.is_some() && matches!(**inner, syntax::Type::Scalar(_)) => {
            Some((task_value.expect("matched above"), gen.lower_type(inner)?))
        }
        _ => None,
    };
    if let Some((_, number_ty)) = number_slot {
        task_value = Some(number_ty);
    }
    if task {
        gen.task_bodies.push(task_body(this, gen, None, task_value));
    }
    for stmt in &this.stmts {
        let lowered = gen.generate_statement(stmt, body);
        if task && lowered.is_err() {
            gen.task_bodies.pop();
        }
        match lowered? {
            Some(b) => body = b,
            None => {
                // The region still needs a last block that yields.
                body = super::dead_continuation(body);
                reached_end = false;
                break;
            }
        }
    }
    // A `return` or a `?` in the last value, as in its last `if`, leaves the task too.
    let last = this.ret.as_ref().filter(|_| reached_end).map(|ret_expr| {
        let waiting = std::mem::take(&mut gen.queued_drops);
        let lowered = gen.generate_expr(ret_expr, body);
        gen.queued_drops.extend(waiting);
        lowered
    });
    if task {
        gen.task_bodies.pop();
    }
    let mut result_types = Vec::new();
    let mut yielded = Vec::new();
    {
        if let Some(lowered) = last {
            let (val, ty, cur) = lowered?;
            body = gen.run_queued_drops(cur)?;
            if this.cancels_on_err.is_some() && wants_value {
                body = cancel_on_err(gen, body, val)?;
            }
            if let Some(slot) = value_slot {
                store_to_value_slot(gen, body, val, ty, slot)?;
            } else if let (true, Some(given_ty)) = (
                reference_cell.is_some() || number_slot.is_some(),
                task_value,
            ) {
                result_types.push(given_ty);
                yielded.push(value_a_task_gives(gen, &body, val, ty, given_ty)?);
            } else if wants_value {
                result_types.push(ty);
                yielded.push(val);
            }
        } else if let Some(ty) = task_value {
            // Each way out of the task is an exit, which yields the value. The last block is
            // never reached, and it yields a zero of the same type.
            let zero = body.append_operation(
                OperationBuilder::new("llvm.mlir.zero", location)
                    .add_results(&[ty])
                    .build()?,
            );
            result_types.push(ty);
            yielded.push(zero.result(0)?.into());
        }
        body.append_operation(
            OperationBuilder::new("vx.yield", location)
                .add_operands(&yielded)
                .build()?,
        );
    }
    let topology = match kind {
        syntax::TaskBlockKind::Tasks => crate::arch::TASKS_BLOCK_DISPATCH_ID,
        syntax::TaskBlockKind::Spawn => crate::arch::TASK_DISPATCH_ID,
    };
    let mut attributes = vec![(
        Identifier::new(gen.context, "topology"),
        IntegerAttribute::new(gen.i32_ty, topology as i64).into(),
    )];
    // The line of a task's `spawn`, which an abort in the task prints.
    if kind == syntax::TaskBlockKind::Spawn {
        let i64_ty = melior::ir::r#type::IntegerType::new(gen.context, 64).into();
        attributes.push((
            Identifier::new(gen.context, "vx.line"),
            IntegerAttribute::new(i64_ty, this.span.line as i64).into(),
        ));
        if let Some(file) = &gen.function_file {
            attributes.push((
                Identifier::new(gen.context, "vx.file"),
                melior::ir::attribute::StringAttribute::new(gen.context, file).into(),
            ));
        }
    }
    let spawn = block.append_operation(
        OperationBuilder::new("vx.spawn", location)
            .add_attributes(&attributes)
            .add_regions([region])
            .add_results(&result_types)
            .build()?,
    );
    if let (Some(cell_ty), Some(&desc_ty)) = (reference_cell, result_types.first()) {
        // The only use of the task's value, so the lowering makes the cell before the task, and
        // the task stores into it.
        let cell = tensor_in_a_slot(gen, &block, spawn.result(0)?.into(), desc_ty, cell_ty)?;
        return Ok((cell, cell_ty, block));
    }
    if let (Some((ptr_ty, _)), Some(&number_ty)) = (number_slot, result_types.first()) {
        // The same for the slot of the number.
        let slot = make_value_slot(gen, block, number_ty)?;
        store_to_value_slot(gen, block, spawn.result(0)?.into(), number_ty, slot)?;
        return Ok((slot, ptr_ty, block));
    }
    if let Some(&ty) = result_types.first() {
        return Ok((spawn.result(0)?.into(), ty, block));
    }
    let zero = block.append_operation(
        OperationBuilder::new("arith.constant", location)
            .add_results(&[gen.i32_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(gen.i32_ty, 0).into(),
            )])
            .build()?,
    );
    Ok((zero.result(0)?.into(), gen.i32_ty, block))
}

fn lower_unsafe_block<'c>(
    this: &UnsafeBlockExpr,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    if let Some(fails_as) = &this.fails_as {
        return lower_failing_tasks_block(this, fails_as, gen, block);
    }
    let mut current_block = block;
    for stmt in &this.stmts {
        if let Some(b) = gen.generate_statement(stmt, current_block)? {
            current_block = b;
        } else {
            // Block was terminated (e.g., by break/continue/return). The
            // tail expression and the placeholder below still have to be
            // emitted somewhere, and it cannot be after that terminator.
            current_block = super::dead_continuation(current_block);
            break;
        }
    }
    if let Some(ret_expr) = &this.ret {
        gen.generate_block_value(ret_expr, current_block)
    } else {
        // Return an i32 0 or something empty if no return type is expected.
        let i32_ty = gen.i32_ty;
        let zero_attr = IntegerAttribute::new(i32_ty, 0).into();
        let zero_op = OperationBuilder::new("arith.constant", gen.loc())
            .add_results(&[i32_ty])
            .add_attributes(&[(Identifier::new(gen.context, "value"), zero_attr)])
            .build()?;
        let zero_val = current_block.append_operation(zero_op).result(0)?.into();
        Ok((zero_val, i32_ty, current_block))
    }
}

/// A `tasks` block that can fail. Its last value, and the failure of a join that leaves it,
/// both go to the block after it, which takes the value of the block. Its tasks run one after
/// another, so nothing waits.
fn lower_failing_tasks_block<'c>(
    this: &UnsafeBlockExpr,
    fails_as: &syntax::Type,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let ty = gen.lower_type(fails_as)?;
    let after = block
        .parent_region()
        .expect("a block being lowered into always sits in a region")
        .append_block(melior::ir::Block::new(&[(ty, gen.loc())]));
    gen.tasks_leaves
        .push((&*after as *const _, fails_as.clone()));
    // A check of the block again, before this code generator, moves a value that nothing uses
    // into the last statement, with no `;`. It is still the value of the block.
    let (stmts, ret) = match (this.ret.as_deref(), this.stmts.split_last()) {
        (None, Some((Statement::ExprStmt(last), rest))) if !last.has_semi => {
            (rest, Some(&last.expr))
        }
        (ret, _) => (&this.stmts[..], ret),
    };
    let mut current_block = block;
    let mut reached_end = true;
    for stmt in stmts {
        match gen.generate_statement(stmt, current_block)? {
            Some(b) => current_block = b,
            None => {
                reached_end = false;
                break;
            }
        }
    }
    if let (true, Some(ret_expr)) = (reached_end, ret) {
        let (val, _, cur) = gen.generate_block_value(ret_expr, current_block)?;
        cur.append_operation(
            OperationBuilder::new("cf.br", gen.loc())
                .add_operands(&[val])
                .add_successors(&[&*after])
                .build()?,
        );
    }
    gen.tasks_leaves.pop();
    let value = after.argument(0)?.into();
    Ok((value, ty, after))
}

impl<'c> LowerToMelior<'c> for MemberAccessExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let MemberAccessExpr {
            base,
            member,
            struct_ty,
            span: _,
        } = self;
        // The field of a reference is in the value that it points to. As a place, a `let mut`
        // reference would give its own stack slot, and a field that holds a reference would give
        // its own address in the struct. So the value of the reference is lowered instead.
        let prev_lvalue = gen.is_lvalue_context;
        let base_is_a_reference = match &**base {
            Expr::Identifier(id) => holds_a_reference(gen, gen.local_of(id)),
            Expr::MemberAccess(_) => matches!(
                gen.infer_ast_type(base),
                Some(
                    syntax::Type::Pointer(..) | syntax::Type::Borrow { .. } | syntax::Type::Ref(..)
                )
            ),
            _ => false,
        };
        if base_is_a_reference {
            gen.is_lvalue_context = false;
        }
        let lowered = gen.generate_expr(base, block);
        gen.is_lvalue_context = prev_lvalue;
        let (base_val, base_ty, block) = lowered?;
        // With no type from the checker, the LLVM struct type of the base names the struct.
        let struct_ty = struct_ty.clone().or_else(|| {
            crate::codegen::generator::llvm_struct_name(base_ty)
                .map(|name| syntax::Type::Struct(name.into(), None))
        });

        let is_ptr = base_ty.is_llvm_pointer_type();

        if let Some((base_name, args)) =
            struct_ty.as_ref().and_then(syntax::Type::nominal_with_args)
        {
            let base_name = base_name.to_string();
            let mapping = gen
                .structs
                .get(base_name.as_str())
                .map_or_else(Default::default, |decl| {
                    crate::codegen::lower::stmt::generic_arg_mapping(args, &decl.generics)
                });

            if let Some(struct_decl) = gen.structs.get(base_name.as_str()).cloned() {
                if let Some(field_idx) = struct_decl.fields.iter().position(|(n, _)| n == member) {
                    let sub_ty = struct_decl.fields[field_idx].1.substitute(&mapping);
                    let field_ty = gen.lower_type(&sub_ty)?;

                    if is_ptr {
                        let ptr_ty = gen.ptr_ty;
                        let struct_llvm_ty = crate::codegen::lower::stmt::struct_instance_ty(
                            gen,
                            &base_name.as_str().into(),
                            &struct_decl,
                            &mapping,
                        )?;

                        let gep_op = OperationBuilder::new("llvm.getelementptr", gen.loc())
                            .add_operands(&[base_val])
                            .add_attributes(&[
                                (
                                    Identifier::new(gen.context, "rawConstantIndices"),
                                    DenseI32ArrayAttribute::new(
                                        gen.context,
                                        &[0, field_idx as i32],
                                    )
                                    .into(),
                                ),
                                (
                                    Identifier::new(gen.context, "elem_type"),
                                    TypeAttribute::new(struct_llvm_ty).into(),
                                ),
                            ])
                            .add_results(&[ptr_ty])
                            .build()
                            .unwrap();
                        let gep_ref = block.append_operation(gep_op);
                        let field_ptr = gep_ref.result(0)?.into();

                        if gen.is_lvalue_context {
                            return Ok((field_ptr, ptr_ty, block));
                        }

                        let stored_ty = field_storage_ty(gen, &sub_ty, field_ty)?;
                        let load_op = OperationBuilder::new("llvm.load", gen.loc())
                            .add_operands(&[field_ptr])
                            .add_results(&[stored_ty])
                            .build()
                            .unwrap();
                        let load_ref = block.append_operation(load_op);
                        let loaded = load_ref.result(0)?.into();
                        let takes = closure_moves_field(base_name.as_str(), &sub_ty);
                        let (val, val_ty) =
                            tensor_from_field(gen, &block, loaded, stored_ty, field_ty, takes)?;
                        return Ok((val, val_ty, block));
                    } else {
                        let pos_attr = melior::ir::attribute::DenseI64ArrayAttribute::new(
                            gen.context,
                            &[field_idx as i64],
                        );

                        let stored_ty = field_storage_ty(gen, &sub_ty, field_ty)?;
                        let ext_op = OperationBuilder::new("llvm.extractvalue", gen.loc())
                            .add_operands(&[base_val])
                            .add_attributes(&[(
                                Identifier::new(gen.context, "position"),
                                pos_attr.into(),
                            )])
                            .add_results(&[stored_ty])
                            .build()
                            .unwrap();
                        let ext_ref = block.append_operation(ext_op);
                        let extracted = ext_ref.result(0)?.into();
                        let (val, val_ty) =
                            tensor_from_field(gen, &block, extracted, stored_ty, field_ty, false)?;
                        return Ok((val, val_ty, block));
                    }
                }
            }
        }
        panic!(
            "no field `{member}` in the struct type {struct_ty:?}, with the MLIR type {base_ty}"
        );
    }
}

/// Lower a tensor initializer list (`Tensor<T>([[..],[..]])`): allocate a buffer of the shape
/// inferred from the nesting and store each constant element in row-major order. The buffer keeps
/// the dynamic `memref<?x..xT>` type (with constant sizes) that the rest of codegen expects.
fn lower_tensor_initializer<'c>(
    gen: &mut MeliorGenerator<'c>,
    elem_ty: Option<Type<'c>>,
    shape: &[usize],
    arr: &ArrayExpr,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let index_ty = Type::index(gen.context);
    let rank = shape.len();

    // With no written element type, the first value gives it, so it is lowered first.
    let values = arr.initializer_values();
    let mut cur = block;
    let mut first = None;
    let elem_ty = match elem_ty {
        Some(t) => t,
        None => {
            let leaf = values.first().ok_or_else(|| {
                LowerError::from("a nested array literal with no values".to_string())
            })?;
            let (v, vty, nb) = gen.generate_expr(leaf, cur)?;
            cur = nb;
            first = Some((v, vty));
            vty
        }
    };

    let a_const = |gen: &mut MeliorGenerator<'c>, b: melior::ir::BlockRef<'c, 'c>, n: usize| {
        let op = OperationBuilder::new("arith.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(index_ty, n as i64).into(),
            )])
            .add_results(&[index_ty])
            .build()?;
        Ok::<Value, LowerError>(b.append_operation(op).result(0)?.into())
    };

    // A dynamic `memref<?x..xT>` sized by constants -- matches how plain `Tensor<T>([n, m])`
    // buffers are typed, so transfers / slices downstream are unaffected.
    let block = cur;
    let tensor_ty = dynamic_memref(elem_ty, rank);
    let mut size_vals = Vec::with_capacity(rank);
    for &d in shape {
        size_vals.push(a_const(gen, block, d)?);
    }
    let alloc_op = OperationBuilder::new("memref.alloc", gen.loc())
        .add_operands(&size_vals)
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[size_vals.len() as i32, 0]).into(),
        )])
        .add_results(&[tensor_ty])
        .build()?;
    let buf: Value = block.append_operation(alloc_op).result(0)?.into();

    for (flat, val_expr) in values.iter().enumerate() {
        let (v, vty) = match first.take() {
            Some(lowered) => lowered,
            None => {
                let (v, vty, nb) = gen.generate_expr(val_expr, cur)?;
                cur = nb;
                (v, vty)
            }
        };
        let v = gen.coerce_type(&cur, v, vty, elem_ty)?;
        // Row-major flat index -> per-dimension coordinates.
        let mut rem = flat;
        let mut coords = vec![0usize; rank];
        for dim in (0..rank).rev() {
            coords[dim] = rem % shape[dim];
            rem /= shape[dim];
        }
        let mut store = OperationBuilder::new("memref.store", gen.loc()).add_operands(&[v, buf]);
        let idx_vals: Vec<Value> = coords
            .iter()
            .map(|&c| a_const(gen, cur, c))
            .collect::<Result<_, _>>()?;
        for iv in &idx_vals {
            store = store.add_operands(std::slice::from_ref(iv));
        }
        cur.append_operation(store.build()?);
    }
    Ok((buf, tensor_ty, cur))
}

/// Static length D of a rank-1 f32, f16 or bf16 slice value. Matches a `vector<Dxf32>` or a
/// rank-1 `memref<Dxf32, ...>` (the S1 row view). Returns `None` for scalars, dynamic dims, and
/// higher-rank memrefs (which are not slice operands).
fn slice_vec_len(ty: Type<'_>) -> Option<u64> {
    let (d, elem) = rank1_shape(ty)?;
    (elem.is_f32() || is_half(elem)).then_some(d)
}

/// Whether a type is a 16-bit float type (`f16` or `bf16`).
fn is_half(ty: Type<'_>) -> bool {
    ty.is_f16() || ty.is_bf16()
}

/// A vector type. Melior has no wrapper for it, and this one gives it the methods of a shaped
/// type: its rank, its dimensions and its element type.
#[derive(Clone, Copy)]
pub(super) struct VectorType<'c>(pub(super) Type<'c>);

impl<'c> TypeLike<'c> for VectorType<'c> {
    fn to_raw(&self) -> mlir_sys::MlirType {
        self.0.to_raw()
    }
}

impl<'c> ShapedTypeLike<'c> for VectorType<'c> {}

/// The length and element type of a vector or memref of rank 1 with a static length.
fn rank1_shape(ty: Type<'_>) -> Option<(u64, Type<'_>)> {
    fn of<'c>(t: &impl ShapedTypeLike<'c>) -> Option<(u64, Type<'c>)> {
        match (t.rank(), t.dim_size(0)) {
            (1, Ok(DimSize::Static(d))) => Some((d, t.element())),
            _ => None,
        }
    }
    if ty.is_vector() {
        of(&VectorType(ty))
    } else {
        of(&MemRefType::try_from(ty).ok()?)
    }
}

/// Emit `linalg.fill(0)` over an existing buffer.
///
/// The zero a `Tensor<T, [..]>::new()` arrives holding, and the beta = 0 a GEMM starts from. One
/// emission, so the two cannot come to disagree about what zero is for an element type.
pub(super) fn emit_zero_fill<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    dst_val: Value<'c, 'c>,
    el_ty: Type<'c>,
) -> Result<(), LowerError> {
    let is_float = el_ty.is_float();

    let zero_attr: melior::ir::Attribute = if is_float {
        FloatAttribute::new(gen.context, el_ty, 0.0).into()
    } else {
        IntegerAttribute::new(el_ty, 0).into()
    };
    let zero_op = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[el_ty])
        .add_attributes(&[(Identifier::new(gen.context, "value"), zero_attr)])
        .build()?;
    let zero_val: Value = block.append_operation(zero_op).result(0)?.into();
    emit_value_fill(gen, block, dst_val, zero_val, el_ty)
}

/// Emit `linalg.fill(v)` over a whole buffer.
///
/// `::new()` fills with a zero it makes itself; `::fill(v)` fills with a value the caller already
/// lowered. One fill either way, so a tensor gets its contents one way.
pub(super) fn emit_value_fill<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    dst_val: Value<'c, 'c>,
    fill_val: Value<'c, 'c>,
    el_ty: Type<'c>,
) -> Result<(), LowerError> {
    let zero_val = fill_val;

    // linalg.fill: one block argument (the value), yielded straight out.
    let region_fill = Region::new();
    let block_fill = melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc())]);
    let yield_fill = OperationBuilder::new("linalg.yield", gen.loc())
        .add_operands(&[block_fill
            .argument(0)
            .map_err(|_| LowerError::from("Missing fill block argument".to_string()))?
            .into()])
        .build()?;
    block_fill.append_operation(yield_fill);
    region_fill.append_block(block_fill);

    let fill_op = OperationBuilder::new("linalg.fill", gen.loc())
        .add_operands(&[zero_val, dst_val])
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[1, 1]).into(),
        )])
        .add_regions([region_fill])
        .build()?;
    block.append_operation(fill_op);
    Ok(())
}

/// Generate the fill value with the type of one tensor element.
fn lower_fill_value<'c>(
    gen: &mut MeliorGenerator<'c>,
    value: &Expr,
    block: melior::ir::BlockRef<'c, 'c>,
    elem_ty: Type<'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    gen.generate_expr_with_expected_type(value, block, Some(elem_ty))
}

/// Emit `linalg.fill(0)` then `linalg.matmul` into an existing buffer.
///
/// The pair is what a GEMM with beta = 0 is, and it is the shape `kernelKindOf`
/// recognises when deciding whether an outlined region can be handed to a
/// vendor kernel (#325). `dst` is written in place, so no result is produced
/// and nothing is allocated.
pub(super) fn emit_matmul_into<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    lhs_val: Value<'c, 'c>,
    rhs_val: Value<'c, 'c>,
    dst_val: Value<'c, 'c>,
    el_ty: Type<'c>,
) -> Result<(), LowerError> {
    let is_float = el_ty.is_float();

    emit_zero_fill(gen, block, dst_val, el_ty)?;

    // linalg.matmul: acc = acc + lhs * rhs, per element.
    let region_matmul = Region::new();
    let block_matmul =
        melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc()), (el_ty, gen.loc())]);
    let arg = |i: usize| -> Result<Value<'c, 'c>, LowerError> {
        Ok(block_matmul
            .argument(i)
            .map_err(|_| LowerError::from(format!("Missing matmul block argument {i}")))?
            .into())
    };
    let (mul_name, add_name) = if is_float {
        ("arith.mulf", "arith.addf")
    } else {
        ("arith.muli", "arith.addi")
    };
    let mul_op = OperationBuilder::new(mul_name, gen.loc())
        .add_operands(&[arg(0)?, arg(1)?])
        .add_results(&[el_ty])
        .build()?;
    let mul_val: Value = block_matmul.append_operation(mul_op).result(0)?.into();
    let add_op = OperationBuilder::new(add_name, gen.loc())
        .add_operands(&[arg(2)?, mul_val])
        .add_results(&[el_ty])
        .build()?;
    let add_val: Value = block_matmul.append_operation(add_op).result(0)?.into();
    let yield_matmul = OperationBuilder::new("linalg.yield", gen.loc())
        .add_operands(&[add_val])
        .build()?;
    block_matmul.append_operation(yield_matmul);
    region_matmul.append_block(block_matmul);

    let matmul_op = OperationBuilder::new("linalg.matmul", gen.loc())
        .add_operands(&[lhs_val, rhs_val, dst_val])
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[2, 1]).into(),
        )])
        .add_regions([region_matmul])
        .build()?;
    block.append_operation(matmul_op);
    Ok(())
}

/// Lower `matmul_into(&mut dst, &a, &b)`: a matmul that fills a buffer it was
/// given rather than allocating one.
///
/// `dst = &a @ &b` cannot express this. The assignment rebinds `dst` to a fresh
/// allocation, so a view over a caller's buffer is left untouched -- which is
/// exactly what a model's `matmul(xout, x, w, ...)` needs to do. It also
/// allocates a result per call, and a decoder does several matmuls per layer per
/// token.
///
/// This is also the only producer of `outkind=buffer`, which the dispatch
/// decoder and both backends have implemented and never seen.
fn lower_matmul_into<'c>(
    gen: &mut MeliorGenerator<'c>,
    args: &[Expr],
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    if args.len() != 3 {
        return Err(LowerError::from(
            "matmul_into expects (dst, a, b)".to_string(),
        ));
    }

    let (dst_val, mut dst_ty, block) = gen.generate_expr(&args[0], block)?;
    let (lhs_val, mut lhs_ty, block) = gen.generate_expr(&args[1], block)?;
    let (rhs_val, mut rhs_ty, block) = gen.generate_expr(&args[2], block)?;

    // Each operand may be a borrow, which is the address of the slot holding
    // the descriptor rather than the descriptor itself.
    let dst_val = load_tensor_slot(gen, &block, dst_val, &mut dst_ty)?;
    let lhs_val = load_tensor_slot(gen, &block, lhs_val, &mut lhs_ty)?;
    let rhs_val = load_tensor_slot(gen, &block, rhs_val, &mut rhs_ty)?;

    let el_ty = shaped_element(dst_ty)
        .filter(|_| is_any_memref(dst_ty))
        .ok_or_else(|| LowerError::from(format!("matmul_into: not a memref: {dst_ty}")))?;

    emit_matmul_into(gen, &block, lhs_val, rhs_val, dst_val, el_ty)?;

    // Writes in place, so there is no value to hand back. The unit stand-in
    // matches what other void builtins return here.
    let zero_op = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[gen.i32_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(gen.i32_ty, 0).into(),
        )])
        .build()?;
    let unit: Value = block.append_operation(zero_op).result(0)?.into();
    Ok((unit, gen.i32_ty, block))
}

/// Lower `tensor_view_1d(ptr, len)` or `tensor_view_2d(ptr, rows, cols)` to a memref
/// descriptor of rank `rank` built over `ptr`, with no allocation and no copy (#336).
///
/// The descriptor MLIR passes for a ranked memref is
/// `{allocated, aligned, offset, sizes[rank], strides[rank]}`, so a view is
/// that struct with both pointers aimed at the caller's storage, a zero offset,
/// the given extents, and row-major strides. `unrealized_conversion_cast` is
/// how a built descriptor re-enters memref-typed IR; it is the same
/// materialization the memref-to-LLVM conversion uses.
///
/// The element type is the type argument if there is one, else the pointer's element, else
/// f32. Nothing here checks that the extents describe the memory truthfully -- that
/// is the caller's claim, which is why the surface form requires `unsafe`.
fn lower_tensor_view<'c>(
    gen: &mut MeliorGenerator<'c>,
    args: &[Expr],
    rank: usize,
    type_args: Option<&[syntax::Type]>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    assert!(rank == 1 || rank == 2, "a tensor view has rank 1 or 2");
    if args.len() != rank + 1 {
        return Err(LowerError::from(format!(
            "a tensor view of rank {rank} expects a pointer and {rank} extents"
        )));
    }

    let elem = match type_args {
        Some(tys) if !tys.is_empty() => gen.lower_type(&tys[0])?,
        _ => match gen.infer_ast_type(&args[0]) {
            Some(syntax::Type::Pointer(inner, _, _))
                if matches!(*inner, syntax::Type::Scalar(_)) =>
            {
                gen.lower_type(&inner)?
            }
            _ => gen.f32_ty,
        },
    };

    let (ptr_val, _ptr_ty, mut block) = gen.generate_expr(&args[0], block)?;

    let i64_ty = gen.i64_ty;
    let mut dims: Vec<Value<'c, 'c>> = Vec::with_capacity(rank);
    for a in &args[1..rank + 1] {
        let (v, t, b) = gen.generate_expr(a, block)?;
        block = b;
        if t == i64_ty {
            dims.push(v);
            continue;
        }
        let ext = OperationBuilder::new("arith.extsi", gen.loc())
            .add_operands(&[v])
            .add_results(&[i64_ty])
            .build()?;
        dims.push(block.append_operation(ext).result(0)?.into());
    }

    let const_i64 = |gen: &mut MeliorGenerator<'c>,
                     n: i64,
                     b: &melior::ir::BlockRef<'c, 'c>|
     -> Result<Value<'c, 'c>, LowerError> {
        let op = OperationBuilder::new("arith.constant", gen.loc())
            .add_results(&[i64_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(i64_ty, n).into(),
            )])
            .build()?;
        Ok(b.append_operation(op).result(0)?.into())
    };
    let zero = const_i64(gen, 0, &block)?;
    let one = const_i64(gen, 1, &block)?;

    let desc_ty = gen.tensor_descriptor_ty(rank);

    let undef = OperationBuilder::new("llvm.mlir.undef", gen.loc())
        .add_results(&[desc_ty])
        .build()?;
    let mut desc: Value = block.append_operation(undef).result(0)?.into();

    // Fields in order: allocated, aligned, offset, sizes, strides. Row-major, so a row
    // stride is the column count and the last stride 1.
    let mut fields: Vec<(Value, Vec<i64>)> =
        vec![(ptr_val, vec![0]), (ptr_val, vec![1]), (zero, vec![2])];
    for (k, d) in dims.iter().enumerate() {
        fields.push((*d, vec![3, k as i64]));
    }
    if rank == 2 {
        fields.push((dims[1], vec![4, 0]));
    }
    fields.push((one, vec![4, rank as i64 - 1]));
    for (val, position) in fields {
        let pos_attr = melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &position);
        let insert = OperationBuilder::new("llvm.insertvalue", gen.loc())
            .add_operands(&[desc, val])
            .add_attributes(&[(Identifier::new(gen.context, "position"), pos_attr.into())])
            .add_results(&[desc_ty])
            .build()?;
        desc = block.append_operation(insert).result(0)?.into();
    }

    let memref_ty = dynamic_memref(elem, rank);
    let cast = OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
        .add_operands(&[desc])
        .add_results(&[memref_ty])
        .build()?;
    let view: Value = block.append_operation(cast).result(0)?.into();

    Ok((view, memref_ty, block))
}

/// Load a tensor descriptor out of the slot holding it, if that is what the
/// operand is.
///
/// `&a` lowers to the address of `a`, which for a tensor is the rank-0 memref
/// its descriptor lives in: `memref<memref<?x?xf32>>`. A matmul needs the
/// descriptor, so it is loaded here and the operand's type updated to match.
/// Anything else passes through untouched, so the by-value spelling is
/// unaffected.
pub(crate) fn load_tensor_slot<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    ty: &mut Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let Some(inner_ty) = memref_in_cell(*ty) else {
        return Ok(val);
    };
    let load_op = OperationBuilder::new("memref.load", gen.loc())
        .add_operands(&[val])
        .add_results(&[inner_ty])
        .build()?;
    let loaded: Value = block.append_operation(load_op).result(0)?.into();
    *ty = inner_ty;
    Ok(loaded)
}

/// Give `ty` the type of the descriptor that it holds when it is a cell, `memref<memref<A>>`
/// to `memref<A>`. Return whether it was a cell.
fn load_tensor_slot_ty(ty: &mut Type<'_>) -> bool {
    let Some(inner_ty) = memref_in_cell(*ty) else {
        return false;
    };
    *ty = inner_ty;
    true
}

/// The slot `val` of type `memref<memref<A>>` as type `to`, `memref<memref<B>>`, when `A` and `B`
/// differ only in their sizes. The two descriptors then have the same layout, so the slot is the
/// same. A new slot cannot be used here: a function returns the slot, and its stack is gone then.
pub(super) fn slot_with_other_sizes<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    from: Type<'c>,
    to: Type<'c>,
) -> Result<Option<Value<'c, 'c>>, LowerError> {
    // The slot's type with the extents of the tensor in it made `?`.
    let without_extents = |slot: Type<'c>| -> Option<Type<'c>> {
        let tensor = memref_in_cell(slot)?;
        let slot = MemRefType::try_from(slot).ok()?;
        let tensor = memref_without_extents(tensor);
        Some(MemRefType::new(tensor, &[], Some(slot.layout()), slot.memory_space()).into())
    };
    match (without_extents(from), without_extents(to)) {
        (Some(a), Some(b)) if a == b => {}
        _ => return Ok(None),
    }
    let desc_ty = Type::parse(gen.context, "!llvm.struct<(ptr, ptr, i64)>")
        .ok_or_else(|| LowerError::from("a rank-0 memref descriptor".to_string()))?;
    let mut v = val;
    for ty in [desc_ty, to] {
        v = block
            .append_operation(
                OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
                    .add_operands(&[v])
                    .add_results(&[ty])
                    .build()?,
            )
            .result(0)?
            .into();
    }
    Ok(Some(v))
}

/// A reference to a tensor, `memref<memref<A>>`, passed where `memref<memref<B>>` is expected.
///
/// A `memref.cast` cannot change what a memref holds, so the descriptor is loaded, given type
/// `B`, and stored in a new slot. It still points at the same data, so writes through a `&mut`
/// reach the tensor.
fn retype_tensor_reference<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    from: Type<'c>,
    to: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let mut src_ty = from;
    let desc = load_tensor_slot(gen, block, val, &mut src_ty)?;
    tensor_in_a_slot(gen, block, desc, src_ty, to)
}

/// What a task gives for its value `val` of type `from`, when the task's value has type `to`: the
/// descriptor in a reference's cell, or the number that a reference points at.
fn value_a_task_gives<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    from: Type<'c>,
    to: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    if is_any_memref(to) {
        return tensor_descriptor(gen, block, val, from, to);
    }
    // A reference to a number is its address, or the cell of a `let mut` number.
    let load = if from.is_llvm_pointer_type() {
        OperationBuilder::new("llvm.load", gen.loc())
    } else {
        assert!(
            one_value_memref_element(from) == Some(to),
            "a task that gives a number gives it from a reference, not from {from}"
        );
        OperationBuilder::new("memref.load", gen.loc())
    }
    .add_operands(&[val])
    .add_results(&[to])
    .build()?;
    Ok(block.append_operation(load).result(0)?.into())
}

/// The descriptor of type `to` of the tensor that `val` names: the descriptor that it holds when
/// it is a cell, else `val` itself.
fn tensor_descriptor<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    from: Type<'c>,
    to: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let mut ty = from;
    let desc = load_tensor_slot(gen, block, val, &mut ty)?;
    if ty == to {
        return Ok(desc);
    }
    super::cast_memref(gen, block, desc, ty, to)
}

/// A new slot of type `to`, `memref<memref<B>>`, that holds the tensor `desc` of type `src_ty`.
/// A kernel takes the tensors of its function's references, and passes one to a call in a slot.
fn tensor_in_a_slot<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    desc: Value<'c, 'c>,
    src_ty: Type<'c>,
    to: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let dst_ty = memref_in_cell(to)
        .ok_or_else(|| LowerError::from(format!("a slot for a tensor, not {to}")))?;
    let mut desc = desc;
    if src_ty != dst_ty {
        // A row, or a parameter that names a memory: `&mut d` of a placed local into
        // `&mut Tensor<f32, [1024], Memory::HBM>`.
        desc = super::cast_memref(gen, block, desc, src_ty, dst_ty)?;
    }
    let slot: Value = block
        .append_operation(
            OperationBuilder::new("memref.alloca", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
                )])
                .add_results(&[to])
                .build()?,
        )
        .result(0)?
        .into();
    block.append_operation(
        OperationBuilder::new("memref.store", gen.loc())
            .add_operands(&[desc, slot])
            .build()?,
    );
    Ok(slot)
}

/// The plain memref type with the same shape as a contiguous strided view, or `None` when the
/// view's strides are not row-major or it is in a GPU memory space. `memref<4xf32, strided<[1],
/// offset: ?>>` gives `memref<4xf32>`. A `?` stride cannot be checked here; only indexing a row
/// out of a tensor makes one, and a row of a tensor is contiguous.
pub(super) fn contiguous_view_as_plain(ty: Type<'_>) -> Option<Type<'_>> {
    let memref = MemRefType::try_from(ty).ok()?;
    if !memref.layout().is_strided_layout() || memref.memory_space().is_some() {
        return None;
    }
    let (strides, offset) = memref.strides_and_offset();
    let dims = memref_dims(ty);
    if (offset != 0 && offset != i64::MIN) || dims.is_empty() {
        return None;
    }
    let mut expect = Some(1i64);
    for k in (0..dims.len()).rev() {
        if let Some(e) = expect.filter(|_| strides[k] != i64::MIN) {
            if strides[k] != e {
                return None;
            }
        }
        expect = expect.zip(dims[k]).map(|(e, d)| e * d);
    }
    Some(MemRefType::new(memref.element(), &memref_shape(ty), None, None).into())
}

/// Stops the program unless `view` has row-major strides: each stride is the product of the
/// sizes after it. An axis of size 1 can have any stride.
fn assert_row_major<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    view: Value<'c, 'c>,
    memref: MemRefType<'c>,
) -> Result<(), LowerError> {
    let rank = memref.rank();
    let index = Type::index(gen.context);
    let base_ty: Type = MemRefType::new(memref.element(), &[], None, memref.memory_space()).into();
    let mut result_types = vec![base_ty, index];
    result_types.extend(std::iter::repeat_n(index, 2 * rank));
    let meta = block.append_operation(
        OperationBuilder::new("memref.extract_strided_metadata", gen.loc())
            .add_operands(&[view])
            .add_results(&result_types)
            .build()?,
    );
    let op = |name: &str, a: Value<'c, 'c>, b: Value<'c, 'c>, ty: Type<'c>| {
        let mut builder = OperationBuilder::new(name, gen.loc())
            .add_operands(&[a, b])
            .add_results(&[ty]);
        if name == "arith.cmpi" {
            // Predicate 0 is `eq`.
            builder = builder.add_attributes(&[(
                Identifier::new(gen.context, "predicate"),
                IntegerAttribute::new(gen.i64_ty, 0).into(),
            )]);
        }
        Ok::<Value<'c, 'c>, LowerError>(block.append_operation(builder.build()?).result(0)?.into())
    };
    let one = index_const(gen, block, 1)?;
    let mut expect = one;
    let mut all: Option<Value<'c, 'c>> = None;
    for k in (0..rank).rev() {
        let size: Value = meta.result(2 + k)?.into();
        let stride: Value = meta.result(2 + rank + k)?.into();
        let same = op("arith.cmpi", stride, expect, gen.i1_ty)?;
        let single = op("arith.cmpi", size, one, gen.i1_ty)?;
        let fine = op("arith.ori", same, single, gen.i1_ty)?;
        all = Some(match all {
            None => fine,
            Some(prev) => op("arith.andi", prev, fine, gen.i1_ty)?,
        });
        expect = op("arith.muli", expect, size, index)?;
    }
    let all = all.ok_or_else(|| LowerError::from("a view of rank 0".to_string()))?;
    block.append_operation(
        OperationBuilder::new("cf.assert", gen.loc())
            .add_operands(&[all])
            .add_attributes(&[(
                Identifier::new(gen.context, "msg"),
                StringAttribute::new(gen.context, crate::codegen::VIEW_NOT_IN_ONE_BLOCK).into(),
            )])
            .build()?,
    );
    Ok(())
}

/// A view's descriptor with its data pointer moved forward by its offset and the offset set to
/// 0, retyped as `plain`, the same shape with no layout.
pub(super) fn move_view_pointer<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    view: Value<'c, 'c>,
    view_ty: Type<'c>,
    plain: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let view_memref = MemRefType::try_from(view_ty)
        .map_err(|_| LowerError::from(format!("a view that is not a memref: {view_ty}")))?;
    // A row or a range of rows has a last stride of 1, and is contiguous. A broadcast, or a view
    // made from one, has a last stride known only when the program runs.
    if crate::codegen::generator::last_stride(view_ty).is_none() {
        assert_row_major(gen, block, view, view_memref)?;
    }
    let desc_ty = gen.tensor_descriptor_ty(view_memref.rank());
    let elem_ty = view_memref.element();
    let op = |b: OperationBuilder<'c>| -> Result<Value<'c, 'c>, LowerError> {
        Ok(block.append_operation(b.build()?).result(0)?.into())
    };
    let position = |n: i64| {
        (
            Identifier::new(gen.context, "position"),
            melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &[n]).into(),
        )
    };
    let desc = op(
        OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
            .add_operands(&[view])
            .add_results(&[desc_ty]),
    )?;
    let aligned = op(OperationBuilder::new("llvm.extractvalue", gen.loc())
        .add_operands(&[desc])
        .add_attributes(&[position(1)])
        .add_results(&[gen.ptr_ty]))?;
    let offset = op(OperationBuilder::new("llvm.extractvalue", gen.loc())
        .add_operands(&[desc])
        .add_attributes(&[position(2)])
        .add_results(&[gen.i64_ty]))?;
    let moved = op(OperationBuilder::new("llvm.getelementptr", gen.loc())
        .add_operands(&[aligned, offset])
        .add_attributes(&[
            (
                Identifier::new(gen.context, "rawConstantIndices"),
                DenseI32ArrayAttribute::new(gen.context, &[i32::MIN]).into(),
            ),
            (
                Identifier::new(gen.context, "elem_type"),
                TypeAttribute::new(elem_ty).into(),
            ),
        ])
        .add_results(&[gen.ptr_ty]))?;
    let zero = op(OperationBuilder::new("llvm.mlir.constant", gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(gen.i64_ty, 0).into(),
        )])
        .add_results(&[gen.i64_ty]))?;
    let desc = op(OperationBuilder::new("llvm.insertvalue", gen.loc())
        .add_operands(&[desc, moved])
        .add_attributes(&[position(1)])
        .add_results(&[desc_ty]))?;
    let desc = op(OperationBuilder::new("llvm.insertvalue", gen.loc())
        .add_operands(&[desc, zero])
        .add_attributes(&[position(2)])
        .add_results(&[desc_ty]))?;
    op(
        OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
            .add_operands(&[desc])
            .add_results(&[plain]),
    )
}

/// Whether an operand should drive the slice-elementwise (S3) vector path: a `vector<...>`
/// value or a strided slice view (`memref<..., strided<...>>`, as produced by S1). A plain
/// contiguous `memref<Nxf32>` (a whole 1-D tensor) is deliberately excluded -- those keep the
/// loop-based lowering that the optimization-pass tests exercise (scf-to-cf, loop unroll).
fn is_slice_operand(ty: Type<'_>) -> bool {
    ty.is_vector() || MemRefType::try_from(ty).is_ok_and(|m| m.layout().is_strided_layout())
}

/// The element type of a slice-elementwise operand: of a vector, a memref or a scalar.
fn slice_operand_elem(ty: Type<'_>) -> Type<'_> {
    if ty.is_vector() {
        VectorType(ty).element()
    } else if let Ok(m) = MemRefType::try_from(ty) {
        m.element()
    } else {
        ty
    }
}

/// Coerce a slice-elementwise operand of type `ty` to a vector of `d` lanes of `elem`: a rank-1
/// memref is `vector.load`ed, and a scalar is `vector.broadcast`ed to the slice width. A half
/// (`f16` or `bf16`) value widens when `elem` is `f32`.
fn to_vector<'c>(
    gen: &mut MeliorGenerator<'c>,
    val: Value<'c, 'c>,
    ty: Type<'c>,
    d: u64,
    elem: Type<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let vec_ty = Type::vector(&[d], elem);
    let own_elem = slice_operand_elem(ty);
    let widen = if own_elem == elem && (elem.is_f32() || is_half(elem)) {
        false
    } else if is_half(own_elem) && elem.is_f32() {
        true
    } else {
        return Err(LowerError::from(format!(
            "a slice operation on `{own_elem}` values has no lowering on the AST code generator"
        )));
    };
    let own_ty = Type::vector(&[d], own_elem);
    let own: Value = if ty.is_vector() {
        val
    } else if ty.is_mem_ref() {
        let index_ty = Type::index(gen.context);
        let c0_op = OperationBuilder::new("arith.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(index_ty, 0).into(),
            )])
            .add_results(&[index_ty])
            .build()?;
        let c0: Value = block.append_operation(c0_op).result(0)?.into();
        let load_op = OperationBuilder::new("vector.load", gen.loc())
            .add_operands(&[val, c0])
            .add_results(&[own_ty])
            .build()?;
        block.append_operation(load_op).result(0)?.into()
    } else {
        let bcast_op = OperationBuilder::new("vector.broadcast", gen.loc())
            .add_operands(&[val])
            .add_results(&[own_ty])
            .build()?;
        block.append_operation(bcast_op).result(0)?.into()
    };
    if !widen {
        return Ok(own);
    }
    let ext = OperationBuilder::new("arith.extf", gen.loc())
        .add_operands(&[own])
        .add_results(&[vec_ty])
        .build()?;
    Ok(block.append_operation(ext).result(0)?.into())
}

/// The memref type and alignment of a tensor of type `written` when it is a tile that the
/// threads of a block share, a static shape in a `scope: sm` memory, or a tensor in registers, a
/// static shape in a `scope: thread` memory. The alignment is at least 16 bytes, the `alignment:`
/// of the memory, and the `aligned(N)` of the type. The bool says that the tile is in registers.
fn shared_tile<'c>(
    gen: &MeliorGenerator<'c>,
    written: Option<&syntax::Type>,
    elem: Type<'c>,
) -> Option<(Type<'c>, u64, bool)> {
    let syntax::Type::Tensor(_, dims, Some(p)) = written? else {
        return None;
    };
    let decl = gen.memories.get(&p.space)?;
    let registers = match decl.scope {
        Some(syntax::Scope::Sm) => false,
        Some(syntax::Scope::Thread) => true,
        _ => return None,
    };
    let extents: Vec<i64> = dims
        .iter()
        .map(|d| d.literal()?.parse().ok())
        .collect::<Option<_>>()?;
    let align = decl
        .alignment
        .map_or(0, |a| a.0)
        .max(p.alignment.unwrap_or(0))
        .max(16);
    if registers {
        return Some((
            MemRefType::new(elem, &extents, None, None).into(),
            align,
            true,
        ));
    }
    let arch = gen.spawn_arches.last().cloned().flatten();
    let space =
        crate::arch::address_space_for_arch(arch.as_deref(), crate::arch::AddressSpace::Workgroup);
    let space = IntegerAttribute::new(gen.i64_ty, space.into()).into();
    Some((
        MemRefType::new(elem, &extents, None, Some(space)).into(),
        align,
        false,
    ))
}

/// The value that a call gives its parameter of type `param_ty` for the argument `arg`. A
/// direct call and a call through a function value use the same rules.
fn call_argument<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    arg: &Expr,
    param_ty: Type<'c>,
) -> Result<(Value<'c, 'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let prev_expected = gen.expected_type;
    gen.expected_type = Some(param_ty);
    // A name that holds a reference to a tensor is passed on as that reference. Reading the name
    // would give the tensor itself. A `let mut` of a reference keeps its own cell, and that cell
    // is the reference.
    let reference = match arg {
        Expr::Identifier(id)
            if !gen.in_a_slot(gen.local_of(id))
                || matches!(
                    gen.ast_type_of(id),
                    Some(syntax::Type::Borrow { inner, .. })
                        if matches!(**inner, syntax::Type::Tensor(..))
                ) =>
        {
            gen.value_of(id).filter(|(_, ty)| {
                memref_in_cell(*ty).is_some() && memref_in_cell(param_ty).is_some()
            })
        }
        _ => None,
    };
    let (mut arg_val, expr_ty, block) = match reference {
        Some((val, ty)) => (val, ty, block),
        None => gen.generate_expr(arg, block)?,
    };
    gen.expected_type = prev_expected;
    if expr_ty != param_ty {
        if memref_in_cell(expr_ty).is_some() && memref_in_cell(param_ty).is_some() {
            arg_val = retype_tensor_reference(gen, &block, arg_val, expr_ty, param_ty)?;
        } else if memref_in_cell(param_ty).is_some() && gen.is_memref(&expr_ty) {
            arg_val = tensor_in_a_slot(gen, &block, arg_val, expr_ty, param_ty)?;
        } else if gen.is_memref(&expr_ty) && gen.is_memref(&param_ty) {
            arg_val = crate::codegen::lower::cast_memref(gen, &block, arg_val, expr_ty, param_ty)?;
        } else if let Some(adapted) =
            gen.adapt_closure_to_nominal(&block, arg_val, expr_ty, param_ty)?
        {
            // A closure literal (`Closure_N` env) passed where a nominal `ClosureK` struct is
            // expected (e.g. `.map(|x| ..)`): build the `{env, func}` value.
            arg_val = adapted;
        } else {
            arg_val = gen.coerce_type(&block, arg_val, expr_ty, param_ty)?;
        }
    }
    Ok((arg_val, block))
}

impl<'c> LowerToMelior<'c> for FunctionCallExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let FunctionCallExpr {
            owner_type_args: _,
            name,
            local,
            args,
            type_args,
            by_the_compiler,
            ..
        } = self;
        // `t.transpose([1, 0])` arrives here as a call to `transpose` that the code generator
        // wrote (see `MethodCallExpr`). A call that the program wrote goes to the program's own
        // function of that name, when it has one.
        let tensor_method = *by_the_compiler || !gen.functions.contains_key(name);
        if matches!(name.as_ref(), "Verified" | "Distinct" | "DisjointRanges") {
            return gen.generate_expr(&args[0], block);
        }
        // The eight raw:: transfer-lowering primitives (#353). They reach codegen
        // only inside an inlined `impl transfer` body -- the checker refuses them
        // anywhere else (E6017) -- and they lower to loads/stores/gpu ops directly in
        // place, never to calls: a func.call inside a kernel region silently costs the
        // kernel its device twin (`isDeviceLowerableDialect` excludes func).
        if let Some(prim) = name.as_ref().strip_prefix("raw::") {
            return lower_raw_primitive(gen, block, prim, args);
        }
        // `$lane_insert(v, x, i)`, which the lowering of `v[i] = x` writes: `v` with lane `i`
        // replaced by `x`. The checker made sure that `i` is a number below the count of lanes.
        if let ("$lane_insert", [v, x, syntax::Expr::Number(lane)]) =
            (name.as_ref(), args.as_slice())
        {
            let (v_val, v_ty, block) = gen.generate_expr(v, block)?;
            let (x_val, _, block) = gen.generate_expr(x, block)?;
            let lane =
                lane.value.as_ref().parse::<i64>().map_err(|_| {
                    LowerError::from("a lane index that is not a number".to_string())
                })?;
            let op = OperationBuilder::new("vector.insert", gen.loc())
                .add_operands(&[x_val, v_val])
                .add_results(&[v_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "static_position"),
                    Attribute::parse(gen.context, &format!("array<i64: {lane}>"))
                        .ok_or_else(|| LowerError::from("a lane position".to_string()))?,
                )])
                .build()?;
            let new_val = block.append_operation(op).result(0)?.into();
            return Ok((new_val, v_ty, block));
        }
        if let Some((elem, lanes, arg)) =
            crate::syntax::expr::builtin_splat_call(self, gen.functions.contains_key("splat"))
        {
            let (x, _, block) = gen.generate_expr(arg, block)?;
            let vec_ty = gen.lower_type(&syntax::Type::Simd(elem.clone(), lanes))?;
            let op = OperationBuilder::new("vector.broadcast", gen.loc())
                .add_operands(&[x])
                .add_results(&[vec_ty])
                .build()?;
            let v = block.append_operation(op).result(0)?.into();
            return Ok((v, vec_ty, block));
        }
        // `barrier()` in a `spawn` region: the same `vx.barrier` the flat code generator emits.
        // A later pass gives it the target's meaning, `gpu.barrier` in a GPU kernel.
        if name.as_ref() == "barrier" && args.is_empty() {
            block.append_operation(OperationBuilder::new("vx.barrier", gen.loc()).build()?);
            let unit = OperationBuilder::new("arith.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(Type::index(gen.context), 0).into(),
                )])
                .add_results(&[Type::index(gen.context)])
                .build()?;
            let unit = block.append_operation(unit).result(0)?.into();
            return Ok((unit, gen.none_ty, block));
        }
        if let Some(routine) = crate::hir::check::lanes::lane_routine(name) {
            let args: Vec<&Expr> = args.iter().collect();
            return match lower_lane_call(gen, block, routine, &args)? {
                (Some((v, ty)), block) => Ok((v, ty, block)),
                // The value of a routine with no value, which nothing reads.
                (None, block) => Ok((constant_i32(gen, block, 0)?, gen.i32_ty, block)),
            };
        }
        // Around the call of a `Drop` impl's `drop` (F6, F6a), with the time limit of the
        // drop in nanoseconds.
        if name.as_ref() == crate::syntax::stmt::CANCEL_OFF {
            let (limit, _, block) = gen.generate_expr(&args[0], block)?;
            crate::codegen::lower::call_runtime_void_with(
                gen,
                block,
                "vx_cancel_off",
                &[(limit, gen.i64_ty)],
            )?;
            return cancel_call_value(gen, block);
        }
        if name.as_ref() == crate::syntax::stmt::CANCEL_ON {
            crate::codegen::lower::call_runtime_void(gen, block, "vx_cancel_on")?;
            return cancel_call_value(gen, block);
        }
        // `tensor_view_1d(ptr, len)` and `tensor_view_2d(ptr, rows, cols)` -- a
        // tensor over memory it does not own, with no copy (#336).
        //
        // The alternative is `Tensor::from_ptr_2d`, which allocates and copies
        // element by element. That is fine once at startup and impossible per
        // token, and a scalar copy loop is not something a later pass removes.
        // A memref *is* a descriptor, so pointing one at existing storage is
        // the natural operation; it just had no spelling.
        //
        // Built here rather than in the stdlib because it has to construct the
        // descriptor `{allocated, aligned, offset, sizes, strides}` directly:
        // `*mut f32` lowers to `!llvm.ptr`, and no memref op takes a bare
        // pointer as its source.
        if name.as_ref() == "matmul_into" {
            return lower_matmul_into(gen, args, block);
        }

        if let Some(rank) = crate::syntax::expr::tensor_view_rank(name) {
            return lower_tensor_view(gen, args, rank, type_args.as_deref(), block);
        }

        if matches!(
            name.as_ref(),
            "Tensor" | "Tensor::new" | "Tensor::uninit" | "Tensor::fill"
        ) {
            // The value of `::fill` is its last argument: `::fill(v)`, or `::fill([n, 2], v)` with
            // a run-time shape. Captured before `args` is rebound to the normalised shape below,
            // which leaves the value out.
            let (fill_expr, args): (Option<Expr>, &[Expr]) = match args.split_last() {
                Some((value, shape)) if name.as_ref() == "Tensor::fill" => {
                    (Some(value.clone()), shape)
                }
                _ => (None, args),
            };
            // `Tensor<T, [d0, d1]>::uninit()` writes its element and shape in the type; the older
            // `Tensor<T>([d0, d1])` splits them between the generic argument and the call
            // arguments. Normalising the first into the second's shape -- one array argument of
            // extents -- keeps a single lowering rather than two that must agree.
            let written = type_args.as_ref().and_then(|t| t.first());
            let (elem, shape_args): (syntax::Type, Vec<Expr>) = match written {
                // A shape with a run-time extent is not in the type, so it stays where it was
                // written; a static one is rebuilt from the type as the one array argument.
                Some(syntax::Type::Tensor(el, dims, _))
                    if dims.iter().any(|d| matches!(d, syntax::Dim::Dyn(_))) =>
                {
                    (syntax::Type::Scalar(el.clone()), args.to_vec())
                }
                Some(syntax::Type::Tensor(el, dims, _)) => (
                    syntax::Type::Scalar(el.clone()),
                    vec![Expr::Array(syntax::ArrayExpr::new(
                        dims.iter().filter_map(|d| d.as_static().cloned()).collect(),
                        syntax::Span::default(),
                    ))],
                ),
                Some(scalar) => (scalar.clone(), args.to_vec()),
                None => panic!("Tensor initialization requires an explicit generic type argument"),
            };
            let elem_ty = gen.lower_type(&elem)?;
            let args: &[Expr] = &shape_args;
            // Initializer list: `Tensor<T>([[..],[..]])` allocates a shaped buffer and stores the
            // constant values in place, so no fill loop is needed.
            if let Some(Expr::Array(arr)) = args.first() {
                if let Some(shape) = arr.initializer_shape() {
                    return lower_tensor_initializer(gen, Some(elem_ty), &shape, arr, block);
                }
            }
            if let Some((tile_ty, align, registers)) = shared_tile(gen, written, elem_ty) {
                let mut attrs = vec![(
                    Identifier::new(gen.context, "alignment"),
                    IntegerAttribute::new(gen.i64_ty, align as i64).into(),
                )];
                if registers {
                    attrs.push((
                        Identifier::new(gen.context, "vx.registers"),
                        melior::ir::attribute::Attribute::unit(gen.context),
                    ));
                }
                let alloca = OperationBuilder::new("memref.alloca", gen.loc())
                    .add_attributes(&attrs)
                    .add_results(&[tile_ty])
                    .build()?;
                // At the top of the region, so that a tile declared in a loop does not take a
                // new stack slot on each pass.
                let entry = block
                    .parent_region()
                    .and_then(|r| r.first_block())
                    .ok_or_else(|| LowerError::from("a tile outside a region".to_string()))?;
                let tile: Value = match entry.first_operation() {
                    Some(first) => entry.insert_operation_before(first, alloca),
                    None => entry.append_operation(alloca),
                }
                .result(0)?
                .into();
                if name.as_ref().ends_with("::new") || name.as_ref() == "Tensor" {
                    emit_zero_fill(gen, &block, tile, elem_ty)?;
                }
                let block = if let Some(fe) = &fill_expr {
                    let (fill_val, _, block) = lower_fill_value(gen, fe, block, elem_ty)?;
                    emit_value_fill(gen, &block, tile, fill_val, elem_ty)?;
                    block
                } else {
                    block
                };
                return Ok((tile, tile_ty, block));
            }
            let size_exprs: &[Expr] = match args {
                [Expr::Array(arr)] => &arr.elements,
                _ => args,
            };
            let mut dynamic_sizes = Vec::with_capacity(size_exprs.len());
            let mut current_b = block;
            for extent in size_exprs {
                // An extent gets its type from its own expression. The tensor type would
                // make an `if` used as an extent try to produce a tensor.
                let (mut val, ty, new_b) =
                    gen.generate_expr_with_expected_type(extent, current_b, None)?;
                current_b = new_b;
                if !ty.is_index() {
                    let cast_op = OperationBuilder::new(gen.index_cast_of(extent), gen.loc())
                        .add_operands(&[val])
                        .add_results(&[gen.index_ty])
                        .build()?;
                    val = current_b.append_operation(cast_op).result(0)?.into();
                }
                dynamic_sizes.push(val);
            }

            let tensor_ty = dynamic_memref(elem_ty, dynamic_sizes.len());
            // In a spawn region, a tensor whose sizes are all numbers gets a buffer of a fixed
            // size, as the flat code generator gives it. A kernel can keep such a buffer on its
            // stack, and not in memory from device `malloc`.
            let fixed: Option<Vec<i64>> = size_exprs
                .iter()
                .map(|e| match e {
                    Expr::Number(n) => n.value.parse::<i64>().ok().filter(|v| *v >= 0),
                    _ => None,
                })
                .collect();
            let fixed_ty: Option<Type> = match fixed {
                Some(dims) if !dims.is_empty() && !gen.spawn_arches.is_empty() => {
                    Some(MemRefType::new(elem_ty, &dims, None, None).into())
                }
                _ => None,
            };

            // A tensor placed in a device's memory. `uninit()` is allocated there; one that is
            // filled is filled on the host and copied there, since the host cannot write it.
            let device = match written {
                Some(syntax::Type::Tensor(_, _, Some(p))) => {
                    gen.placed_topology(p).filter(|t| *t != 0)
                }
                _ => None,
            };
            let (context, i32_ty) = (gen.context, gen.i32_ty);
            let top_attr = move |t: i32| {
                (
                    Identifier::new(context, "target_topology"),
                    IntegerAttribute::new(i32_ty, t as i64).into(),
                )
            };
            let alloc_op = match device {
                Some(t) if name.as_ref().ends_with("::uninit") => {
                    OperationBuilder::new("vx.alloc", gen.loc())
                        .add_operands(&dynamic_sizes)
                        .add_attributes(&[top_attr(t)])
                        .add_results(&[tensor_ty])
                        .build()?
                }
                _ => {
                    let (sizes, ty) = match (device, fixed_ty) {
                        (None, Some(t)) => (&[][..], t),
                        _ => (&dynamic_sizes[..], tensor_ty),
                    };
                    OperationBuilder::new("memref.alloc", gen.loc())
                        .add_operands(sizes)
                        .add_attributes(&[(
                            Identifier::new(gen.context, "operandSegmentSizes"),
                            DenseI32ArrayAttribute::new(gen.context, &[sizes.len() as i32, 0])
                                .into(),
                        )])
                        .add_results(&[ty])
                        .build()?
                }
            };
            let copy_to_device = device.filter(|_| !name.as_ref().ends_with("::uninit"));
            // A size can end the block it started in (`[if c { 3 } else { 2 }]` lands in the
            // `if`'s merge block), so what follows goes where the sizes left off.
            let block = current_b;
            let alloc_ref = block.append_operation(alloc_op);
            let mut alloc_val: Value = alloc_ref.result(0)?.into();
            if alloc_val.r#type() != tensor_ty {
                alloc_val = block
                    .append_operation(
                        OperationBuilder::new("memref.cast", gen.loc())
                            .add_operands(&[alloc_val])
                            .add_results(&[tensor_ty])
                            .build()?,
                    )
                    .result(0)?
                    .into();
            }
            // `::new()` zeroes what `::uninit()` leaves as it was found, and so does the older
            // `Tensor<T>([..])`: only `::uninit()`, which belongs inside `unsafe`, skips the fill.
            // The same fill a matmul emits before it accumulates, so there is one answer to what
            // zero is per element.
            if name.as_ref().ends_with("::new") || name.as_ref() == "Tensor" {
                emit_zero_fill(gen, &block, alloc_val, elem_ty)?;
            }
            let block = if let Some(fe) = &fill_expr {
                let (fill_val, _, block) = lower_fill_value(gen, fe, block, elem_ty)?;
                emit_value_fill(gen, &block, alloc_val, fill_val, elem_ty)?;
                block
            } else {
                block
            };
            if let Some(t) = copy_to_device {
                let transfer = OperationBuilder::new("vx.transfer", gen.loc())
                    .add_operands(&[alloc_val])
                    .add_attributes(&[top_attr(t)])
                    .add_results(&[tensor_ty])
                    .build()?;
                let placed: Value = block.append_operation(transfer).result(0)?.into();
                return Ok((placed, tensor_ty, block));
            }
            return Ok((alloc_val, tensor_ty, block));
        }

        if tensor_method && name.as_ref() == "broadcast" && args.len() == 2 {
            return lower_broadcast(gen, block, &args[0], &args[1]);
        }

        if tensor_method
            && (name.as_ref() == "reshape"
                || **name == *"transpose"
                || (**name == *"pad" && args.len() == 2 && matches!(args[1], Expr::Array(_))))
        {
            // `memref.cast` cannot reshape or permute data (it only changes
            // static/dynamic/ranked info), so model these as buffer views:
            //   - reshape: reinterpret the contiguous source as the target shape
            //     (a row-major view; also handles a smaller "trim" target).
            //   - transpose: a permuted-stride view, materialized into a fresh
            //     contiguous buffer so downstream ops see row-major data.
            // See GitHub #148.
            let is_transpose = **name == *"transpose";
            let (arg_val, mut expr_ty, block) = gen.generate_expr(&args[0], block)?;
            // A `let mut` tensor is a slot holding the tensor, and the slot keeps only `?`
            // extents. The shape below is read off the memref type, so put the static extents
            // the Vx type still knows back on it.
            let mut arg_val = load_tensor_slot(gen, &block, arg_val, &mut expr_ty)?;
            // A reshape and a transpose read the source from offset 0 with row-major strides. A row
            // starts at an offset into its tensor, so it first becomes a plain memref that starts
            // there. `t.pad(shape)` copies each axis through the source's own strides.
            if **name != *"pad"
                && MemRefType::try_from(expr_ty).is_ok_and(|m| m.layout().is_strided_layout())
            {
                let plain = contiguous_view_as_plain(expr_ty)
                    .ok_or_else(|| LowerError::from(format!("`{name}` of a {expr_ty} view")))?;
                arg_val = move_view_pointer(gen, &block, arg_val, expr_ty, plain)?;
                expr_ty = plain;
            }
            if memref_has_unknown_size(expr_ty) {
                if let Some(syntax::Type::Tensor(_, dims, _)) = gen.infer_ast_type(&args[0]) {
                    let extents: Option<Vec<&str>> = dims.iter().map(|d| d.literal()).collect();
                    extract_mlir_element_type(expr_ty).unwrap_or_else(|e| panic!("{}", e));
                    let el = shaped_element(expr_ty).expect("a memref has an element type");
                    if let Some(extents) = extents {
                        let extents = extents
                            .iter()
                            .map(|e| e.parse::<i64>())
                            .collect::<Result<Vec<i64>, _>>()
                            .map_err(|_| LowerError::ParseType(extents.join("x")))?;
                        let static_ty: Type = MemRefType::new(el, &extents, None, None).into();
                        let cast = OperationBuilder::new("memref.cast", gen.loc())
                            .add_operands(&[arg_val])
                            .add_results(&[static_ty])
                            .build()?;
                        arg_val = block.append_operation(cast).result(0)?.into();
                        expr_ty = static_ty;
                    }
                }
            }
            // Only a number is supported as the element.
            extract_mlir_element_type(expr_ty).unwrap_or_else(|e| panic!("{}", e));
            let el_ty = shaped_element(expr_ty).expect("a memref has an element type");

            // The extents of the source known at compile time, up to the first unknown one.
            let src_dims: Vec<i64> = memref_dims(expr_ty).into_iter().map_while(|d| d).collect();

            // Row-major (contiguous) strides for a shape.
            let contiguous = |dims: &[i64]| -> Vec<i64> {
                let mut s = vec![1i64; dims.len()];
                for i in (0..dims.len().saturating_sub(1)).rev() {
                    s[i] = s[i + 1] * dims[i + 1];
                }
                s
            };

            // The second argument is an integer array: the target shape for
            // `reshape`, or the dimension permutation for `transpose`.
            let idx_vals: Vec<i64> = match &args[1] {
                Expr::Array(arr) => arr
                    .elements
                    .iter()
                    .filter_map(|el| match el {
                        Expr::Number(num) => num.value.parse::<i64>().ok(),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            };

            let plain_ty =
                |dims: &[i64]| -> Type<'c> { MemRefType::new(el_ty, dims, None, None).into() };
            let reinterpret = |src: Value<'c, 'c>,
                               sizes: &[i64],
                               strides: &[i64],
                               result_ty: Type<'c>,
                               blk: melior::ir::BlockRef<'c, 'c>|
             -> Value<'c, 'c> {
                let op = OperationBuilder::new("memref.reinterpret_cast", gen.loc())
                    .add_operands(&[src])
                    .add_attributes(&[
                        (
                            Identifier::new(gen.context, "operandSegmentSizes"),
                            DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0, 0]).into(),
                        ),
                        (
                            Identifier::new(gen.context, "static_offsets"),
                            DenseI64ArrayAttribute::new(gen.context, &[0]).into(),
                        ),
                        (
                            Identifier::new(gen.context, "static_sizes"),
                            DenseI64ArrayAttribute::new(gen.context, sizes).into(),
                        ),
                        (
                            Identifier::new(gen.context, "static_strides"),
                            DenseI64ArrayAttribute::new(gen.context, strides).into(),
                        ),
                    ])
                    .add_results(&[result_ty])
                    .build()
                    .expect("Failed to build reinterpret_cast");
                blk.append_operation(op)
                    .result(0)
                    .expect("Failed to get result")
                    .into()
            };

            if is_transpose {
                let src_strides = contiguous(&src_dims);
                let view_dims: Vec<i64> = idx_vals.iter().map(|&p| src_dims[p as usize]).collect();
                let view_strides: Vec<i64> =
                    idx_vals.iter().map(|&p| src_strides[p as usize]).collect();

                let layout = strided_layout(gen.context, 0, &view_strides);
                let view_ty: Type = MemRefType::new(el_ty, &view_dims, Some(layout), None).into();
                let view_val = reinterpret(arg_val, &view_dims, &view_strides, view_ty, block);

                let dst_ty = plain_ty(&view_dims);
                let alloc = OperationBuilder::new("memref.alloc", gen.loc())
                    .add_attributes(&[(
                        Identifier::new(gen.context, "operandSegmentSizes"),
                        DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
                    )])
                    .add_results(&[dst_ty])
                    .build()?;
                let dst_val = block.append_operation(alloc).result(0)?.into();

                let copy = OperationBuilder::new("memref.copy", gen.loc())
                    .add_operands(&[view_val, dst_val])
                    .build()?;
                block.append_operation(copy);

                return Ok((dst_val, dst_ty, block));
            }

            if **name == *"pad" {
                return lower_padded_copy(gen, block, arg_val, expr_ty, &idx_vals, true);
            }

            // reshape
            let tgt_dims = idx_vals;
            let tgt_strides = contiguous(&tgt_dims);
            let tgt_ty = plain_ty(&tgt_dims);
            if args.get(2).is_some_and(crate::syntax::is_pad_mode_pad) {
                return lower_padded_copy(gen, block, arg_val, expr_ty, &tgt_dims, false);
            }
            let out_val = reinterpret(arg_val, &tgt_dims, &tgt_strides, tgt_ty, block);
            return Ok((out_val, tgt_ty, block));
        }

        if tensor_method && name.as_ref() == "clone" && args.len() == 1 {
            return lower_clone_call(gen, block, &args[0]);
        }

        // `t.as_ptr()` / `t.as_mut_ptr()` on a tensor: its data pointer as a bare `!llvm.ptr`.
        // A method of that name on anything else was renamed by the checker before it got here.
        if tensor_method && matches!(name.as_ref(), "as_ptr" | "as_mut_ptr") && args.len() == 1 {
            let (val, val_ty, block) = gen.generate_expr(&args[0], block)?;
            // `(&mut c[0][0]).as_mut_ptr()`: a borrow is already the element's address.
            if val_ty == gen.ptr_ty {
                return Ok((val, gen.ptr_ty, block));
            }
            if !is_any_memref(val_ty) || memref_in_cell(val_ty).is_some() {
                return Err(LowerError::from(format!(
                    "`{name}()` on something that is not a tensor: {val_ty}"
                )));
            }
            // A view (a row, `q[i]`) starts at an offset into its buffer. Its pointer is the
            // address of its first element, which the descriptor's offset and strides give.
            if MemRefType::try_from(val_ty).is_ok_and(|m| m.layout().is_strided_layout()) {
                let rank = memref_dims(val_ty).len();
                let index_ty = Type::index(gen.context);
                let zero: Value = block
                    .append_operation(
                        OperationBuilder::new("arith.constant", gen.loc())
                            .add_attributes(&[(
                                Identifier::new(gen.context, "value"),
                                IntegerAttribute::new(index_ty, 0).into(),
                            )])
                            .add_results(&[index_ty])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                let indices = vec![zero; rank];
                let ptr = tensor_element_pointer(gen, block, val, val_ty, &indices)?;
                return Ok((ptr, gen.ptr_ty, block));
            }
            let ptr = memref_data_pointer(gen, block, val)?;
            return Ok((ptr, gen.ptr_ty, block));
        }

        if tensor_method && name.as_ref() == "map" {
            return lower_map_call(gen, block, args);
        }

        if tensor_method && name.as_ref() == "reduce" && args.len() == 3 {
            return lower_reduce_call(gen, block, args);
        }

        if name.as_ref() == "print" {
            return lower_print_call(gen, block, args);
        }

        if name.as_ref() == "printf" || **name == *"vx_internal_printf" {
            let mut arg_vals = Vec::new();
            let mut current_b = block;
            for arg in args {
                let (arg_val, _arg_ty, new_b) = gen.generate_expr(arg, current_b)?;
                arg_vals.push(arg_val);
                current_b = new_b;
            }

            let printf_func_ty = TypeAttribute::new(
                Type::parse(gen.context, "!llvm.func<i32 (!llvm.ptr, ...)>").unwrap(),
            );

            // Iterate over operations to check if printf is already declared
            // We can't iterate easily over body in melior, but we can just use a separate set for llvm_funcs.
            // Wait, we can just check a boolean in gen or insert "llvm_printf" into gen.functions.
            // Let's just forcefully insert it if we haven't seen it in gen.functions, BUT wait,
            // gen.functions has "printf" from the AST extern. So let's use a unique key for the llvm decl.
            if !gen.functions.contains_key("llvm_printf_decl") {
                let printf_decl = OperationBuilder::new("llvm.func", gen.loc())
                    .add_attributes(&[
                        (
                            Identifier::new(gen.context, "sym_name"),
                            StringAttribute::new(gen.context, "printf").into(),
                        ),
                        (
                            Identifier::new(gen.context, "linkage_name"),
                            StringAttribute::new(gen.context, "printf").into(),
                        ),
                        (
                            Identifier::new(gen.context, "function_type"),
                            printf_func_ty.into(),
                        ),
                    ])
                    .add_regions([melior::ir::Region::new()])
                    .build()?;

                gen.module.body().append_operation(printf_decl);
                gen.functions.insert(
                    "llvm_printf_decl".to_string().into(),
                    (gen.i32_ty, vec![gen.ptr_ty]),
                );
            }

            let call_op = current_b.append_operation(
                OperationBuilder::new("llvm.call", gen.loc())
                    .add_operands(&arg_vals)
                    .add_attributes(&[
                        (
                            Identifier::new(gen.context, "callee"),
                            FlatSymbolRefAttribute::new(gen.context, "printf").into(),
                        ),
                        (
                            Identifier::new(gen.context, "var_callee_type"),
                            printf_func_ty.into(),
                        ),
                        (
                            Identifier::new(gen.context, "operandSegmentSizes"),
                            DenseI32ArrayAttribute::new(gen.context, &[arg_vals.len() as i32, 0])
                                .into(),
                        ),
                        (
                            Identifier::new(gen.context, "op_bundle_sizes"),
                            DenseI32ArrayAttribute::new(gen.context, &[]).into(),
                        ),
                    ])
                    .add_results(&[gen.i32_ty])
                    .build()?,
            );

            return Ok((call_op.result(0)?.into(), gen.i32_ty, current_b));
        }

        // A local that holds a function pointer hides a function of the same name, as it does in
        // the checker. The numbering pass gives the call the ID of that local.
        let callee_value = local.and_then(|l| gen.env.get(&l).copied());
        let callee_type = local.and_then(|l| gen.ast_env.get(&l));
        let local_fn = callee_value.is_some()
            && matches!(
                callee_type,
                Some(syntax::Type::Function(..) | syntax::Type::Closure(..))
            );
        if let (false, Some((ret_ty, arg_tys))) = (local_fn, gen.functions.get(name).cloned()) {
            // A callee returning a statically shaped tensor writes into a buffer we allocate and
            // pass as its first argument, and the call itself produces nothing -- the result is
            // that buffer (#643).
            let ret_slot = if gen.uses_return_slot(name, ret_ty) {
                Some(return_slot(gen, block, ret_ty)?)
            } else {
                None
            };
            let mut arg_vals: Vec<Value> = ret_slot.into_iter().collect();
            let mut current_b = block;
            for (i, arg) in args.iter().enumerate() {
                let (arg_val, new_b) = call_argument(gen, current_b, arg, arg_tys[i])?;
                current_b = new_b;
                arg_vals.push(arg_val);
            }

            let name_attr = FlatSymbolRefAttribute::new(gen.context, name);
            let builder = OperationBuilder::new("func.call", gen.loc())
                .add_operands(&arg_vals)
                .add_attributes(&[(Identifier::new(gen.context, "callee"), name_attr.into())]);
            let reference = gen.returns_reference(name);
            finish_call(gen, current_b, builder, ret_ty, ret_slot, reference)
        } else if let Some((ptr_val, func_ty)) = callee_value {
            let callee_type = local.and_then(|l| gen.ast_env.get(&l)).cloned();
            let is_closure = func_ty == closure_pair_ty(gen);
            let params = match &callee_type {
                Some(syntax::Type::Function(params, ..) | syntax::Type::Closure(params, _)) => {
                    params.clone()
                }
                _ => Vec::new(),
            };
            // A function pointer or a closure has the signature that `abi_signature` gives the
            // function, built from the checker's type. A local of a function type has it already.
            let (actual_func_ty, ret_ty, reference, slotted) = if func_ty == gen.ptr_ty
                || is_closure
            {
                let ret = match &callee_type {
                    Some(syntax::Type::Function(_, ret, _)) if !is_closure => ret.as_ref().clone(),
                    Some(syntax::Type::Closure(_, ret)) if is_closure => ret.as_ref().clone(),
                    _ => panic!("Missing signature for function pointer '{}'", name),
                };
                indirect_signature(gen, &params, &ret, is_closure)?
            } else {
                let Ok(fty) = melior::ir::r#type::FunctionType::try_from(func_ty) else {
                    panic!(
                        "Function pointer {} missing type info. func_ty={}",
                        name, func_ty
                    );
                };
                (func_ty, fty.result(0).unwrap_or(gen.none_ty), false, false)
            };
            let mlir_func_ty = melior::ir::r#type::FunctionType::try_from(actual_func_ty)
                .expect("a signature is a function type");
            let slot = if slotted {
                Some(return_slot(gen, block, ret_ty)?)
            } else {
                None
            };

            let mut env_ptr = None;
            let mut actual_ptr_val = ptr_val;
            if is_closure {
                // Extract env_ptr
                let extract_env_op = OperationBuilder::new("llvm.extractvalue", gen.loc())
                    .add_operands(&[ptr_val])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "position"),
                        melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &[0])
                            .into(),
                    )])
                    .add_results(&[gen.ptr_ty])
                    .build()?;
                let extract_env_ref = block.append_operation(extract_env_op);
                env_ptr = Some(extract_env_ref.result(0)?.into());

                // Extract func_ptr
                let extract_func_op = OperationBuilder::new("llvm.extractvalue", gen.loc())
                    .add_operands(&[ptr_val])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "position"),
                        melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &[1])
                            .into(),
                    )])
                    .add_results(&[gen.ptr_ty])
                    .build()?;
                let extract_func_ref = block.append_operation(extract_func_op);
                actual_ptr_val = extract_func_ref.result(0)?.into();
            }
            // The result buffer comes first, then the environment, then the arguments.
            let leading: Vec<Value> = slot.into_iter().chain(env_ptr).collect();

            let mut arg_vals = Vec::new();
            let mut current_b = block;
            for (i, arg) in args.iter().enumerate() {
                let field_ty = mlir_func_ty.input(i + leading.len()).unwrap();
                let (arg_val, new_b) = call_argument(gen, current_b, arg, field_ty)?;
                current_b = new_b;
                arg_vals.push(arg_val);
            }

            if func_ty == gen.ptr_ty || is_closure {
                let cast_op =
                    OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
                        .add_operands(&[actual_ptr_val])
                        .add_results(&[actual_func_ty])
                        .build()
                        .unwrap();
                let cast_ref = current_b.append_operation(cast_op);
                actual_ptr_val = cast_ref.result(0)?.into();
            }

            let mut builder = OperationBuilder::new("func.call_indirect", gen.loc())
                .add_operands(&[actual_ptr_val])
                .add_operands(&leading)
                .add_operands(&arg_vals);
            if let Some(owned) = gen.owned_args_attr(&params, leading.len()) {
                builder = builder.add_attributes(&[owned]);
            }
            finish_call(gen, current_b, builder, ret_ty, slot, reference)
        } else {
            panic!("Function {} not found", name);
        }
    }
}

impl<'c> LowerToMelior<'c> for IndirectCallExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let IndirectCallExpr {
            callee,
            args,
            target_func_ty,
            span: _,
        } = self;

        let (callee_val, callee_ty, block) = gen.generate_expr(callee, block)?;
        // The checker gives the type of the callee: a closure value, which is a pair of its
        // environment and its function, or a plain function.
        let target_func_ty = target_func_ty
            .as_ref()
            .expect("IndirectCallExpr MLIR lowering needs explicit target_func_ty from Sema");
        let (func_args, ret, is_closure) = match target_func_ty {
            syntax::Type::Closure(func_args, ret) => (func_args, ret, true),
            syntax::Type::Function(func_args, ret, _) => (func_args, ret, false),
            other => panic!("Unsupported callee type for indirect call: {other}"),
        };
        let pair = callee_ty == closure_pair_ty(gen);
        assert_eq!(
            pair, is_closure,
            "an indirect call of a closure takes a pair, and of a function a pointer: {callee_ty}"
        );

        let extract = |block: melior::ir::BlockRef<'c, 'c>,
                       position: i64|
         -> Result<Value<'c, 'c>, LowerError> {
            let op = OperationBuilder::new("llvm.extractvalue", gen.loc())
                .add_operands(&[callee_val])
                .add_attributes(&[(
                    Identifier::new(gen.context, "position"),
                    melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &[position])
                        .into(),
                )])
                .add_results(&[gen.ptr_ty])
                .build()?;
            Ok(block.append_operation(op).result(0)?.into())
        };
        let (env_ptr, mut actual_ptr_val) = if is_closure {
            (Some(extract(block, 0)?), extract(block, 1)?)
        } else {
            (None, callee_val)
        };

        // `func.call_indirect` needs the callee's exact function type, so build it from the
        // checker's type.
        let (actual_func_ty, ret_ty, reference, slotted) =
            indirect_signature(gen, func_args, ret, is_closure)?;
        let mlir_func_ty = melior::ir::r#type::FunctionType::try_from(actual_func_ty)
            .expect("a signature is a function type");
        let slot = if slotted {
            Some(return_slot(gen, block, ret_ty)?)
        } else {
            None
        };
        // The result buffer comes first, then the environment, then the arguments.
        let leading: Vec<Value> = slot.into_iter().chain(env_ptr).collect();

        let mut arg_vals = Vec::new();
        let mut current_b = block;
        for (i, arg) in args.iter().enumerate() {
            let param_ty = mlir_func_ty.input(i + leading.len()).unwrap();
            let (arg_val, new_b) = call_argument(gen, current_b, arg, param_ty)?;
            arg_vals.push(arg_val);
            current_b = new_b;
        }

        // Cast the raw func ptr to the actual function signature
        let cast_op = OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
            .add_operands(&[actual_ptr_val])
            .add_results(&[actual_func_ty])
            .build()?;
        let cast_ref = current_b.append_operation(cast_op);
        actual_ptr_val = cast_ref.result(0)?.into();

        let mut builder = OperationBuilder::new("func.call_indirect", gen.loc())
            .add_operands(&[actual_ptr_val])
            .add_operands(&leading)
            .add_operands(&arg_vals);
        if let Some(owned) = gen.owned_args_attr(func_args, leading.len()) {
            builder = builder.add_attributes(&[owned]);
        }
        finish_call(gen, current_b, builder, ret_ty, slot, reference)
    }
}

/// The signature of the function that a call through a function value or a closure reaches,
/// as `abi_signature` gives it, from the checker's types of its parameters and its result. A
/// closure's function takes its environment first. Also the lowered result type, whether the
/// result is a reference, and whether the call passes a buffer for the result.
fn indirect_signature<'c>(
    gen: &MeliorGenerator<'c>,
    params: &[syntax::Type],
    ret: &syntax::Type,
    is_closure: bool,
) -> Result<(Type<'c>, Type<'c>, bool, bool), LowerError> {
    let r = gen.lower_type(ret)?;
    let mut a: Vec<_> = if is_closure {
        vec![gen.ptr_ty]
    } else {
        Vec::new()
    };
    for t in params {
        a.push(gen.lower_type(t)?);
    }
    let reference = crate::codegen::flat::borrowed_tensor_memref(ret).is_some();
    let (abi_ret, abi_args) = gen.abi_signature_of(reference, r, &a);
    let slotted = abi_args.len() > a.len();
    let fty = function_type(gen, &abi_args, abi_ret.unwrap_or(gen.none_ty));
    Ok((fty, r, reference, slotted))
}

/// The buffer that a call fills with its statically shaped result of type `ret_ty`. A large
/// result goes on the heap, as a large local does. An element with no width of its own counts
/// as 8 bytes.
fn return_slot<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    ret_ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let elem_bytes = crate::codegen::generator::shaped_element(ret_ty)
        .and_then(crate::codegen::generator::scalar_bits)
        .map_or(8, |bits| u64::from(bits).div_ceil(8));
    let dims = crate::codegen::generator::memref_dims(ret_ty);
    let op = if crate::codegen::fits_on_the_stack(&dims, elem_bytes) {
        "memref.alloca"
    } else {
        "memref.alloc"
    };
    let alloc_op = OperationBuilder::new(op, gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
        )])
        .add_results(&[ret_ty])
        .build()?;
    Ok(block.append_operation(alloc_op).result(0)?.into())
}

/// The value of the call that `builder` has every operand of, as the function's definition
/// gives it back: in `slot`, the buffer for a statically shaped tensor; as the descriptor of the
/// tensor that a reference names; as a value; or as nothing.
fn finish_call<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    builder: OperationBuilder<'c>,
    ret_ty: Type<'c>,
    slot: Option<Value<'c, 'c>>,
    reference: bool,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    if let Some(slot) = slot {
        block.append_operation(builder.build()?);
        return Ok((slot, ret_ty, block));
    }
    if reference {
        // The callee gives back the descriptor of the tensor it names. A reference is a cell
        // that holds a descriptor, so the result goes into a cell here.
        let desc_ty = gen.reference_result_ty(ret_ty);
        let call_ref = block.append_operation(builder.add_results(&[desc_ty]).build()?);
        let desc = call_ref.result(0)?.into();
        let cell = tensor_in_a_slot(gen, &block, desc, desc_ty, ret_ty)?;
        return Ok((cell, ret_ty, block));
    }
    if !ret_ty.is_none() {
        let call_ref = block.append_operation(builder.add_results(&[ret_ty]).build()?);
        return Ok((call_ref.result(0)?.into(), ret_ty, block));
    }
    block.append_operation(builder.build()?);
    // A placeholder for the value of a call that gives nothing. Nothing reads it.
    let dummy_op = OperationBuilder::new("llvm.mlir.constant", gen.loc())
        .add_results(&[gen.i32_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(gen.i32_ty, 0).into(),
        )])
        .build()?;
    Ok((
        block.append_operation(dummy_op).result(0)?.into(),
        gen.none_ty,
        block,
    ))
}

impl<'c> LowerToMelior<'c> for MethodCallExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let MethodCallExpr {
            base,
            method_name,
            args,
            type_args: _,
            span,
        } = self;
        let mut new_args = vec![*base.clone()];
        new_args.extend(args.clone());
        // The compiler wrote this call. So it stays the method of the tensor when the program
        // has a function of the same name.
        gen.generate_expr(
            &Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: None,
                name: method_name.clone(),
                local: None,
                type_args: None,
                args: new_args,
                span: *span,
                by_the_compiler: true,
            }),
            block,
        )
    }
}

impl<'c> LowerToMelior<'c> for InlineMlirExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;

    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let mut mlir_args = Vec::new();
        let mut input_types_str = Vec::new();

        for (name, expr, ty_str) in &self.inputs {
            let (mut val, mut val_ty, block) = gen.generate_expr(expr, block)?;
            // The type the block names for this input, as the program spells it.
            let want = Type::parse(gen.context, ty_str);
            if let Some(inner_ty) =
                memref_in_cell(val_ty).filter(|_| want.is_some_and(is_any_memref))
            {
                // A reference to a tensor: load the tensor, with its own type.
                let load_op = OperationBuilder::new("memref.load", gen.loc())
                    .add_operands(&[val])
                    .add_results(&[inner_ty])
                    .build()?;
                val = block.append_operation(load_op).result(0)?.into();
                val_ty = inner_ty;
            }
            // A tensor can have a static size or the address space of its memory, where the
            // block names another type.
            if let Some(want) = want {
                if gen.is_memref(&val_ty) && gen.is_memref(&want) && val_ty != want {
                    val = crate::codegen::lower::cast_memref(gen, &block, val, val_ty, want)?;
                }
            }
            mlir_args.push(val);
            input_types_str.push(format!("{}: {}", name, ty_str));
        }

        let args_str = input_types_str.join(", ");

        let mut ret_str = String::new();
        let mut call_ret_tys = Vec::new();
        if let Some(ret_ty) = &self.returns {
            let mlir_ret_ty = gen.lower_type(ret_ty)?;
            ret_str = format!("-> {}", mlir_ret_ty);
            call_ret_tys.push(mlir_ret_ty);
        }

        let prefix = crate::codegen::flat::mlir_wrapper_prefix(
            "vx_macro_mlir_",
            gen.functions.keys().map(|n| n.as_ref()),
        );
        let unique_id = format!(
            "{prefix}L{}_C{}_{}",
            self.span.line, self.span.column, gen.mlir_block_counter
        );
        gen.mlir_block_counter += 1;

        let block_str = self.block_str.replace("macro.yield", "return");

        // The CPU copy of a kernel cannot run a block that every thread of a threadgroup runs.
        let attrs = if self.threads.is_some() {
            format!(
                "attributes {{vx.threadgroup_block = \"line {}, column {}\"}}",
                self.span.line, self.span.column
            )
        } else {
            String::new()
        };
        let mlir_source = format!(
            "module {{\n    func.func private @{}({}) {} {} {{\n{}\n    }}\n}}",
            unique_id, args_str, ret_str, attrs, block_str
        );

        gen.context.set_allow_unregistered_dialects(true);
        // A block a programmer can write wrong is a diagnostic, not a crash (Vx#414).
        let parsed_module =
            melior::ir::Module::parse(gen.context, &mlir_source).ok_or_else(|| {
                LowerError::ParseType(format!(
                    "mlir! block at line {}, column {} does not parse:\n{}",
                    self.span.line, self.span.column, mlir_source
                ))
            })?;

        use melior::ir::BlockLike;
        let func_op = parsed_module.body().first_operation().unwrap();
        let cloned_func = (*func_op).clone();

        gen.module.body().append_operation(cloned_func);

        let call_op = OperationBuilder::new("func.call", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "callee"),
                FlatSymbolRefAttribute::new(gen.context, &unique_id).into(),
            )])
            .add_operands(&mlir_args)
            .add_results(&call_ret_tys)
            .build()?;

        let op = block.append_operation(call_op);

        if let Some(ret_ty) = &self.returns {
            Ok((op.result(0)?.into(), gen.lower_type(ret_ty)?, block))
        } else {
            let dummy_val = OperationBuilder::new("arith.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(Type::index(gen.context), 0).into(),
                )])
                .add_results(&[Type::index(gen.context)])
                .build()?;
            Ok((
                block.append_operation(dummy_val).result(0)?.into(),
                Type::index(gen.context),
                block,
            ))
        }
    }
}

impl<'c> LowerToMelior<'c> for ArrayExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let ArrayExpr { elements, span: _ } = self;
        // These three used to be a `panic!` and two `unwrap`s, so an array literal the checker
        // let through killed the compiler instead of reporting anything (Vx#354). E3018 now
        // rejects both shapes with a span before codegen runs; this is the second line of
        // defence, because an internal error is the one outcome that tells the programmer
        // nothing at all.
        if elements.is_empty() {
            return Err(LowerError::from(
                "an empty array literal has no element type to lower".to_string(),
            ));
        }
        if let Some(shape) = self.initializer_shape() {
            return lower_tensor_initializer(gen, None, &shape, self, block);
        }
        let mut vals = Vec::new();
        let mut el_ty = None;
        let mut current_b = block;
        for el in elements {
            let (v, t, new_b) = gen.generate_expr(el, current_b)?;
            vals.push(v);
            current_b = new_b;
            if el_ty.is_none() {
                el_ty = Some(t);
            }
        }
        let el_ty = el_ty.ok_or_else(|| {
            LowerError::from("an array literal produced no element type".to_string())
        })?;
        let num_elements = elements.len();

        // A memref, like every other tensor value this backend produces. `tensor.from_elements`
        // gave the literal a `tensor<Nx...>` that nothing downstream reads -- indexing emits
        // `memref.load`, and no bufferization runs between the two (Vx#422).
        //
        // A non-scalar element has no spelling here, and a `memref<Nx memref<..>>` is a valid
        // type -- so the check has to be its own, else a nested literal reaches the verifier
        // instead of a diagnostic.
        let scalar_element = el_ty.is_integer() || el_ty.is_float() || el_ty.is_index();
        if !scalar_element {
            return Err(LowerError::from(format!(
                "an array literal's elements must be scalars; `{el_ty}` cannot be the \
                 element type of a tensor"
            )));
        }
        let memref_ty: Type = MemRefType::new(el_ty, &[num_elements as i64], None, None).into();

        let alloc = OperationBuilder::new("memref.alloc", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
            )])
            .add_results(&[memref_ty])
            .build()?;
        let buf: Value = current_b.append_operation(alloc).result(0)?.into();

        let index_ty = Type::index(gen.context);
        for (i, v) in vals.into_iter().enumerate() {
            let idx_op = OperationBuilder::new("arith.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(index_ty, i as i64).into(),
                )])
                .add_results(&[index_ty])
                .build()?;
            let idx = current_b.append_operation(idx_op).result(0)?.into();
            let store = OperationBuilder::new("memref.store", gen.loc())
                .add_operands(&[v, buf, idx])
                .build()?;
            current_b.append_operation(store);
        }

        Ok((buf, memref_ty, current_b))
    }
}

impl<'c> LowerToMelior<'c> for MemorySpaceExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        _gen: &mut MeliorGenerator<'c>,
        _block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        panic!("Should not be evaluated directly")
    }
}

impl<'c> LowerToMelior<'c> for TopologyExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        // A topology used as a value lowers to its stable runtime dispatch id
        // (an i32 discriminant, `arch::topology_dispatch_id`). This makes
        // `Topology::GPU` storable (e.g. in `Vec<Topology>`) and comparable at
        // runtime. Comptime placement comparisons are folded before codegen, so
        // a topology reaching here is genuinely being used as a value.
        let i32_ty = gen.i32_ty;
        let id = crate::arch::topology_dispatch_id(&self.top) as i64;
        let op = OperationBuilder::new("arith.constant", gen.loc())
            .add_results(&[i32_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(i32_ty, id).into(),
            )])
            .build()?;
        let val = block.append_operation(op).result(0)?.into();
        Ok((val, i32_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for NumberExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let NumberExpr {
            written: _,
            value: val_str,
            ty: ast_ty_opt,
            span: _,
        } = self;
        let ty = if let Some(ast_ty) = ast_ty_opt {
            gen.lower_type(&syntax::Type::Scalar(ast_ty.clone()))
                .unwrap()
        } else if crate::parser::expr::is_float_literal_spelling(val_str) {
            gen.f32_ty
        } else {
            gen.i32_ty
        };
        if ty.is_float() {
            let v = val_str.parse::<f64>().unwrap();
            let v = ast_ty_opt
                .as_ref()
                .and_then(|e| e.nearest_narrow_value(v))
                .unwrap_or(v);
            let op = OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    FloatAttribute::new(gen.context, ty, v).into(),
                )])
                .build()?;
            let op_ref = block.append_operation(op);
            Ok((op_ref.result(0)?.into(), ty, block))
        } else {
            // The flat path builds the same value in `lower_number_literal`.
            let value = super::integer_constant(gen.context, ty, val_str);
            let op = OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[ty])
                .add_attributes(&[(Identifier::new(gen.context, "value"), value)])
                .build()?;
            let op_ref = block.append_operation(op);
            Ok((op_ref.result(0)?.into(), ty, block))
        }
    }
}

/// The type of the payload at `position` of the variant `vn` of the enum `en`. The type
/// arguments are the ones that the pattern writes, such as `T` of `Result<T, E>::Ok`, or else the
/// ones of the matched value.
pub(crate) fn variant_payload_type(
    gen: &MeliorGenerator<'_>,
    en: &str,
    type_args: Option<&[syntax::Type]>,
    vn: &str,
    position: usize,
    scrutinee_ty: Option<&syntax::Type>,
) -> Option<syntax::Type> {
    let args = match (type_args, scrutinee_ty) {
        (Some(args), _) if !args.is_empty() => args.to_vec(),
        (_, Some(syntax::Type::GenericInstance(_, args))) => args.clone(),
        _ => Vec::new(),
    };
    let base = crate::symbol::Symbol::from(en);
    let declared = gen
        .enums
        .get(&base)?
        .iter()
        .find(|(v, _)| v.as_ref() == vn)?
        .1
        .as_ref()?
        .get(position)?
        .clone();
    let generics = gen.enum_generics.get(&base).cloned().unwrap_or_default();
    let mapping = generics.into_iter().zip(args).collect();
    Some(declared.substitute(&mapping))
}

impl<'c> LowerToMelior<'c> for MatchExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        // Read before the scrutinee is generated, which may set it for its own operands.
        let outer_expected = gen.expected_type;
        // The matched value is a value even when this `match` is a statement. A `match` that
        // `?` became must not read `none` here and give no value.
        gen.expected_type = None;
        let scrutinee = gen.generate_expr(&self.expr, block);
        gen.expected_type = outer_expected;
        let (mut match_val, mut match_ty, block) = scrutinee?;
        let mut matched_reference = None;
        // `match self` with `self : &Op`: the scrutinee is a pointer, and the arms read the
        // tag out of the enum it points at.
        if match_ty == gen.ptr_ty {
            if let Some(subject_ty @ syntax::Type::Borrow { .. }) = gen.infer_ast_type(&self.expr) {
                let syntax::Type::Borrow { inner, .. } = &subject_ty else {
                    unreachable!("the pattern above is a reference");
                };
                let enum_ty = gen.lower_type(inner)?;
                if self.binds_references {
                    matched_reference = Some((match_val, subject_ty.clone()));
                }
                match_val = block
                    .append_operation(
                        OperationBuilder::new("llvm.load", gen.loc())
                            .add_operands(&[match_val])
                            .add_results(&[enum_ty])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                match_ty = enum_ty;
            }
        }

        // The match yields a value exactly when an arm ends in a tail expression -- the same
        // rule the checker uses to type it. The merge block then takes that value as a block
        // argument and each arm branches with its own, which is what makes the match evaluate
        // to what its arms say. The type comes from the first such arm rather than from
        // `expected_type`, which is unset for an unannotated `let`.
        let tail_arms: Vec<_> = self
            .arms
            .iter()
            .filter_map(|arm| match arm.body.last() {
                Some(syntax::Statement::ExprStmt(syntax::stmt::ExprStmtStmt {
                    expr,
                    has_semi: false,
                    ..
                })) if syntax::expr::block_gives_a_value(&arm.body) => Some((arm, expr)),
                _ => None,
            })
            .collect();
        let tail_expr = tail_arms.first().map(|(_, e)| *e);
        // A pattern such as `Option::Some(x)` names no type arguments. The scrutinee has them.
        let scrutinee_ty = gen.infer_ast_type(&self.expr);
        // The fallback to `expected_type` applies only when there *is* a tail expression whose
        // type could not be inferred. Applying it to a match with no tail expression at all
        // would make a statement-position match look value-producing, and every arm would then
        // have to yield something it never had.
        // A statement `match` produces no value, whatever its arms end in: a trailing `if` or
        // `unsafe { }` there is a statement too.
        let in_statement = outer_expected == Some(gen.none_ty);
        // Every arm gives the same type, so the first arm whose value has a known type decides
        // it. `r * 3` with a payload binding `r` has none, but a later `0` arm does.
        let arm_value_ty = |gen: &MeliorGenerator<'c>, arm: &syntax::MatchArm, e: &Expr| match e {
            // `infer_ast_type` has no arm for a bare literal, and an arm body is usually
            // exactly that. Read the literal's own type, which the checker stamps, and fall
            // back to how the parser would have typed it.
            Expr::Number(n) => {
                let elem = n
                    .ty
                    .clone()
                    .unwrap_or_else(|| crate::parser::expr::default_number_elem(n.value.as_ref()));
                gen.lower_type(&syntax::Type::Scalar(elem)).ok()
            }
            other => gen
                .infer_match_arm_ast_type(arm, scrutinee_ty.as_ref(), self.binds_references)
                .or_else(|| match other {
                    // `r * 3`: the checker gives the operands' type, which is the result's.
                    Expr::BinaryOp(b) if b.op != syntax::expr::BinaryOp::MatMul => {
                        b.operand_ty.clone().map(syntax::Type::Scalar)
                    }
                    _ => None,
                })
                .and_then(|t| gen.lower_type(&t).ok()),
        };
        let value_ty = if tail_expr.is_none() || in_statement {
            None
        } else {
            tail_arms
                .iter()
                .find_map(|(arm, e)| arm_value_ty(gen, arm, e))
                .or(gen.expected_type)
        };
        // An arm gives a value, so the placeholder below would replace it with a wrong one.
        if tail_expr.is_some() && !in_statement && value_ty.is_none() {
            return Err(LowerError::ParseType(
                "cannot find the type of the value that this `match` gives".to_string(),
            ));
        }

        let parent_region = block.parent_region().unwrap();
        let merge_block = match value_ty {
            Some(ty) => parent_region.append_block(melior::ir::Block::new(&[(ty, gen.loc())])),
            None => parent_region.append_block(melior::ir::Block::new(&[])),
        };
        // The checker binds references, so the arms need the address of the enum.
        if self.binds_references && matched_reference.is_none() {
            return Err(LowerError::from(
                "a `match` through a reference whose value is not an address".to_string(),
            ));
        }
        generate_match_chain(
            gen,
            &self.arms,
            match_val,
            match_ty,
            matched_reference.as_ref(),
            scrutinee_ty.as_ref(),
            block,
            merge_block,
            value_ty,
        )?;
        let block = merge_block;

        if let Some(ty) = value_ty {
            return Ok((block.argument(0)?.into(), ty, block));
        }

        // No arm ends in a tail expression, so the match produces nothing of its own. There
        // are two ways to arrive here and they need different answers.
        //
        // A match written as a statement is the ordinary one: nothing reads the result, and a
        // placeholder is the whole story.
        //
        // The other is a match whose arms each `return`. The parser turns a trailing match into
        // `return match ...`, so the caller is waiting for a value of the function's return
        // type. Control reaches the merge block only when no arm matches the value, as for a
        // number with no `_` arm. Then, as with the default code generator, a number gives 0, a
        // pointer gives null, and any other type stops the program.
        // A `void` function's return type lowers to MLIR's `none`, which is not a value any
        // operation can produce -- and a void caller has nothing to receive anyway, so the
        // placeholder below is the right answer there.
        if let Some(ty) = outer_expected.filter(|t| !t.is_none()) {
            let is_integer =
                melior::ir::r#type::IntegerType::try_from(ty).is_ok_and(|int| int.is_signless());
            let op = if is_integer {
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        IntegerAttribute::new(ty, 0).into(),
                    )])
                    .build()?
            } else if ty.is_float() {
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        FloatAttribute::new(gen.context, ty, 0.0).into(),
                    )])
                    .build()?
            } else if ty == gen.ptr_ty {
                OperationBuilder::new("llvm.mlir.zero", gen.loc())
                    .add_results(&[ty])
                    .build()?
            } else {
                let never = OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[gen.i1_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        IntegerAttribute::new(gen.i1_ty, 0).into(),
                    )])
                    .build()?;
                let never = block.append_operation(never).result(0)?.into();
                block.append_operation(
                    OperationBuilder::new("cf.assert", gen.loc())
                        .add_operands(&[never])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "msg"),
                            StringAttribute::new(
                                gen.context,
                                "no arm of the match returned a value",
                            )
                            .into(),
                        )])
                        .build()?,
                );
                OperationBuilder::new("llvm.mlir.undef", gen.loc())
                    .add_results(&[ty])
                    .build()?
            };
            let op_ref = block.append_operation(op);
            return Ok((op_ref.result(0)?.into(), ty, block));
        }
        let ty = melior::ir::r#type::IntegerType::new(gen.context, 32).into();
        let op = OperationBuilder::new("arith.constant", gen.loc())
            .add_results(&[ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(ty, 0).into(),
            )])
            .build()?;
        let op_ref = block.append_operation(op);
        Ok((op_ref.result(0)?.into(), ty, block))
    }
}

/// Reads the bits of `val` back as type `to`, through a stack slot of type `slot`. `slot` is
/// an enum's byte slot, which is at least as large as either type. The stack slot goes at the
/// start of the region being lowered, so a loop does not make a new one on each pass.
pub(crate) fn reinterpret_through_memory<'c>(
    gen: &MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    to: Type<'c>,
    slot: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let entry = block
        .parent_region()
        .and_then(|r| r.first_block())
        .ok_or_else(|| LowerError::from("a block outside any region".to_string()))?;
    let one = entry.insert_operation(
        0,
        OperationBuilder::new("llvm.mlir.constant", gen.loc())
            .add_results(&[gen.i32_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(gen.i32_ty, 1).into(),
            )])
            .build()?,
    );
    let ptr: Value<'c, 'c> = entry
        .insert_operation_after(
            one,
            OperationBuilder::new("llvm.alloca", gen.loc())
                .add_operands(&[one.result(0)?.into()])
                .add_results(&[gen.ptr_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "elem_type"),
                    TypeAttribute::new(slot).into(),
                )])
                .build()?,
        )
        .result(0)?
        .into();
    block.append_operation(
        OperationBuilder::new("llvm.store", gen.loc())
            .add_operands(&[val, ptr])
            .build()?,
    );
    let load = OperationBuilder::new("llvm.load", gen.loc())
        .add_operands(&[ptr])
        .add_results(&[to])
        .build()?;
    Ok(block.append_operation(load).result(0)?.into())
}

/// Resizes an enum payload to the width of the slot that holds it.
///
/// A slot is sized for the widest variant, so a narrower variant is zero-extended into
/// it. The AST path then binds a matched payload at the slot type rather than at its own
/// variant's type, so the value coming back is too wide and is truncated here. Either
/// direction round-trips the bits, so the signedness this path no longer knows does not
/// matter. A genuinely too-wide value cannot reach this point: E3008 rejects it.
pub(crate) fn fit_payload_to_slot<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    payload_val: Value<'c, 'c>,
    payload_ty: &Type<'c>,
    slot_ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    // A byte slot holds payloads of different kinds. The payload goes in as its bits.
    if gen.is_llvm_array(slot_ty) && *payload_ty != slot_ty {
        if is_any_memref(*payload_ty) {
            return Err(LowerError::from(format!(
                "the legacy code generator cannot put a {payload_ty} in an enum whose variants \
                 carry different kinds of payload"
            )));
        }
        let mut val = payload_val;
        if payload_ty.is_index() {
            let cast = OperationBuilder::new("arith.index_cast", gen.loc())
                .add_operands(&[val])
                .add_results(&[gen.i64_ty])
                .build()?;
            val = block.append_operation(cast).result(0)?.into();
        }
        return reinterpret_through_memory(gen, block, val, slot_ty, slot_ty);
    }
    // Integers only. Reinterpreting an integer into a float slot would make a denormal
    // that a copy may flush to zero, which is the hazard
    // `tests/optimizations/pass/enum_payload_per_variant.vx` records.
    let int_bits = |t: Type<'c>| {
        melior::ir::r#type::IntegerType::try_from(t)
            .ok()
            .filter(|int| int.is_signless())
            .map(|int| int.width())
    };
    // A loop variable is an `index` in MLIR and an integer in Vx, and `index` is not a type a
    // struct can hold, so it is cast to the slot's integer type.
    if payload_ty.is_index() && int_bits(slot_ty).is_some() {
        let cast = OperationBuilder::new("arith.index_cast", gen.loc())
            .add_operands(&[payload_val])
            .add_results(&[slot_ty])
            .build()?;
        return Ok(block.append_operation(cast).result(0)?.into());
    }
    // A float in an integer slot goes in as its bits.
    let mut payload_val = payload_val;
    let mut payload_ty = *payload_ty;
    if payload_ty.is_float() && int_bits(slot_ty).is_some() {
        let bits = crate::codegen::generator::scalar_bits(payload_ty)
            .ok_or_else(|| LowerError::from(format!("a float of no width: {payload_ty}")))?;
        let as_int: Type = melior::ir::r#type::IntegerType::new(gen.context, bits).into();
        let cast = OperationBuilder::new("arith.bitcast", gen.loc())
            .add_operands(&[payload_val])
            .add_results(&[as_int])
            .build()?;
        payload_val = block.append_operation(cast).result(0)?.into();
        payload_ty = as_int;
    }
    let (Some(have), Some(want)) = (int_bits(payload_ty), int_bits(slot_ty)) else {
        return Ok(payload_val);
    };
    if have == want {
        return Ok(payload_val);
    }
    let op = if have < want {
        "arith.extui"
    } else {
        "arith.trunci"
    };
    let cast = OperationBuilder::new(op, gen.loc())
        .add_operands(&[payload_val])
        .add_results(&[slot_ty])
        .build()?;
    Ok(block.append_operation(cast).result(0)?.into())
}

fn enum_tag_constant<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    ty: Type<'c>,
    value: u64,
) -> Result<Value<'c, 'c>, LowerError> {
    if ty.is_llvm_pointer_type() {
        return Ok(block
            .append_operation(
                OperationBuilder::new("llvm.mlir.zero", gen.loc())
                    .add_results(&[ty])
                    .build()?,
            )
            .result(0)?
            .into());
    }
    let op = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(ty, value as i64).into(),
        )])
        .build()?;
    Ok(block.append_operation(op).result(0)?.into())
}

fn insert_enum_value_at_path<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    ty: Type<'c>,
    path: &[i64],
    value: Value<'c, 'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let Some((&index, rest)) = path.split_first() else {
        return Ok(value);
    };
    let index = usize::try_from(index)
        .map_err(|_| LowerError::from(format!("invalid enum field index {index}")))?;
    let fields = crate::codegen::generator::llvm_struct_fields(ty);
    let field_ty = *fields.get(index).ok_or_else(|| {
        LowerError::from(format!("enum field index {index} is outside type {ty}"))
    })?;
    let child = insert_enum_value_at_path(gen, block, field_ty, rest, value)?;
    let undef = block
        .append_operation(
            OperationBuilder::new("llvm.mlir.undef", gen.loc())
                .add_results(&[ty])
                .build()?,
        )
        .result(0)?
        .into();
    let insert = OperationBuilder::new("llvm.insertvalue", gen.loc())
        .add_operands(&[undef, child])
        .add_results(&[ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "position"),
            DenseI64ArrayAttribute::new(gen.context, &[index as i64]).into(),
        )])
        .build()?;
    Ok(block.append_operation(insert).result(0)?.into())
}

impl<'c> LowerToMelior<'c> for EnumVariantExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let EnumVariantExpr {
            enum_name,
            variant_name,
            payload,
            span: _,
            type_args,
        } = self;

        let mut tag_val = 0;
        let mut enum_ty = gen.i32_ty;
        let mut has_payload = false;

        if let Some(enum_def) = gen.enums.get(enum_name) {
            for (i, v) in enum_def.iter().enumerate() {
                if *v.0 == **variant_name {
                    tag_val = i as i64;
                    break;
                }
            }
            // An instance of a generic enum with a payload, such as `Option<i32>`, lowers to a
            // `{tag, payload}` struct.
            let generic = type_args.as_ref().is_some_and(|args| !args.is_empty());
            if generic && crate::codegen::generator::enum_has_payload(enum_def) {
                enum_ty = gen.lower_type(&self.ty())?;
                has_payload = true;
            } else if let Some(ty) = gen.enum_payload_type(enum_name) {
                // A non-generic enum with a payload has the same `{tag, payload}` shape.
                enum_ty = ty;
                has_payload = true;
            }
        }

        let variant_ordinal = tag_val;
        if !has_payload {
            let tag_val = enum_tag_constant(gen, &block, gen.i32_ty, variant_ordinal as u64)?;
            return Ok((tag_val, gen.i32_ty, block));
        }

        // We have an enum payload struct.
        let struct_ty = enum_ty;
        let tag_layout = gen
            .enum_tag_layout(struct_ty)
            .ok_or_else(|| LowerError::from(format!("enum type {struct_ty} has no tag layout")))?;
        let mut block = block;
        let undef = || -> Result<Value<'c, 'c>, LowerError> {
            Ok(block
                .append_operation(
                    OperationBuilder::new("llvm.mlir.undef", gen.loc())
                        .add_results(&[struct_ty])
                        .build()?,
                )
                .result(0)?
                .into())
        };
        let mut struct_val = match &tag_layout {
            crate::layout::EnumTagLayout::Explicit { .. } => {
                let start = block
                    .append_operation(
                        OperationBuilder::new("llvm.mlir.undef", gen.loc())
                            .add_results(&[struct_ty])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                let tag_val = enum_tag_constant(gen, &block, gen.i32_ty, variant_ordinal as u64)?;
                let insert_tag_op = OperationBuilder::new("llvm.insertvalue", gen.loc())
                    .add_operands(&[start, tag_val])
                    .add_results(&[struct_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "position"),
                        melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &[0])
                            .into(),
                    )])
                    .build()?;
                block.append_operation(insert_tag_op).result(0)?.into()
            }
            crate::layout::EnumTagLayout::Niche { tag, .. } => {
                let index = usize::try_from(variant_ordinal).map_err(|_| {
                    LowerError::from(format!(
                        "enum variant ordinal {variant_ordinal} is outside its tag"
                    ))
                })?;
                match tag.variants.get(index) {
                    Some(crate::layout::EnumVariantTag::Sentinel(value)) => {
                        let (path, scalar_ty) = gen.niche_tag_path(struct_ty, tag)?;
                        let sentinel = enum_tag_constant(gen, &block, scalar_ty, *value)?;
                        insert_enum_value_at_path(gen, &block, struct_ty, &path, sentinel)?
                    }
                    Some(crate::layout::EnumVariantTag::Payload) => undef()?,
                    None => {
                        return Err(LowerError::from(format!(
                            "enum variant ordinal {variant_ordinal} is outside its tag"
                        )));
                    }
                }
            }
        };

        if let Some(payload_exprs) = payload {
            // Each element of the payload goes in the slot for its position.
            let slots = gen.enum_payload_slots(struct_ty);
            for (i, payload_expr) in payload_exprs.iter().enumerate() {
                let inferred_ty = gen.infer_ast_type(payload_expr);
                let rank = inferred_ty.as_ref().and_then(|ty| {
                    match crate::codegen::generator::tensor_payload_of(ty) {
                        Some(syntax::Type::Tensor(_, dims, _)) => Some(dims.len()),
                        _ => None,
                    }
                });
                let (mut payload_val, mut payload_val_ty, next) =
                    gen.generate_expr(payload_expr, block)?;
                block = next;
                // A memref that goes in a slot for a descriptor is a tensor whose type the
                // expression does not show, such as `unsafe { Distinct(t) }`.
                let rank = rank.or_else(|| {
                    let memref = melior::ir::r#type::MemRefType::try_from(payload_val_ty).ok()?;
                    let rank = memref.rank();
                    (*slots.get(i)? == gen.tensor_descriptor_ty(rank)).then_some(rank)
                });
                // A tensor goes in as its descriptor.
                if let Some(rank) = rank {
                    payload_val = tensor_into_field(
                        gen,
                        &block,
                        payload_val,
                        payload_val_ty,
                        payload_val_ty,
                        rank,
                    )?;
                    payload_val_ty = payload_val.r#type();
                }
                let slot = *slots.get(i).ok_or_else(|| {
                    crate::codegen::lower::LowerError::from(format!(
                        "enum variant {enum_name}::{variant_name} has more payload values than \
                         its type has slots"
                    ))
                })?;
                let payload_val =
                    fit_payload_to_slot(gen, block, payload_val, &payload_val_ty, slot)?;
                let insert_payload_op = OperationBuilder::new("llvm.insertvalue", gen.loc())
                    .add_operands(&[struct_val, payload_val])
                    .add_results(&[struct_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "position"),
                        melior::ir::attribute::DenseI64ArrayAttribute::new(
                            gen.context,
                            &[super::enum_payload_field(gen, struct_ty, i) as i64],
                        )
                        .into(),
                    )])
                    .build()?;
                struct_val = block.append_operation(insert_payload_op).result(0)?.into();
            }
        }

        Ok((struct_val, struct_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for VecMacroExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let mut el_ty = syntax::ElementType::F32;
        if !self.elements.is_empty() {
            if let Some(syntax::Type::Scalar(t)) = gen.infer_ast_type(&self.elements[0]) {
                el_ty = t;
            } else if let Some(syntax::Type::Struct(s, _)) = gen.infer_ast_type(&self.elements[0]) {
                if s == "String".into() {
                    // String is equivalent to pointer, but generic instantiation requires element type
                }
            }
        }

        let type_suffix = match el_ty {
            syntax::ElementType::I32 => "i32",
            syntax::ElementType::F32 => "f32",
            syntax::ElementType::I64 => "i64",
            syntax::ElementType::F64 => "f64",
            syntax::ElementType::Bool => "Bool",
            _ => {
                if let Some(syntax::Type::Struct(s, _)) =
                    gen.infer_ast_type(self.elements.first().unwrap_or(&Expr::Number(NumberExpr {
                        written: None,
                        value: "0".into(),
                        ty: None,
                        span: Span::default(),
                    })))
                {
                    if s == "String".into() {
                        "String"
                    } else {
                        "f32"
                    }
                } else {
                    "f32"
                }
            }
        };

        let new_call = Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: None,
            name: format!("Vec_{}::new", type_suffix).into(),
            local: None,
            args: vec![],
            type_args: None,
            span: self.span,
            by_the_compiler: false,
        });

        let (vec_val, vec_ty, block) = gen.generate_expr(&new_call, block)?;

        let i32_ty = gen.i32_ty;
        let c1_op = block.append_operation(
            OperationBuilder::new("llvm.mlir.constant", gen.loc())
                .add_results(&[i32_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(i32_ty, 1).into(),
                )])
                .build()?,
        );
        let c1 = c1_op.result(0)?.into();

        let ptr_ty = gen.ptr_ty;
        let alloca_op = block.append_operation(
            OperationBuilder::new("llvm.alloca", gen.loc())
                .add_operands(&[c1])
                .add_results(&[ptr_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "elem_type"),
                    TypeAttribute::new(vec_ty).into(),
                )])
                .build()?,
        );
        let ptr_val = alloca_op.result(0)?.into();

        block.append_operation(
            OperationBuilder::new("llvm.store", gen.loc())
                .add_operands(&[vec_val, ptr_val])
                .build()?,
        );

        let tmp_vec_name = format!("__vec_ptr_{}", gen.string_counter);
        gen.string_counter += 1;
        let tmp_vec = gen.declare_new(&tmp_vec_name);
        gen.env.insert(tmp_vec, (ptr_val, vec_ty));
        gen.allocs.insert(tmp_vec);

        for el in &self.elements {
            let push_call = Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: None,
                name: format!("Vec_{}::push", type_suffix).into(),
                local: None,
                args: vec![
                    Expr::Borrow(BorrowExpr {
                        expr: Box::new(Expr::Identifier(IdentifierExpr {
                            local: Some(tmp_vec),
                            name: tmp_vec_name.clone().into(),
                            span: Span::default(),
                        })),
                        is_mut: true,
                        span: Span::default(),
                    }),
                    el.clone(),
                ],
                type_args: None,
                span: self.span,
                by_the_compiler: false,
            });
            gen.generate_expr(&push_call, block)?;
        }

        let load_op = block.append_operation(
            OperationBuilder::new("llvm.load", gen.loc())
                .add_operands(&[ptr_val])
                .add_results(&[vec_ty])
                .build()?,
        );
        Ok((load_op.result(0)?.into(), vec_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for ClosureExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;

    fn lower(
        &self,
        _gen: &mut MeliorGenerator<'c>,
        _block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        unreachable!("ClosureExpr should be transformed to StructInitExpr by Sema")
    }
}

/// Switches the `vx_print_*` helpers to standard error, or back, around an `eprint!` or a `panic`.
fn switch_print_stream<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    to_stderr: bool,
) -> Result<(), LowerError> {
    let on = OperationBuilder::new("llvm.mlir.constant", gen.loc())
        .add_results(&[gen.i32_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(gen.i32_ty, i64::from(to_stderr)).into(),
        )])
        .build()?;
    let on = block.append_operation(on).result(0)?.into();
    let i32_ty = gen.i32_ty;
    super::call_runtime_fn(gen, block, "vx_print_to_stderr", &[(on, i32_ty)], i32_ty)?;
    Ok(())
}

impl<'c> LowerToMelior<'c> for syntax::expr::PrintExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        // An argument such as `a && b` ends in a new block, and the next argument goes there.
        let mut block = block;
        if self.to_stderr {
            switch_print_stream(gen, block, true)?;
        }
        // Every argument is evaluated, left to right, before anything is printed, so a call in an
        // argument that prints cannot split the line.
        let mut values = Vec::with_capacity(self.args.len());
        for arg in &self.args {
            // `t as Tensor<u32, []>` only marks a rank-0 tensor of an unsigned type for print:
            // the tensor itself is read, and its one value is printed below.
            let value = match arg {
                Expr::AsCast(c) if matches!(&c.target_ty, syntax::Type::Tensor(_, dims, _) if dims.is_empty()) => {
                    &*c.expr
                }
                other => other,
            };
            // A `println!(..);` statement expects no value, but each argument gives one. Without
            // this reset, an `if` or a `match` argument takes the `none` type of the statement.
            let prev_expected = gen.expected_type.take();
            let lowered = gen.generate_expr(value, block);
            gen.expected_type = prev_expected;
            let (arg_val, arg_ty, next) = lowered?;
            block = next;
            values.push((arg, arg_val, arg_ty));
        }
        for (i, (arg, arg_val, arg_ty)) in values.into_iter().enumerate() {
            // A rank-0 tensor prints its one value. The result of an operator on borrowed
            // tensors has the type of a borrow here.
            let rank_zero = match gen.infer_ast_type(arg) {
                Some(syntax::Type::Tensor(_, dims, _)) => dims.is_empty(),
                Some(syntax::Type::Borrow { inner, .. }) => {
                    matches!(&*inner, syntax::Type::Tensor(_, dims, _) if dims.is_empty())
                }
                _ => false,
            };
            let (arg_val, arg_ty) = if rank_zero {
                load_rank_zero(gen, &block, arg_val, arg_ty)?
            } else {
                (arg_val, arg_ty)
            };
            if let Some(decimals) = self.precision(i) {
                // `{:.N}`: the runtime prints the float with `N` decimals. An `f32` widens to
                // `f64` with no change of value, so one helper prints both.
                let wide = if arg_ty.is_f64() {
                    arg_val
                } else if arg_ty.is_f32() {
                    block
                        .append_operation(
                            OperationBuilder::new("arith.extf", gen.loc())
                                .add_operands(&[arg_val])
                                .add_results(&[gen.f64_ty])
                                .build()?,
                        )
                        .result(0)?
                        .into()
                } else {
                    return Err(LowerError::from(format!(
                        "`{{:.N}}` prints a float, not a value of type {arg_ty}"
                    )));
                };
                let digits = block
                    .append_operation(
                        OperationBuilder::new("arith.constant", gen.loc())
                            .add_attributes(&[(
                                Identifier::new(gen.context, "value"),
                                IntegerAttribute::new(gen.i32_ty, i64::from(decimals)).into(),
                            )])
                            .add_results(&[gen.i32_ty])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                super::call_runtime_fn(
                    gen,
                    block,
                    "vx_print_f64_fixed",
                    &[(wide, gen.f64_ty), (digits, gen.i32_ty)],
                    gen.i32_ty,
                )?;
                continue;
            }
            if let Some((fn_name, arg_val, arg_ty)) =
                super::pick_scalar_print(gen, block, arg, arg_val, arg_ty)?
            {
                super::call_scalar_print(gen, block, fn_name, arg_val, arg_ty)?;
                continue;
            }

            let mut arg_val = arg_val;
            // A `String` prints its bytes: the `data` and `len` fields of its `bytes`, a
            // `Vec<u8>`. A reference to a `String`, such as `&s` or `v.get_ref(0)`, is a pointer
            // to it, and the `String` is read through it.
            let string_ast_ty = match gen.infer_ast_type(arg) {
                Some(syntax::Type::Borrow { inner, .. }) => Some(*inner),
                Some(t) => Some(t),
                None => None,
            }
            .filter(|t| matches!(t, syntax::Type::Struct(n, _) if n.as_ref() == "String"));
            if let Some(string_ast_ty) = string_ast_ty {
                let string_ty = gen.lower_type(&string_ast_ty)?;
                if arg_ty == gen.ptr_ty {
                    arg_val = block
                        .append_operation(
                            OperationBuilder::new("llvm.load", gen.loc())
                                .add_operands(&[arg_val])
                                .add_results(&[string_ty])
                                .build()?,
                        )
                        .result(0)?
                        .into();
                } else if arg_ty != string_ty {
                    return Err(LowerError::from(format!(
                        "print expected a String, not a value of type {arg_ty}"
                    )));
                }
                let field = |position: &str, ty: Type<'c>| -> Result<Value<'c, 'c>, LowerError> {
                    Ok(block
                        .append_operation(
                            OperationBuilder::new("llvm.extractvalue", gen.loc())
                                .add_operands(&[arg_val])
                                .add_results(&[ty])
                                .add_attributes(&[(
                                    Identifier::new(gen.context, "position"),
                                    Attribute::parse(gen.context, position).ok_or_else(|| {
                                        LowerError::from("a field position of a String".to_string())
                                    })?,
                                )])
                                .build()?,
                        )
                        .result(0)?
                        .into())
                };
                let data = field("array<i64: 0, 0>", gen.ptr_ty)?;
                let len = field("array<i64: 0, 1>", gen.i32_ty)?;
                let (ptr_ty, i32_ty) = (gen.ptr_ty, gen.i32_ty);
                super::call_runtime_fn(
                    gen,
                    block,
                    "vx_print_bytes",
                    &[(data, ptr_ty), (len, i32_ty)],
                    i32_ty,
                )?;
                continue;
            }
            if arg_ty != gen.ptr_ty {
                return Err(LowerError::from(format!(
                    "print cannot print a value of type {arg_ty}"
                )));
            }
            let (ptr_ty, i32_ty) = (gen.ptr_ty, gen.i32_ty);
            super::call_runtime_fn(gen, block, "vx_print_str", &[(arg_val, ptr_ty)], i32_ty)?;
        }
        if self.to_stderr {
            switch_print_stream(gen, block, false)?;
        }

        let dummy_op = OperationBuilder::new("llvm.mlir.constant", gen.loc())
            .add_results(&[gen.i32_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(gen.i32_ty, 0).into(),
            )])
            .build()?;

        Ok((
            block.append_operation(dummy_op).result(0)?.into(),
            gen.i32_ty,
            block,
        ))
    }
}

impl<'c> LowerToMelior<'c> for syntax::expr::PrintlnExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        // First, reuse PrintExpr logic for arguments
        let mut block = block;
        if self.to_stderr {
            switch_print_stream(gen, block, true)?;
        }
        if !self.args.is_empty() {
            let print_expr = syntax::expr::PrintExpr {
                args: self.args.clone(),
                span: self.span,
                to_stderr: false,
                precisions: self.precisions.clone(),
            };
            block = print_expr.lower(gen, block)?.2;
        }

        // Then emit a call to vx_println()
        if !gen.functions.contains_key("vx_println") {
            let func_ty = Type::parse(gen.context, "() -> i32").unwrap();

            let func_decl = OperationBuilder::new("func.func", gen.loc())
                .add_attributes(&[
                    (
                        Identifier::new(gen.context, "sym_name"),
                        StringAttribute::new(gen.context, "vx_println").into(),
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
                .insert("vx_println".to_string().into(), (gen.i32_ty, vec![]));
        }

        let name_attr = FlatSymbolRefAttribute::new(gen.context, "vx_println");
        let call_op = OperationBuilder::new("func.call", gen.loc())
            .add_results(&[gen.i32_ty])
            .add_attributes(&[(Identifier::new(gen.context, "callee"), name_attr.into())])
            .build()?;
        let status = block.append_operation(call_op).result(0)?.into();
        if self.to_stderr {
            switch_print_stream(gen, block, false)?;
        }

        Ok((status, gen.i32_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for syntax::expr::SizeOfExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;

    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let size: i64 = match &self.target_ty {
            // Scalar byte size from the single width source (`scalar_size_align` -> `ElementType::bits`),
            // rather than a fourth hand-maintained per-type table; also sizes sub-byte scalars (`i4` = 1)
            // that the old match dropped to the `_ => 8` fallback.
            syntax::Type::Scalar(e) => crate::layout::scalar_size_align(e)
                .map(|(s, _)| s as i64)
                .unwrap_or(8),
            // A reference to a tensor is the tensor's descriptor, as in a struct field.
            ty @ syntax::Type::Borrow { inner, .. }
                if matches!(**inner, syntax::Type::Tensor(..)) =>
            {
                gen.type_size_align(ty, 0)
                    .map(|(s, _)| s as i64)
                    .unwrap_or(8)
            }
            syntax::Type::Pointer(..) | syntax::Type::Borrow { .. } | syntax::Type::Ref(..) => 8,
            // A nominal struct (or a monomorphized generic instance of one) gets its *real* layout
            // size, not the old hardcoded `8` — otherwise a `Vec<struct>`'s element buffer sized by
            // `sizeof<T>()` under-allocates and its element stores run out of bounds (a `Vec<Vec<T>>`
            // UB). Falls back to `8` for a type the layout pass doesn't model (tensor, closure). (#242)
            ty @ (syntax::Type::Struct(..)
            | syntax::Type::GenericInstance(..)
            | syntax::Type::Tensor(..)
            | syntax::Type::Simd(..)) => gen
                .type_size_align(ty, 0)
                .map(|(s, _)| s as i64)
                .unwrap_or(8),
            // An unbound type parameter has no size, and the checker refuses the call that
            // would bring one here, so this is an internal error rather than a case for 8.
            ty @ syntax::Type::Generic(..) => {
                return Err(LowerError::from(format!(
                    "internal: sizeof of a generic type reached codegen (should have been \
                     monomorphized): {:?}",
                    ty
                )));
            }
            _ => 8,
        };

        let size_ty = gen.i64_ty;
        let const_op = OperationBuilder::new("arith.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(size_ty, size).into(),
            )])
            .add_results(&[size_ty])
            .build()?;

        let const_op = block.append_operation(const_op);
        Ok((const_op.result(0)?.into(), size_ty, block))
    }
}

impl<'c> LowerToMelior<'c> for syntax::expr::AsCastExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;

    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        // A slice `as` converts each element: the value widens to a `vector<Dxf32>`, and a cast
        // to a half type narrows it.
        let tensor_dims = match self.source_ty.as_ref() {
            Some(syntax::Type::Tensor(_, dims, _)) => Some(dims),
            Some(syntax::Type::Borrow { inner, .. }) => match &**inner {
                syntax::Type::Tensor(_, dims, _) => Some(dims),
                _ => None,
            },
            _ => None,
        };
        if let Some(dims) =
            tensor_dims.filter(|_| matches!(&self.target_ty, syntax::Type::Scalar(_)))
        {
            let (val, mut val_ty, block) = gen.generate_expr(&self.expr, block)?;
            // A borrowed tensor arrives as the slot that holds it.
            let val = load_tensor_slot(gen, &block, val, &mut val_ty)?;
            // A tensor in memory: a new tensor of each element cast.
            if val_ty.is_mem_ref() {
                let target = gen.lower_type(&self.target_ty)?;
                let elements = match (self.source_ty.as_ref(), &self.target_ty) {
                    (Some(syntax::Type::Tensor(from, ..)), syntax::Type::Scalar(to)) => (from, to),
                    (Some(syntax::Type::Borrow { inner, .. }), syntax::Type::Scalar(to)) => {
                        match &**inner {
                            syntax::Type::Tensor(from, ..) => (from, to),
                            _ => unreachable!("tensor_dims found a tensor"),
                        }
                    }
                    _ => unreachable!("tensor_dims found a tensor and a scalar target"),
                };
                return lower_tensor_cast(gen, block, val, val_ty, target, elements);
            }
            {
                let d = dims[0]
                    .literal()
                    .and_then(|v| v.parse::<u64>().ok())
                    .ok_or_else(|| {
                        LowerError::from(
                            "a cast over a slice whose length is not known".to_string(),
                        )
                    })?;
                let wide = to_vector(gen, val, val_ty, d, Type::float32(gen.context), block)?;
                let target = gen.lower_type(&self.target_ty)?;
                let result = if target.is_f32() {
                    wide
                } else if is_half(target) {
                    let op = OperationBuilder::new("arith.truncf", gen.loc())
                        .add_operands(&[wide])
                        .add_results(&[Type::vector(&[d], target)])
                        .build()?;
                    block.append_operation(op).result(0)?.into()
                } else {
                    return Err(LowerError::from(format!(
                        "a cast of a slice to `{target}` has no lowering on the AST code generator"
                    )));
                };
                let result_ty = result.r#type();
                return Ok((result, result_ty, block));
            }
        }
        let (source_val, _source_ty, block) = gen.generate_expr(&self.expr, block)?;
        // `v as f32` on a vector: each lane cast, as one number.
        if let (Some(syntax::Type::Simd(from, lanes)), syntax::Type::Scalar(to)) =
            (self.source_ty.as_ref(), &self.target_ty)
        {
            let lanes = *lanes;
            let to_ty = gen.lower_type(&self.target_ty)?;
            let from_ty = VectorType(_source_ty).element();
            let vector_ty = Type::vector(&[lanes as u64], to_ty);
            // From integer lanes, one conversion of the whole vector, as the flat code generator
            // makes. A float saturates on its way to an integer, so it goes lane by lane.
            if !from.is_float() && *to != syntax::ElementType::USize {
                let op = crate::codegen::flat::cast_op(from, to).ok_or_else(|| {
                    LowerError::from(format!("a cast of a vector of {from} to {to}"))
                })?;
                if op.is_empty() {
                    return Ok((source_val, vector_ty, block));
                }
                let cast = OperationBuilder::new(op, gen.loc())
                    .add_operands(&[source_val])
                    .add_results(&[vector_ty])
                    .build()?;
                let result = block.append_operation(cast).result(0)?.into();
                return Ok((result, vector_ty, block));
            }
            let position = |k: usize| {
                Attribute::parse(gen.context, &format!("array<i64: {k}>"))
                    .ok_or_else(|| LowerError::from("a lane position".to_string()))
            };
            let mut result: Option<Value> = None;
            for k in 0..lanes {
                let lane = OperationBuilder::new("vector.extract", gen.loc())
                    .add_operands(&[source_val])
                    .add_results(&[from_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "static_position"),
                        position(k)?,
                    )])
                    .build()?;
                let lane: Value = block.append_operation(lane).result(0)?.into();
                let converted = convert_number(gen, &block, lane, (from, from_ty), (to, to_ty))?;
                let next = match result {
                    None => OperationBuilder::new("vector.broadcast", gen.loc())
                        .add_operands(&[converted])
                        .add_results(&[vector_ty])
                        .build()?,
                    Some(v) => OperationBuilder::new("vector.insert", gen.loc())
                        .add_operands(&[converted, v])
                        .add_results(&[vector_ty])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "static_position"),
                            position(k)?,
                        )])
                        .build()?,
                };
                result = Some(block.append_operation(next).result(0)?.into());
            }
            let result = result.expect("a vector has at least one lane");
            return Ok((result, vector_ty, block));
        }
        if let syntax::Type::Closure(_, _) = &self.target_ty {
            let closure_struct_name = match self.source_ty.as_ref() {
                Some(syntax::Type::Struct(name, _)) => name.clone(),
                Some(syntax::Type::Borrow { inner, .. }) => {
                    if let syntax::Type::Struct(name, _) = &**inner {
                        name.clone()
                    } else {
                        panic!("Expected Closure_N struct, got {:?}", inner);
                    }
                }
                Some(t) => panic!("Expected Closure_N struct, got {:?}", t),
                None => panic!("Missing source_ty for AsCast expression"),
            };

            let call_fn_name = format!("{}_call", closure_struct_name);
            let (ret_ty, orig_arg_types) = gen
                .functions
                .get(&*call_fn_name)
                .cloned()
                .expect("Closure call function not found");

            // The type of the call function's address, as its definition has it: no result for a
            // `void` closure.
            let (ret, args) = gen.abi_signature(&call_fn_name, ret_ty, &orig_arg_types);
            let fn_ty = melior::ir::r#type::FunctionType::new(gen.context, &args, ret.as_slice());
            let const_op = OperationBuilder::new("func.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    FlatSymbolRefAttribute::new(gen.context, &call_fn_name).into(),
                )])
                .add_results(&[fn_ty.into()])
                .build()?;
            let const_ref = block.append_operation(const_op);
            let mut fn_ptr_val: melior::ir::Value = const_ref.result(0)?.into();

            let ptr_ty = gen.ptr_ty;
            let bitcast_op = OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
                .add_operands(&[fn_ptr_val])
                .add_results(&[ptr_ty])
                .build()?;
            let bitcast_ref = block.append_operation(bitcast_op);
            fn_ptr_val = bitcast_ref.result(0)?.into();

            // Fat-pointer layout is { env, func }, the ClosureK convention every call site extracts.
            let fat_ptr_ty = Type::parse(gen.context, "!llvm.struct<(ptr, ptr)>").unwrap();
            let undef_op = OperationBuilder::new("llvm.mlir.undef", gen.loc())
                .add_results(&[fat_ptr_ty])
                .build()?;
            let undef_ref = block.append_operation(undef_op);
            let mut fat_ptr_val: melior::ir::Value = undef_ref.result(0)?.into();

            let insert_fn_op = OperationBuilder::new("llvm.insertvalue", gen.loc())
                .add_operands(&[fat_ptr_val, fn_ptr_val])
                .add_attributes(&[(
                    Identifier::new(gen.context, "position"),
                    melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &[1]).into(),
                )])
                .add_results(&[fat_ptr_ty])
                .build()?;
            let insert_fn_ref = block.append_operation(insert_fn_op);
            fat_ptr_val = insert_fn_ref.result(0)?.into();

            // The fat pointer's second half is an address. A by-value env struct is spilled to a
            // stack slot; a borrowed env is already a pointer and is used as-is.
            let mut env_ptr_val = source_val;
            if _source_ty != ptr_ty {
                let i32_ty = gen.i32_ty;
                let c1 = block
                    .append_operation(
                        OperationBuilder::new("llvm.mlir.constant", gen.loc())
                            .add_results(&[i32_ty])
                            .add_attributes(&[(
                                Identifier::new(gen.context, "value"),
                                IntegerAttribute::new(i32_ty, 1).into(),
                            )])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                let slot: melior::ir::Value = block
                    .append_operation(
                        OperationBuilder::new("llvm.alloca", gen.loc())
                            .add_operands(&[c1])
                            .add_results(&[ptr_ty])
                            .add_attributes(&[(
                                Identifier::new(gen.context, "elem_type"),
                                TypeAttribute::new(_source_ty).into(),
                            )])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                block.append_operation(
                    OperationBuilder::new("llvm.store", gen.loc())
                        .add_operands(&[env_ptr_val, slot])
                        .build()?,
                );
                env_ptr_val = slot;
            }

            let insert_env_op = OperationBuilder::new("llvm.insertvalue", gen.loc())
                .add_operands(&[fat_ptr_val, env_ptr_val])
                .add_attributes(&[(
                    Identifier::new(gen.context, "position"),
                    melior::ir::attribute::DenseI64ArrayAttribute::new(gen.context, &[0]).into(),
                )])
                .add_results(&[fat_ptr_ty])
                .build()?;
            let insert_env_ref = block.append_operation(insert_env_op);
            fat_ptr_val = insert_env_ref.result(0)?.into();

            return Ok((fat_ptr_val, fat_ptr_ty, block));
        } else if let syntax::Type::Scalar(target_elem) = &self.target_ty {
            let target_ty_mlir = gen.lower_type(&self.target_ty)?;
            // Widening an unsigned number brings in zeroes, not copies of its top bit.
            // `coerce_type` cannot tell: it sees only the printed MLIR type, which has no
            // sign. The cast does know, because it kept the type it started from.
            if let Some(syntax::Type::Scalar(source_elem)) = self.source_ty.as_ref() {
                // A float to `usize` checks its range in `cast_float_to_integer`.
                if *target_elem == syntax::ElementType::USize && !source_elem.is_float() {
                    super::check_usize_cast(gen, &block, source_val, source_elem)?;
                }
                let converted = convert_number(
                    gen,
                    &block,
                    source_val,
                    (source_elem, _source_ty),
                    (target_elem, target_ty_mlir),
                )?;
                return Ok((converted, target_ty_mlir, block));
            }
            let coerced_val = gen.coerce_type(&block, source_val, _source_ty, target_ty_mlir)?;
            return Ok((coerced_val, target_ty_mlir, block));
        } else if let syntax::Type::Pointer(..) = &self.target_ty {
            // `&mut x as *mut T`: the borrow is a pointer already, or a scalar's slot whose data
            // pointer is the address.
            if let Some(syntax::Type::Borrow { .. }) = self.source_ty.as_ref() {
                let source_ty = source_val.r#type();
                if source_ty == gen.ptr_ty {
                    return Ok((source_val, gen.ptr_ty, block));
                }
                if is_any_memref(source_ty) && memref_in_cell(source_ty).is_none() {
                    let ptr = memref_data_pointer(gen, block, source_val)?;
                    return Ok((ptr, gen.ptr_ty, block));
                }
                return Err(LowerError::from(format!(
                    "a borrow cast to a raw pointer, from {source_ty}"
                )));
            }
            // Between `*const T` and `*mut T` the address is unchanged.
            if let Some(syntax::Type::Pointer(..)) = self.source_ty.as_ref() {
                return Ok((source_val, _source_ty, block));
            }
            if let Some(syntax::Type::Scalar(_)) = self.source_ty.as_ref() {
                let ptr_ty = gen.ptr_ty;
                let cast_op = OperationBuilder::new("llvm.inttoptr", gen.loc())
                    .add_operands(&[source_val])
                    .add_results(&[ptr_ty])
                    .build()?;
                let cast_ref = block.append_operation(cast_op);
                return Ok((cast_ref.result(0)?.into(), ptr_ty, block));
            }
        }

        panic!("Unsupported cast operation in codegen");
    }
}

/// `t.clone()`: a new buffer of `t`'s shape and a `memref.copy` into it. The copy reads `t`
/// through its own layout, so cloning a row copies that row.
/// One size of a tensor: known while compiling, or read at run time.
#[derive(Clone, Copy)]
enum Size<'c> {
    Known(i64),
    AtRunTime(Value<'c, 'c>),
}

/// `t.broadcast(shape)`: a view of `t` with the new sizes, as the flat code generator builds it.
/// The source's own strides come from its descriptor, so a row works too. An axis that repeats
/// gets a stride of 0, so the view copies nothing. The extents line up from the right. A
/// run-time extent of the source must be 1 or the new extent, or the program stops.
fn lower_broadcast<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    src: &Expr,
    shape: &Expr,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    const EQ: i64 = 0;
    const DYNAMIC: i64 = i64::MIN;
    let (val, mut ty, block) = gen.generate_expr(src, block)?;
    let val = load_tensor_slot(gen, &block, val, &mut ty)?;
    let memref = MemRefType::try_from(ty)
        .map_err(|_| LowerError::from(format!("a broadcast of {ty}, which is not a tensor")))?;
    let new_sizes: Vec<i64> = match shape {
        Expr::Array(arr) => arr
            .elements
            .iter()
            .map(|e| match e {
                Expr::Number(n) => n.value.parse::<i64>().ok(),
                _ => None,
            })
            .collect::<Option<Vec<i64>>>(),
        _ => None,
    }
    .ok_or_else(|| {
        LowerError::from("a broadcast shape that is not a list of numbers".to_string())
    })?;
    let src_dims = crate::codegen::generator::memref_dims(ty);
    let rank = src_dims.len();
    let skipped = new_sizes
        .len()
        .checked_sub(rank)
        .ok_or_else(|| LowerError::from("a broadcast that removes an axis".to_string()))?;
    let index = Type::index(gen.context);
    let base_ty: Type = MemRefType::new(memref.element(), &[], None, memref.memory_space()).into();
    let mut result_types = vec![base_ty, index];
    result_types.extend(std::iter::repeat_n(index, 2 * rank));
    let meta = block.append_operation(
        OperationBuilder::new("memref.extract_strided_metadata", gen.loc())
            .add_operands(&[val])
            .add_results(&result_types)
            .build()?,
    );
    let base: Value = meta.result(0)?.into();
    let offset: Value = meta.result(1)?.into();
    let zero = index_const(gen, &block, 0)?;
    let mut strides = Vec::new();
    for (j, &new) in new_sizes.iter().enumerate() {
        let Some(k) = j.checked_sub(skipped) else {
            strides.push(zero);
            continue;
        };
        let stride: Value = meta.result(2 + rank + k)?.into();
        match src_dims[k] {
            Some(1) if new != 1 => strides.push(zero),
            Some(_) => strides.push(stride),
            None => {
                let size: Value = meta.result(2 + k)?.into();
                let compare = |to: Value<'c, 'c>| -> Result<Value<'c, 'c>, LowerError> {
                    let op = OperationBuilder::new("arith.cmpi", gen.loc())
                        .add_operands(&[size, to])
                        .add_results(&[gen.i1_ty])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "predicate"),
                            IntegerAttribute::new(gen.i64_ty, EQ).into(),
                        )])
                        .build()?;
                    Ok(block.append_operation(op).result(0)?.into())
                };
                let one = compare(index_const(gen, &block, 1)?)?;
                let fits = compare(index_const(gen, &block, new)?)?;
                let ok = block.append_operation(
                    OperationBuilder::new("arith.ori", gen.loc())
                        .add_operands(&[one, fits])
                        .add_results(&[gen.i1_ty])
                        .build()?,
                );
                block.append_operation(
                    OperationBuilder::new("cf.assert", gen.loc())
                        .add_operands(&[ok.result(0)?.into()])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "msg"),
                            StringAttribute::new(
                                gen.context,
                                "broadcast: an extent of the tensor is neither 1 nor the extent \
                                 of the new shape",
                            )
                            .into(),
                        )])
                        .build()?,
                );
                let select = block.append_operation(
                    OperationBuilder::new("arith.select", gen.loc())
                        .add_operands(&[one, zero, stride])
                        .add_results(&[index])
                        .build()?,
                );
                strides.push(select.result(0)?.into());
            }
        }
    }
    let dynamic_strides = vec![DYNAMIC; new_sizes.len()];
    let layout = crate::codegen::generator::strided_layout(gen.context, DYNAMIC, &dynamic_strides);
    let view_ty: Type = MemRefType::new(
        memref.element(),
        &new_sizes,
        Some(layout),
        memref.memory_space(),
    )
    .into();
    let mut operands = vec![base, offset];
    operands.extend(strides.iter().copied());
    let view = block.append_operation(
        OperationBuilder::new("memref.reinterpret_cast", gen.loc())
            .add_operands(&operands)
            .add_attributes(&[
                (
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    DenseI32ArrayAttribute::new(gen.context, &[1, 1, 0, strides.len() as i32])
                        .into(),
                ),
                (
                    Identifier::new(gen.context, "static_offsets"),
                    DenseI64ArrayAttribute::new(gen.context, &[DYNAMIC]).into(),
                ),
                (
                    Identifier::new(gen.context, "static_sizes"),
                    DenseI64ArrayAttribute::new(gen.context, &new_sizes).into(),
                ),
                (
                    Identifier::new(gen.context, "static_strides"),
                    DenseI64ArrayAttribute::new(gen.context, &dynamic_strides).into(),
                ),
            ])
            .add_results(&[view_ty])
            .build()?,
    );
    Ok((view.result(0)?.into(), view_ty, block))
}

fn index_const<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    v: i64,
) -> Result<Value<'c, 'c>, LowerError> {
    let index_ty = Type::index(gen.context);
    let op = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[index_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(index_ty, v).into(),
        )])
        .build()?;
    Ok(block.append_operation(op).result(0)?.into())
}

/// The sizes and element type of the tensor `src` of type `src_ty`, such as
/// `memref<2x?xf32, ..>`. Each `?` is read with `memref.dim`.
fn tensor_sizes<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    src: Value<'c, 'c>,
    src_ty: Type<'c>,
) -> Result<(Vec<Size<'c>>, Type<'c>), LowerError> {
    let src_memref = MemRefType::try_from(src_ty)
        .map_err(|_| format!("sizes of something that is not a tensor: {src_ty}"))?;
    let mut sizes = Vec::new();
    for (k, d) in memref_dims(src_ty).into_iter().enumerate() {
        if d.is_none() {
            let c = index_const(gen, block, k as i64)?;
            let dim = OperationBuilder::new("memref.dim", gen.loc())
                .add_operands(&[src, c])
                .add_results(&[Type::index(gen.context)])
                .build()?;
            sizes.push(Size::AtRunTime(
                block.append_operation(dim).result(0)?.into(),
            ));
        } else if let Some(n) = d {
            sizes.push(Size::Known(n));
        }
    }
    Ok((sizes, src_memref.element()))
}

/// The number of elements of a tensor with these sizes.
fn element_count<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    sizes: &[Size<'c>],
) -> Result<Size<'c>, LowerError> {
    let mut known = 1i64;
    let mut at_run_time: Option<Value<'c, 'c>> = None;
    for s in sizes {
        match s {
            Size::Known(n) => known *= n,
            Size::AtRunTime(v) => {
                at_run_time = Some(match at_run_time {
                    None => *v,
                    Some(acc) => {
                        let mul = OperationBuilder::new("arith.muli", gen.loc())
                            .add_operands(&[acc, *v])
                            .add_results(&[Type::index(gen.context)])
                            .build()?;
                        block.append_operation(mul).result(0)?.into()
                    }
                });
            }
        }
    }
    let Some(v) = at_run_time else {
        return Ok(Size::Known(known));
    };
    let c = index_const(gen, block, known)?;
    let mul = OperationBuilder::new("arith.muli", gen.loc())
        .add_operands(&[v, c])
        .add_results(&[Type::index(gen.context)])
        .build()?;
    Ok(Size::AtRunTime(
        block.append_operation(mul).result(0)?.into(),
    ))
}

/// `memref.reinterpret_cast` of `src` at offset 0 with these sizes and strides. A size read
/// at run time is an operand, and a `?` in the result type.
fn reinterpret_with_sizes<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    src: Value<'c, 'c>,
    sizes: &[Size<'c>],
    strides: &[i64],
    elem: Type<'c>,
) -> Result<(Value<'c, 'c>, Type<'c>), LowerError> {
    let dims: Vec<i64> = sizes
        .iter()
        .map(|s| match s {
            Size::Known(n) => *n,
            Size::AtRunTime(_) => i64::MIN,
        })
        .collect();
    let contiguous = sizes.len() == 1 && strides == [1];
    let layout = (!contiguous).then(|| strided_layout(gen.context, 0, strides));
    let ty: Type = MemRefType::new(elem, &dims, layout, None).into();
    let dynamic: Vec<Value> = sizes
        .iter()
        .filter_map(|s| match s {
            Size::AtRunTime(v) => Some(*v),
            Size::Known(_) => None,
        })
        .collect();
    let static_sizes: Vec<i64> = sizes
        .iter()
        .map(|s| match s {
            Size::Known(n) => *n,
            Size::AtRunTime(_) => i64::MIN,
        })
        .collect();
    let mut operands = vec![src];
    operands.extend(&dynamic);
    let op = OperationBuilder::new("memref.reinterpret_cast", gen.loc())
        .add_operands(&operands)
        .add_attributes(&[
            (
                Identifier::new(gen.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(gen.context, &[1, 0, dynamic.len() as i32, 0]).into(),
            ),
            (
                Identifier::new(gen.context, "static_offsets"),
                DenseI64ArrayAttribute::new(gen.context, &[0]).into(),
            ),
            (
                Identifier::new(gen.context, "static_sizes"),
                DenseI64ArrayAttribute::new(gen.context, &static_sizes).into(),
            ),
            (
                Identifier::new(gen.context, "static_strides"),
                DenseI64ArrayAttribute::new(gen.context, strides).into(),
            ),
        ])
        .add_results(&[ty])
        .build()?;
    Ok((block.append_operation(op).result(0)?.into(), ty))
}

/// A new buffer of `tgt_dims` filled with zeros, with the source copied into it.
/// - `t.reshape(shape, PadMode::Pad)`: into its first elements, both seen as flat, so the copy
///   keeps row order.
/// - `t.pad(shape)` (`each_axis`): into a view of the new buffer with the source's sizes and
///   the new buffer's strides, so element [i][j] stays at [i][j].
///
/// A source size known only at run time is read with `memref.dim`.
fn lower_padded_copy<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    src: Value<'c, 'c>,
    src_ty: Type<'c>,
    tgt_dims: &[i64],
    each_axis: bool,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (src_sizes, elem) = tensor_sizes(gen, &block, src, src_ty)?;
    let tgt_ty: Type = MemRefType::new(elem, tgt_dims, None, None).into();
    let alloc = OperationBuilder::new("memref.alloc", gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
        )])
        .add_results(&[tgt_ty])
        .build()?;
    let dst: Value = block.append_operation(alloc).result(0)?.into();
    if each_axis {
        assert_eq!(
            src_sizes.len(),
            tgt_dims.len(),
            "the checker keeps pad's number of axes"
        );
        let mut strides = vec![1i64; tgt_dims.len()];
        for i in (0..tgt_dims.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * tgt_dims[i + 1];
        }
        let (corner, _) = reinterpret_with_sizes(gen, &block, dst, &src_sizes, &strides, elem)?;
        emit_zero_fill(gen, &block, dst, elem)?;
        let copy = OperationBuilder::new("memref.copy", gen.loc())
            .add_operands(&[src, corner])
            .build()?;
        block.append_operation(copy);
        return Ok((dst, tgt_ty, block));
    }
    let n = element_count(gen, &block, &src_sizes)?;
    if let Size::Known(n) = n {
        assert!(
            n <= tgt_dims.iter().product(),
            "the checker refuses PadMode::Pad to a smaller shape"
        );
    }
    let (src_flat, _) = reinterpret_with_sizes(gen, &block, src, &[n], &[1], elem)?;
    let (dst_prefix, _) = reinterpret_with_sizes(gen, &block, dst, &[n], &[1], elem)?;
    emit_zero_fill(gen, &block, dst, elem)?;
    let copy = OperationBuilder::new("memref.copy", gen.loc())
        .add_operands(&[src_flat, dst_prefix])
        .build()?;
    block.append_operation(copy);
    Ok((dst, tgt_ty, block))
}

fn lower_clone_call<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    src_expr: &Expr,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    // A returned clone copies into the caller's buffer; taken before the source is lowered, so
    // nothing inside it claims the buffer.
    let nrvo_slot = gen.nrvo_slot.take();
    let (src, src_ty, block) = gen.generate_expr(src_expr, block)?;
    let src_memref = MemRefType::try_from(src_ty)
        .map_err(|_| format!("clone of something that is not a tensor: {src_ty}"))?;
    let index_ty = Type::index(gen.context);
    let mut sizes = Vec::new();
    for (k, d) in memref_dims(src_ty).into_iter().enumerate() {
        if d.is_none() {
            let attr = IntegerAttribute::new(index_ty, k as i64).into();
            let c = OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[index_ty])
                .add_attributes(&[(Identifier::new(gen.context, "value"), attr)])
                .build()?;
            let c: Value = block.append_operation(c).result(0)?.into();
            let dim = OperationBuilder::new("memref.dim", gen.loc())
                .add_operands(&[src, c])
                .add_results(&[index_ty])
                .build()?;
            sizes.push(block.append_operation(dim).result(0)?.into());
        }
    }
    // The same extents and element, without the source's layout and memory space.
    let dst_ty: Type =
        MemRefType::new(src_memref.element(), &memref_shape(src_ty), None, None).into();
    if let Some(slot) = nrvo_slot.filter(|s| s.r#type() == dst_ty) {
        let copy = OperationBuilder::new("memref.copy", gen.loc())
            .add_operands(&[src, slot])
            .build()?;
        block.append_operation(copy);
        return Ok((slot, dst_ty, block));
    }
    let alloc = OperationBuilder::new("memref.alloc", gen.loc())
        .add_operands(&sizes)
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[sizes.len() as i32, 0]).into(),
        )])
        .add_results(&[dst_ty])
        .build()?;
    let dst: Value = block.append_operation(alloc).result(0)?.into();
    let copy = OperationBuilder::new("memref.copy", gen.loc())
        .add_operands(&[src, dst])
        .build()?;
    block.append_operation(copy);
    Ok((dst, dst_ty, block))
}

/// The type a struct field is stored as: a tensor's descriptor, or the field's own type.
fn field_storage_ty<'c>(
    gen: &MeliorGenerator<'c>,
    ty: &syntax::Type,
    field_ty: Type<'c>,
) -> Result<Type<'c>, LowerError> {
    Ok(crate::codegen::generator::tensor_field_rank(ty)
        .map_or(field_ty, |rank| gen.tensor_descriptor_ty(rank)))
}

/// A tensor going into a struct field: a row is rebased to a plain memref first, so its
/// offset is in the data pointer, and it is stored as its descriptor.
pub(crate) fn tensor_into_field<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    val_ty: Type<'c>,
    field_ty: Type<'c>,
    rank: usize,
) -> Result<Value<'c, 'c>, LowerError> {
    let mut val_ty = val_ty;
    // A reference to a tensor is a cell that holds the descriptor. The field holds the
    // descriptor itself.
    let mut val = load_tensor_slot(gen, block, val, &mut val_ty)?;
    let mut field_ty = field_ty;
    load_tensor_slot_ty(&mut field_ty);
    if MemRefType::try_from(val_ty).is_ok_and(|m| m.layout().is_strided_layout()) {
        let plain_ty = contiguous_view_as_plain(val_ty)
            .ok_or_else(|| LowerError::from(format!("cannot store a {val_ty} view in a field")))?;
        val = move_view_pointer(gen, block, val, val_ty, plain_ty)?;
        val_ty = plain_ty;
    }
    if val_ty != field_ty {
        let field_is_desc = field_ty.is_llvm_struct_type();
        val = if gen.is_memref(&val_ty) && gen.is_memref(&field_ty) {
            // `memref<?xf32>` into a `memref<4xf32>` field, or the reverse: a `memref.cast`.
            super::cast_memref(gen, block, val, val_ty, field_ty)?
        } else if gen.is_memref(&val_ty) && field_is_desc {
            // Keep `val` as the `memref` so `descriptor_of` extracts the descriptor
            // instead of `coerce_type` falling back to a bitcast warning.
            val
        } else {
            gen.coerce_type(block, val, val_ty, field_ty)?
        };
        val_ty = val.r#type();
    }
    descriptor_of(gen, block, val, val_ty, rank)
}

/// The memory space number of a memref type, `1` in `memref<4xf32, 1>`. 0 when it has none.
fn memref_space(ty: Type<'_>) -> u32 {
    crate::codegen::generator::memory_space(ty)
        .and_then(|space| IntegerAttribute::try_from(space).ok())
        .and_then(|space| u32::try_from(space.value()).ok())
        .unwrap_or(0)
}

/// The descriptor `from`, of a tensor of `rank`, with its two pointers cast from address space
/// `from_space` to `to_space`. A slot, such as a struct field, holds the descriptor with plain
/// pointers, in any memory.
fn recast_descriptor<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    from: Value<'c, 'c>,
    rank: usize,
    from_space: u32,
    to_space: u32,
) -> Result<Value<'c, 'c>, LowerError> {
    let to = gen.spaced_descriptor_ty(rank, to_space);
    let to_ptr = melior::dialect::llvm::r#type::pointer(gen.context, to_space);
    let fields = gen.descriptor_fields(rank, from_space);
    let undef = OperationBuilder::new("llvm.mlir.undef", gen.loc())
        .add_results(&[to])
        .build()?;
    let mut out: Value = block.append_operation(undef).result(0)?.into();
    for (i, field_ty) in fields.into_iter().enumerate() {
        let position = (
            Identifier::new(gen.context, "position"),
            DenseI64ArrayAttribute::new(gen.context, &[i as i64]).into(),
        );
        let extract = OperationBuilder::new("llvm.extractvalue", gen.loc())
            .add_operands(&[from])
            .add_results(&[field_ty])
            .add_attributes(&[position])
            .build()?;
        let mut v: Value = block.append_operation(extract).result(0)?.into();
        if i < 2 {
            let cast = OperationBuilder::new("llvm.addrspacecast", gen.loc())
                .add_operands(&[v])
                .add_results(&[to_ptr])
                .build()?;
            v = block.append_operation(cast).result(0)?.into();
        }
        let position = (
            Identifier::new(gen.context, "position"),
            DenseI64ArrayAttribute::new(gen.context, &[i as i64]).into(),
        );
        let insert = OperationBuilder::new("llvm.insertvalue", gen.loc())
            .add_operands(&[out, v])
            .add_results(&[to])
            .add_attributes(&[position])
            .build()?;
        out = block.append_operation(insert).result(0)?.into();
    }
    Ok(out)
}

/// A tensor as the descriptor that a slot holds: two plain pointers, an offset, and the sizes
/// and strides.
pub(crate) fn descriptor_of<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    memref: Type<'c>,
    rank: usize,
) -> Result<Value<'c, 'c>, LowerError> {
    let space = memref_space(memref);
    let own_ty = gen.spaced_descriptor_ty(rank, space);
    let cast = OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
        .add_operands(&[val])
        .add_results(&[own_ty])
        .build()?;
    let own_val: Value = block.append_operation(cast).result(0)?.into();
    if space == 0 {
        return Ok(own_val);
    }
    recast_descriptor(gen, block, own_val, rank, space, 0)
}

/// The tensor of type `memref` that the descriptor `desc` of a slot holds.
pub(crate) fn memref_of<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    desc: Value<'c, 'c>,
    memref: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    memref_of_taken(gen, block, desc, memref, false)
}

/// `memref_of`. With `takes`, the function takes the tensor out of a closure and owns it.
fn memref_of_taken<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    desc: Value<'c, 'c>,
    memref: Type<'c>,
    takes: bool,
) -> Result<Value<'c, 'c>, LowerError> {
    let space = memref_space(memref);
    let mut val = desc;
    if space != 0 {
        let rank = buffer_rank(memref).ok_or_else(|| LowerError::from(memref.to_string()))?;
        val = recast_descriptor(gen, block, desc, rank, 0, space)?;
    }
    let mut cast = OperationBuilder::new("builtin.unrealized_conversion_cast", gen.loc())
        .add_operands(&[val])
        .add_results(&[memref]);
    if takes {
        cast = cast.add_attributes(&[(
            Identifier::new(gen.context, "vx.closure_takes"),
            Attribute::unit(gen.context),
        )]);
    }
    Ok(block.append_operation(cast.build()?).result(0)?.into())
}

/// The rank of `ty` when it is a buffer, `memref<4x?xf32>`, which a slot keeps as its
/// descriptor.
pub(crate) fn buffer_rank(ty: Type) -> Option<usize> {
    MemRefType::try_from(ty).ok().map(|memref| memref.rank())
}

/// A struct field read back: a tensor's descriptor becomes the memref again. With `takes`, the
/// function takes the tensor out of a closure (see `closure_moves_field`).
fn tensor_from_field<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    stored_ty: Type<'c>,
    field_ty: Type<'c>,
    takes: bool,
) -> Result<(Value<'c, 'c>, Type<'c>), LowerError> {
    if stored_ty == field_ty {
        return Ok((val, field_ty));
    }
    // A reference to a tensor is read back as the tensor. A `let` of it, or a call, makes the
    // cell that a reference is.
    let mut tensor_ty = field_ty;
    load_tensor_slot_ty(&mut tensor_ty);
    Ok((
        memref_of_taken(gen, block, val, tensor_ty, takes)?,
        tensor_ty,
    ))
}

/// Whether the field `member : field_ty` of the struct `struct_name` is a tensor that a
/// closure's body moves. The closure holds such a tensor itself, not a reference to it, and the
/// call of the closure takes it.
fn closure_moves_field(struct_name: &str, field_ty: &syntax::Type) -> bool {
    struct_name.starts_with("Closure_") && matches!(field_ty, syntax::Type::Tensor(..))
}

/// The memref type `ty` with no `strided<..>` layout: the type of a new buffer of the same
/// shape, element type and memory space.
fn without_strided_layout(ty: Type<'_>) -> Type<'_> {
    let Ok(memref) = MemRefType::try_from(ty) else {
        return ty;
    };
    if !memref.layout().is_strided_layout() {
        return ty;
    }
    let shape = memref_shape(ty);
    MemRefType::new(memref.element(), &shape, None, memref.memory_space()).into()
}

/// The type of a closure value: the pair `{env, func}` of two pointers.
fn closure_pair_ty<'c>(gen: &MeliorGenerator<'c>) -> Type<'c> {
    melior::dialect::llvm::r#type::r#struct(gen.context, &[gen.ptr_ty, gen.ptr_ty], false)
}

/// Whether some part of the size of a memref is known only when the program runs: an extent,
/// or a stride or the offset of its layout. Each is a `?` in the printed type.
fn memref_has_unknown_size(ty: Type<'_>) -> bool {
    let Ok(memref) = MemRefType::try_from(ty) else {
        return false;
    };
    if !memref.has_static_shape() {
        return true;
    }
    if !memref.layout().is_strided_layout() {
        return false;
    }
    let (strides, offset) = memref.strides_and_offset();
    offset == i64::MIN || strides.contains(&i64::MIN)
}

/// A new tensor of the shape of `src`, with elements of type `out_elem`, or of the element type
/// of `src` when that is `None`. Returns the tensor, its type, the rank and the element type of
/// `src`.
fn alloc_like<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    src: Value<'c, 'c>,
    src_ty: Type<'c>,
    out_elem: Option<Type<'c>>,
) -> Result<(Value<'c, 'c>, Type<'c>, usize, Type<'c>), LowerError> {
    let elem = MemRefType::try_from(src_ty)
        .map_err(|_| format!("an element operation on something that is not a tensor: {src_ty}"))?
        .element();
    let dims = memref_dims(src_ty);
    let index_ty = Type::index(gen.context);
    let mut sizes = Vec::new();
    for (k, d) in dims.iter().enumerate() {
        if d.is_none() {
            let attr = IntegerAttribute::new(index_ty, k as i64).into();
            let c = OperationBuilder::new("arith.constant", gen.loc())
                .add_results(&[index_ty])
                .add_attributes(&[(Identifier::new(gen.context, "value"), attr)])
                .build()?;
            let c: Value = block.append_operation(c).result(0)?.into();
            let dim = OperationBuilder::new("memref.dim", gen.loc())
                .add_operands(&[src, c])
                .add_results(&[index_ty])
                .build()?;
            sizes.push(block.append_operation(dim).result(0)?.into());
        }
    }
    let out_ty: Type =
        MemRefType::new(out_elem.unwrap_or(elem), &memref_shape(src_ty), None, None).into();
    let alloc = OperationBuilder::new("memref.alloc", gen.loc())
        .add_operands(&sizes)
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            DenseI32ArrayAttribute::new(gen.context, &[sizes.len() as i32, 0]).into(),
        )])
        .add_results(&[out_ty])
        .build()?;
    let out: Value = block.append_operation(alloc).result(0)?.into();
    Ok((out, out_ty, dims.len(), elem))
}

/// A `linalg.generic` that writes each element of `out` from the same element of each tensor
/// in `srcs`. `body` takes those elements and the element of `out`, and ends with a
/// `linalg.yield`.
fn each_element<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    srcs: &[Value<'c, 'c>],
    out: Value<'c, 'c>,
    rank: usize,
    body: melior::ir::Block<'c>,
) -> Result<(), LowerError> {
    let region = Region::new();
    region.append_block(body);
    each_element_of_region(gen, block, srcs, out, rank, region)
}

/// `each_element` with a region that holds the body already.
fn each_element_of_region<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    srcs: &[Value<'c, 'c>],
    out: Value<'c, 'c>,
    rank: usize,
    region: Region<'c>,
) -> Result<(), LowerError> {
    let dims: Vec<String> = (0..rank).map(|k| format!("d{k}")).collect();
    let map = Attribute::parse(
        gen.context,
        &format!("affine_map<({0}) -> ({0})>", dims.join(", ")),
    )
    .ok_or_else(|| "an affine map that does not parse".to_string())?;
    let parallel = Attribute::parse(gen.context, "#linalg.iterator_type<parallel>")
        .ok_or_else(|| "an iterator type that does not parse".to_string())?;
    let mut operands = srcs.to_vec();
    operands.push(out);
    let generic = OperationBuilder::new("linalg.generic", gen.loc())
        .add_operands(&operands)
        .add_attributes(&[
            (
                Identifier::new(gen.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(gen.context, &[srcs.len() as i32, 1]).into(),
            ),
            (
                Identifier::new(gen.context, "indexing_maps"),
                ArrayAttribute::new(gen.context, &vec![map; operands.len()]).into(),
            ),
            (
                Identifier::new(gen.context, "iterator_types"),
                ArrayAttribute::new(gen.context, &vec![parallel; rank]).into(),
            ),
        ])
        .add_regions([region])
        .build()?;
    block.append_operation(generic);
    Ok(())
}

/// The element type of a tensor's memref type: `f16` in `memref<?xf16, strided<[1]>>`. `None` for
/// a scalar, and for a memref with no dimensions or with memrefs in it.
fn tensor_elem(ty: Type<'_>) -> Option<Type<'_>> {
    let memref = MemRefType::try_from(ty).ok()?;
    let elem = memref.element();
    (memref.rank() > 0 && !is_any_memref(elem)).then_some(elem)
}

/// The width of a float that tensor arithmetic computes in: `f16`, `bf16`, `f32` or `f64`.
/// `None` for any other type.
fn float_bits(ty: Type<'_>) -> Option<u32> {
    if ty.is_f16() || ty.is_bf16() {
        Some(16)
    } else if ty.is_f32() {
        Some(32)
    } else if ty.is_f64() {
        Some(64)
    } else {
        None
    }
}

/// Whether arithmetic on `ty` uses the float operations (`arith.addf`, not `arith.addi`):
/// `ty`, or the element of a vector or a memref, is `f16`, `bf16`, `f32` or `f64`.
pub(super) fn is_float_arith(ty: Type<'_>) -> bool {
    match shaped_element(ty) {
        Some(elem) => is_float_arith(elem),
        None => float_bits(ty).is_some(),
    }
}

/// `t + s` or `s * t` for a tensor `t` and a scalar `s`, or `(h as f32) - b` for a half tensor
/// `h`. A `linalg.generic` reads the scalar for each element, and converts each operand to the
/// element type of the result. One element type stays. With `widened`, an operand is the half
/// tensor of `h as f32`, and the result is f32, as in the slice path of `BinaryOpExpr`.
fn lower_mixed_tensor_operation<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    (op, elem, widened): (&BinaryOp, Option<&syntax::ElementType>, bool),
    (lhs, lhs_ty): (Value<'c, 'c>, Type<'c>),
    (rhs, rhs_ty): (Value<'c, 'c>, Type<'c>),
    into: Option<Value<'c, 'c>>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let elem_of = |t: Type<'c>| tensor_elem(t).unwrap_or(t);
    let (le, re) = (elem_of(lhs_ty), elem_of(rhs_ty));
    let out_elem = if le == re && !widened { le } else { gen.f32_ty };
    let (shape, shape_ty) = if tensor_elem(lhs_ty).is_some() {
        (lhs, lhs_ty)
    } else {
        (rhs, rhs_ty)
    };
    // The result goes into `into` when that buffer has the result's type, as in `t op= x`.
    let wanted: Type = MemRefType::new(out_elem, &memref_shape(shape_ty), None, None).into();
    let (out, out_ty, rank) = match into.filter(|slot| slot.r#type() == wanted) {
        Some(slot) => (slot, wanted, memref_dims(shape_ty).len()),
        None => {
            let (out, out_ty, rank, _) = alloc_like(gen, block, shape, shape_ty, Some(out_elem))?;
            (out, out_ty, rank)
        }
    };
    // One element type: the operation on one element, as for two numbers, with the sign that the
    // checker recorded.
    let body = match elem {
        Some(elem) if le == re && !widened => element_operation(gen, op, elem, le)?,
        // Floats need no sign, and the slice rule of the checker records none.
        _ => two_float_types_operation(gen, op, (le, re), out_elem)?,
    };
    let region = Region::new();
    region.append_block(body);
    let dims: Vec<String> = (0..rank).map(|k| format!("d{k}")).collect();
    let dims = dims.join(", ");
    let map = |to: &str| {
        Attribute::parse(gen.context, &format!("affine_map<({dims}) -> ({to})>"))
            .ok_or_else(|| LowerError::from("an affine map that does not parse".to_string()))
    };
    let (each, scalar) = (map(&dims)?, map("")?);
    let map_of = |t: Type<'c>| {
        if tensor_elem(t).is_some() {
            each
        } else {
            scalar
        }
    };
    let parallel = Attribute::parse(gen.context, "#linalg.iterator_type<parallel>")
        .ok_or_else(|| "an iterator type that does not parse".to_string())?;
    let generic = OperationBuilder::new("linalg.generic", gen.loc())
        .add_operands(&[lhs, rhs, out])
        .add_attributes(&[
            (
                Identifier::new(gen.context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(gen.context, &[2, 1]).into(),
            ),
            (
                Identifier::new(gen.context, "indexing_maps"),
                ArrayAttribute::new(gen.context, &[map_of(lhs_ty), map_of(rhs_ty), each]).into(),
            ),
            (
                Identifier::new(gen.context, "iterator_types"),
                ArrayAttribute::new(gen.context, &vec![parallel; rank]).into(),
            ),
        ])
        .add_regions([region])
        .build()?;
    block.append_operation(generic);
    Ok((out, out_ty, block))
}

/// The body of a loop on two operands of the float types `le` and `re`: each converts to `out`,
/// the element type of the result, and then `op` combines them.
fn two_float_types_operation<'c>(
    gen: &mut MeliorGenerator<'c>,
    op: &BinaryOp,
    (le, re): (Type<'c>, Type<'c>),
    out_elem: Type<'c>,
) -> Result<melior::ir::Block<'c>, LowerError> {
    let (o_el, f32_ty) = (out_elem, gen.f32_ty);
    let body = melior::ir::Block::new(&[(le, gen.loc()), (re, gen.loc()), (o_el, gen.loc())]);
    let convert = |op: &str, ty: Type<'c>, v: Value<'c, '_>| -> Result<Value<'c, '_>, LowerError> {
        let op = OperationBuilder::new(op, gen.loc())
            .add_operands(&[v])
            .add_results(&[ty])
            .build()?;
        Ok(body.append_operation(op).result(0)?.into())
    };
    let mut operands = Vec::new();
    for (k, elem) in [(0, le), (1, re)] {
        let x: Value = body.argument(k)?.into();
        let x = match (float_bits(elem), float_bits(out_elem)) {
            _ if elem == out_elem => x,
            (Some(from), Some(to)) if from < to => convert("arith.extf", o_el, x)?,
            (Some(from), Some(to)) if from > to => convert("arith.truncf", o_el, x)?,
            (Some(_), Some(_)) => convert("arith.truncf", o_el, convert("arith.extf", f32_ty, x)?)?,
            _ => return Err(format!("a tensor operation on {le} and {re}").into()),
        };
        operands.push(x);
    }
    let is_float = float_bits(out_elem).is_some();
    let arith = OperationBuilder::new(op.get_op_name(is_float, false), gen.loc())
        .add_operands(&operands)
        .add_results(&[o_el])
        .build()?;
    let value: Value = body.append_operation(arith).result(0)?.into();
    body.append_operation(
        OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[value])
            .build()?,
    );
    Ok(body)
}

/// `-t` on a tensor: a new tensor of each element negated, by a `linalg.generic`. A float uses
/// `arith.negf`, which keeps the sign of zero right; an integer is `0 - x`.
fn lower_tensor_negate<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    src: Value<'c, 'c>,
    src_ty: Type<'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (out, out_ty, rank, el_ty) = alloc_like(gen, block, src, src_ty, None)?;
    let body = melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc())]);
    let x: Value = body.argument(0)?.into();
    let negated: Value = if el_ty.is_float() {
        let op = OperationBuilder::new("arith.negf", gen.loc())
            .add_operands(&[x])
            .add_results(&[el_ty])
            .build()?;
        body.append_operation(op).result(0)?.into()
    } else {
        let zero = OperationBuilder::new("arith.constant", gen.loc())
            .add_results(&[el_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(el_ty, 0).into(),
            )])
            .build()?;
        let zero: Value = body.append_operation(zero).result(0)?.into();
        let op = OperationBuilder::new("arith.subi", gen.loc())
            .add_operands(&[zero, x])
            .add_results(&[el_ty])
            .build()?;
        body.append_operation(op).result(0)?.into()
    };
    body.append_operation(
        OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[negated])
            .build()?,
    );
    each_element(gen, block, &[src], out, rank, body)?;
    Ok((out, out_ty, block))
}

/// `a < b` on two tensors of `elem`: a new tensor of `bool`, one for each pair of elements.
fn lower_tensor_compare<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    op: &RelationalOp,
    elem: &syntax::ElementType,
    (lhs, lhs_ty): (Value<'c, 'c>, Type<'c>),
    rhs: Value<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let i1_ty = gen.i1_ty;
    let (out, out_ty, rank, el_ty) = alloc_like(gen, block, lhs, lhs_ty, Some(i1_ty))?;
    let body =
        melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc()), (i1_ty, gen.loc())]);
    let (x, y): (Value, Value) = (body.argument(0)?.into(), body.argument(1)?.into());
    let unsigned = !elem.is_float() && !elem.is_signed_int();
    let predicate = op
        .get_predicate(elem.is_float(), unsigned)
        .expect("every relational operator has a predicate");
    let cmp = OperationBuilder::new(op.get_op_name(elem.is_float(), unsigned), gen.loc())
        .add_operands(&[x, y])
        .add_results(&[i1_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "predicate"),
            IntegerAttribute::new(gen.i64_ty, predicate).into(),
        )])
        .build()?;
    let result: Value = body.append_operation(cmp).result(0)?.into();
    body.append_operation(
        OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[result])
            .build()?,
    );
    each_element(gen, block, &[lhs, rhs], out, rank, body)?;
    Ok((out, out_ty, block))
}

/// `!t` on a tensor of integers or bools: a new tensor of each element flipped.
fn lower_tensor_not<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    src: Value<'c, 'c>,
    src_ty: Type<'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (out, out_ty, rank, el_ty) = alloc_like(gen, block, src, src_ty, None)?;
    let body = melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc())]);
    let x: Value = body.argument(0)?.into();
    let ones = OperationBuilder::new("arith.constant", gen.loc())
        .add_results(&[el_ty])
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(el_ty, -1).into(),
        )])
        .build()?;
    let ones: Value = body.append_operation(ones).result(0)?.into();
    let op = OperationBuilder::new("arith.xori", gen.loc())
        .add_operands(&[x, ones])
        .add_results(&[el_ty])
        .build()?;
    let flipped: Value = body.append_operation(op).result(0)?.into();
    body.append_operation(
        OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[flipped])
            .build()?,
    );
    each_element(gen, block, &[src], out, rank, body)?;
    Ok((out, out_ty, block))
}

/// The body of a loop that does `op` on one element of each of two tensors of `elem`, as for
/// two numbers. A shift takes its count modulo the element width.
fn element_operation<'c>(
    gen: &MeliorGenerator<'c>,
    op: &BinaryOp,
    elem: &syntax::ElementType,
    el_ty: Type<'c>,
) -> Result<melior::ir::Block<'c>, LowerError> {
    let body =
        melior::ir::Block::new(&[(el_ty, gen.loc()), (el_ty, gen.loc()), (el_ty, gen.loc())]);
    let a: Value = body.argument(0)?.into();
    let mut b: Value = body.argument(1)?.into();
    if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
        let width = elem.int_bits().expect("a shift of integers");
        let mask = OperationBuilder::new("arith.constant", gen.loc())
            .add_results(&[el_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(el_ty, i64::from(width - 1)).into(),
            )])
            .build()?;
        let mask: Value = body.append_operation(mask).result(0)?.into();
        let count = OperationBuilder::new("arith.andi", gen.loc())
            .add_operands(&[b, mask])
            .add_results(&[el_ty])
            .build()?;
        b = body.append_operation(count).result(0)?.into();
    }
    let unsigned = !elem.is_float() && !elem.is_signed_int();
    let name = op.get_op_name(elem.is_float(), unsigned);
    let result = OperationBuilder::new(name, gen.loc())
        .add_operands(&[a, b])
        .add_results(&[el_ty])
        .build()?;
    let result: Value = body.append_operation(result).result(0)?.into();
    body.append_operation(
        OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[result])
            .build()?,
    );
    Ok(body)
}

/// `t as T`: a new tensor of each element cast, as one number, by a `linalg.generic`.
fn lower_tensor_cast<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    src: Value<'c, 'c>,
    src_ty: Type<'c>,
    target: Type<'c>,
    (from, to): (&syntax::ElementType, &syntax::ElementType),
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (out, out_ty, rank, elem) = alloc_like(gen, block, src, src_ty, Some(target))?;
    let region = Region::new();
    let body = region.append_block(melior::ir::Block::new(&[
        (elem, gen.loc()),
        (target, gen.loc()),
    ]));
    let x: Value = body.argument(0)?.into();
    let converted = convert_number(gen, &body, x, (from, elem), (to, target))?;
    body.append_operation(
        OperationBuilder::new("linalg.yield", gen.loc())
            .add_operands(&[converted])
            .build()?,
    );
    each_element_of_region(gen, block, &[src], out, rank, region)?;
    Ok((out, out_ty, block))
}

/// `value`, one number of type `from`, converted to `to` with the rule of `as`. Each type comes
/// with its MLIR type. A float to an integer saturates. A cast to `usize` from an integer needs a
/// check of its range first, which this does not make.
fn convert_number<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    value: Value<'c, 'c>,
    (from, from_ty): (&syntax::ElementType, Type<'c>),
    (to, to_ty): (&syntax::ElementType, Type<'c>),
) -> Result<Value<'c, 'c>, LowerError> {
    let op = |name: &str, v: Value<'c, 'c>, ty: Type<'c>| -> Result<Value<'c, 'c>, LowerError> {
        let op = OperationBuilder::new(name, gen.loc())
            .add_operands(&[v])
            .add_results(&[ty])
            .build()?;
        Ok(block.append_operation(op).result(0)?.into())
    };
    if from.is_float() && to.int_bits().is_some() && *to != syntax::ElementType::Bool {
        return super::cast_float_to_integer(gen, block, value, to, to_ty);
    }
    // Two float types of one width (`f16` and `bf16`): neither `extf` nor `truncf` converts
    // between them. f32 holds every value of both, so this rounds once.
    if from.is_float() && to.is_float() && from != to && from.bits() == to.bits() {
        let wide = op("arith.extf", value, gen.f32_ty)?;
        return op("arith.truncf", wide, to_ty);
    }
    // Widening an unsigned number brings in zeroes, not copies of its top bit. `coerce_type`
    // cannot tell, because the MLIR type has no sign.
    let widening = matches!(
        (from.int_bits(), to.int_bits()),
        (Some(a), Some(b)) if a < b
    );
    if widening && !from.is_signed_int() {
        return op("arith.extui", value, to_ty);
    }
    // For the same reason, an unsigned number converts to a float with the unsigned op:
    // `3000000000u32 as f64` is not negative.
    if from.int_bits().is_some()
        && !from.is_signed_int()
        && to.is_float()
        && melior::ir::TypeLike::is_integer(&from_ty)
    {
        return op("arith.uitofp", value, to_ty);
    }
    gen.coerce_type(block, value, from_ty, to_ty)
}

/// The MLIR type of a function taking `args` and returning `ret`. A function returning `void`
/// lowers with no results, so its type must have none either: `() -> none` is a different type
/// from `() -> ()`, and `func.call_indirect` refuses a callee whose type does not match.
fn function_type<'c>(gen: &MeliorGenerator<'c>, args: &[Type<'c>], ret: Type<'c>) -> Type<'c> {
    let results: &[Type<'c>] = if ret == gen.none_ty { &[] } else { &[ret] };
    melior::ir::r#type::FunctionType::new(gen.context, args, results).into()
}

/// The memref of a tensor argument of a lane routine.
fn lane_tensor_operand<'c>(
    gen: &mut MeliorGenerator<'c>,
    tensor: &Expr,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    let (mut t, t_ty, block) = gen.generate_expr(tensor, block)?;
    // A tensor that the code generator keeps behind a pointer.
    if let Ok(outer) = melior::ir::r#type::MemRefType::try_from(t_ty) {
        use melior::ir::r#type::ShapedTypeLike;
        let inner = outer.element();
        if melior::ir::r#type::MemRefType::try_from(inner).is_ok() {
            let load = OperationBuilder::new("memref.load", gen.loc())
                .add_operands(&[t])
                .add_results(&[inner])
                .build()?;
            t = block.append_operation(load).result(0)?.into();
        }
    }
    Ok((t, block))
}

/// A call to a lane routine, or a lane matmul, as its op. In a region whose `across` loops run on
/// one lane, the op is `serial`: both copies of the kernel expand it into the loops of the CPU.
/// The value is `None` for a routine with no value.
#[allow(clippy::type_complexity)]
pub(crate) fn lower_lane_call<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    routine: &'static crate::hir::check::lanes::LaneRoutine,
    args: &[&Expr],
) -> Result<
    (
        Option<(Value<'c, 'c>, melior::ir::Type<'c>)>,
        melior::ir::BlockRef<'c, 'c>,
    ),
    LowerError,
> {
    use crate::hir::check::lanes::{LaneArg, LaneAttr, LaneSite};
    if args.len() != routine.args.len() {
        return Err(LowerError::ParseType(format!(
            "the lane routine `{}` takes {} arguments",
            routine.name,
            routine.args.len()
        )));
    }
    let mut block = block;
    let mut operands = Vec::new();
    for (&arg, &kind) in args.iter().zip(routine.args) {
        // An integer of the place, or an `i32`, which the op takes as an `i32`.
        let mut integer = |gen: &mut MeliorGenerator<'c>, e: &Expr| -> Result<(), LowerError> {
            let (v, v_ty, b) = gen.generate_expr(e, block)?;
            block = b;
            operands.push(gen.coerce_type(&block, v, v_ty, gen.i32_ty)?);
            Ok(())
        };
        match kind {
            LaneArg::Place => {
                let Expr::Array(place) = arg else {
                    return Err(LowerError::ParseType(
                        "the place of a lane copy is a list such as `[r, c]`".to_string(),
                    ));
                };
                for e in &place.elements {
                    integer(gen, e)?;
                }
            }
            LaneArg::I32 => integer(gen, arg)?,
            LaneArg::Scalar => {
                let (v, _, b) = gen.generate_expr(arg, block)?;
                block = b;
                operands.push(v);
            }
            _ => {
                let (t, b) = lane_tensor_operand(gen, arg, block)?;
                block = b;
                operands.push(t);
            }
        }
    }
    let subgroup = gen.across_kinds.last() == Some(&crate::arch::LevelKind::Subgroups);
    let lanes = match (routine.lanes, &gen.across_map) {
        (false, _) => 0,
        (true, None) => 1,
        (true, Some(_)) if subgroup => super::across::subgroup_lanes(gen)?,
        (true, Some(m)) => m.lanes,
    };
    let own_row = match &gen.across_map {
        Some(m) if routine.own_row && subgroup => {
            routine.own_row_of(args, |e| m.subgroup_row_number(e))
        }
        _ => None,
    };
    let site = LaneSite {
        serial: gen.across_map.is_none(),
        subgroup,
        subgroup_row: routine.row_tile(args).is_some_and(|t| {
            gen.across_map
                .as_ref()
                .is_some_and(|m| m.row_of_subgroup(t))
        }),
        own_row,
        lane_own: own_row.is_some()
            && gen
                .across_map
                .as_ref()
                .is_some_and(|m| m.subgroup_keeps_its_row()),
        lanes,
    };
    let attrs: Vec<(Identifier<'c>, Attribute<'c>)> = routine
        .op_attributes(&site)
        .into_iter()
        .map(|(name, value)| {
            let value = match value {
                LaneAttr::Unit => Attribute::unit(gen.context),
                LaneAttr::Str(s) => StringAttribute::new(gen.context, s).into(),
                LaneAttr::I64(n) => IntegerAttribute::new(gen.i64_ty, n as i64).into(),
            };
            (Identifier::new(gen.context, name), value)
        })
        .collect();
    let result = routine.result.map(|value| match value {
        crate::hir::check::lanes::LaneValue::F32 => gen.f32_ty,
        crate::hir::check::lanes::LaneValue::I32 => gen.i32_ty,
    });
    let mut op = OperationBuilder::new(routine.mlir, gen.loc())
        .add_operands(&operands)
        .add_attributes(&attrs);
    if let Some(ty) = result {
        op = op.add_results(&[ty]);
    }
    let op = block.append_operation(op.build()?);
    Ok(match result {
        Some(ty) => (Some((op.result(0)?.into(), ty)), block),
        None => (None, block),
    })
}

/// The value of `vx::cancel_off(..)` and `vx::cancel_on()`, which nothing reads: the constant 0.
fn cancel_call_value<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<
    (
        Value<'c, 'c>,
        melior::ir::Type<'c>,
        melior::ir::BlockRef<'c, 'c>,
    ),
    LowerError,
> {
    let zero = OperationBuilder::new("arith.constant", gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(gen.i32_ty, 0).into(),
        )])
        .add_results(&[gen.i32_ty])
        .build()?;
    let v = block.append_operation(zero).result(0)?.into();
    Ok((v, gen.i32_ty, block))
}
