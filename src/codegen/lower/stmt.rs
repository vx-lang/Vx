use super::*;
use crate::syntax;
use crate::syntax::*;
use melior::ir::{
    attribute::{DenseI32ArrayAttribute, IntegerAttribute, TypeAttribute},
    operation::OperationBuilder,
    Identifier, Type,
};

impl<'c> LowerToMelior<'c> for ReturnStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let ReturnStmt { expr, span: _ } = self;
        // A `return` in a task ends the task with the value.
        if super::expr::leaving_task(gen) {
            let (val, block) = match expr {
                Some(e) => {
                    let (val, _, block) = gen.generate_expr(e, block)?;
                    (Some(val), block)
                }
                None => (None, block),
            };
            let block = gen.run_value_drops(block)?;
            super::expr::emit_task_exit(gen, block, val)?;
            return Ok(None);
        }
        // A bare `return;` -- only a `void` function may write one, which the checker enforces.
        // Nothing to compute and nothing to convert, so emit the terminator and stop.
        let Some(expr) = expr else {
            let block = gen.run_value_drops(block)?;
            super::expr::emit_func_return(gen, block, None)?;
            return Ok(None);
        };
        // `return unsafe { ..; return x; }`, as in the call function of a closure: every path in
        // the block returns, so the block has no value of its own to return.
        if crate::syntax::expr::diverges_on_every_path(expr) {
            let (_, _, block) = gen.generate_expr(expr, block)?;
            if block.terminator().is_none() {
                block.append_operation(
                    OperationBuilder::new("llvm.unreachable", gen.loc()).build()?,
                );
            }
            return Ok(None);
        }
        gen.expected_type = gen.current_return_type;
        // Offer the caller's buffer to the expression being returned, so a tensor operator builds
        // the answer there instead of in a buffer of its own that we then copy out of. Only an
        // operator is offered it: it takes the slot before lowering its own operands, which is
        // what keeps a nested operator from claiming it. A returned `.clone()` copies straight in.
        let is_clone = |e: &Expr| match e {
            Expr::MethodCall(mc) => mc.method_name.as_ref() == "clone" && mc.args.is_empty(),
            Expr::FunctionCall(fc) => fc.name.as_ref() == "clone" && fc.args.len() == 1,
            _ => false,
        };
        if matches!(expr, Expr::BinaryOp(_)) || is_clone(expr) {
            gen.nrvo_slot = gen.current_return_slot.filter(|_| !gen.in_spawn);
        }
        let (mut val, expr_ty, block) = gen.generate_expr(expr, block)?;
        gen.nrvo_slot = None;
        gen.expected_type = None;
        if gen.current_returns_reference && !gen.in_spawn {
            return return_reference(gen, block, val, expr_ty);
        }
        // `return f();` in a function returning `void`, such as `apply<T>` with `T = void`:
        // the call has run, and there is no value to return.
        if !gen.in_spawn && gen.current_return_type == Some(gen.none_ty) {
            let block = gen.run_value_drops(block)?;
            super::expr::emit_func_return(gen, block, None)?;
            gen.has_returned = true;
            return Ok(None);
        }
        // A row of a tensor is a strided view of the tensor's memory, and the function returns a
        // tensor of its own. A cast cannot change the layout, so the row is copied: into the
        // caller's return slot, which the copy below does, or into a new buffer.
        let returns_a_view = gen.current_return_type.is_some_and(|ret_ty| {
            gen.is_memref(&expr_ty)
                && expr_ty.to_string().contains("strided<")
                && !ret_ty.to_string().contains("strided<")
        });
        if returns_a_view {
            if gen.current_return_slot.filter(|_| !gen.in_spawn).is_none() {
                let ret_ty = gen.current_return_type.expect("checked above");
                val = copy_into_new_buffer(gen, &block, val, ret_ty)?;
            }
        } else if let Some(ret_ty) = gen.current_return_type {
            if expr_ty != ret_ty {
                if let Some(slot) =
                    super::expr::slot_with_other_sizes(gen, &block, val, expr_ty, ret_ty)?
                {
                    val = slot;
                } else if gen.is_memref(&expr_ty) && gen.is_memref(&ret_ty) {
                    let expr_parts = expr_ty.to_string();
                    let ret_parts = ret_ty.to_string();
                    let space_differs =
                        expr_parts.matches(',').count() != ret_parts.matches(',').count();
                    // `memref.memory_space_cast` changes the space and nothing else, and
                    // `memref.cast` cannot change the space at all. A return whose type differs in
                    // both -- a placed tensor with a written shape, returned from a body that
                    // allocated it dynamically -- needs one of each, shape first (Vx#429).
                    if space_differs {
                        if let Some(no_space) =
                            crate::codegen::generator::strip_memref_space(&ret_parts)
                                .filter(|s| *s != expr_parts)
                        {
                            let shaped = Type::parse(gen.context, &no_space)
                                .ok_or_else(|| LowerError::ParseType(no_space.clone()))?;
                            let shape_op = OperationBuilder::new("memref.cast", gen.loc())
                                .add_operands(&[val])
                                .add_results(&[shaped])
                                .build()?;
                            val = block.append_operation(shape_op).result(0)?.into();
                        }
                    }
                    let cast_op_name = if space_differs {
                        "memref.memory_space_cast"
                    } else {
                        "memref.cast"
                    };
                    let cast_op = OperationBuilder::new(cast_op_name, gen.loc())
                        .add_operands(&[val])
                        .add_results(&[ret_ty])
                        .build()?;
                    val = block.append_operation(cast_op).result(0)?.into();
                } else if ret_ty.to_string() == "i32" && gen.is_memref(&expr_ty) {
                    let zero_op = OperationBuilder::new("arith.constant", gen.loc())
                        .add_results(&[ret_ty])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "value"),
                            IntegerAttribute::new(ret_ty, 0).into(),
                        )])
                        .build()?;
                    val = block.append_operation(zero_op).result(0)?.into();
                } else {
                    val = gen.coerce_type(&block, val, expr_ty, ret_ty)?;
                }
            }
        }
        let op_name = if gen.in_spawn {
            "vx.return"
        } else {
            "func.return"
        };
        // Returning through a buffer the caller allocated: copy the result in and return nothing.
        // A `vx.return` is a spawn region's yield rather than the function's, so it is untouched.
        if let Some(slot) = gen.current_return_slot.filter(|_| !gen.in_spawn) {
            if val != slot {
                let copy_op = OperationBuilder::new("memref.copy", gen.loc())
                    .add_operands(&[val, slot])
                    .build()?;
                block.append_operation(copy_op);
                // The copy moved the result into the caller's buffer. What it was copied from
                // is freed when this function owned it, and left alone when it is a view.
                let drop = OperationBuilder::new("vx.drop", gen.loc())
                    .add_operands(&[val])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "owned_only"),
                        melior::ir::attribute::Attribute::unit(gen.context),
                    )])
                    .build()?;
                block.append_operation(drop);
            }
            // In the region of a `tasks` block, the return leaves the region, and the function
            // returns after the block.
            let block = gen.run_value_drops(block)?;
            super::expr::emit_func_return(gen, block, None)?;
            gen.has_returned = true;
            return Ok(None);
        }
        let block = gen.run_value_drops(block)?;
        if op_name == "func.return" {
            super::expr::emit_func_return(gen, block, Some(val))?;
        } else {
            let ret_op = OperationBuilder::new(op_name, gen.loc())
                .add_operands(&[val])
                .build()?;
            block.append_operation(ret_op);
        }
        gen.has_returned = true;
        Ok(None)
    }
}

impl<'c> LowerToMelior<'c> for LetDeclStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let LetDeclStmt {
            name,
            is_mut,
            ty_ann,
            expr,
            span: _,
        } = self;
        gen.note_shadow(name.as_ref());
        // The initializer is expected to be the annotated type, or whatever it is. Not the
        // type the enclosing code expected: inside a statement `if`, that is "no value", and an
        // `if` initializer would then drop its value.
        let prev_expected = gen.expected_type;
        gen.expected_type = ty_ann.as_ref().and_then(|ann| gen.lower_type(ann).ok());
        let (val, ty, block) = gen.generate_expr(expr, block)?;
        // `let c : Closure1<..> = |x| ..` holds the `{env, func}` pair, not the literal's captures.
        let (val, ty) = match gen.expected_type {
            Some(want) => match gen.adapt_closure_to_nominal(&block, val, ty, want)? {
                Some(adapted) => (adapted, want),
                None => (val, ty),
            },
            None => (val, ty),
        };
        if let Expr::Closure(c) = expr {
            let func_args = c.params.iter().map(|(_, t)| t.clone()).collect();
            let ret_ty = c
                .ret_ty
                .clone()
                .unwrap_or(syntax::Type::Scalar(syntax::ElementType::I32));
            gen.ast_env.insert(
                name.clone(),
                syntax::Type::Closure(func_args, Box::new(ret_ty)),
            );
        }
        gen.expected_type = prev_expected;

        let ast_ty = ty_ann.clone().or_else(|| gen.infer_ast_type(expr));
        // An operation on two rows, `let r = o[0] + o[1]`, gives a `vector<2xf32>`. A tensor local
        // keeps it in a buffer of its own, as the assignment `t = o[0] + o[1]` stores it.
        let rows = ty.to_string().starts_with("vector<")
            && match &ast_ty {
                Some(t) => matches!(t, syntax::Type::Tensor(..)),
                None => has_a_tensor_operand(gen, expr),
            };
        let (val, ty) = if rows {
            let buffer = store_vector_in_a_new_buffer(gen, &block, val, ty)?;
            let have = buffer.r#type();
            let want = match &ast_ty {
                Some(t) => gen.lower_type(t)?,
                None => have,
            };
            if have == want {
                (buffer, want)
            } else {
                let cast = crate::codegen::lower::cast_memref(gen, &block, buffer, have, want)?;
                (cast, want)
            }
        } else {
            (val, ty)
        };
        if let Some(ref t) = ast_ty {
            gen.ast_env.insert(name.to_string().into(), t.clone());
        } else if !matches!(expr, Expr::Closure(_)) {
            // The type of an earlier local of this name is not the type of this one. A closure
            // has its type recorded above.
            gen.ast_env.remove(name.as_ref());
        }
        if syntax::is_tensor_construction(expr) {
            gen.owned_tensors.insert(name.to_string().into());
        }

        // A local declared `*mut T` holds a pointer, but `&mut x` on a scalar local lowers to
        // `x`'s `memref` descriptor. Turn it into the raw pointer here, at the binding, so every
        // later read of the name sees the same `!llvm.ptr` that a pointer *parameter* carries.
        // Without this the descriptor reached each consumer instead, and each one got it wrong in
        // its own way: a call argument loaded the pointee, and `p[0] = v` stored through a rank-0
        // memref with an index.
        let (val, ty) =
            if matches!(ast_ty, Some(syntax::Type::Pointer(..))) && gen.is_scalar_memref(&ty) {
                let ptr_ty = gen.ptr_ty;
                (gen.coerce_type(&block, val, ty, ptr_ty)?, ptr_ty)
            } else {
                (val, ty)
            };

        // A loop variable is an `index` in MLIR and an integer in Vx. A local made from one
        // holds the integer -- the declared type, or `i32` -- so `&mut` of it is a pointer to
        // that integer, as the function it is passed to expects.
        let (val, ty) = if ty == gen.index_ty {
            let int_ty = match ty_ann {
                Some(ann) => gen.lower_type(ann)?,
                None => gen.i32_ty,
            };
            let cast = OperationBuilder::new("arith.index_cast", gen.loc())
                .add_operands(&[val])
                .add_results(&[int_ty])
                .build()?;
            (block.append_operation(cast).result(0)?.into(), int_ty)
        } else {
            (val, ty)
        };

        // `let t : Tensor<f32, []> = 1.0`: a rank-0 tensor is a buffer holding one value, so the
        // scalar the initializer produced is stored into one.
        let (val, ty) = match ty_ann {
            Some(syntax::Type::Tensor(_, dims, _)) if dims.is_empty() && !gen.is_memref(&ty) => {
                let buffer_ty =
                    Type::parse(gen.context, &format!("memref<{ty}>")).ok_or_else(|| {
                        crate::codegen::lower::LowerError::ParseType(format!("memref<{ty}>"))
                    })?;
                let alloc = OperationBuilder::new("memref.alloc", gen.loc())
                    .add_attributes(&[(
                        Identifier::new(gen.context, "operandSegmentSizes"),
                        DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
                    )])
                    .add_results(&[buffer_ty])
                    .build()?;
                let buffer: Value = block.append_operation(alloc).result(0)?.into();
                let store = OperationBuilder::new("memref.store", gen.loc())
                    .add_operands(&[val, buffer])
                    .build()?;
                block.append_operation(store);
                gen.owned_tensors.insert(name.to_string().into());
                (buffer, buffer_ty)
            }
            _ => (val, ty),
        };

        // A borrowed value needs one address for all its borrows, so it lives in a slot as a
        // `let mut` does. Without one, each `&x` copied `x` to a new place.
        let borrowed_value =
            gen.address_taken.contains(name) && !gen.is_memref(&ty) && ty != gen.ptr_ty;
        if *is_mut || borrowed_value {
            let ty_str = ty.to_string();
            // A borrowed value is never assigned, so a plain slot will do, and its address is
            // the bare pointer an `&T` parameter takes.
            if ty_str.contains("!llvm.struct") || ty_str.contains("!llvm.ptr") || !*is_mut {
                let ptr_ty = gen.ptr_ty;
                let i32_ty = gen.i32_ty;
                let one_attr = IntegerAttribute::new(i32_ty, 1).into();
                let const_op = OperationBuilder::new("llvm.mlir.constant", gen.loc())
                    .add_results(&[i32_ty])
                    .add_attributes(&[(Identifier::new(gen.context, "value"), one_attr)])
                    .build()?;
                let one_val = block.append_operation(const_op).result(0)?.into();

                let alloca_op = OperationBuilder::new("llvm.alloca", gen.loc())
                    .add_operands(&[one_val])
                    .add_results(&[ptr_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "elem_type"),
                        TypeAttribute::new(ty).into(),
                    )])
                    .build()?;
                let alloca_ref = block.append_operation(alloca_op);
                let alloca_val = alloca_ref.result(0)?.into();
                // The checker writes where the struct's lifetime ends (`DropStmt::ends_lifetime`).
                if ty_str.contains("!llvm.struct") {
                    gen.emit_lifetime_marker("llvm.intr.lifetime.start", alloca_val, block)?;
                    gen.started_slots
                        .insert(MeliorGenerator::slot_key(alloca_val));
                }

                let store_op = OperationBuilder::new("llvm.store", gen.loc())
                    .add_operands(&[val, alloca_val])
                    .build()?;
                block.append_operation(store_op);

                gen.env.insert(name.to_string().into(), (alloca_val, ty));
                gen.allocs.insert(name.to_string());
            } else {
                // `let mut r = &t` gets `t`'s cell. `r` gets a cell of its own that holds the
                // same descriptor, so `r = &u` later does not change `t`.
                let mut ty = ty;
                let tensor_reference = matches!(
                    ty_ann.clone().or_else(|| gen.infer_ast_type(expr)),
                    Some(syntax::Type::Borrow { inner, .. })
                        if matches!(*inner, syntax::Type::Tensor(..))
                );
                let val = if tensor_reference {
                    crate::codegen::lower::expr::load_tensor_slot(gen, &block, val, &mut ty)?
                } else {
                    val
                };
                let memref_ty = format!("memref<{}>", ty);
                let parsed_memref_ty = Type::parse(gen.context, &memref_ty).ok_or_else(|| {
                    crate::codegen::lower::LowerError::ParseType("Type::parse failed".to_string())
                })?;
                let mut alloca_op = OperationBuilder::new("memref.alloca", gen.loc())
                    .add_results(&[parsed_memref_ty]);
                // A vector's loads and stores use its own alignment, up to 64 bytes, which is
                // more than the default alignment of the slot.
                if ty.to_string().starts_with("vector<") {
                    alloca_op = alloca_op.add_attributes(&[(
                        Identifier::new(gen.context, "alignment"),
                        IntegerAttribute::new(gen.i64_ty, 64).into(),
                    )]);
                }
                let alloca_op = alloca_op.build()?;
                let alloca_ref = block.append_operation(alloca_op);
                let alloca_val = alloca_ref.result(0)?.into();

                let store_op = OperationBuilder::new("memref.store", gen.loc())
                    .add_operands(&[val, alloca_val])
                    .build()?;
                block.append_operation(store_op);
                gen.env
                    .insert(name.to_string().into(), (alloca_val, parsed_memref_ty));
                gen.allocs.insert(name.to_string());
            }
        } else {
            // A reference to a tensor is a cell that holds the descriptor. `let r = s.field` or a
            // closure's capture gives the tensor itself, so `r` gets a cell of its own. A call
            // passes that cell to a `&Tensor` parameter.
            let tensor_reference = matches!(
                ty_ann.clone().or_else(|| gen.infer_ast_type(expr)),
                Some(syntax::Type::Borrow { inner, .. })
                    if matches!(*inner, syntax::Type::Tensor(..))
            );
            let ty_str = ty.to_string();
            let (val, ty) = if tensor_reference
                && ty_str.starts_with("memref<")
                && !ty_str.starts_with("memref<memref<")
            {
                let cell_ty = Type::parse(gen.context, &format!("memref<{ty_str}>"))
                    .ok_or_else(|| LowerError::ParseType(format!("memref<{ty_str}>")))?;
                let cell: Value = block
                    .append_operation(
                        OperationBuilder::new("memref.alloca", gen.loc())
                            .add_attributes(&[(
                                Identifier::new(gen.context, "operandSegmentSizes"),
                                DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
                            )])
                            .add_results(&[cell_ty])
                            .build()?,
                    )
                    .result(0)?
                    .into();
                block.append_operation(
                    OperationBuilder::new("memref.store", gen.loc())
                        .add_operands(&[val, cell])
                        .build()?,
                );
                (cell, cell_ty)
            } else {
                (val, ty)
            };
            gen.env.insert(name.to_string().into(), (val, ty));
            // A value, not a stack slot, even if an outer `let mut` of this name had one.
            gen.allocs.remove(name.as_ref());
        }
        Ok(Some(block))
    }
}

/// `return r` in a function that returns `&Tensor` or `&mut Tensor`: give back the memref of
/// the tensor that `r` names, never a copy. A row is a strided view, so its pointer moves to
/// the row, as for a row passed to a `&Tensor` parameter.
fn return_reference<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    ty: Type<'c>,
) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
    let cell_ty = gen
        .current_return_type
        .expect("a function has a return type");
    let ret_ty = gen.reference_result_ty(cell_ty);
    let mut ty = ty;
    let mut val = super::expr::load_tensor_slot(gen, &block, val, &mut ty)?;
    if ty != ret_ty {
        val = super::cast_memref(gen, &block, val, ty, ret_ty)?;
    }
    let block = gen.run_value_drops(block)?;
    super::expr::emit_func_return(gen, block, Some(val))?;
    gen.has_returned = true;
    Ok(None)
}

/// The nominal struct/enum name a type ultimately names, peeling reference/pointer wrappers and
/// generic instantiation. `&Vec<i32>` -> `Vec`. Used to recover a struct name for field assignment
/// when the base lowers to a bare `!llvm.ptr` (which carries no struct identity) and sema did not
/// stamp `struct_name` on the assignment target (#205).
/// A new buffer of type `ty` holding a copy of `val`, a view with the same extents in another
/// layout. A `?` extent of `ty` is read off `val`.
fn copy_into_new_buffer<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let ty_str = ty.to_string();
    let extents = ty_str
        .strip_prefix("memref<")
        .ok_or_else(|| LowerError::from(format!("not a memref: {ty_str}")))?
        .split('x');
    let mut dynamic = Vec::new();
    for (axis, extent) in extents.enumerate() {
        if extent != "?" {
            continue;
        }
        let axis_val = block
            .append_operation(
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[gen.index_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        IntegerAttribute::new(gen.index_ty, axis as i64).into(),
                    )])
                    .build()?,
            )
            .result(0)?
            .into();
        let dim = block
            .append_operation(
                OperationBuilder::new("memref.dim", gen.loc())
                    .add_operands(&[val, axis_val])
                    .add_results(&[gen.index_ty])
                    .build()?,
            )
            .result(0)?
            .into();
        dynamic.push(dim);
    }
    let buffer = block
        .append_operation(
            OperationBuilder::new("memref.alloc", gen.loc())
                .add_operands(&dynamic)
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    melior::ir::attribute::DenseI32ArrayAttribute::new(
                        gen.context,
                        &[dynamic.len() as i32, 0],
                    )
                    .into(),
                )])
                .add_results(&[ty])
                .build()?,
        )
        .result(0)?
        .into();
    block.append_operation(
        OperationBuilder::new("memref.copy", gen.loc())
            .add_operands(&[val, buffer])
            .build()?,
    );
    Ok(buffer)
}

fn nominal_struct_name(ty: &syntax::Type) -> Option<crate::symbol::Symbol> {
    use syntax::Type;
    match ty {
        Type::Struct(n, _) | Type::Enum(n, _) => Some(n.clone()),
        Type::GenericInstance(base, _) => nominal_struct_name(base),
        Type::Ref(inner, _)
        | Type::Pointer(inner, _, _)
        | Type::Verified(inner)
        | Type::Distinct(inner)
        | Type::DisjointRanges(inner)
        | Type::Pinned(inner, _) => nominal_struct_name(inner),
        Type::Borrow { inner, .. } => nominal_struct_name(inner),
        _ => None,
    }
}

/// For `place.member = rhs` where `place` is itself a field (`a.b`), a struct literal that
/// copies every field of `place` but `member`, which is `rhs`. `None` when `place` is not a
/// field of a variable path, or is a generic struct with no type arguments.
fn struct_with_one_field_replaced(
    gen: &MeliorGenerator<'_>,
    place: &Expr,
    member: &crate::symbol::Symbol,
    rhs: &Expr,
) -> Option<Expr> {
    let Expr::MemberAccess(_) = place else {
        return None;
    };
    // `place` is read once per field, so it must be a plain path such as `a.b.c`.
    let mut root = place;
    while let Expr::MemberAccess(m) = root {
        root = &m.base;
    }
    if !matches!(root, Expr::Identifier(_)) {
        return None;
    }
    // `name` is the type as written, `Holder<i64>` for a generic struct. `base` is `Holder`.
    let ty = gen.infer_ast_type(place)?;
    let base = match &ty {
        syntax::Type::Struct(name, _) => name.as_ref().split('<').next()?.to_string(),
        syntax::Type::GenericInstance(base, _) => match &**base {
            syntax::Type::Struct(name, _) => name.to_string(),
            _ => return None,
        },
        _ => return None,
    };
    let name: crate::symbol::Symbol = ty.to_string().into();
    let decl = gen.structs.get(base.as_str())?;
    if !decl.generics.is_empty() && !name.contains('<') {
        return None;
    }
    let fields = decl
        .fields
        .iter()
        .map(|(field, _)| {
            let value = if field == member {
                rhs.clone()
            } else {
                Expr::MemberAccess(MemberAccessExpr {
                    base: Box::new(place.clone()),
                    member: field.clone(),
                    struct_name: Some(name.clone()),
                    span: place.span(),
                })
            };
            (field.clone(), value)
        })
        .collect();
    Some(Expr::StructInit(syntax::StructInitExpr::new(
        name,
        fields,
        place.span(),
    )))
}

/// Substitution `struct generic param -> concrete type arg`, parsed from a monomorphized struct name
/// like `Vec<i32>` and the struct's declared generics. Mirrors the read-path logic so a generic
/// field type (`data: *mut T`) lowers correctly on the *assignment* path (#205), instead of a raw
/// `T` reaching codegen.
fn generic_arg_mapping(
    resolved_struct_name: &str,
    generics: &[syntax::GenericParam],
) -> std::collections::HashMap<crate::symbol::Symbol, syntax::Type> {
    use syntax::Type;
    let mut mapping = std::collections::HashMap::new();
    let (Some(lt), true) = (
        resolved_struct_name.find('<'),
        resolved_struct_name.ends_with('>'),
    ) else {
        return mapping;
    };
    let inner = &resolved_struct_name[lt + 1..resolved_struct_name.len() - 1];
    let inner_tys: Vec<Type> = crate::syntax::split_type_args(inner)
        .into_iter()
        .map(crate::codegen::lower::parse_type_arg)
        .collect();
    for (i, param) in generics.iter().enumerate() {
        if let Some(ty) = inner_tys.get(i) {
            mapping.insert(param.name().into(), ty.clone());
        }
    }
    mapping
}

/// The LLVM type of struct `base` instantiated by `mapping`, under the name every other use of
/// that instance gives it. Spelled with the bare `base`, two instances of one generic struct
/// were two bodies under one name, which MLIR refuses.
pub(crate) fn struct_instance_ty<'c>(
    gen: &mut MeliorGenerator<'c>,
    base: &crate::symbol::Symbol,
    decl: &syntax::StructDecl,
    mapping: &std::collections::HashMap<crate::symbol::Symbol, syntax::Type>,
) -> Result<melior::ir::Type<'c>, crate::codegen::lower::LowerError> {
    let nominal = syntax::Type::Struct(base.clone(), None);
    if decl.generics.is_empty() {
        return gen.lower_type(&nominal);
    }
    let args = decl
        .generics
        .iter()
        .map(|g| {
            mapping.get(g.name()).cloned().ok_or_else(|| {
                crate::codegen::lower::LowerError::from(format!(
                    "no type argument for `{}` of `{}`",
                    g.name(),
                    base
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    gen.lower_type(&syntax::Type::GenericInstance(Box::new(nominal), args))
}

/// `place.member = val` where `place` is a struct behind a pointer: `(*p).a = v` with a raw
/// pointer `p`, `p[i].a = v` with a raw pointer `p`, `m.r.x = v` where the field `m.r` is a
/// reference, or a field of one of these, `(*p).inner.a = v`. The value is stored through the
/// pointer. `None` when `place` is not a struct behind a pointer.
fn store_field_through_pointer<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    place: &Expr,
    member: &crate::symbol::Symbol,
    val: melior::ir::Value<'c, 'c>,
    val_ty: Type<'c>,
) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
    let Some((struct_ptr, pointee, block)) = struct_address_through_pointer(gen, block, place)?
    else {
        return Ok(None);
    };
    let Some((field_ptr, field)) = field_address(gen, &block, struct_ptr, &pointee, member)? else {
        return Ok(None);
    };
    let field_ty = gen.lower_type(&field)?;
    let field_val = if val_ty == field_ty {
        val
    } else {
        gen.coerce_type(&block, val, val_ty, field_ty)?
    };
    block.append_operation(
        OperationBuilder::new("llvm.store", gen.loc())
            .add_operands(&[field_val, field_ptr])
            .build()?,
    );
    Ok(Some(block))
}

/// The address of the struct that `place` names when a pointer leads to it, and the type of the
/// struct. The places are those of `store_field_through_pointer`.
fn struct_address_through_pointer<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    place: &Expr,
) -> Result<
    Option<(
        melior::ir::Value<'c, 'c>,
        syntax::Type,
        melior::ir::BlockRef<'c, 'c>,
    )>,
    LowerError,
> {
    use syntax::Type as T;
    // The expression that gives the pointer, and the type of the struct it points at.
    let (ptr_expr, pointee) = match place {
        Expr::Dereference(d) => match gen.infer_ast_type(&d.expr) {
            Some(T::Pointer(inner, _, _) | T::Ref(inner, _) | T::Borrow { inner, .. }) => {
                (d.expr.as_ref(), *inner)
            }
            _ => return Ok(None),
        },
        Expr::MemberAccess(m) => match gen.infer_ast_type(place) {
            Some(T::Pointer(inner, _, _) | T::Ref(inner, _) | T::Borrow { inner, .. }) => {
                (place, *inner)
            }
            // `(*p).inner`: a struct field of a struct behind a pointer.
            Some(_) => {
                let Some((ptr, parent, block)) =
                    struct_address_through_pointer(gen, block, &m.base)?
                else {
                    return Ok(None);
                };
                return Ok(field_address(gen, &block, ptr, &parent, &m.member)?
                    .map(|(field_ptr, field)| (field_ptr, field, block)));
            }
            None => return Ok(None),
        },
        // `p[i]` is lowered as a place below, which gives the address of the element.
        Expr::IndexAccess(ix) => match gen.infer_ast_type(&ix.base) {
            Some(T::Pointer(inner, _, _)) => (place, *inner),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    if nominal_struct_name(&pointee).is_none() {
        return Ok(None);
    }
    let prev_lvalue = gen.is_lvalue_context;
    gen.is_lvalue_context = prev_lvalue || matches!(place, Expr::IndexAccess(_));
    let lowered = gen.generate_expr(ptr_expr, block);
    gen.is_lvalue_context = prev_lvalue;
    let (ptr_val, ptr_ty, block) = lowered?;
    assert!(
        ptr_ty.to_string().starts_with("!llvm.ptr"),
        "a struct behind a pointer lowers to a pointer, not {ptr_ty}"
    );
    Ok(Some((ptr_val, pointee, block)))
}

/// The address of field `member` of the struct of type `ty` at `ptr`, and the type of the field.
/// `None` when `ty` is not a struct with that field.
fn field_address<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    ptr: melior::ir::Value<'c, 'c>,
    ty: &syntax::Type,
    member: &crate::symbol::Symbol,
) -> Result<Option<(melior::ir::Value<'c, 'c>, syntax::Type)>, LowerError> {
    let Some(base_struct) = nominal_struct_name(ty) else {
        return Ok(None);
    };
    let base_struct: crate::symbol::Symbol =
        base_struct.split('<').next().unwrap_or(&base_struct).into();
    let Some(decl) = gen.structs.get(&base_struct).cloned() else {
        return Ok(None);
    };
    let Some(field_idx) = decl.fields.iter().position(|(n, _)| n == member) else {
        return Ok(None);
    };
    let mapping = generic_arg_mapping(&ty.to_string(), &decl.generics);
    let struct_ty = struct_instance_ty(gen, &base_struct, &decl, &mapping)?;
    let field_ptr: melior::ir::Value = block
        .append_operation(
            OperationBuilder::new("llvm.getelementptr", gen.loc())
                .add_attributes(&[
                    (
                        Identifier::new(gen.context, "rawConstantIndices"),
                        DenseI32ArrayAttribute::new(gen.context, &[0, field_idx as i32]).into(),
                    ),
                    (
                        Identifier::new(gen.context, "elem_type"),
                        TypeAttribute::new(struct_ty).into(),
                    ),
                ])
                .add_operands(&[ptr])
                .add_results(&[gen.ptr_ty])
                .build()?,
        )
        .result(0)?
        .into();
    Ok(Some((
        field_ptr,
        decl.fields[field_idx].1.substitute(&mapping),
    )))
}

/// Whether `e` has a call in it, so that it must be computed only once.
fn runs_a_call(e: &Expr) -> bool {
    let mut found = false;
    crate::syntax::visit_expr(e, &mut |e| {
        found |= matches!(e, Expr::FunctionCall(_) | Expr::MethodCall(_));
    });
    found
}

/// Whether `e` is an operator with a tensor among its operands, as `o[0] + o[1]` is.
fn has_a_tensor_operand(gen: &MeliorGenerator, e: &Expr) -> bool {
    let tensor = |e: &Expr| match gen.infer_ast_type(e) {
        Some(syntax::Type::Tensor(..)) => true,
        Some(syntax::Type::Ref(inner, _)) => matches!(*inner, syntax::Type::Tensor(..)),
        _ => false,
    };
    match e {
        Expr::BinaryOp(b) => {
            tensor(&b.lhs)
                || tensor(&b.rhs)
                || has_a_tensor_operand(gen, &b.lhs)
                || has_a_tensor_operand(gen, &b.rhs)
        }
        _ => false,
    }
}

/// A new buffer `memref<Nxf32>` that holds the `vector<Nxf32>` `val` of type `ty`.
fn store_vector_in_a_new_buffer<'c>(
    gen: &MeliorGenerator<'c>,
    block: &melior::ir::BlockRef<'c, 'c>,
    val: Value<'c, 'c>,
    ty: Type<'c>,
) -> Result<Value<'c, 'c>, LowerError> {
    let ty_str = ty.to_string();
    let shape = ty_str
        .strip_prefix("vector<")
        .and_then(|s| s.strip_suffix('>'))
        .ok_or_else(|| LowerError::from(format!("a vector type with no shape: {ty_str}")))?;
    let buffer_ty = Type::parse(gen.context, &format!("memref<{shape}>"))
        .ok_or_else(|| LowerError::ParseType(format!("memref<{shape}>")))?;
    let alloc = OperationBuilder::new("memref.alloc", gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "operandSegmentSizes"),
            melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[0, 0]).into(),
        )])
        .add_results(&[buffer_ty])
        .build()?;
    let buffer: Value = block.append_operation(alloc).result(0)?.into();
    let index_ty = Type::index(gen.context);
    let zero = OperationBuilder::new("arith.constant", gen.loc())
        .add_attributes(&[(
            Identifier::new(gen.context, "value"),
            IntegerAttribute::new(index_ty, 0).into(),
        )])
        .add_results(&[index_ty])
        .build()?;
    let zero: Value = block.append_operation(zero).result(0)?.into();
    block.append_operation(
        OperationBuilder::new("vector.store", gen.loc())
            .add_operands(&[val, buffer, zero])
            .build()?,
    );
    Ok(buffer)
}

/// Whether evaluating `e` runs no code: a variable, a field of one, or what one points at.
fn runs_no_code(e: &Expr) -> bool {
    match e {
        Expr::Identifier(_) => true,
        Expr::MemberAccess(m) => runs_no_code(&m.base),
        Expr::Dereference(d) => runs_no_code(&d.expr),
        _ => false,
    }
}

/// The tensor that `t[i][j]` indexes: `t`.
fn index_base(mut e: &Expr) -> &Expr {
    while let Expr::IndexAccess(ix) = e {
        e = &ix.base;
    }
    e
}

/// `vx.lane_matmul`. In a region whose `across` loops run on one lane it is `serial`, which the
/// host lowering expands into loops.
fn lower_lane_matmul<'c>(
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
    m: &crate::hir::check::lanes::LaneMatmul,
) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
    let routine = crate::hir::check::lanes::matmul_routine(m.accumulate);
    let (_, block) = super::expr::lower_lane_call(gen, block, routine, &[m.acc, m.lhs, m.rhs])?;
    // Each lane of the subgroup writes some elements of `acc`, and reads the others after this.
    if gen.across_map.is_some() {
        super::across::barrier(gen, block, super::across::Level::Subgroup)?;
    }
    Ok(block)
}

impl<'c> LowerToMelior<'c> for AssignStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let AssignStmt {
            lhs,
            rhs,
            span,
            in_place,
        } = self;

        // A lane matmul in the code of a subgroup.
        if gen.across_kinds.last() == Some(&crate::arch::LevelKind::Subgroups) {
            if let Some(m) = crate::hir::check::lanes::lane_matmul(self) {
                return lower_lane_matmul(gen, block, &m).map(Some);
            }
        }

        // `v[2] = x` on a vector is lowered as `v = $lane_insert(v, x, 2)`: a new vector with
        // lane 2 replaced, which `v` then holds.
        if let Expr::IndexAccess(ix) = lhs {
            if let (Some(syntax::Type::Simd(..)), Expr::Identifier(_)) =
                (gen.infer_ast_type(&ix.base), ix.base.as_ref())
            {
                let mut call = syntax::FunctionCallExpr::new(
                    "$lane_insert".into(),
                    None,
                    vec![(*ix.base).clone(), rhs.clone(), (*ix.index).clone()],
                    *span,
                );
                call.by_the_compiler = true;
                let assign = AssignStmt::new((*ix.base).clone(), Expr::FunctionCall(call), *span);
                return assign.lower(gen, block);
            }
        }

        // `a.b.c = v` is lowered as `a.b = B { c: v, d: a.b.d, ... }`. The store below handles
        // only a field of a variable, so each level of nesting peels off one field.
        if let Expr::MemberAccess(m) = lhs {
            if let Some(rebuilt) = struct_with_one_field_replaced(gen, &m.base, &m.member, rhs) {
                let assign = AssignStmt::new((*m.base).clone(), rebuilt, *span);
                return assign.lower(gen, block);
            }
        }

        // Slice/row initializer: `o[i] = [a, b, c, d]`. Lower the LHS partial index to its S1 row
        // view and store each element. This is cold setup code, so scalar stores are fine.
        if let (Expr::IndexAccess(_), Expr::Array(arr)) = (lhs, rhs) {
            let (row, row_ty, mut b) = gen.generate_expr(lhs, block)?;
            let row_ty_str = row_ty.to_string();
            if row_ty_str.starts_with("memref<") {
                let elem_ty_str = row_ty_str
                    .strip_prefix("memref<")
                    .and_then(|s| s.split(',').next())
                    .and_then(|s| s.rsplit('x').next())
                    .unwrap_or("f32");
                let elem_ty = Type::parse(gen.context, elem_ty_str).ok_or_else(|| {
                    crate::codegen::lower::LowerError::ParseType(elem_ty_str.to_string())
                })?;
                let index_ty = Type::index(gen.context);
                for (k, el) in arr.elements.iter().enumerate() {
                    let (v, vty, nb) = gen.generate_expr(el, b)?;
                    b = nb;
                    let v = gen.coerce_type(&b, v, vty, elem_ty)?;
                    let idx_op = OperationBuilder::new("arith.constant", gen.loc())
                        .add_attributes(&[(
                            Identifier::new(gen.context, "value"),
                            IntegerAttribute::new(index_ty, k as i64).into(),
                        )])
                        .add_results(&[index_ty])
                        .build()?;
                    let idx = b.append_operation(idx_op).result(0)?.into();
                    let store = OperationBuilder::new("memref.store", gen.loc())
                        .add_operands(&[v, row, idx])
                        .build()?;
                    b.append_operation(store);
                }
                return Ok(Some(b));
            }
        }

        // A row copied into a row: `p[0] = q[1]`. Both sides are views, and the elements are
        // copied from one into the other.
        let lhs_is_a_row = {
            let mut base = lhs;
            let mut indices = 0;
            while let Expr::IndexAccess(ix) = base {
                base = &ix.base;
                indices += 1;
            }
            indices > 0
                && matches!(
                    gen.infer_ast_type(base),
                    Some(syntax::Type::Tensor(_, dims, _)) if dims.len() > indices
                )
        };
        // Only a tensor variable or a row on the right: an expression such as `a[i] + b[i]` is
        // lowered further down, into a store of its result.
        if lhs_is_a_row && matches!(rhs, Expr::Identifier(_) | Expr::IndexAccess(_)) {
            let (dst, dst_ty, b) = gen.generate_expr(lhs, block)?;
            let (src, mut src_ty, b) = gen.generate_expr(rhs, b)?;
            let src = super::expr::load_tensor_slot(gen, &b, src, &mut src_ty)?;
            let is_view = |t: &Type| {
                let t = t.to_string();
                t.starts_with("memref<") && !t.starts_with("memref<memref<")
            };
            if is_view(&dst_ty) && is_view(&src_ty) {
                b.append_operation(
                    OperationBuilder::new("memref.copy", gen.loc())
                        .add_operands(&[src, dst])
                        .build()?,
                );
                return Ok(Some(b));
            }
            return Err(LowerError::from(format!(
                "a tensor assigned to an element of another: {src_ty} into {dst_ty}"
            )));
        }

        // `c = a @ b` or `c = a + b` where the checker chose to write into the buffer `c`
        // holds, rather than to make a second buffer and give `c` that one (Vx#391).
        if *in_place {
            let Expr::BinaryOp(BinaryOpExpr {
                lhs: ml,
                op,
                rhs: mr,
                ..
            }) = rhs
            else {
                unreachable!("the checker writes only an operator's value in place")
            };
            if !matches!(op, BinaryOp::MatMul) {
                let (dst_val, mut dst_ty, block) = gen.generate_expr(lhs, block)?;
                let dst_val = super::expr::load_tensor_slot(gen, &block, dst_val, &mut dst_ty)?;
                // The operator writes into the buffer in `nrvo_slot` when its type is the one
                // the operator makes.
                let outer = gen.nrvo_slot.replace(dst_val);
                let (val, _, block) = gen.generate_expr(rhs, block)?;
                gen.nrvo_slot = outer;
                if val != dst_val {
                    // The operator made a buffer of its own: copy it into `c`'s, and free it.
                    block.append_operation(
                        OperationBuilder::new("memref.copy", gen.loc())
                            .add_operands(&[val, dst_val])
                            .build()?,
                    );
                    block.append_operation(
                        OperationBuilder::new("memref.dealloc", gen.loc())
                            .add_operands(&[val])
                            .build()?,
                    );
                }
                return Ok(Some(block));
            }
            {
                let (dst_val, mut dst_ty, block) = gen.generate_expr(lhs, block)?;
                let (a_val, mut a_ty, block) = gen.generate_expr(ml, block)?;
                let (b_val, mut b_ty, block) = gen.generate_expr(mr, block)?;
                let dst_val = super::expr::load_tensor_slot(gen, &block, dst_val, &mut dst_ty)?;
                let a_val = super::expr::load_tensor_slot(gen, &block, a_val, &mut a_ty)?;
                let b_val = super::expr::load_tensor_slot(gen, &block, b_val, &mut b_ty)?;
                let dst_ty_str = dst_ty.to_string();
                let el_ty_str = dst_ty_str
                    .rsplit('x')
                    .next()
                    .and_then(|t| t.strip_suffix('>'))
                    .ok_or_else(|| LowerError::from(format!("not a memref: {dst_ty_str}")))?
                    .to_string();
                super::expr::emit_matmul_into(gen, &block, a_val, b_val, dst_val, &el_ty_str)?;
                return Ok(Some(block));
            }
        }

        let mut expected_ty = None;
        if let Expr::Identifier(IdentifierExpr { name, span: _ }) = lhs {
            if let Some((_, mem_ty)) = gen.env.get(name) {
                let mem_ty_str = mem_ty.to_string();
                if mem_ty_str.starts_with("memref<") {
                    let inner_ty_str = &mem_ty_str[7..mem_ty_str.len() - 1];
                    expected_ty =
                        Some(Type::parse(gen.context, inner_ty_str).ok_or_else(|| {
                            crate::codegen::lower::LowerError::ParseType(
                                "Type::parse failed".to_string(),
                            )
                        })?);
                } else {
                    expected_ty = Some(*mem_ty);
                }
            }
        }

        if expected_ty.is_none() {
            if let Some(ast_ty) = gen.infer_ast_type(lhs) {
                expected_ty = gen.lower_type(&ast_ty).ok();
            }
        }

        // The code in the place runs before the value: the indices of `t[i]`, and a call that the
        // place goes through. A variable in the place is read at the write, so a value that
        // gives `t` a new tensor stores into the new one.
        let mut place_indices = None;
        let mut element_place = None;
        let mut deref_place = None;
        let mut block = block;
        match lhs {
            Expr::IndexAccess(_) if !lhs_is_a_row && !runs_no_code(index_base(lhs)) => {
                let (base_val, base_ty, indices, b) =
                    gen.flatten_indices(lhs, block).ok_or_else(|| {
                        LowerError::from("the place of an assignment has no lowering".to_string())
                    })?;
                element_place = Some((base_val, base_ty, indices));
                block = b;
            }
            Expr::IndexAccess(_) => {
                let (values, b) = gen.index_values(lhs, block).ok_or_else(|| {
                    LowerError::from("an index of an assignment has no lowering".to_string())
                })?;
                place_indices = Some(values);
                block = b;
            }
            Expr::Dereference(d) if !runs_no_code(&d.expr) => {
                let (ptr_val, ptr_ty, b) =
                    crate::codegen::lower::expr::deref_target(gen, d.expr.as_ref(), block)?;
                deref_place = Some((ptr_val, ptr_ty));
                block = b;
            }
            _ => {}
        }

        // With no type from the target, the value has no expected type. It must not keep the
        // `none` of a statement around the assignment, such as a `spawn on` region.
        let prev_expected = gen.expected_type;
        gen.expected_type = expected_ty;
        let (rhs_val, rhs_ty, block) = gen.generate_expr(rhs, block)?;
        gen.expected_type = prev_expected;

        // Slice store (S3): `o[i] = <slice>` where the RHS is a vector<Dxf32> (from a slice
        // elementwise op). Lower the LHS partial index to its S1 row view (a reinterpret_cast'd
        // rank-1 memref aliasing `o`) and `vector.store` the result back into it.
        let to_a_vector_local = matches!(lhs, Expr::Identifier(_))
            && matches!(gen.infer_ast_type(lhs), Some(syntax::Type::Simd(..)));
        if rhs_ty.to_string().starts_with("vector<") && !to_a_vector_local {
            gen.place_indices = place_indices.take();
            let lowered = gen.generate_expr(lhs, block);
            gen.place_indices = None;
            let (dst, _dst_ty, block) = lowered?;
            let index_ty = Type::index(gen.context);
            let c0_op = OperationBuilder::new("arith.constant", gen.loc())
                .add_attributes(&[(
                    Identifier::new(gen.context, "value"),
                    IntegerAttribute::new(index_ty, 0).into(),
                )])
                .add_results(&[index_ty])
                .build()?;
            let c0 = block.append_operation(c0_op).result(0)?.into();
            let store_op = OperationBuilder::new("vector.store", gen.loc())
                .add_operands(&[rhs_val, dst, c0])
                .build()?;
            block.append_operation(store_op);
            return Ok(Some(block));
        }

        // A tile into a row of a larger tensor, `acc[w] = acc[w] + p`: a copy into the row's view.
        let rhs_ty_str = rhs_ty.to_string();
        if lhs_is_a_row
            && rhs_ty_str.starts_with("memref<")
            && !rhs_ty_str.starts_with("memref<memref<")
        {
            let (dst, dst_ty, block) = gen.generate_expr(lhs, block)?;
            if !dst_ty.to_string().starts_with("memref<") {
                return Err(LowerError::from(format!(
                    "a tensor assigned to an element of another: {rhs_ty} into {dst_ty}"
                )));
            }
            block.append_operation(
                OperationBuilder::new("memref.copy", gen.loc())
                    .add_operands(&[rhs_val, dst])
                    .build()?,
            );
            // The value is freed when it is a buffer of its own, and left alone when it is a view.
            block.append_operation(
                OperationBuilder::new("vx.drop", gen.loc())
                    .add_operands(&[rhs_val])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "owned_only"),
                        melior::ir::attribute::Attribute::unit(gen.context),
                    )])
                    .build()?,
            );
            return Ok(Some(block));
        }

        // The old value's drops run now that the new value is computed, before it is stored.
        let block = gen.run_value_drops(block)?;
        if let Expr::Identifier(IdentifierExpr { name, span: _ }) = lhs {
            if let Some((mem_val, mem_ty)) = gen.env.get(name).cloned() {
                let mem_ty_str = mem_ty.to_string();
                if mem_ty_str.starts_with("memref<") {
                    let mut store_val = rhs_val;
                    let inner_ty_str = &mem_ty_str[7..mem_ty_str.len() - 1];
                    let inner_ty = Type::parse(gen.context, inner_ty_str).ok_or_else(|| {
                        crate::codegen::lower::LowerError::ParseType(
                            "Type::parse failed".to_string(),
                        )
                    })?;
                    // Coerce the value to the slot's element type. An annotated `let` now sizes its
                    // slot from the annotation and types its literal to match (#240), so a later
                    // assignment of a default-`i32` literal to a wider slot (`let mut r: i64; r = 5`)
                    // must widen; `coerce_type` also still handles the `index`↔`i32` loop case.
                    // `r = &u` on a `let mut` reference gives `u`'s cell. `r`'s cell takes the
                    // descriptor that it holds.
                    let mut rhs_ty = rhs_ty;
                    if matches!(
                        gen.ast_env.get(name),
                        Some(syntax::Type::Borrow { inner, .. })
                            if matches!(**inner, syntax::Type::Tensor(..))
                    ) {
                        store_val = crate::codegen::lower::expr::load_tensor_slot(
                            gen,
                            &block,
                            store_val,
                            &mut rhs_ty,
                        )?;
                    }
                    if rhs_ty != inner_ty && gen.is_memref(&rhs_ty) && gen.is_memref(&inner_ty) {
                        store_val = crate::codegen::lower::cast_memref(
                            gen, &block, store_val, rhs_ty, inner_ty,
                        )?;
                    } else if rhs_ty != inner_ty {
                        store_val = gen.coerce_type(&block, store_val, rhs_ty, inner_ty)?;
                    }

                    let store_op = OperationBuilder::new("memref.store", gen.loc())
                        .add_operands(&[store_val, mem_val])
                        .build()?;
                    block.append_operation(store_op);
                } else if gen.allocs.contains(name.as_ref()) {
                    // `last = &x` into a slot that holds a bare pointer gives `x`'s memref.
                    let store_val = if rhs_ty != mem_ty {
                        gen.coerce_type(&block, rhs_val, rhs_ty, mem_ty)?
                    } else {
                        rhs_val
                    };
                    let store_op = OperationBuilder::new("llvm.store", gen.loc())
                        .add_operands(&[store_val, mem_val])
                        .build()?;
                    block.append_operation(store_op);
                } else {
                    gen.env.insert(name.to_string().into(), (rhs_val, rhs_ty));
                }
            }
        } else if let Expr::IndexAccess(syntax::IndexAccessExpr {
            base,
            index: _,
            span: _,
        }) = lhs
        {
            let place = match element_place {
                Some((base_val, base_ty, indices)) => Some((base_val, base_ty, indices, block)),
                None => {
                    gen.place_indices = place_indices.take();
                    gen.flatten_indices(
                        &syntax::Expr::IndexAccess(syntax::IndexAccessExpr {
                            base: base.clone(),
                            index: match lhs {
                                Expr::IndexAccess(i) => i.index.clone(),
                                _ => unreachable!(),
                            },
                            span: Span::default(),
                        }),
                        block,
                    )
                }
            };
            if let Some((base_val, base_ty, indices, new_b)) = place {
                let base_ty_str = base_ty.to_string();
                if base_ty_str.starts_with("!llvm.ptr") {
                    // A buffer of tensors holds the descriptor of each one.
                    let (mut rhs_val, mut rhs_ty) =
                        match crate::codegen::lower::expr::buffer_rank(gen, rhs_ty) {
                            Some(rank) => {
                                let d = crate::codegen::lower::expr::tensor_into_field(
                                    gen, &new_b, rhs_val, rhs_ty, rhs_ty, rank,
                                )?;
                                (d, d.r#type())
                            }
                            None => (rhs_val, rhs_ty),
                        };
                    if rhs_val.r#type() == Type::index(gen.context) {
                        // A loop index has no type an element can hold, so store it as the
                        // element's own type. The element type is what the place would read
                        // back; with no type from the place, an integer is the only choice.
                        let elem_ty = match expected_ty {
                            Some(t) if t != Type::index(gen.context) => t,
                            _ => gen.i64_ty,
                        };
                        let cast_op = OperationBuilder::new("arith.index_cast", gen.loc())
                            .add_operands(&[rhs_val])
                            .add_results(&[elem_ty])
                            .build()?;
                        rhs_val = new_b.append_operation(cast_op).result(0)?.into();
                        rhs_ty = elem_ty;
                    }
                    let i64_ty = gen.i64_ty;
                    let cast_op = OperationBuilder::new("arith.index_cast", gen.loc())
                        .add_operands(&[indices[0]])
                        .add_results(&[i64_ty])
                        .build()?;
                    let idx_i64 = new_b.append_operation(cast_op).result(0)?.into();

                    let gep_op = OperationBuilder::new("llvm.getelementptr", gen.loc())
                        .add_attributes(&[
                            (
                                Identifier::new(gen.context, "rawConstantIndices"),
                                DenseI32ArrayAttribute::new(gen.context, &[-2147483648]).into(),
                            ),
                            (
                                Identifier::new(gen.context, "elem_type"),
                                TypeAttribute::new(rhs_ty).into(),
                            ),
                        ])
                        .add_operands(&[base_val, idx_i64])
                        .add_results(&[base_ty])
                        .build()?;

                    let gep_ref = new_b.append_operation(gep_op);
                    let ptr_val = gep_ref.result(0)?.into();

                    let store_op = OperationBuilder::new("llvm.store", gen.loc())
                        .add_operands(&[rhs_val, ptr_val])
                        .build()?;

                    new_b.append_operation(store_op);
                } else {
                    let mut inner_ty_str = String::new();
                    if let Some(start) = base_ty_str.find('<') {
                        let inner = &base_ty_str[start + 1..base_ty_str.len() - 1];
                        let parts: Vec<&str> = inner.split(',').collect();
                        let shape_type = parts[0].trim();
                        if let Some(last_x) = shape_type.rfind('x') {
                            inner_ty_str = shape_type[last_x + 1..].to_string();
                        } else {
                            inner_ty_str = shape_type.to_string();
                        }
                    }

                    let mut store_val = rhs_val;
                    if !inner_ty_str.is_empty() {
                        let inner_ty = melior::ir::Type::parse(gen.context, &inner_ty_str)
                            .ok_or_else(|| {
                                crate::codegen::lower::LowerError::ParseType(
                                    "Type::parse failed".to_string(),
                                )
                            })?;
                        store_val = gen.coerce_type(&new_b, store_val, rhs_ty, inner_ty)?;
                    }

                    let mut store_builder = OperationBuilder::new("memref.store", gen.loc())
                        .add_operands(&[store_val, base_val]);
                    if let Expr::IndexAccess(ix) = lhs {
                        store_builder = store_builder
                            .add_attributes(&super::across::lane_element_attrs(gen, ix))
                            .add_attributes(&super::across::lane_own_attrs(gen, ix));
                    }

                    for idx in indices {
                        store_builder = store_builder.add_operands(&[idx]);
                    }

                    let store_op = store_builder.build()?;
                    new_b.append_operation(store_op);
                }
                return Ok(Some(new_b));
            }
        } else if let Expr::Dereference(d) = lhs {
            // `*p = val`: store the RHS *through* the pointer. Without this case a dereference
            // assignment fell through to the no-op tail below and was **silently dropped** (`Box`'s
            // `*p = val` never wrote, so a read-back saw uninitialized memory). The store type comes
            // from the RHS value, so there's no pointee-type guesswork. (#242)
            let (ptr_val, ptr_ty, new_b) = match deref_place {
                Some((ptr_val, ptr_ty)) => (ptr_val, ptr_ty, block),
                None => crate::codegen::lower::expr::deref_target(gen, d.expr.as_ref(), block)?,
            };
            // `*t = v` with `t : &mut Tensor<..>`: the new tensor's elements are copied into the
            // tensor `t` refers to.
            if matches!(
                gen.infer_ast_type(d.expr.as_ref()),
                Some(syntax::Type::Borrow { ref inner, .. }) if matches!(**inner, syntax::Type::Tensor(..))
            ) && gen.is_memref(&rhs_ty)
            {
                let mut dst_ty = ptr_ty;
                let dst = crate::codegen::lower::expr::load_tensor_slot(
                    gen,
                    &new_b,
                    ptr_val,
                    &mut dst_ty,
                )?;
                let src = crate::codegen::lower::cast_memref(gen, &new_b, rhs_val, rhs_ty, dst_ty)?;
                new_b.append_operation(
                    OperationBuilder::new("memref.copy", gen.loc())
                        .add_operands(&[src, dst])
                        .build()?,
                );
                // A tensor made for this assignment is freed once copied. A named one is only
                // read here, and is freed where its scope ends.
                if !matches!(
                    rhs,
                    Expr::Identifier(_)
                        | Expr::MemberAccess(_)
                        | Expr::IndexAccess(_)
                        | Expr::Dereference(_)
                ) {
                    new_b.append_operation(
                        OperationBuilder::new("vx.drop", gen.loc())
                            .add_operands(&[rhs_val])
                            .add_attributes(&[(
                                Identifier::new(gen.context, "owned_only"),
                                melior::ir::attribute::Attribute::unit(gen.context),
                            )])
                            .build()?,
                    );
                }
                return Ok(Some(new_b));
            }
            // A `&mut` to a mutable local holds that local's scalar memref.
            let ptr_ty_str = ptr_ty.to_string();
            let op_name = if ptr_ty_str.starts_with("memref<") && !ptr_ty_str.contains('x') {
                "memref.store"
            } else {
                "llvm.store"
            };
            let store_op = OperationBuilder::new(op_name, gen.loc())
                .add_operands(&[rhs_val, ptr_val])
                .build()?;
            new_b.append_operation(store_op);
            return Ok(Some(new_b));
        } else if let Expr::MemberAccess(MemberAccessExpr {
            base,
            member,
            struct_name,
            span: _,
        }) = lhs
        {
            if let Expr::Identifier(IdentifierExpr {
                name: base_name,
                span: _,
            }) = &**base
            {
                let (base_val, base_ty, new_b) = gen.generate_expr(base, block)?;
                let base_ty_str = base_ty.to_string();

                let mut struct_name_opt = struct_name.clone();
                if struct_name_opt.is_none() {
                    if let Some(start_idx) = base_ty_str.find('"') {
                        if let Some(end_idx) = base_ty_str[start_idx + 1..].find('"') {
                            struct_name_opt = Some(
                                base_ty_str[start_idx + 1..start_idx + 1 + end_idx]
                                    .to_string()
                                    .into(),
                            );
                        }
                    }
                }
                // #205: a `&Struct` base lowers to a bare `!llvm.ptr` with no embedded struct name,
                // and sema does not always stamp `struct_name` on an assignment target. Without the
                // name we cannot find the field to store to, and the write is silently dropped (the
                // bug that broke `Vec::push`'s `self.len = self.len + 1`). Recover it from the base's
                // AST type.
                if struct_name_opt.is_none() {
                    if let Some(ast_ty) = gen.ast_env.get(base_name) {
                        struct_name_opt = nominal_struct_name(ast_ty);
                    }
                }

                let is_ptr = base_ty_str.starts_with("!llvm.ptr");

                if let Some(resolved_struct_name) = struct_name_opt {
                    // A monomorphized generic carries its instantiation in the name ("Vec<i32>"),
                    // but `gen.structs` and the emitted LLVM struct type are keyed by the *base*
                    // name ("Vec"). Strip the args before looking the declaration up — without this
                    // the lookup missed and the field store was silently dropped (#205, e.g.
                    // `Vec::push`'s `self.len = self.len + 1`). The field order (hence offset) is the
                    // same for every instantiation, so the generic declaration is the right one.
                    let base_struct: crate::symbol::Symbol = resolved_struct_name
                        .split('<')
                        .next()
                        .unwrap_or(resolved_struct_name.as_ref())
                        .into();
                    if let Some(struct_decl) = gen.structs.get(&base_struct).cloned() {
                        if let Some(field_idx) =
                            struct_decl.fields.iter().position(|(n, _)| n == member)
                        {
                            // Substitute the struct's generic params (T -> i32, …) so a generic field
                            // type like `data: *mut T` lowers instead of a raw `T` reaching codegen.
                            let mapping =
                                generic_arg_mapping(&resolved_struct_name, &struct_decl.generics);
                            let field_ty = gen.lower_type(
                                &struct_decl.fields[field_idx].1.substitute(&mapping),
                            )?;
                            let mut field_val = rhs_val;

                            if rhs_ty != field_ty
                                && ((rhs_ty.to_string() == "index"
                                    && field_ty.to_string() == "i32")
                                    || (rhs_ty.to_string() == "i32"
                                        && field_ty.to_string() == "index"))
                            {
                                let cast_op = OperationBuilder::new("arith.index_cast", gen.loc())
                                    .add_operands(&[rhs_val])
                                    .add_results(&[field_ty])
                                    .build()
                                    .unwrap();
                                field_val = new_b.append_operation(cast_op).result(0)?.into();
                            } else if let Some(adapted) =
                                gen.adapt_closure_to_nominal(&new_b, rhs_val, rhs_ty, field_ty)?
                            {
                                field_val = adapted;
                            }
                            if let Some(rank) = crate::codegen::generator::tensor_field_rank(
                                &struct_decl.fields[field_idx].1,
                            ) {
                                field_val = super::expr::tensor_into_field(
                                    gen, &new_b, field_val, rhs_ty, field_ty, rank,
                                )?;
                            }

                            if is_ptr {
                                let ptr_ty = gen.ptr_ty;
                                let struct_llvm_ty =
                                    struct_instance_ty(gen, &base_struct, &struct_decl, &mapping)?;

                                let gep_op = OperationBuilder::new("llvm.getelementptr", gen.loc())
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
                                    .add_operands(&[base_val])
                                    .add_results(&[ptr_ty])
                                    .build()
                                    .unwrap();

                                let gep_ref = new_b.append_operation(gep_op);
                                let ptr_val = gep_ref.result(0)?.into();

                                let store_op = OperationBuilder::new("llvm.store", gen.loc())
                                    .add_operands(&[field_val, ptr_val])
                                    .build()
                                    .unwrap();
                                new_b.append_operation(store_op);
                            } else {
                                let pos_attr = melior::ir::attribute::DenseI64ArrayAttribute::new(
                                    gen.context,
                                    &[field_idx as i64],
                                );
                                let insert_op =
                                    OperationBuilder::new("llvm.insertvalue", gen.loc())
                                        .add_operands(&[base_val, field_val])
                                        .add_attributes(&[(
                                            Identifier::new(gen.context, "position"),
                                            pos_attr.into(),
                                        )])
                                        .add_results(&[base_ty])
                                        .build()
                                        .unwrap();

                                let new_struct_val =
                                    new_b.append_operation(insert_op).result(0)?.into();

                                if let Some((mem_val, mem_ty)) = gen.env.get(base_name).cloned() {
                                    let mem_ty_str = mem_ty.to_string();
                                    if mem_ty_str.starts_with("memref<") {
                                        let store_op =
                                            OperationBuilder::new("memref.store", gen.loc())
                                                .add_operands(&[new_struct_val, mem_val])
                                                .build()
                                                .unwrap();
                                        new_b.append_operation(store_op);
                                    } else if gen.allocs.contains(base_name.as_ref()) {
                                        // A `let mut` struct lives behind a pointer. Store the
                                        // updated struct through it, as a plain `x = v` does;
                                        // replacing the pointer with the value made the next
                                        // read load from a struct.
                                        let store_op =
                                            OperationBuilder::new("llvm.store", gen.loc())
                                                .add_operands(&[new_struct_val, mem_val])
                                                .build()
                                                .unwrap();
                                        new_b.append_operation(store_op);
                                    } else {
                                        gen.env.insert(
                                            base_name.to_string().into(),
                                            (new_struct_val, base_ty),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                return Ok(Some(new_b));
            } else if let Some(new_b) =
                store_field_through_pointer(gen, block, base, member, rhs_val, rhs_ty)?
            {
                return Ok(Some(new_b));
            } else {
                return Err(LowerError::ParseType(format!(
                    "line {}, column {}: this code generator cannot write a field of this place. \
                     Take a `&mut` reference to the struct and write the field through it",
                    span.line, span.column
                )));
            }
        }
        Ok(Some(block))
    }
}

impl<'c> LowerToMelior<'c> for CompoundAssignStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let CompoundAssignStmt {
            lhs,
            op,
            rhs,
            span,
            operand_ty,
        } = self;
        // `(*v.index_mut(i)).n op= x`, from `v[i].n op= x`: the call runs once, and the field
        // is read and written at the address that it gives.
        let mut block = block;
        let mut field_place = None;
        if let Expr::MemberAccess(m) = lhs {
            if runs_a_call(lhs) {
                if let Some((ptr, parent, b)) = struct_address_through_pointer(gen, block, &m.base)?
                {
                    block = b;
                    field_place = field_address(gen, &block, ptr, &parent, &m.member)?;
                }
            }
        }
        // `*p op= v`, `s.f op= v` and `p[i] op= v` through a raw pointer are lowered as
        // `lhs = lhs op v`, which stores through the place the way a plain assignment does.
        // Reading such a place twice has no effect.
        let through_raw_pointer = match lhs {
            Expr::IndexAccess(i) => {
                matches!(gen.infer_ast_type(&i.base), Some(syntax::Type::Pointer(..)))
            }
            _ => false,
        };
        if field_place.is_none()
            && (matches!(lhs, Expr::Dereference(_) | Expr::MemberAccess(_)) || through_raw_pointer)
        {
            let assign = AssignStmt {
                lhs: lhs.clone(),
                rhs: Expr::BinaryOp(syntax::BinaryOpExpr {
                    lhs: Box::new(lhs.clone()),
                    op: op.clone(),
                    rhs: Box::new(rhs.clone()),
                    span: *span,
                    operand_ty: operand_ty.clone(),
                }),
                span: *span,
                in_place: false,
            };
            return assign.lower(gen, block);
        }
        // Keep the array and calculated indices for both the read and the write.
        let indexed_place = if matches!(lhs, Expr::IndexAccess(_)) {
            Some(gen.flatten_indices(lhs, block).ok_or_else(|| {
                LowerError::from(
                    "cannot calculate the compound assignment's indexed location".to_string(),
                )
            })?)
        } else {
            None
        };
        let (lhs_val, ty, block) = if let Some((field_ptr, field)) = &field_place {
            let ty = gen.lower_type(field)?;
            let load = OperationBuilder::new("llvm.load", gen.loc())
                .add_operands(&[*field_ptr])
                .add_results(&[ty])
                .build()?;
            (block.append_operation(load).result(0)?.into(), ty, block)
        } else if let Some((base, mem_ty, indices, block)) = &indexed_place {
            use melior::ir::r#type::ShapedTypeLike;
            let memref = melior::ir::r#type::MemRefType::try_from(*mem_ty).map_err(|_| {
                LowerError::from("an indexed compound assignment needs a tensor".to_string())
            })?;
            let ty = memref.element();
            let mut operands = vec![*base];
            operands.extend(indices.iter().copied());
            let load = OperationBuilder::new("memref.load", gen.loc())
                .add_operands(&operands)
                .add_results(&[ty])
                .build()?;
            (block.append_operation(load).result(0)?.into(), ty, *block)
        } else {
            gen.generate_expr(lhs, block)?
        };
        let prev_expected = gen.expected_type;
        gen.expected_type = Some(ty);
        let (rhs_val, rhs_ty, block) = gen.generate_expr(rhs, block)?;
        gen.expected_type = prev_expected;

        // Coerce the operand to the accumulator's type before the arithmetic. Now that an
        // annotated `let` types its literal at the annotation (#240), a wider accumulator
        // (`let mut i: i64`) legitimately combines with a default-`i32` literal (`i += 5`); the
        // general `coerce_type` widens/narrows it (and still handles the `index`↔`i32` loop case).
        let mut actual_rhs = rhs_val;
        if rhs_ty != ty {
            actual_rhs = gen.coerce_type(&block, rhs_val, rhs_ty, ty)?;
        }

        let is_float = ty.to_string().contains("f32")
            || ty.to_string().contains("f64")
            || ty.to_string().contains("f16")
            || ty.to_string().contains("bf16");
        let is_unsigned = matches!(operand_ty, Some(e) if !e.is_float() && !e.is_signed_int());
        let checked = if *operand_ty == Some(syntax::ElementType::USize) {
            crate::codegen::lower::lower_usize_checked(gen, &block, op, lhs_val, actual_rhs)?
        } else {
            None
        };
        let result_val = match checked {
            Some(v) => v,
            None => {
                let bin_op =
                    OperationBuilder::new(op.get_op_name(is_float, is_unsigned), gen.loc())
                        .add_operands(&[lhs_val, actual_rhs])
                        .add_results(&[ty])
                        .build()?;
                block.append_operation(bin_op).result(0)?.into()
            }
        };

        if let Expr::Identifier(IdentifierExpr { name, span: _ }) = lhs {
            if let Some((mem_val, mem_ty)) = gen.env.get(name).cloned() {
                let mem_ty_str = mem_ty.to_string();
                if mem_ty_str.starts_with("memref<") {
                    let store_op = OperationBuilder::new("memref.store", gen.loc())
                        .add_operands(&[result_val, mem_val])
                        .build()?;
                    block.append_operation(store_op);
                } else {
                    gen.env.insert(name.to_string().into(), (result_val, ty));
                }
                return Ok(Some(block));
            }
        } else if let Some((field_ptr, _)) = field_place {
            block.append_operation(
                OperationBuilder::new("llvm.store", gen.loc())
                    .add_operands(&[result_val, field_ptr])
                    .build()?,
            );
            return Ok(Some(block));
        } else if let Some((base, _, indices, _)) = indexed_place {
            let mut operands = vec![result_val, base];
            operands.extend(indices);
            let store = OperationBuilder::new("memref.store", gen.loc())
                .add_operands(&operands)
                .build()?;
            block.append_operation(store);
            return Ok(Some(block));
        }
        // Computing the new value and dropping it is how `*p += 1` used to do nothing.
        Err(LowerError::from(format!(
            "a compound assignment to this place is not stored: {lhs:?}"
        )))
    }
}

impl<'c> LowerToMelior<'c> for ExprStmtStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let ExprStmtStmt {
            expr,
            has_semi: _,
            span: _,
        } = self;
        let prev = gen.expected_type;
        gen.expected_type = Some(gen.none_ty);
        let (_, _, updated_block) = gen.generate_expr(expr, block)?;
        gen.expected_type = prev;
        Ok(Some(updated_block))
    }
}
