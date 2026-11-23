use super::*;
use crate::syntax;
use crate::syntax::*;
use melior::ir::{
    attribute::{FloatAttribute, IntegerAttribute},
    operation::OperationBuilder,
    Identifier, Type, Value,
};

impl<'c> LowerToMelior<'c> for IfExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let IfExpr {
            is_comptime,
            cond,
            then_block,
            else_block: else_block_opt,
            span: _,
        } = self;

        if *is_comptime {
            let depth = gen.open_block();
            let mut last_val = None;
            let target_block = if !then_block.is_empty() {
                Some(then_block)
            } else {
                else_block_opt.as_ref()
            };

            // The surviving branch is spliced straight into the enclosing block,
            // with no branch of its own -- which means every statement in it can
            // move the insertion point, and the branch as a whole can close the
            // block outright. A `for` opens three blocks and lands in a fourth;
            // an `if` lands in its merge block; a `return` ends the block for
            // good. Lowering the rest of the function into the block we started
            // in appends past a terminator, so `if comptime <taken> { for ... }`
            // did not compile at all.
            let mut cur = block;
            let mut terminated = false;
            if let Some(tb) = target_block {
                for (i, stmt) in tb.iter().enumerate() {
                    let is_last = i == tb.len() - 1;
                    if is_last {
                        if let syntax::Statement::ExprStmt(syntax::stmt::ExprStmtStmt {
                            expr,
                            has_semi,
                            ..
                        }) = stmt
                        {
                            let (val, ty, tail_block) = gen.generate_expr(expr, cur)?;
                            cur = tail_block;
                            cur = gen.run_queued_drops(cur)?;
                            if !has_semi {
                                last_val = Some((val, ty));
                            }
                            continue;
                        }
                    }
                    match gen.generate_statement(stmt, cur)? {
                        Some(b) => cur = b,
                        None => {
                            terminated = true;
                            break;
                        }
                    }
                }
            }

            if terminated {
                cur = super::dead_continuation(cur);
            }
            gen.close_blocks_to(depth);

            if let Some((val, ty)) = last_val {
                return Ok((val, ty, cur));
            }

            let ret_ty = gen.expected_type.unwrap_or(gen.f32_ty);
            let dummy_op = if ret_ty.to_string() == "f32" {
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        FloatAttribute::new(gen.context, ret_ty, 0.0).into(),
                    )])
                    .add_results(&[ret_ty])
                    .build()?
            } else if ret_ty.to_string() == "i1" {
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        IntegerAttribute::new(ret_ty, 0).into(),
                    )])
                    .add_results(&[ret_ty])
                    .build()?
            } else {
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        IntegerAttribute::new(ret_ty, 0).into(),
                    )])
                    .add_results(&[ret_ty])
                    .build()?
            };
            return Ok((
                cur.append_operation(dummy_op).result(0)?.into(),
                ret_ty,
                cur,
            ));
        }

        // A condition is a `bool`, also when the `if` itself gives no value. An `if` as the
        // condition then gives its value, not its own condition.
        let expected = gen.expected_type.replace(gen.i1_ty);
        let cond = gen.generate_expr(cond, block);
        gen.expected_type = expected;
        let (cond_val, _, block) = cond?;
        let has_ret = expected.is_none_or(|t| {
            let t = t.to_string();
            t != "none" && t != "void"
        });
        let parent_region = block.parent_region().unwrap();
        let then_b = parent_region.append_block(melior::ir::Block::new(&[]));
        let else_b = parent_region.append_block(melior::ir::Block::new(&[]));
        // The merge block's argument is added once both branches are lowered, because with no
        // expected type the value's type is whatever the branches produce.
        let merge_b = parent_region.append_block(melior::ir::Block::new(&[]));

        block.append_operation(
            OperationBuilder::new("cf.cond_br", gen.loc())
                .add_operands(&[cond_val])
                .add_successors(&[&*then_b, &*else_b])
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0])
                        .into(),
                )])
                .build()?,
        );

        let empty = Vec::new();
        let (then_end, then_val) = lower_branch(gen, then_block, then_b, has_ret)?;
        let (else_end, else_val) = lower_branch(
            gen,
            else_block_opt.as_ref().unwrap_or(&empty),
            else_b,
            has_ret,
        )?;

        // With no expected type and no value from either branch, the `if` is `void`, as in
        // `let u = if c { print(..); };`. There is no value to merge.
        let has_ret = has_ret && (expected.is_some() || then_val.is_some() || else_val.is_some());

        // Without an expected type, the branches decide. A loop variable or an extent is an
        // `index` in MLIR but an `i32` in Vx, so an `index` value is given the Vx type, and a
        // branch that yields an `i32` and one that yields an `index` agree.
        let ret_ty = match expected {
            Some(t) => t,
            None => match then_val.or(else_val).map(|(_, t)| t) {
                Some(t) if t == gen.index_ty => gen.i32_ty,
                Some(t) => t,
                None => gen.f32_ty,
            },
        };
        let merge_arg = has_ret.then(|| merge_b.add_argument(ret_ty, gen.loc()));

        for (end, val) in [(then_end, then_val), (else_end, else_val)] {
            let Some(end) = end else { continue };
            let mut yield_operands = vec![];
            if has_ret {
                let v = match val {
                    Some((v, t)) => gen.coerce_type(&end, v, t, ret_ty)?,
                    None => {
                        let dummy_op = OperationBuilder::new("arith.constant", gen.loc())
                            .add_attributes(&[(
                                Identifier::new(gen.context, "value"),
                                melior::ir::attribute::IntegerAttribute::new(ret_ty, 0).into(),
                            )])
                            .build()?;
                        end.append_operation(dummy_op).result(0)?.into()
                    }
                };
                yield_operands.push(v);
            }
            end.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_operands(&yield_operands)
                    .add_successors(&[&*merge_b])
                    .build()?,
            );
        }

        // Both arms ended in a terminator, so nothing branches to the merge block -- but it still
        // needs a terminator of its own, because a block without one fails the MLIR verifier. That
        // is what a body ending in `if c { return a; } else { return b; }` produced: an empty block
        // the verifier rejected, after the frontend had accepted the program.
        // What follows the `if` then goes in a block of its own, since nothing may come after the
        // terminator: `while true { ..; break; }` lowers to an `if` both of whose arms `break`,
        // and the loop's back-edge used to land after the `llvm.unreachable`.
        let next = if then_end.is_none() && else_end.is_none() {
            merge_b.append_operation(OperationBuilder::new("llvm.unreachable", gen.loc()).build()?);
            super::dead_continuation(merge_b)
        } else {
            merge_b
        };

        match merge_arg {
            Some(res) => Ok((res, ret_ty, next)),
            None => Ok((cond_val, ret_ty, next)),
        }
    }
}

/// Lower one branch of an `if` into `b`. Returns the block the branch ends in, or `None` when it
/// ended in a terminator of its own (a `return`), and the value of its last expression when the
/// `if` produces one.
#[allow(clippy::type_complexity)]
fn lower_branch<'c>(
    gen: &mut MeliorGenerator<'c>,
    stmts: &[syntax::Statement],
    b: melior::ir::BlockRef<'c, 'c>,
    has_ret: bool,
) -> Result<
    (
        Option<melior::ir::BlockRef<'c, 'c>>,
        Option<(Value<'c, 'c>, Type<'c>)>,
    ),
    LowerError,
> {
    let depth = gen.open_block();
    let lowered = lower_branch_statements(gen, stmts, b, has_ret);
    gen.close_blocks_to(depth);
    lowered
}

#[allow(clippy::type_complexity)]
fn lower_branch_statements<'c>(
    gen: &mut MeliorGenerator<'c>,
    stmts: &[syntax::Statement],
    mut b: melior::ir::BlockRef<'c, 'c>,
    has_ret: bool,
) -> Result<
    (
        Option<melior::ir::BlockRef<'c, 'c>>,
        Option<(Value<'c, 'c>, Type<'c>)>,
    ),
    LowerError,
> {
    if !has_ret {
        return Ok((super::across::lower_level_statements(gen, stmts, b)?, None));
    }
    let mut val = None;
    for (i, stmt) in stmts.iter().enumerate() {
        if i == stmts.len() - 1 && has_ret {
            if let syntax::Statement::ExprStmt(syntax::stmt::ExprStmtStmt {
                expr,
                has_semi: false,
                ..
            }) = stmt
            {
                let (v, t, next) = gen.generate_expr(expr, b)?;
                b = next;
                b = gen.run_queued_drops(b)?;
                val = Some((v, t));
                continue;
            }
        }
        match gen.generate_statement(stmt, b)? {
            Some(next) => b = next,
            None => return Ok((None, None)),
        }
    }
    Ok((Some(b), val))
}

impl<'c> LowerToMelior<'c> for ForLoopStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    /// The loop variable is a value, not a stack slot, so a `let mut` of the same name earlier
    /// in the function must not make the body read it through that slot. What the name meant
    /// before the loop is put back after it.
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let depth = gen.open_block();
        gen.note_shadow(self.iter.as_str());
        gen.allocs.remove(self.iter.as_str());
        // A range's variable has the range's type, so an index `t[k]` of a `u8` range is
        // widened as an unsigned number.
        if let Some(ty) = range_type(gen, self) {
            gen.ast_env.insert(self.iter.clone().into(), ty);
        } else {
            gen.ast_env.remove(self.iter.as_str());
        }
        let kind = self.across.as_ref().and_then(|a| a.kind);
        gen.across_kinds.extend(kind);
        let result = lower_for_loop(self, gen, block);
        if kind.is_some() {
            gen.across_kinds.pop();
        }
        gen.close_blocks_to(depth);
        result
    }
}

/// The marks of a loop whose passes a later pass runs on threads, blocks or host workers: on the
/// store of its start, on the store of its bound, and on the step of its counter.
pub(super) struct LoopMarks {
    init: &'static str,
    bound: Option<&'static str>,
    step: &'static str,
}

/// The marks the `spawn` region's recorded split gives this loop, if any. Taken, so that the
/// loops in its body do not get them too. The plan names its loops by source position, which
/// survives the checker's run and the copies the driver makes of the functions.
fn loop_marks(for_loop: &ForLoopStmt, gen: &mut MeliorGenerator<'_>) -> Option<LoopMarks> {
    let one_loop = std::mem::take(&mut gen.mark_next_for);
    match &gen.two_level_plan {
        Some(plan) if plan.block == for_loop.span => Some(LoopMarks {
            init: "vx.parallel_binit",
            bound: Some("vx.parallel_bbound"),
            step: "vx.parallel_bstep",
        }),
        Some(plan) if plan.threads.contains(&for_loop.span) => Some(LoopMarks {
            init: "vx.parallel_tinit",
            bound: None,
            step: "vx.parallel_tstep",
        }),
        _ if one_loop => Some(LoopMarks {
            init: "vx.parallel_init",
            bound: Some("vx.parallel_bound"),
            step: "vx.parallel_step",
        }),
        _ => None,
    }
}

/// The type of the range of `for_loop`, as the checker gives it to a bound. Both bounds have
/// the same type.
fn range_type(gen: &MeliorGenerator<'_>, for_loop: &ForLoopStmt) -> Option<syntax::Type> {
    let Expr::Range(range) = &*for_loop.iterable else {
        return None;
    };
    gen.infer_ast_type(&range.start)
        .or_else(|| gen.infer_ast_type(&range.end))
}

/// Whether the range of `for_loop` has an unsigned type. An MLIR integer has no sign, so the
/// checker's type of a bound decides.
fn range_is_unsigned(gen: &MeliorGenerator<'_>, for_loop: &ForLoopStmt) -> bool {
    matches!(range_type(gen, for_loop), Some(syntax::Type::Scalar(e)) if e.is_unsigned_int())
}

/// The compare that keeps a loop over the range of `for_loop` going: `ult` for an unsigned
/// range, else `slt`.
fn range_less_than(
    gen: &MeliorGenerator<'_>,
    for_loop: &ForLoopStmt,
) -> melior::dialect::arith::CmpiPredicate {
    if range_is_unsigned(gen, for_loop) {
        melior::dialect::arith::CmpiPredicate::Ult
    } else {
        melior::dialect::arith::CmpiPredicate::Slt
    }
}

/// A loop over `start..end` whose counter is an integer in a stack slot, as the flat code
/// generator makes it. A later pass reads the marks, when there are any, on the two stores and
/// the step. The SPIR-V conversion needs this form, because it cannot take a block argument of
/// type `index`. The body reads the counter as it reads a `let mut` variable. With `stride`, the
/// counter starts at `start + first` and goes up by `step`: the passes of one lane or block of an
/// `across` loop.
pub(super) fn lower_marked_range_loop<'c>(
    for_loop: &ForLoopStmt,
    marks: Option<LoopMarks>,
    (start, end, ty): (Value<'c, 'c>, Value<'c, 'c>, Type<'c>),
    stride: Option<(Value<'c, 'c>, Value<'c, 'c>)>,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
    let unit = melior::ir::Attribute::unit(gen.context);
    let start = match stride {
        Some((first, _)) => block
            .append_operation(
                OperationBuilder::new("arith.addi", gen.loc())
                    .add_operands(&[start, first])
                    .add_results(&[ty])
                    .build()?,
            )
            .result(0)?
            .into(),
        None => start,
    };
    let slot_ty = Type::parse(gen.context, &format!("memref<{ty}>"))
        .ok_or_else(|| LowerError::ParseType(format!("memref<{ty}>")))?;
    let slot_of = |gen: &MeliorGenerator<'c>, value: Value<'c, 'c>, marks: &[&str]| {
        let slot: Value<'c, 'c> = block
            .append_operation(
                OperationBuilder::new("memref.alloca", gen.loc())
                    .add_results(&[slot_ty])
                    .build()?,
            )
            .result(0)?
            .into();
        let mut store =
            OperationBuilder::new("memref.store", gen.loc()).add_operands(&[value, slot]);
        for mark in marks {
            store = store.add_attributes(&[(Identifier::new(gen.context, mark), unit)]);
        }
        block.append_operation(store.build()?);
        Ok::<_, LowerError>(slot)
    };
    // `vx.parallel_unsigned` says that the loop counts in an unsigned type, so the trip and the
    // split over the workers use unsigned arithmetic.
    let mut init_marks: Vec<&str> = marks.as_ref().map(|m| m.init).into_iter().collect();
    if init_marks == ["vx.parallel_init"] && range_is_unsigned(gen, for_loop) {
        init_marks.push("vx.parallel_unsigned");
    }
    let counter = slot_of(gen, start, &init_marks)?;
    let bound = slot_of(gen, end, marks.as_ref().and_then(|m| m.bound).as_slice())?;

    let region = block.parent_region().unwrap();
    let cond_block = region.append_block(melior::ir::Block::new(&[]));
    let body_block = region.append_block(melior::ir::Block::new(&[]));
    let latch_block = region.append_block(melior::ir::Block::new(&[]));
    let merge_block = region.append_block(melior::ir::Block::new(&[]));
    let branch_to = |gen: &MeliorGenerator<'c>,
                     from: melior::ir::BlockRef<'c, 'c>,
                     to: &melior::ir::Block<'c>| {
        from.append_operation(
            OperationBuilder::new("cf.br", gen.loc())
                .add_successors(&[to])
                .build()?,
        );
        Ok::<_, LowerError>(())
    };
    let load =
        |gen: &MeliorGenerator<'c>, at: melior::ir::BlockRef<'c, 'c>, slot: Value<'c, 'c>| {
            Ok::<Value<'c, 'c>, LowerError>(
                at.append_operation(
                    OperationBuilder::new("memref.load", gen.loc())
                        .add_operands(&[slot])
                        .add_results(&[ty])
                        .build()?,
                )
                .result(0)?
                .into(),
            )
        };
    branch_to(gen, block, &cond_block)?;

    let now = load(gen, cond_block, counter)?;
    let last = load(gen, cond_block, bound)?;
    let more: Value = cond_block
        .append_operation(
            OperationBuilder::new("arith.cmpi", gen.loc())
                .add_operands(&[now, last])
                .add_results(&[gen.i1_ty])
                .add_attributes(&[(
                    Identifier::new(gen.context, "predicate"),
                    IntegerAttribute::new(gen.i64_ty, range_less_than(gen, for_loop) as i64).into(),
                )])
                .build()?,
        )
        .result(0)?
        .into();
    cond_block.append_operation(
        OperationBuilder::new("cf.cond_br", gen.loc())
            .add_operands(&[more])
            .add_successors(&[&*body_block, &*merge_block])
            .add_attributes(&[(
                Identifier::new(gen.context, "operandSegmentSizes"),
                melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0]).into(),
            )])
            .build()?,
    );

    gen.env
        .insert(for_loop.iter.clone().into(), (counter, slot_ty));
    gen.allocs.insert(for_loop.iter.to_string());
    gen.break_blocks.push(&*merge_block as *const _);
    gen.continue_blocks.push(&*latch_block as *const _);
    let body_end = super::across::lower_level_statements(gen, &for_loop.body, body_block)?;
    gen.break_blocks.pop();
    gen.continue_blocks.pop();
    if let Some(body_end) = body_end {
        branch_to(gen, body_end, &latch_block)?;
    }

    let now = load(gen, latch_block, counter)?;
    let one: Value = match stride {
        Some((_, step)) => step,
        None => latch_block
            .append_operation(
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        IntegerAttribute::new(ty, 1).into(),
                    )])
                    .build()?,
            )
            .result(0)?
            .into(),
    };
    let mut step = OperationBuilder::new("arith.addi", gen.loc())
        .add_operands(&[now, one])
        .add_results(&[ty]);
    if let Some(marks) = &marks {
        step = step.add_attributes(&[(Identifier::new(gen.context, marks.step), unit)]);
    }
    let next: Value = latch_block
        .append_operation(step.build()?)
        .result(0)?
        .into();
    latch_block.append_operation(
        OperationBuilder::new("memref.store", gen.loc())
            .add_operands(&[next, counter])
            .build()?,
    );
    branch_to(gen, latch_block, &cond_block)?;
    Ok(Some(merge_block))
}

fn lower_for_loop<'c>(
    for_loop: &ForLoopStmt,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
    if let Some(kind) = super::across::mapped_kind(gen, for_loop) {
        return super::across::lower_across_for(for_loop, kind, gen, block);
    }
    let marks = loop_marks(for_loop, gen);
    let in_spirv_kernel = gen.in_spirv_region();
    {
        let ForLoopStmt {
            iter,
            iterable,
            invariants: _,
            body,
            span: _,
            next_fn,
            unroll: _,
            across: _,
        } = for_loop;

        if let Expr::Range(syntax::expr::RangeExpr {
            start,
            end,
            span: _,
        }) = &**iterable
        {
            let (start_val, start_ty, block) = gen.generate_expr(start, block)?;
            let (end_val, end_ty, block) = gen.generate_expr(end, block)?;

            // The later pass reads only an integer counter, not an `index` one.
            if (marks.is_some() || in_spirv_kernel)
                && for_loop.unroll.is_none()
                && start_ty == end_ty
                && melior::ir::r#type::TypeLike::is_integer(&start_ty)
            {
                return lower_marked_range_loop(
                    for_loop,
                    marks,
                    (start_val, end_val, start_ty),
                    None,
                    gen,
                    block,
                );
            }

            let ty_index = gen.index_ty;
            // An unsigned bound widens with zeros, so 130u8 stays 130 and not -126.
            let to_index = if range_is_unsigned(gen, for_loop) {
                "arith.index_castui"
            } else {
                "arith.index_cast"
            };

            let start_idx = if start_ty == ty_index {
                start_val
            } else {
                let cast_start_op = OperationBuilder::new(to_index, gen.loc())
                    .add_operands(&[start_val])
                    .add_results(&[ty_index])
                    .build()?;
                block.append_operation(cast_start_op).result(0)?.into()
            };

            let end_idx = if end_ty == ty_index {
                end_val
            } else {
                let cast_end_op = OperationBuilder::new(to_index, gen.loc())
                    .add_operands(&[end_val])
                    .add_results(&[ty_index])
                    .build()?;
                block.append_operation(cast_end_op).result(0)?.into()
            };

            let step_op = block.append_operation(
                OperationBuilder::new("arith.constant", gen.loc())
                    .add_results(&[ty_index])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "value"),
                        IntegerAttribute::new(ty_index, 1).into(),
                    )])
                    .build()?,
            );
            let step_idx = step_op.result(0)?.into();

            let parent_region = block.parent_region().unwrap();
            let cond_block =
                parent_region.append_block(melior::ir::Block::new(&[(ty_index, gen.loc())]));
            let mut body_block = parent_region.append_block(melior::ir::Block::new(&[]));
            let merge_block = parent_region.append_block(melior::ir::Block::new(&[]));

            block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_operands(&[start_idx])
                    .add_successors(&[&*cond_block])
                    .build()?,
            );

            let current_idx = cond_block
                .argument(0)
                .map_err(|_| {
                    crate::codegen::lower::LowerError::from(format!("Missing argument {} block", 0))
                })?
                .into();

            let cmp_op = cond_block.append_operation(
                OperationBuilder::new("arith.cmpi", gen.loc())
                    .add_operands(&[current_idx, end_idx])
                    .add_results(&[gen.i1_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "predicate"),
                        IntegerAttribute::new(gen.i64_ty, range_less_than(gen, for_loop) as i64)
                            .into(),
                    )])
                    .build()?,
            );
            let cond_val = cmp_op.result(0)?.into();

            cond_block.append_operation(
                OperationBuilder::new("cf.cond_br", gen.loc())
                    .add_operands(&[cond_val])
                    .add_successors(&[&*body_block, &*merge_block])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "operandSegmentSizes"),
                        melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0])
                            .into(),
                    )])
                    .build()?,
            );

            // The variable has the type of the range, as the checker gives it. A struct field,
            // a tuple or a tensor literal that holds it then gets the type it expects.
            let iter_binding =
                if start_ty != ty_index && melior::ir::r#type::TypeLike::is_integer(&start_ty) {
                    let cast = if start_ty == gen.i32_ty && !range_is_unsigned(gen, for_loop) {
                        // Both bounds are i32, so every counter value fits without signed overflow.
                        let wide = body_block
                            .append_operation(
                                OperationBuilder::new("arith.index_cast", gen.loc())
                                    .add_operands(&[current_idx])
                                    .add_results(&[gen.i64_ty])
                                    .build()?,
                            )
                            .result(0)?
                            .into();
                        OperationBuilder::new("arith.trunci", gen.loc())
                            .add_operands(&[wide])
                            .add_results(&[start_ty])
                            .add_attributes(&[(
                                Identifier::new(gen.context, "overflowFlags"),
                                melior::ir::Attribute::parse(gen.context, "#arith.overflow<nsw>")
                                    .expect("valid signed overflow flag"),
                            )])
                            .build()?
                    } else {
                        OperationBuilder::new("arith.index_cast", gen.loc())
                            .add_operands(&[current_idx])
                            .add_results(&[start_ty])
                            .build()?
                    };
                    (
                        body_block.append_operation(cast).result(0)?.into(),
                        start_ty,
                    )
                } else {
                    (current_idx, ty_index)
                };
            gen.env.insert(iter.clone().into(), iter_binding);
            // `continue` must still advance the loop index, so it targets a
            // dedicated latch block rather than branching to the condition
            // block directly (which would skip the increment and, since the
            // condition block takes the index as an argument, emit invalid IR).
            let latch_block = parent_region.append_block(melior::ir::Block::new(&[]));
            gen.break_blocks.push(&*merge_block as *const _);
            gen.continue_blocks.push(&*latch_block as *const _);

            let mut body_terminated = false;
            match super::across::lower_level_statements(gen, body, body_block)? {
                Some(b) => body_block = b,
                None => body_terminated = true,
            }

            gen.break_blocks.pop();
            gen.continue_blocks.pop();

            if !body_terminated {
                body_block.append_operation(
                    OperationBuilder::new("cf.br", gen.loc())
                        .add_successors(&[&*latch_block])
                        .build()?,
                );
            }

            // Latch: increment the index and branch back to the condition.
            // Both normal fall-through and `continue` route through here.
            let next_idx_op = latch_block.append_operation(
                OperationBuilder::new("arith.addi", gen.loc())
                    .add_operands(&[current_idx, step_idx])
                    .add_results(&[ty_index])
                    .build()?,
            );
            let next_idx = next_idx_op.result(0)?.into();
            latch_block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_operands(&[next_idx])
                    .add_successors(&[&*cond_block])
                    .build()?,
            );

            return Ok(Some(merge_block));
        }

        let (iter_val, iter_ty, block) = gen.generate_expr(iterable, block)?;
        let iter_ty_str = iter_ty.to_string();

        if iter_ty_str.starts_with("tensor<") {
            let ty_index = gen.index_ty;
            let start_idx = block
                .append_operation(
                    OperationBuilder::new("arith.constant", gen.loc())
                        .add_results(&[ty_index])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "value"),
                            IntegerAttribute::new(ty_index, 0).into(),
                        )])
                        .build()?,
                )
                .result(0)?
                .into();

            let len_str = iter_ty_str
                .split('x')
                .next()
                .unwrap()
                .split('<')
                .nth(1)
                .unwrap();
            let len: i64 = len_str.parse().unwrap();

            let end_idx = block
                .append_operation(
                    OperationBuilder::new("arith.constant", gen.loc())
                        .add_results(&[ty_index])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "value"),
                            IntegerAttribute::new(ty_index, len).into(),
                        )])
                        .build()?,
                )
                .result(0)?
                .into();

            let step_idx = block
                .append_operation(
                    OperationBuilder::new("arith.constant", gen.loc())
                        .add_results(&[ty_index])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "value"),
                            IntegerAttribute::new(ty_index, 1).into(),
                        )])
                        .build()?,
                )
                .result(0)?
                .into();

            let parent_region = block.parent_region().unwrap();
            let cond_block =
                parent_region.append_block(melior::ir::Block::new(&[(ty_index, gen.loc())]));
            let mut body_block = parent_region.append_block(melior::ir::Block::new(&[]));
            let merge_block = parent_region.append_block(melior::ir::Block::new(&[]));

            block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_operands(&[start_idx])
                    .add_successors(&[&*cond_block])
                    .build()?,
            );

            let current_idx = cond_block
                .argument(0)
                .map_err(|_| {
                    crate::codegen::lower::LowerError::from(format!("Missing argument {} block", 0))
                })?
                .into();

            let cmp_op = cond_block.append_operation(
                OperationBuilder::new("arith.cmpi", gen.loc())
                    .add_operands(&[current_idx, end_idx])
                    .add_results(&[gen.i1_ty])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "predicate"),
                        IntegerAttribute::new(
                            gen.i64_ty,
                            melior::dialect::arith::CmpiPredicate::Slt as i64,
                        )
                        .into(),
                    )])
                    .build()?,
            );
            let cond_val = cmp_op.result(0)?.into();

            cond_block.append_operation(
                OperationBuilder::new("cf.cond_br", gen.loc())
                    .add_operands(&[cond_val])
                    .add_successors(&[&*body_block, &*merge_block])
                    .add_attributes(&[(
                        Identifier::new(gen.context, "operandSegmentSizes"),
                        melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0])
                            .into(),
                    )])
                    .build()?,
            );

            let el_ty_str = iter_ty_str.split('x').nth(1).unwrap().trim_end_matches('>');
            let el_ty = Type::parse(gen.context, el_ty_str).ok_or_else(|| {
                crate::codegen::lower::LowerError::ParseType("Type::parse failed".to_string())
            })?;

            let extract_op = OperationBuilder::new("tensor.extract", gen.loc())
                .add_operands(&[iter_val, current_idx])
                .add_results(&[el_ty])
                .build()?;

            let el_val = body_block.append_operation(extract_op).result(0)?.into();

            gen.env.insert(iter.clone().into(), (el_val, el_ty));
            // `continue` must still advance the loop index, so it targets a
            // dedicated latch block rather than branching to the condition
            // block directly (which would skip the increment and, since the
            // condition block takes the index as an argument, emit invalid IR).
            let latch_block = parent_region.append_block(melior::ir::Block::new(&[]));
            gen.break_blocks.push(&*merge_block as *const _);
            gen.continue_blocks.push(&*latch_block as *const _);

            let mut body_terminated = false;
            match super::across::lower_level_statements(gen, body, body_block)? {
                Some(b) => body_block = b,
                None => body_terminated = true,
            }

            gen.break_blocks.pop();
            gen.continue_blocks.pop();

            if !body_terminated {
                body_block.append_operation(
                    OperationBuilder::new("cf.br", gen.loc())
                        .add_successors(&[&*latch_block])
                        .build()?,
                );
            }

            // Latch: increment the index and branch back to the condition.
            // Both normal fall-through and `continue` route through here.
            let next_idx_op = latch_block.append_operation(
                OperationBuilder::new("arith.addi", gen.loc())
                    .add_operands(&[current_idx, step_idx])
                    .add_results(&[ty_index])
                    .build()?,
            );
            let next_idx = next_idx_op.result(0)?.into();
            latch_block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_operands(&[next_idx])
                    .add_successors(&[&*cond_block])
                    .build()?,
            );

            return Ok(Some(merge_block));
        }

        // Generic Iterator loop via cf
        let ptr_ty = gen.ptr_ty;
        // Resolve the monomorphized `next` for *this* iterator. The mangler spells it with `$`
        // (`VecIter$i32$next$i32`), which the old `_next_`/`_next` patterns never matched (hence the
        // `Function next not found` panic). Prefer a `next` whose name shares the iterator's struct-name
        // prefix (from its MLIR type `!llvm.struct<"VecIter_i32", …>` -> `VecIter`), so the right
        // iterator's `next` is chosen when several are in scope. (#242)
        let iter_base: String = iter_ty_str
            .find('"')
            .and_then(|q| {
                iter_ty_str[q + 1..]
                    .find('"')
                    .map(|e| &iter_ty_str[q + 1..q + 1 + e])
            })
            .unwrap_or("")
            .chars()
            .take_while(|c| c.is_alphabetic())
            .collect();
        let is_next = |name: &str| {
            name.contains("_next_")
                || name.ends_with("_next")
                || name.contains("$next$")
                || name.ends_with("$next")
        };
        let mut actual_next_name = "next".to_string();
        if let Some(n) = next_fn
            .as_ref()
            .filter(|n| gen.functions.contains_key(n.as_ref()))
        {
            actual_next_name = n.to_string();
        }
        for (name, (_, _args)) in gen.functions.iter().filter(|_| actual_next_name == "next") {
            if is_next(name) && (iter_base.is_empty() || name.starts_with(&iter_base)) {
                actual_next_name = name.to_string();
                break;
            }
        }
        // Fallback: any `next` (a single-iterator program, or an unnamed iterator type).
        if actual_next_name == "next" {
            for (name, (_, _args)) in &gen.functions {
                if is_next(name) {
                    actual_next_name = name.to_string();
                    break;
                }
            }
        }

        let i32_ty = gen.i32_ty;
        // A loop over a variable advances that variable, so what it has not handed out is
        // still there for its drop after the loop. Any other iterator gets a slot of its own.
        let in_place = match &**iterable {
            Expr::Identifier(id) if gen.allocs.contains(id.name.as_ref()) => {
                gen.env.get(&id.name).map(|(slot, _)| *slot)
            }
            _ => None,
        };
        let ptr_val = match in_place {
            Some(slot) => slot,
            None => {
                let c1_op_alloc = block.append_operation(
                    OperationBuilder::new("llvm.mlir.constant", gen.loc())
                        .add_results(&[i32_ty])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "value"),
                            IntegerAttribute::new(i32_ty, 1).into(),
                        )])
                        .build()?,
                );
                let c1_val_alloc = c1_op_alloc.result(0)?.into();
                let alloca_op = block.append_operation(
                    OperationBuilder::new("llvm.alloca", gen.loc())
                        .add_operands(&[c1_val_alloc])
                        .add_results(&[ptr_ty])
                        .add_attributes(&[(
                            Identifier::new(gen.context, "elem_type"),
                            melior::ir::attribute::TypeAttribute::new(iter_ty).into(),
                        )])
                        .build()?,
                );
                let ptr_val = alloca_op.result(0)?.into();
                block.append_operation(
                    OperationBuilder::new("llvm.store", gen.loc())
                        .add_operands(&[iter_val, ptr_val])
                        .build()?,
                );
                ptr_val
            }
        };

        let tmp_iter_name = format!("__iter_ptr_{}", gen.string_counter);
        gen.string_counter += 1;
        gen.env
            .insert(tmp_iter_name.clone().into(), (ptr_val, iter_ty));
        gen.allocs.insert(tmp_iter_name.clone());

        let parent_region = block.parent_region().unwrap();
        let cond_block = parent_region.append_block(melior::ir::Block::new(&[]));
        let mut body_block = parent_region.append_block(melior::ir::Block::new(&[]));
        let merge_block = parent_region.append_block(melior::ir::Block::new(&[]));

        block.append_operation(
            OperationBuilder::new("cf.br", gen.loc())
                .add_successors(&[&*cond_block])
                .build()?,
        );

        let next_call = Expr::FunctionCall(FunctionCallExpr {
            owner_type_args: None,
            name: actual_next_name.into(),
            type_args: None,
            args: vec![Expr::Borrow(BorrowExpr {
                expr: Box::new(Expr::Identifier(IdentifierExpr {
                    name: tmp_iter_name.clone().into(),
                    span: Span::default(),
                })),
                is_mut: true,
                span: Span::default(),
            })],
            span: Span::default(),
            by_the_compiler: false,
        });

        let (opt_val, opt_ty, cond_block_end) = gen.generate_expr(&next_call, cond_block)?;

        // `Option` declares `Some` first.
        let cond_val =
            crate::codegen::lower::emit_variant_test(gen, &cond_block_end, opt_val, opt_ty, 0)?;

        cond_block_end.append_operation(
            OperationBuilder::new("cf.cond_br", gen.loc())
                .add_operands(&[cond_val])
                .add_successors(&[&*body_block, &*merge_block])
                .add_attributes(&[(
                    Identifier::new(gen.context, "operandSegmentSizes"),
                    melior::ir::attribute::DenseI32ArrayAttribute::new(gen.context, &[1, 0, 0])
                        .into(),
                )])
                .build()?,
        );

        let opt_ty_str = opt_ty.to_string();
        let mut payload_ty_str = crate::codegen::lower::expr::enum_payload_slot_texts(&opt_ty_str)
            .into_iter()
            .next()
            .unwrap_or_else(|| "i32".to_string());
        // A struct payload prints inside the option's type without its dialect prefix, and
        // parses only with it, as `match` lowering also finds.
        if ["struct", "ptr", "array"]
            .iter()
            .any(|p| payload_ty_str.starts_with(p))
        {
            payload_ty_str = format!("!llvm.{payload_ty_str}");
        }
        let payload_ty = Type::parse(gen.context, &payload_ty_str).ok_or_else(|| {
            crate::codegen::lower::LowerError::ParseType("Type::parse failed".to_string())
        })?;

        let extract_payload_op = OperationBuilder::new("llvm.extractvalue", gen.loc())
            .add_operands(&[opt_val])
            .add_results(&[payload_ty])
            .add_attributes(&[(
                Identifier::new(gen.context, "position"),
                melior::ir::attribute::DenseI64ArrayAttribute::new(
                    gen.context,
                    &[crate::codegen::lower::enum_payload_field(gen, &opt_ty_str, 0) as i64],
                )
                .into(),
            )])
            .build()?;
        let payload_val = body_block
            .append_operation(extract_payload_op)
            .result(0)?
            .into();

        gen.env
            .insert(iter.clone().into(), (payload_val, payload_ty));
        gen.break_blocks.push(&*merge_block as *const _);
        gen.continue_blocks.push(&*cond_block as *const _);

        let mut body_terminated = false;
        match super::across::lower_level_statements(gen, body, body_block)? {
            Some(b) => body_block = b,
            None => body_terminated = true,
        }

        gen.break_blocks.pop();
        gen.continue_blocks.pop();

        if !body_terminated {
            body_block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_successors(&[&*cond_block])
                    .build()?,
            );
        }

        Ok(Some(merge_block))
    }
}

impl<'c> LowerToMelior<'c> for LoopStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    /// A block: a `let` in it hides an outer variable of the same name only until it ends.
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let depth = gen.open_block();
        let lowered = lower_loop_body(self, gen, block);
        gen.close_blocks_to(depth);
        lowered
    }
}

fn lower_loop_body<'c>(
    this: &LoopStmt,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError> {
    let LoopStmt {
        invariants: _,
        body,
        span: _,
    } = this;

    let parent_region = block.parent_region().unwrap();
    let mut body_block = parent_region.append_block(melior::ir::Block::new(&[]));
    let loop_entry_block_ref = body_block; // separate variable
    let merge_block = parent_region.append_block(melior::ir::Block::new(&[]));

    let loop_entry_block = &*loop_entry_block_ref as *const melior::ir::Block<'c>;

    block.append_operation(
        OperationBuilder::new("cf.br", gen.loc())
            .add_successors(&[&*body_block])
            .build()?,
    );

    gen.break_blocks.push(&*merge_block as *const _);
    gen.continue_blocks.push(loop_entry_block);

    let mut body_terminated = false;
    match super::across::lower_level_statements(gen, body, body_block)? {
        Some(b) => body_block = b,
        None => body_terminated = true,
    }

    gen.break_blocks.pop();
    gen.continue_blocks.pop();

    if !body_terminated {
        let entry_b: &melior::ir::Block<'c> = unsafe { &*loop_entry_block };
        body_block.append_operation(
            OperationBuilder::new("cf.br", gen.loc())
                .add_successors(&[entry_b])
                .build()?,
        );
    }

    // No `break` leaves the loop, so nothing reaches the block after it.
    if !crate::syntax::expr::breaks_out_of_loop(body) {
        merge_block.append_operation(OperationBuilder::new("llvm.unreachable", gen.loc()).build()?);
        return Ok(None);
    }
    Ok(Some(merge_block))
}

impl<'c> LowerToMelior<'c> for BreakStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        // The `Err` arm of the join of a task that failed: the block after the `tasks` block
        // takes the failure as the value of the block.
        if let Some(value) = &self.tasks_value {
            // A `?` in a task: the task ends with `Err(value)`.
            if super::expr::leaving_task(gen) {
                let ty = gen
                    .task_bodies
                    .last()
                    .and_then(|t| t.fails())
                    .expect("the checker passes an error up only to a task that can fail");
                let failure = crate::syntax::Expr::EnumVariant(crate::syntax::failure_of(
                    &ty,
                    (**value).clone(),
                    self.span,
                ));
                let (val, _, block) = gen.generate_expr(&failure, block)?;
                super::expr::emit_task_exit(gen, block, Some(val))?;
                return Ok(None);
            }
            if let Some((slot, fails_as)) = super::expr::region_failure_slot(gen) {
                let failure = crate::syntax::Expr::EnumVariant(crate::syntax::failure_of(
                    &fails_as,
                    (**value).clone(),
                    self.span,
                ));
                let (val, _, block) = gen.generate_expr(&failure, block)?;
                block.append_operation(
                    OperationBuilder::new("llvm.store", gen.loc())
                        .add_operands(&[val, slot])
                        .build()?,
                );
                super::expr::emit_tasks_exit(gen, block, super::expr::TasksExitKind::Leave)?;
                return Ok(None);
            }
            let (after_ptr, fails_as) = gen
                .tasks_leaves
                .last()
                .cloned()
                .expect("the checker leaves only a tasks block that can fail");
            let failure = crate::syntax::Expr::EnumVariant(crate::syntax::failure_of(
                &fails_as,
                (**value).clone(),
                self.span,
            ));
            let (val, _, block) = gen.generate_expr(&failure, block)?;
            let after: &melior::ir::Block<'c> = unsafe { &*after_ptr };
            block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_operands(&[val])
                    .add_successors(&[after])
                    .build()?,
            );
            return Ok(None);
        }
        if super::expr::leaving_tasks(gen, true) {
            super::expr::emit_tasks_exit(gen, block, super::expr::TasksExitKind::Break)?;
            return Ok(None);
        }
        if let Some(&break_ptr) = gen.break_blocks.last() {
            let break_block: &melior::ir::Block<'c> = unsafe { &*break_ptr };
            block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_successors(&[break_block])
                    .build()?,
            );
        } else {
            panic!("break outside of a loop");
        }
        Ok(None)
    }
}

impl<'c> LowerToMelior<'c> for ContinueStmt {
    type Output = Result<Option<melior::ir::BlockRef<'c, 'c>>, LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        if super::expr::leaving_tasks(gen, true) {
            super::expr::emit_tasks_exit(gen, block, super::expr::TasksExitKind::Continue)?;
            return Ok(None);
        }
        if let Some(&continue_ptr) = gen.continue_blocks.last() {
            let continue_block: &melior::ir::Block<'c> = unsafe { &*continue_ptr };
            block.append_operation(
                OperationBuilder::new("cf.br", gen.loc())
                    .add_successors(&[continue_block])
                    .build()?,
            );
        } else {
            panic!("continue outside of a loop");
        }
        Ok(None)
    }
}
