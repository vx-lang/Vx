//! Block labels, branches, and returning from the function.
//!
//! One `impl` block on the per-function emitter; the dispatch that reaches these
//! lives in `step`, next to the struct.

use super::super::*;

impl FnEmit<'_> {
    // Block markers → MLIR blocks. Block 0 is the func's entry block (implicit; it carries the
    // params), so it gets no label; every other id opens `^bbN:`.
    pub(crate) fn op_block_start(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        if ins.imm != 0 {
            self.body += &format!("^bb{}:\n", ins.imm);
        }
        self.terminated = false;
        Ok(())
    }

    pub(crate) fn op_br(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        match self.loop_hint.take() {
            Some(attrs) => self.body += &format!("  cf.br ^bb{} {attrs}\n", ins.imm),
            None => self.body += &format!("  cf.br ^bb{}\n", ins.imm),
        }
        self.terminated = true;
        Ok(())
    }

    /// The `across` level of a loop that `-fauto-schedule-levels` made a plain loop, for the
    /// `cf.br` back to its header. `vx.across` is for MLIR passes. A loop over lanes or subgroups
    /// also asks LLVM to vectorize it: the checker proved that no pass writes what another reads.
    /// Its access group has no accesses yet. It makes the loop's metadata its own, as LLVM needs.
    pub(crate) fn op_loop_hint(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let kind = match ins.imm {
            crate::bytecode::LOOP_HINT_BLOCKS => {
                self.loop_hint = Some("{vx.across = \"blocks\"}".to_string());
                return Ok(());
            }
            crate::bytecode::LOOP_HINT_SUBGROUPS => "subgroups",
            crate::bytecode::LOOP_HINT_LANES => "lanes",
            _ => return Err(crate::emitter_gap!()),
        };
        let group = self.next_distinct;
        self.next_distinct += 1;
        let attrs = format!(
            "{{loop_annotation = #llvm.loop_annotation<vectorize = \
             #llvm.loop_vectorize<disable = false>, parallelAccesses = \
             #llvm.access_group<id = distinct[{group}]<>>>, vx.across = \"{kind}\"}}"
        );
        self.loop_hint = Some(attrs);
        Ok(())
    }

    // `imm` packs the two targets as `then | (else << 32)` (see `flatten::pack_targets`).
    pub(crate) fn op_cond_br(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let cond = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let then_b = ins.imm & 0xffff_ffff;
        let else_b = ins.imm >> 32;
        self.body += &format!("  cf.cond_br {cond}, ^bb{then_b}, ^bb{else_b}\n");
        self.terminated = true;
        Ok(())
    }

    pub(crate) fn op_ret(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        // A bare `return;`: emitted as an effect, so it carries the no-type sentinel and there is
        // no operand to name. Only a `void` function may write one, which the checker enforces.
        if ins.type_idx.0 == u32::MAX {
            self.body += "  func.return\n";
            self.terminated = true;
            return Ok(());
        }
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        if let Some(e) = elem_of_gid(gid) {
            // Coerce the returned scalar to the function's declared return type if they differ
            // (e.g. `return 10` — a default-`i32` literal — from an `-> i64` function ->
            // `arith.extsi`), mirroring the AST's `coerce_type` at return. Otherwise the
            // `func.return` type contradicts the signature.
            let target = self.ret_elem.clone().unwrap_or_else(|| e.clone());
            if mlir_scalar(&e).ok_or(crate::emitter_gap!())?
                != mlir_scalar(&target).ok_or(crate::emitter_gap!())?
            {
                match cast_op(&e, &target).ok_or(crate::emitter_gap!())? {
                    "" => {
                        self.body += &format!(
                            "  func.return {a} : {}\n",
                            mlir_scalar(&target).ok_or(crate::emitter_gap!())?
                        )
                    }
                    op => {
                        let c = format!("%rc{idx}");
                        self.body += &format!(
                            "  {c} = {op} {a} : {} to {}\n",
                            mlir_scalar(&e).ok_or(crate::emitter_gap!())?,
                            mlir_scalar(&target).ok_or(crate::emitter_gap!())?
                        );
                        self.body += &format!(
                            "  func.return {c} : {}\n",
                            mlir_scalar(&target).ok_or(crate::emitter_gap!())?
                        );
                    }
                }
            } else {
                self.body += &format!(
                    "  func.return {a} : {}\n",
                    mlir_scalar(&e).ok_or(crate::emitter_gap!())?
                );
            }
        } else if gid == ptr_gid() {
            self.body += &format!("  func.return {a} : !llvm.ptr\n"); // a pointer return (#235)
        } else if let Some((elem, shape)) = self.ctx.tensors.get(&gid) {
            let slot = self.ret_slot.clone();
            if let Some(vecty) = self.vec_of.get(ins.operand1.0 as usize).cloned().flatten() {
                // An elementwise result is a vector register; the result is a buffer. Store the
                // vector into the caller's slot, or into a fresh one when there is no slot (a
                // `?`-shaped return, where the caller could not have sized it).
                let memty = tensor_memref_ty(elem, shape).ok_or(crate::emitter_gap!())?;
                // The caller makes a new buffer for the result, so it starts at a multiple of 16.
                let al = vector_align_attr(&vecty, false);
                let rc = format!("%rc{idx}");
                let rt = match &slot {
                    Some((s, _)) => s.clone(),
                    None => {
                        let rt = format!("%rt{idx}");
                        self.body += &format!("  {rt} = memref.alloc() : {memty}\n");
                        rt
                    }
                };
                self.body += &format!("  {rc} = arith.constant 0 : index\n");
                self.body += &format!("  vector.store {a}, {rt}[{rc}]{al} : {memty}, {vecty}\n");
                match &slot {
                    Some(_) => self.body += "  func.return\n",
                    None => self.body += &format!("  func.return {rt} : {memty}\n"),
                }
            } else {
                // A memref value: its tracked type is authoritative (a strided row differs from
                // the plain spelling); fall back to the GID's shape.
                let memty = match self.mem_of.get(ins.operand1.0 as usize).cloned().flatten() {
                    Some(m) => m,
                    None => tensor_memref_ty(elem, shape).ok_or(crate::emitter_gap!())?,
                };
                match &slot {
                    // Under NRVO the value already is the slot -- the body has been writing into
                    // the caller's buffer all along, so there is nothing left to do.
                    Some((s, _)) if *s == a => self.body += "  func.return\n",
                    // Otherwise the result lives somewhere else (a parameter, a call result) and
                    // has to be copied into the caller's buffer before the frame goes away.
                    Some((s, slot_ty)) => {
                        let src = if &memty == slot_ty {
                            a.clone()
                        } else {
                            // A strided row or a `?`-spelled view reaching a statically shaped
                            // return: `memref.copy` wants both sides spelled the same.
                            let c = format!("%rcast{idx}");
                            self.body +=
                                &format!("  {c} = memref.cast {a} : {memty} to {slot_ty}\n");
                            c
                        };
                        self.body +=
                            &format!("  memref.copy {src}, {s} : {slot_ty} to {slot_ty}\n");
                        // The copy moved the result into the caller's buffer. What it was copied
                        // from is freed when this function owned it, and left alone when it is a
                        // view of something else.
                        self.body += &format!("  vx.drop {a} {{owned_only}} : {memty}\n");

                        self.body += "  func.return\n";
                    }
                    None => {
                        let reference = borrowed_tensor_memref(&self.func.return_type);
                        let declared = tensor_memref_of_type(&self.func.return_type)
                            .or_else(|| reference.clone())
                            .ok_or(crate::emitter_gap!())?;
                        if declared == memty {
                            self.body += &format!("  func.return {a} : {memty}\n");
                        } else if reference.is_some() {
                            // A reference names the tensor it was given, so it is never a copy.
                            // A row of it is a strided view: give back the same memory, as a
                            // call does with a row passed to a `&Tensor` parameter.
                            let r = self.cast_memref_value(
                                &format!("rref{idx}"),
                                &a,
                                &memty,
                                &declared,
                            )?;
                            self.body += &format!("  func.return {r} : {declared}\n");
                        } else {
                            // A row is a strided view, and a `?`-shaped result is a buffer of
                            // its own: return a copy.
                            let mut sizes = Vec::new();
                            for (k, d) in shape.iter().enumerate() {
                                if d == DYN_DIM {
                                    let (c, v) = (format!("%rk{idx}_{k}"), format!("%rd{idx}_{k}"));
                                    self.body += &format!("  {c} = arith.constant {k} : index\n");
                                    self.body +=
                                        &format!("  {v} = memref.dim {a}, {c} : {memty}\n");
                                    sizes.push(v);
                                }
                            }
                            let rt = format!("%rt{idx}");
                            self.body += &format!(
                                "  {rt} = memref.alloc({}) : {declared}\n",
                                sizes.join(", ")
                            );
                            self.body +=
                                &format!("  memref.copy {a}, {rt} : {memty} to {declared}\n");
                            self.body += &format!("  func.return {rt} : {declared}\n");
                        }
                    }
                }
            }
        } else if let Some(agg) = self.ctx.aggs.get(&gid) {
            // A struct return (#215). The operand is either a slot pointer (a constructed
            // struct) -> load the value; or already a struct value (a returned call result) ->
            // return it directly.
            if self
                .agg_of
                .get(ins.operand1.0 as usize)
                .copied()
                .flatten()
                .is_some()
            {
                let rv = format!("%rv{idx}");
                self.body += &format!("  {rv} = llvm.load {a} : !llvm.ptr -> {}\n", agg.struct_ty);
                self.body += &format!("  func.return {rv} : {}\n", agg.struct_ty);
            } else {
                self.body += &format!("  func.return {a} : {}\n", agg.struct_ty);
            }
        } else if let Some(vecty) = self
            .vec_of
            .get(ins.operand1.0 as usize)
            .cloned()
            .flatten()
            .filter(|_| matches!(peel_wrappers(&self.func.return_type), Type::Simd(..)))
        {
            // A `<N x T>` return: the register already holds the vector value.
            self.body += &format!("  func.return {a} : {vecty}\n");
        } else {
            return Err(crate::emitter_gap!());
        }
        self.terminated = true;
        Ok(())
    }
}

impl FnEmit<'_> {
    // `for i in a..b` as `affine.for`. A bound is a number, the index of an enclosing affine
    // loop, or a value cast to `index` before the outermost affine loop: a value made inside an
    // affine loop is not a valid bound.
    pub(crate) fn op_affine_for(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let e = self.ty_at(ins.type_idx.0).ok_or(crate::emitter_gap!())?;
        let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
        let mut bounds = Vec::new();
        for (r, which) in [
            (ins.operand1.0 as usize, "lb"),
            (ins.operand2.0 as usize, "ub"),
        ] {
            if let Some(c) = self.int_consts.get(&r) {
                bounds.push(c.to_string());
                continue;
            }
            // A loop index is a dimension, and a bound written as a bare value is a symbol.
            if let Some(l) = self.affine_loops.iter().find(|l| l.var == r) {
                bounds.push(format!("affine_map<(d0) -> (d0)>({})", l.index));
                continue;
            }
            let src = self.names.get(r).ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}_{which}");
            let cast = format!("  {n} = arith.index_cast {src} : {mt} to index\n");
            match self.affine_loops.first().map(|l| l.at) {
                Some(at) => {
                    self.body.insert_str(at, &cast);
                    for l in &mut self.affine_loops {
                        l.at += cast.len();
                    }
                }
                None => self.body += &cast,
            }
            bounds.push(n);
        }
        let index = format!("%v{idx}_i");
        let branches = ins.imm & AFFINE_FOR_BRANCHES != 0;
        let at = self.body.len();
        self.body += &format!("  affine.for {index} = {} to {} {{\n", bounds[0], bounds[1]);
        if e == ElementType::I32 {
            // Both bounds are i32, so every counter value fits without signed overflow.
            self.body += &format!("  %v{idx}_wide = arith.index_cast {index} : index to i64\n");
            self.body +=
                &format!("  %v{idx} = arith.trunci %v{idx}_wide overflow<nsw> : i64 to i32\n");
        } else {
            self.body += &format!("  %v{idx} = arith.index_cast {index} : index to {mt}\n");
        }
        if branches {
            self.body += "  scf.execute_region {\n";
        }
        self.names[idx] = format!("%v{idx}");
        self.etypes[idx] = Some(e);
        self.affine_loops.push(AffineLoop {
            at,
            index,
            var: idx,
            branches,
        });
        self.terminated = false;
        Ok(())
    }

    pub(crate) fn op_affine_for_end(&mut self, _idx: usize, _ins: &HirInstruction) -> Lowered<()> {
        let l = self.affine_loops.pop().ok_or(crate::emitter_gap!())?;
        if l.branches {
            if !self.terminated {
                self.body += "  scf.yield\n";
            }
            self.body += "  }\n";
        }
        self.body += "  }\n";
        self.terminated = false;
        Ok(())
    }
}
