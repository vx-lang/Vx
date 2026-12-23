//! Parameters, stack slots, and the loads and stores that reach them.
//!
//! One `impl` block on the per-function emitter; the dispatch that reaches these
//! lives in `step`, next to the struct.

use super::super::*;

impl FnEmit<'_> {
    // Parameter materialization: the register *is* the block argument, no op emitted. A
    // scalar param records its element type; a tensor param records its memref type (from the
    // side table) so later index/store ops address it.
    pub(crate) fn op_load(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        // `arg_offset` is 1 when a return slot took `%arg0`, so declared parameter `i` is
        // `%arg{i + 1}` in the signature this body was emitted against.
        self.names[idx] = format!("%arg{}", ins.imm as u32 + self.arg_offset);
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        if let Some(e) = elem_of_gid(gid) {
            self.etypes[idx] = Some(e);
        } else if gid == ptr_gid() {
            self.ptr_of[idx] = true; // a `!llvm.ptr` parameter (#235)
                                     // A pointer *to a modelled aggregate* (`self : &mut Vec<i32>`): also track its
                                     // pointee layout GID, so a `FieldLoad`/`FieldStore` through `self` GEPs the field
                                     // exactly as through an aggregate slot (#242).
            if let Some(agg_gid) = self
                .func
                .params
                .get(ins.imm as usize)
                .and_then(|(_, ty)| pointee_agg_gid(ty, self.ctx))
            {
                self.agg_of[idx] = Some(agg_gid);
            }
        } else if let Some((elem, shape)) = self.ctx.tensors.get(&gid) {
            // The type of the signature, which holds the memory space of a shared tensor.
            self.mem_of[idx] = self
                .func
                .params
                .get(ins.imm as usize)
                .and_then(|(_, ty)| crate::codegen::flat::ty_memref(ty, self.ctx))
                .or_else(|| tensor_memref_ty(elem, shape));
            // A caller can pass a range to a `&` tensor, but only a whole tensor to an owned one.
            self.off_grid[idx] = !self
                .func
                .params
                .get(ins.imm as usize)
                .is_some_and(|(_, ty)| owns_its_tensor(ty));
        } else if self.ctx.aggs.contains_key(&gid) {
            // A by-value aggregate parameter (`self : Option<i32>` in `Option::unwrap`, a
            // by-value struct arg): an `!llvm.struct` value, tracked so it can be spilled to a
            // slot / passed on by value. (#242)
            self.agg_val_of[idx] = Some(gid);
        } else if let Some(Type::Simd(e, lanes)) = self
            .func
            .params
            .get(ins.imm as usize)
            .map(|(_, ty)| peel_wrappers(ty))
        {
            // A `<N x T>` parameter: a `vector<NxT>` block argument. The spelling comes off the
            // declared type rather than a GID side table -- a vector carries no shape beyond its
            // element and lane count, both of which the declaration already states.
            self.vec_of[idx] = VectorTy::new(e, *lanes);
        }
        Ok(())
    }

    // A named local's stack slot. A struct's slot is an `llvm.alloca` of its `!llvm.struct` type,
    // its pointer tracked in `agg_of` so field ops can address it. Any other local gets a `Slot`.
    pub(crate) fn op_alloca(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        // `&x` needs a real `!llvm.ptr`, and a rank-0 memref is not one. (#230)
        let address_taken = ins.imm == crate::bytecode::IMM_ADDRESS_TAKEN;
        let place = |value| {
            if address_taken {
                Slot::Alloca(value)
            } else {
                Slot::Memref(value)
            }
        };
        let slot = if let Some(e) = elem_of_gid(gid) {
            place(SlotValue::Scalar(e))
        } else if gid == ptr_gid() {
            // A pointer local (memory mode): one `!llvm.ptr` cell. (#235)
            Slot::Alloca(SlotValue::Pointer)
        } else if let Some((elem, shape)) = self.ctx.tensors.get(&gid) {
            // A tensor local holds its memref, as the AST codegen does.
            let mt = tensor_memref_ty(elem, shape).ok_or(crate::emitter_gap!())?;
            Slot::Memref(SlotValue::Tensor(mt))
        } else if let Some((e, lanes)) = crate::hir::flatten::vector_of_gid(gid) {
            place(SlotValue::Vector(
                VectorTy::new(&e, lanes).ok_or(crate::emitter_gap!())?,
            ))
        } else {
            let agg = self.ctx.aggs.get(&gid).ok_or(Decline::TypeNotModelled {
                what: "an aggregate slot with no struct type",
            })?;
            let cnt = format!("%n{idx}");
            let n = format!("%v{idx}");
            self.emit_slot(&format!("  {cnt} = llvm.mlir.constant(1 : i32) : i32\n"));
            self.emit_slot(&format!(
                "  {n} = llvm.alloca {cnt} x {} : (i32) -> !llvm.ptr\n",
                agg.struct_ty
            ));
            self.names[idx] = n;
            self.agg_of[idx] = Some(gid);
            return Ok(());
        };
        let n = format!("%v{idx}");
        let (Slot::Memref(value) | Slot::Alloca(value)) = &slot;
        let ty = value.mlir()?;
        // The loads and stores of a vector use its own alignment, up to 64 bytes, which is more
        // than the default alignment of a slot.
        let vector_slot = matches!(value, SlotValue::Vector(_));
        let memref_align = if vector_slot { " alignment = 64" } else { "" };
        let llvm_align = if vector_slot {
            " {alignment = 64 : i64}"
        } else {
            ""
        };
        match &slot {
            Slot::Memref(_) => {
                self.emit_slot(&format!(
                    "  {n} = memref.alloca(){memref_align} : memref<{ty}>\n"
                ));
            }
            Slot::Alloca(_) => {
                let cnt = format!("%n{idx}");
                self.emit_slot(&format!("  {cnt} = llvm.mlir.constant(1 : i32) : i32\n"));
                self.emit_slot(&format!(
                    "  {n} = llvm.alloca {cnt} x {ty}{llvm_align} : (i32) -> !llvm.ptr\n"
                ));
            }
        }
        self.names[idx] = n;
        match &slot {
            Slot::Memref(SlotValue::Scalar(e)) => self.etypes[idx] = Some(e.clone()),
            // `&x` passes the slot as a pointer. Its register is not a scalar, so `etypes` stays
            // empty, or a call would take `&x` for its element.
            Slot::Alloca(SlotValue::Scalar(_) | SlotValue::Vector(_)) => self.ptr_of[idx] = true,
            _ => {}
        }
        self.slot_of[idx] = Some(slot);
        Ok(())
    }

    // `llvm.intr.lifetime.start` or `.end` on the `llvm.alloca` of a struct's or enum's slot.
    // LLVM gives two slots one place in the frame when their lifetimes do not overlap.
    pub(crate) fn op_lifetime(&mut self, ins: &HirInstruction, which: &str) -> Lowered<()> {
        let r = ins.operand1.0 as usize;
        if !matches!(self.agg_of.get(r), Some(Some(_))) {
            return Err(crate::emitter_gap!());
        }
        let slot = self.names.get(r).ok_or(crate::emitter_gap!())?;
        self.body += &format!("  llvm.intr.lifetime.{which} {slot} : !llvm.ptr\n");
        Ok(())
    }

    // Store a value into a slot (no result), with the operation that its `Slot` needs. A struct's
    // slot (a struct value spilled from a struct-returning call) takes an `llvm.store` (#215).
    pub(crate) fn op_store(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let slot = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let val = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // The induction-variable init of a stridable loop carries its tag into the MLIR
        // text as a discardable attribute -- the marker the device clone offsets by an id
        // (#251 flat grid-stride; Vx#379 block/thread), and the loop bound alongside it,
        // which the host clone moves to give each worker a contiguous range.
        // `vx.parallel_unsigned` says that the loop counts in an unsigned type, so the trip and
        // the split over the workers use unsigned arithmetic.
        let unsigned = self
            .elem_at(ins.operand2.0)
            .is_some_and(|e| e.is_unsigned_int());
        let attr = match ins.imm {
            crate::bytecode::IMM_PARALLEL_INIT if unsigned => {
                " {vx.parallel_init, vx.parallel_unsigned}"
            }
            crate::bytecode::IMM_PARALLEL_INIT => " {vx.parallel_init}",
            crate::bytecode::IMM_BLOCK_INIT => " {vx.parallel_binit}",
            crate::bytecode::IMM_THREAD_INIT => " {vx.parallel_tinit}",
            crate::bytecode::IMM_PARALLEL_BOUND => " {vx.parallel_bound}",
            crate::bytecode::IMM_BLOCK_BOUND => " {vx.parallel_bbound}",
            _ => "",
        };
        if let Some(mut slot_kind) = self.slot_of.get(ins.operand1.0 as usize).cloned().flatten() {
            // A tensor can come in a memref of another layout: cast it to the slot's.
            let val = if let Slot::Memref(SlotValue::Tensor(mt)) = &slot_kind {
                let src = self
                    .mem_of
                    .get(ins.operand2.0 as usize)
                    .cloned()
                    .flatten()
                    .ok_or(crate::emitter_gap!())?;
                let mt = match self.slot_for_a_broadcast(ins.operand1.0 as usize, &slot, mt, &src) {
                    Some(viewed) => {
                        slot_kind = Slot::Memref(SlotValue::Tensor(viewed.clone()));
                        viewed
                    }
                    None => mt.clone(),
                };
                let slot_reg = ins.operand1.0 as usize;
                if self
                    .off_grid
                    .get(ins.operand2.0 as usize)
                    .copied()
                    .unwrap_or(true)
                {
                    // A load before this store, as in a loop, already claimed 16-byte alignment.
                    if self.slots_read_on_grid.contains(&slot_reg) {
                        return Err(Decline::TypeNotModelled {
                            what: "a range stored in a tensor variable after a read of it",
                        });
                    }
                    self.off_grid[slot_reg] = true;
                }
                self.cast_memref_value(&format!("ts{_idx}"), &val, &src, &mt)?
            } else {
                val
            };
            match &slot_kind {
                Slot::Memref(value) => {
                    let ty = value.mlir()?;
                    self.body += &format!("  memref.store {val}, {slot}[]{attr} : memref<{ty}>\n");
                }
                Slot::Alloca(value) => {
                    let ty = value.mlir()?;
                    self.body += &format!("  llvm.store {val}, {slot}{attr} : {ty}, !llvm.ptr\n");
                }
            }
        } else if let Some(&Some(agg_gid)) = self.agg_of.get(ins.operand1.0 as usize) {
            let agg = self.ctx.aggs.get(&agg_gid).ok_or(crate::emitter_gap!())?;
            // A constructed struct is a slot of its own: load its value first.
            let val = if matches!(self.agg_of.get(ins.operand2.0 as usize), Some(Some(_))) {
                let v = format!("%sv{_idx}");
                self.body += &format!("  {v} = llvm.load {val} : !llvm.ptr -> {}\n", agg.struct_ty);
                v
            } else {
                val
            };
            self.body += &format!(
                "  llvm.store {val}, {slot} : {}, !llvm.ptr\n",
                agg.struct_ty
            );
        } else {
            let e = self.elem_at(ins.operand1.0).ok_or(crate::emitter_gap!())?;
            let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
            self.body += &format!("  memref.store {val}, {slot}[]{attr} : memref<{mt}>\n");
        }
        Ok(())
    }

    /// The type that the slot `r` of a tensor, `slot` in the MLIR, takes for `src`, when `src`
    /// is a broadcast or a view made from one. Such a view has strides known only when the
    /// program runs, and a slot of a plain tensor cannot hold it. So a slot that nothing has read
    /// or written yet takes the view's layout, with its own extents. A plain tensor stored into it
    /// later goes in with a `memref.cast`.
    fn slot_for_a_broadcast(
        &mut self,
        r: usize,
        slot: &str,
        mt: &MemrefTy,
        src: &MemrefTy,
    ) -> Option<MemrefTy> {
        let layout = src.layout()?;
        if mt.layout().is_some()
            || layout.strides.last() != Some(&None)
            || src.space() != mt.space()
            || self.body.contains(&format!("{slot}[]"))
        {
            return None;
        }
        let viewed = mt.clone().strided(vec![None; mt.dims().len()], None);
        let plain = format!("  {slot} = memref.alloca() : memref<{mt}>\n");
        let with_layout = format!("  {slot} = memref.alloca() : memref<{viewed}>\n");
        if self.entry.contains(&plain) {
            self.entry = self.entry.replacen(&plain, &with_layout, 1);
        } else if self.body.contains(&plain) {
            self.body = self.body.replacen(&plain, &with_layout, 1);
        } else {
            return None;
        }
        self.slot_of[r] = Some(Slot::Memref(SlotValue::Tensor(viewed.clone())));
        Some(viewed)
    }

    // Load a value back from a slot, with the operation that its `Slot` needs. A struct's slot
    // loads the whole `!llvm.struct` value (`llvm.load`, #242 Vec<Vec<T>>).
    pub(crate) fn op_slot_load(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        if let Some(slot_kind) = self.slot_of.get(ins.operand1.0 as usize).cloned().flatten() {
            let slot = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}");
            let value = match slot_kind {
                Slot::Memref(value) => {
                    let ty = value.mlir()?;
                    self.body += &format!("  {n} = memref.load {slot}[] : memref<{ty}>\n");
                    value
                }
                Slot::Alloca(value) => {
                    let ty = value.mlir()?;
                    self.body += &format!("  {n} = llvm.load {slot} : !llvm.ptr -> {ty}\n");
                    value
                }
            };
            self.names[idx] = n;
            match value {
                SlotValue::Scalar(e) => self.etypes[idx] = Some(e),
                SlotValue::Vector(v) => self.vec_of[idx] = Some(v),
                SlotValue::Pointer => self.ptr_of[idx] = true,
                SlotValue::Tensor(mt) => {
                    let slot_reg = ins.operand1.0 as usize;
                    self.mem_of[idx] = Some(mt);
                    self.off_grid[idx] = self.off_grid[slot_reg];
                    if !self.off_grid[slot_reg] {
                        self.slots_read_on_grid.insert(slot_reg);
                    }
                }
            }
        } else if let Some(&Some(agg_gid)) = self.agg_of.get(ins.operand1.0 as usize) {
            let agg = self.ctx.aggs.get(&agg_gid).ok_or(crate::emitter_gap!())?;
            let slot = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}");
            self.body += &format!(
                "  {n} = llvm.load {slot} : !llvm.ptr -> {}\n",
                agg.struct_ty
            );
            self.names[idx] = n;
            self.agg_val_of[idx] = Some(agg_gid);
        } else {
            let e = self.ty_at(ins.type_idx.0).ok_or(crate::emitter_gap!())?;
            let mt = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
            let slot = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            let n = format!("%v{idx}");
            self.body += &format!("  {n} = memref.load {slot}[] : memref<{mt}>\n");
            self.names[idx] = n;
            self.etypes[idx] = Some(e);
        }
        Ok(())
    }
}

/// Whether a parameter of type `ty` owns its tensor. A caller passes a whole tensor there,
/// never a view of one (E4011).
fn owns_its_tensor(ty: &Type) -> bool {
    match ty {
        Type::Verified(inner) | Type::Distinct(inner) | Type::DisjointRanges(inner) => {
            owns_its_tensor(inner)
        }
        Type::Tensor(..) => true,
        _ => false,
    }
}
