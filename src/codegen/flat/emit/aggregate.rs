//! Aggregates: struct field access, and indexing and storing through raw pointers.
//!
//! One `impl` block on the per-function emitter; the dispatch that reaches these
//! lives in `step`, next to the struct.

use super::super::*;

/// Is this field a number or a vector, rather than a pointer, a struct or an array? Only such
/// a slot may be written and read at a type other than the one it was declared with.
fn is_scalar_field(fty: &MlirTy) -> bool {
    matches!(fty, MlirTy::Scalar(_) | MlirTy::Vector { .. })
}

impl FnEmit<'_> {
    // Store a field by explicit index.
    // The stored register supplies the active value type, including enum payload values.
    pub(crate) fn op_field_store(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = (*self
            .agg_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?)
        .ok_or(crate::emitter_gap!())?;
        let agg = self.ctx.aggs.get(&gid).ok_or(crate::emitter_gap!())?;
        let field_idx = agg.field_index(ins.imm)?;
        // Tensor descriptors use the storage field's declared type.
        let fty = agg
            .field_tys
            .get(field_idx)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let slot = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let val = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let p = format!("%p{idx}");
        self.body += &format!(
            "  {p} = llvm.getelementptr {slot}[0, {field_idx}] : (!llvm.ptr) -> !llvm.ptr, {}\n",
            self.ctx
                .field_access_ty(&gid, agg, self.used_struct_aliases)
        );
        // A tensor value goes in as its descriptor. A rank the field does not have (a rank-0
        // `Tensor<f32>()` for a `[?, ?]` field, which the checker admits) has no descriptor the
        // field can hold, and no pass folds the cast, so the function declines.
        // An enum's payload slot uses integer storage, so a tensor goes in as the descriptor of its
        // own rank.
        let mut descriptor = None;
        let mut tensor = self.mem_of.get(ins.operand2.0 as usize).cloned().flatten();
        let mut val = val;
        // A sum of two rows is a vector. The field needs a buffer, which its owner frees.
        if let Some(vecty) = self.tensor_in_a_vector(ins.operand2.0 as usize) {
            // Nothing frees the buffer of a field that borrows. That field must also refer to
            // the variable, not to a copy of it.
            if crate::bytecode::field_is_borrowed(ins.imm) {
                return Err(Decline::TypeNotModelled {
                    what: "a reference to a sum of two rows in a field",
                });
            }
            let (buf, memty) = self.store_vector_in_new_buffer(&idx.to_string(), &val, &vecty)?;
            val = buf;
            tensor = Some(memty);
        }
        let val = match tensor {
            Some(memty) => {
                let rank = memty.rank();
                let fty = match fty {
                    MlirTy::Descriptor(r) if r == rank => fty.clone(),
                    MlirTy::Descriptor(_) => return Err(crate::emitter_gap!()),
                    _ if !agg.variant_payloads.is_empty() => MlirTy::Descriptor(rank),
                    _ => return Err(crate::emitter_gap!()),
                };
                descriptor = Some(fty.clone());
                // A row is a strided view whose descriptor carries an offset into its tensor. The
                // field is read back as a plain memref, whose type says the offset is 0, so the
                // offset would be lost and the read would land in row 0. Move the data pointer
                // to the row first.
                let (val, memty) = if memty.layout().is_some() {
                    // The same extents and element, in host memory with no layout.
                    let plain = MemrefTy::new(memty.dims().to_vec(), memty.elem());
                    let v = self.cast_memref_value(&format!("fv{idx}"), &val, &memty, &plain)?;
                    (v, plain)
                } else {
                    (val, memty)
                };
                let d = format!("%fd{idx}");
                self.body += &format!(
                    "  {d} = builtin.unrealized_conversion_cast {val} : {memty} to {fty}\n"
                );
                d
            }
            None => val,
        }; // A place-write store carries alias-scope metadata (M2b-2): it belongs to its own scope
           // and does not alias its disjoint siblings' scopes. Direct field stores are unscoped.
        let attrs = self
            .alias_scope_of
            .get(&idx)
            .map(|(own, sibs)| alias_store_attrs(*own, sibs))
            .unwrap_or_default();
        // Enum variants share storage but can store different types. Use the value's own type.
        let value_agg = self
            .agg_val_of
            .get(ins.operand2.0 as usize)
            .copied()
            .flatten()
            .and_then(|g| self.ctx.aggs.get(&g))
            .map(|a| a.struct_ty.to_string());
        // A tensor goes in as its descriptor, which is a struct too, so only a value that is
        // not a tensor takes its own scalar type in a struct-shaped slot.
        let is_tensor = descriptor.is_some();
        let vector = self.vec_of.get(ins.operand2.0 as usize).cloned().flatten();
        let store_ty = if let Some(d) = descriptor {
            d.to_string()
        } else if self.is_pointer_value(ins.operand2.0 as usize)? {
            "!llvm.ptr".to_string()
        } else if let Some(v) = vector {
            v.to_string()
        } else {
            match self.etypes.get(ins.operand2.0 as usize).cloned().flatten() {
                Some(e) if !is_tensor => crate::mlir_ty::mlir_scalar(&e)
                    .ok_or(crate::emitter_gap!())?
                    .to_string(),
                _ => value_agg.unwrap_or_else(|| fty.to_string()),
            }
        };
        self.body += &format!("  llvm.store {val}, {p}{attrs} : {store_ty}, !llvm.ptr\n");
        Ok(())
    }

    // Load a field by index, or an enum payload by variant and payload position.
    pub(crate) fn op_field_load(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = (*self
            .agg_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?)
        .ok_or(crate::emitter_gap!())?;
        let agg = self.ctx.aggs.get(&gid).ok_or(crate::emitter_gap!())?;
        let payload_index = (ins.opcode == Opcode::EnumPayloadLoad)
            .then(|| crate::bytecode::EnumPayloadIndex::decode(ins.imm));
        // A payload comes after the tag, in an enum that has one.
        let field_idx = match payload_index {
            Some(index) => (index.field as usize)
                .checked_add(usize::from(agg.null_variant.is_none()))
                .ok_or(crate::emitter_gap!())?,
            None => agg.field_index(ins.imm)?,
        };
        // The field's declared MLIR type drives the load: a scalar field yields its element
        // (tracked in `etypes`), a pointer field (`Vec`'s `data`) an `!llvm.ptr` value
        // (tracked in `ptr_of`) — the type is taken from the layout, not the read register's
        // `type_idx`, so a pointer field (whose `type_idx` is `ptr_gid`) resolves too (#242).
        let fty = agg
            .field_tys
            .get(field_idx)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // A pointer field pointing to a modelled aggregate (`VecIter`'s `vec : *const Vec<T>`)
        // tags its loaded value with the pointee GID, so a chained field access through it
        // (`(*self.vec).len`) GEPs the pointee. (#242)
        let payload = match payload_index {
            None => None,
            Some(index) => Some(
                agg.variant_payloads
                    .get(index.variant as usize)
                    .and_then(|payloads| payloads.get(index.field as usize))
                    .ok_or(crate::emitter_gap!())?,
            ),
        };
        let pointee = match payload {
            Some(payload) => payload.pointer_target_id,
            None => agg.field_pointee.get(field_idx).copied().flatten(),
        };
        let nested = match payload {
            Some(payload) => payload.aggregate_id,
            None => agg.field_agg.get(field_idx).copied().flatten(),
        };
        // A payload is a pointer when a struct field of its type would be one. A function is a
        // pointer too, and a borrowed tensor is its descriptor.
        let pointer = match payload {
            Some(payload) => matches!(
                crate::layout::structural_field_info(&payload.ty),
                Some((_, _, crate::layout::FieldTy::Opaque))
            ),
            None => fty == MlirTy::Ptr,
        };
        let slot = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let p = format!("%p{idx}");
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {p} = llvm.getelementptr {slot}[0, {field_idx}] : (!llvm.ptr) -> !llvm.ptr, {}\n",
            self.ctx
                .field_access_ty(&gid, agg, self.used_struct_aliases)
        );
        // Read back at the type this instruction says it produces, for the same reason the
        // store writes at the value's: an enum payload slot holds whichever variant was
        // built, not the one the layout is named after.
        let result_agg = nested
            .or_else(|| self.types.get(ins.type_idx.0 as usize).copied())
            .and_then(|g| self.ctx.aggs.get(&g))
            .map(|a| a.struct_ty.to_string());
        let result_is_tensor = self
            .types
            .get(ins.type_idx.0 as usize)
            .is_some_and(|g| self.ctx.tensors.contains_key(g));
        // A tensor in an enum's payload slot is the descriptor of its own rank.
        let fty = match self
            .types
            .get(ins.type_idx.0 as usize)
            .and_then(|g| self.ctx.tensors.get(g))
        {
            Some((_, shape)) if payload.is_some() => MlirTy::Descriptor(shape.len()),
            _ => fty,
        };
        let vector = match payload.map(|p| crate::layout::structural_field_info(&p.ty)) {
            Some(Some((_, _, crate::layout::FieldTy::Vector(e, lanes)))) => {
                Some(VectorTy::new(&e, lanes).ok_or(crate::emitter_gap!())?)
            }
            Some(_) => None,
            // A struct field of a vector type: the type of the result says so.
            None => match self
                .types
                .get(ins.type_idx.0 as usize)
                .copied()
                .and_then(crate::hir::flatten::vector_of_gid)
            {
                Some((e, lanes)) => Some(VectorTy::new(&e, lanes).ok_or(crate::emitter_gap!())?),
                None => None,
            },
        };
        let load_ty = if pointer {
            "!llvm.ptr".to_string()
        } else if let Some(v) = &vector {
            v.to_string()
        } else if payload.is_some() && result_is_tensor {
            fty.to_string()
        } else {
            match self
                .types
                .get(ins.type_idx.0 as usize)
                .copied()
                .and_then(elem_of_gid)
            {
                Some(e)
                    if payload.is_some()
                        || is_scalar_field(&fty)
                        || (fty.is_struct() && !result_is_tensor) =>
                {
                    match crate::mlir_ty::mlir_scalar(&e) {
                        Some(et) => et.to_string(),
                        None => fty.to_string(),
                    }
                }
                _ => result_agg.unwrap_or_else(|| fty.to_string()),
            }
        };
        self.body += &format!("  {n} = llvm.load {p} : !llvm.ptr -> {load_ty}\n");
        self.names[idx] = n;
        // A tensor field comes out as its descriptor, cast back to the memref the result names.
        let gid_res = self.types.get(ins.type_idx.0 as usize).copied();
        if let Some((elem, shape)) = gid_res.and_then(|g| self.ctx.tensors.get(&g).cloned()) {
            let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
            let d = self.names[idx].clone();
            let m = format!("%fm{idx}");
            // A tensor that this function takes out of a closure: it owns the buffer.
            let takes = if crate::bytecode::field_is_taken(ins.imm) {
                " {vx.closure_takes}"
            } else {
                ""
            };
            self.body += &format!(
                "  {m} = builtin.unrealized_conversion_cast {d} : {fty} to {memty}{takes}\n"
            );
            self.names[idx] = m;
            self.mem_of[idx] = Some(memty);
            return Ok(());
        }
        if pointer {
            self.ptr_of[idx] = true;
            self.agg_of[idx] = pointee;
        } else if vector.is_some() {
            self.vec_of[idx] = vector;
        } else if let Some(nested_gid) = nested {
            // A by-value nested-aggregate field load yields the whole `!llvm.struct` value,
            // tracked as an aggregate value so it can be re-stored / passed by value. (#242)
            self.agg_val_of[idx] = Some(nested_gid);
        } else if let Some(g) = gid_res.filter(|g| fty.is_struct() && self.ctx.aggs.contains_key(g))
        {
            // The result type can identify an aggregate when field metadata is unavailable.
            self.agg_val_of[idx] = Some(g);
        } else {
            // The instruction's own type keeps the field's signedness, which its MLIR spelling
            // does not (`i64` is both `i64` and `u64`): a comparison reads it from here.
            let declared = gid_res.and_then(elem_of_gid);
            self.etypes[idx] = match &fty {
                MlirTy::Scalar(s) => {
                    // The layout stores this field as a scalar, so the flattener must give the
                    // read a scalar type. Stop here if it does not. A later check would only
                    // decline the function, with no reason.
                    assert!(
                        payload.is_some() || declared.is_some(),
                        "The read of field {field_idx} has a type that is not a scalar. \
                         The layout stores this field as {fty}."
                    );
                    declared.or(Some(s.element()))
                }
                _ => declared,
            };
        }
        Ok(())
    }

    // The address of a by-value nested-aggregate field (`&outer.inner`): GEP to the field and
    // yield the pointer, tracked as an aggregate slot (its layout GID from `type_idx`), so a
    // chained field access or a method receiver addresses through it. (#242)
    pub(crate) fn op_field_addr(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let parent_gid = (*self
            .agg_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?)
        .ok_or(crate::emitter_gap!())?;
        let agg = self
            .ctx
            .aggs
            .get(&parent_gid)
            .ok_or(crate::emitter_gap!())?;
        let field_idx = agg.field_index(ins.imm)?;
        let field_gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let slot = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {n} = llvm.getelementptr {slot}[0, {field_idx}] : (!llvm.ptr) -> !llvm.ptr, {}\n",
            self.ctx
                .field_access_ty(&parent_gid, agg, self.used_struct_aliases)
        );
        self.names[idx] = n;
        // A nested-aggregate field's address is tracked as an aggregate slot, so a chained field
        // access GEPs through it (#242); a *scalar* field's address (`&param.scalar`, #275 M3b
        // reference returns) is a plain element pointer — the result GID is the field's scalar GID,
        // which is not in `aggs`, so track it as a pointer instead.
        if self.ctx.aggs.contains_key(&field_gid) {
            self.agg_of[idx] = Some(field_gid);
        } else {
            self.ptr_of[idx] = true;
        }
        Ok(())
    }

    // Index a raw pointer `p[i]` (`p : *mut T`): GEP the element, then either load it (a value
    // read) or hand back the element pointer as a store place. `operand1` is the base pointer,
    // `operand2` the (scalar) index, `type_idx` the pointee element type. The GEP's base
    // element type sets the stride, so `p[i]` addresses `base + i * sizeof(T)`. (#242)
    pub(crate) fn op_ptr_index(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let base = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // The pointee element is a scalar (`*mut i32`) or a by-value aggregate
        // (`*mut Vec<i32>`, #242 Vec<Vec<T>>). The GEP's base element type (`et`) sets the
        // stride either way; a struct element loads/stores the whole `!llvm.struct`.
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        // A pointer whose pointee is itself a pointer (`&&T`): the element is a bare `!llvm.ptr`
        // — the deref loads/stores an 8-byte pointer and the loaded value is itself a pointer
        // (`ptr_of`), so a further deref (`**rr`) chains. (#278)
        let elem_is_ptr = gid == ptr_gid();
        // A tensor element (`*mut Tensor<f32, [4]>`, a channel's buffer) is its descriptor.
        let tensor_memty = match self.ctx.tensors.get(&gid) {
            Some((elem, shape)) => {
                Some(tensor_memref_ty(elem, shape).ok_or(crate::emitter_gap!())?)
            }
            None => None,
        };
        let mut vector_e = None;
        let (et, scalar_e, agg_gid) = if elem_is_ptr {
            (MlirTy::Ptr, None, None)
        } else if let Some((_, shape)) = self.ctx.tensors.get(&gid) {
            (MlirTy::Descriptor(shape.len()), None, None)
        } else if let Some(e) = elem_of_gid(gid) {
            (
                MlirTy::Scalar(ScalarTy::of(&e).ok_or(crate::emitter_gap!())?),
                Some(e),
                None,
            )
        } else if let Some(agg) = self.ctx.aggs.get(&gid) {
            (agg.struct_ty.clone(), None, Some(gid))
        } else if let Some((e, lanes)) = crate::hir::flatten::vector_of_gid(gid) {
            // A vector element (`&mut <4 x f64>`) is the whole vector.
            let v = VectorTy::new(&e, lanes).ok_or(crate::emitter_gap!())?;
            let et = MlirTy::from(&v);
            vector_e = Some(v);
            (et, None, None)
        } else {
            return Err(crate::emitter_gap!());
        };
        let ie = self.elem_at(ins.operand2.0).ok_or(crate::emitter_gap!())?;
        let mut imt = mlir_scalar(&ie).ok_or(crate::emitter_gap!())?;
        let mut iname = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // `getelementptr` sign-extends a narrow index, so an unsigned one is widened first.
        if ie.is_unsigned_int() && ie.bits().is_some_and(|b| b < 64) {
            let wide = format!("%pgi{idx}");
            self.body += &format!("  {wide} = arith.extui {iname} : {imt} to i64\n");
            (iname, imt) = (wide, "i64");
        }
        let p = format!("%pg{idx}");
        self.body += &format!(
            "  {p} = llvm.getelementptr {base}[{iname}] : (!llvm.ptr, {imt}) -> !llvm.ptr, {et}\n"
        );
        if ins.imm == 1 {
            // An element place: the following `PtrStore` writes through it.
            self.names[idx] = p;
            self.ptr_of[idx] = true;
            self.pptr_elem[idx] = Some(et);
        } else {
            let n = format!("%v{idx}");
            // A read in the first `n` elements of a `requires !overlaps(p, q, n)` pointer.
            let attrs = self
                .alias_scope_of
                .get(&idx)
                .map(|(own, sibs)| alias_store_attrs(*own, sibs))
                .unwrap_or_default();
            self.body += &format!("  {n} = llvm.load {p}{attrs} : !llvm.ptr -> {et}\n");
            if let Some(memty) = tensor_memty {
                let m = format!("%pm{idx}");
                self.body +=
                    &format!("  {m} = builtin.unrealized_conversion_cast {n} : {et} to {memty}\n");
                self.names[idx] = m;
                self.mem_of[idx] = Some(memty);
                return Ok(());
            }
            self.names[idx] = n;
            self.etypes[idx] = scalar_e;
            self.agg_val_of[idx] = agg_gid;
            self.vec_of[idx] = vector_e;
            // The loaded value is a pointer (`*rr : &i32`): mark it so an outer deref treats it
            // as a `!llvm.ptr` base rather than a scalar. (#278)
            if elem_is_ptr {
                self.ptr_of[idx] = true;
            }
        }
        Ok(())
    }

    // Store into a raw-pointer place (no result): `operand1` is the `PtrIndex` place (the GEP'd
    // element pointer), `operand2` the value, and the pointee element type comes from the
    // place. (#242)
    pub(crate) fn op_ptr_store(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let place = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let et = self
            .pptr_elem
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let mut val = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // A struct literal (`t[1] = Pair { .. }`) is a stack slot. Load the struct from it
        // first. A place that holds a pointer stores the slot's address itself.
        let slot_gid = self.agg_of.get(ins.operand2.0 as usize).copied().flatten();
        if let (Some(gid), false) = (slot_gid, et == MlirTy::Ptr) {
            let struct_ty = &self
                .ctx
                .aggs
                .get(&gid)
                .ok_or(crate::emitter_gap!())?
                .struct_ty;
            assert_eq!(
                *struct_ty, et,
                "a struct stored through a pointer has the pointer's element type"
            );
            let loaded = format!("%ps{idx}");
            self.body += &format!("  {loaded} = llvm.load {val} : !llvm.ptr -> {et}\n");
            val = loaded;
        }
        // A tensor goes in as its descriptor.
        if let Some(memty) = self.mem_of.get(ins.operand2.0 as usize).cloned().flatten() {
            let d = format!("%pd{idx}");
            self.body +=
                &format!("  {d} = builtin.unrealized_conversion_cast {val} : {memty} to {et}\n");
            val = d;
        }
        // A write in the first `n` elements of a `requires !overlaps(p, q, n)` pointer.
        let attrs = self
            .alias_scope_of
            .get(&idx)
            .map(|(own, sibs)| alias_store_attrs(*own, sibs))
            .unwrap_or_default();
        self.body += &format!("  llvm.store {val}, {place}{attrs} : {et}, !llvm.ptr\n");
        Ok(())
    }
}
