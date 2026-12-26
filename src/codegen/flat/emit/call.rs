//! Calls: argument collection, direct calls, function constants and indirect calls.
//!
//! One `impl` block on the per-function emitter; the dispatch that reaches these
//! lives in `step`, next to the struct.

use super::super::*;

impl FnEmit<'_> {
    /// Whether register `r` is passed as a bare `!llvm.ptr`: a pointer value, a pointer local's
    /// slot handed out by `&mut p` (the slot's address is the pointer the callee wants), or an
    /// aggregate slot passed by reference.
    pub(super) fn is_pointer_value(&self, r: usize) -> Lowered<bool> {
        Ok(*self.ptr_of.get(r).ok_or(crate::emitter_gap!())?
            || matches!(
                self.slot_of.get(r),
                Some(Some(Slot::Alloca(SlotValue::Pointer)))
            )
            || self.agg_of.get(r).copied().flatten().is_some())
    }

    /// The MLIR type of the argument in register `a`. A scalar is its element type. A pointer (a
    /// string value, an FFI pointer, or a struct slot passed by reference, `&v` or `self`) is
    /// `!llvm.ptr`. A struct passed by value is its `!llvm.struct`, and a tensor is its memref.
    fn arg_ty(&self, a: u32) -> Lowered<MlirTy> {
        Ok(if let Some(e) = self.elem_at(a) {
            MlirTy::Scalar(ScalarTy::of(&e).ok_or(crate::emitter_gap!())?)
        } else if let Some(agg_gid) = self.agg_val_of.get(a as usize).copied().flatten() {
            // `push(&outer, a)` passes `a : Vec<i32>` by value into a `Vec<Vec<T>>::push` (#242).
            self.ctx
                .aggs
                .get(&agg_gid)
                .ok_or(crate::emitter_gap!())?
                .struct_ty
                .clone()
        } else if self.is_pointer_value(a as usize)? {
            MlirTy::Ptr
        } else if let Some(v) = self.vec_of.get(a as usize).cloned().flatten() {
            MlirTy::from(&v)
        } else {
            let m = self
                .mem_of
                .get(a as usize)
                .ok_or(crate::emitter_gap!())?
                .clone()
                .ok_or(crate::emitter_gap!())?;
            MlirTy::Memref(m)
        })
    }

    // One argument of the following `Call`: record its value register (no op emitted).
    pub(crate) fn op_arg(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        self.pending_args.push(ins.operand1.0);
        Ok(())
    }

    // A fixed-arity call. `type_idx` is the callee's GID (resolved to name + return type via
    // `ctx.callees`); `imm` is the arg count, taken from the tail of `pending_args`. Emit
    // `%r = func.call @name(%a, %b) : (Ta, Tb) -> Tret`.
    pub(crate) fn op_call(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let callee = self.ctx.callees.get(&gid).ok_or(crate::emitter_gap!())?;
        // Return type: a scalar, an `!llvm.struct` by value for a struct-returning callee
        // (#215), a pointer, or `()` for a void callee (a `&mut` mutator called in statement
        // position, #230).
        let rt = if let Some(e) = &callee.ret {
            Some(MlirTy::Scalar(
                ScalarTy::of(e).ok_or(crate::emitter_gap!())?,
            ))
        } else if let Some(agg_gid) = callee.ret_agg {
            Some(
                self.ctx
                    .aggs
                    .get(&agg_gid)
                    .ok_or(crate::emitter_gap!())?
                    .struct_ty
                    .clone(),
            )
        } else if let Some(mt) = &callee.ret_tensor {
            // A `?`-shaped tensor return: the result is a memref value the callee made.
            Some(MlirTy::Memref(mt.clone()))
        } else if callee.ret_ptr {
            Some(MlirTy::Ptr) // an FFI pointer-returning callee (#235)
        } else if let Some(v) = &callee.ret_vec {
            Some(MlirTy::from(v))
        } else if callee.ret_void {
            None
        } else {
            return Err(Decline::TypeNotModelled {
                what: "a callee whose return type has no MLIR spelling",
            });
        };
        let n = ins.imm as usize;
        if self.pending_args.len() < n {
            return Err(crate::emitter_gap!());
        }
        let args = self.pending_args.split_off(self.pending_args.len() - n);
        let mut arg_names = Vec::with_capacity(n);
        let mut arg_types = Vec::with_capacity(n);
        for a in &args {
            arg_names.push(
                self.names
                    .get(*a as usize)
                    .ok_or(crate::emitter_gap!())?
                    .clone(),
            );
            arg_types.push(self.arg_ty(*a)?);
        }
        // A row is a strided view, and the callee takes a plain memref: pass the same memory
        // under the callee's spelling.
        let param_tensors = callee.param_tensors.clone();
        for (k, declared) in param_tensors.iter().enumerate().take(n) {
            if let (Some(declared), MlirTy::Memref(actual)) = (declared, arg_types[k].clone()) {
                // A tensor in shared memory: the callee's header has the same memory space.
                let shared = actual == declared.clone().in_space(Some(self.shared_addrspace()));
                if actual != *declared && !shared {
                    arg_names[k] = self.cast_memref_value(
                        &format!("pc{idx}_{k}"),
                        &arg_names[k],
                        &actual,
                        declared,
                    )?;
                    arg_types[k] = MlirTy::Memref(declared.clone());
                }
            }
        }
        // A callee returning a statically shaped tensor writes into a buffer we hand it, so
        // allocate one and pass it as the first argument (#643). The slot goes in our entry block:
        // a call in a loop then reuses one buffer rather than taking a fresh one per iteration,
        // which is right because the result is consumed before the next iteration overwrites it.
        let ret_slot_ty = callee
            .ret_tensor
            .as_ref()
            .filter(|mt| mt.has_static_shape() && !callee.ret_placed && !callee.ret_reference)
            .cloned();
        if let Some(slot_ty) = &ret_slot_ty {
            let slot = format!("%rs{idx}");
            self.emit_result_slot(&slot, slot_ty);
            arg_names.insert(0, slot.clone());
            arg_types.insert(0, MlirTy::Memref(slot_ty.clone()));
            self.names[idx] = slot;
            self.mem_of[idx] = Some(slot_ty.clone()); // downstream ops index the buffer
        }
        // A callee that writes its result into the slot returns nothing.
        let sig = FunctionTy {
            params: arg_types,
            ret: rt.filter(|_| ret_slot_ty.is_none()),
        };
        if sig.ret.is_none() {
            // A void call binds no result register (MLIR forbids `%v = func.call ... -> ()`);
            // the call is a pure effect (mutation through a `&mut` arg). The private extern decl
            // records no return (no `->`) so a void `extern` declares as `(args)`. (#230)
            self.body += &format!(
                "  func.call {}({}) : {sig}\n",
                sym_ref(&callee.name),
                arg_names.join(", "),
            );
            self.calls.push((callee.name.clone(), sig));
        } else {
            let nm = format!("%v{idx}");
            self.body += &format!(
                "  {nm} = func.call {}({}) : {sig}\n",
                sym_ref(&callee.name),
                arg_names.join(", "),
            );
            // Record the callee's signature so the module emitter can declare it if it is a
            // called-but-undefined symbol (an `extern`): the private decl's signature is taken
            // from the emitted call, so they match by construction.
            self.calls.push((callee.name.clone(), sig));
            self.names[idx] = nm;
            if let Some(e) = &callee.ret {
                self.etypes[idx] = Some(e.clone());
            } else if callee.ret_ptr {
                self.ptr_of[idx] = true; // the call result is a pointer value (#235)
                if let Some(pointee) = callee.ret_pointee {
                    self.agg_of[idx] = Some(pointee);
                }
                if let Some((len, size)) = callee.ret_valid.clone() {
                    self.assume_valid_result(idx, &len, size, &args, &arg_names);
                }
            } else if let Some(agg_gid) = callee.ret_agg {
                // A struct-returning call result is a struct *value*; tracked so it can be
                // spilled to a slot (`Store`), returned (`Ret`), or passed by value to another
                // call (#242).
                self.agg_val_of[idx] = Some(agg_gid);
            } else if let Some(mt) = &callee.ret_tensor {
                self.mem_of[idx] = Some(mt.clone()); // a tensor result: downstream ops index it
            } else if let Some(v) = &callee.ret_vec {
                self.vec_of[idx] = Some(v.clone());
            }
        }
        Ok(())
    }

    /// `ensures valid(return, n)` of a callee: an `llvm.intr.assume` that `n` elements of `size`
    /// bytes at the result `%v{idx}` can be read. `args` and `names` are the arguments of the
    /// call. A length of a type that is not an integer gives none.
    fn assume_valid_result(
        &mut self,
        idx: usize,
        len: &crate::hir::check::pointer_clauses::Length,
        size: u64,
        args: &[u32],
        names: &[String],
    ) {
        use crate::hir::check::pointer_clauses::Length;
        let k = format!("%vx_rv{idx}");
        let count = match len {
            Length::Constant(c) => {
                self.body += &format!("  {k}_n = arith.constant {c} : i64\n");
                format!("{k}_n")
            }
            Length::Param(j) => {
                let (Some(&arg), Some(name)) = (args.get(*j), names.get(*j)) else {
                    return;
                };
                match self.elem_at(arg) {
                    Some(ElementType::I64 | ElementType::U64 | ElementType::USize) => name.clone(),
                    Some(e @ (ElementType::I32 | ElementType::I16 | ElementType::I8)) => {
                        let from = mlir_scalar(&e).unwrap_or("i32");
                        self.body += &format!("  {k}_n = arith.extsi {name} : {from} to i64\n");
                        format!("{k}_n")
                    }
                    Some(e @ (ElementType::U32 | ElementType::U16 | ElementType::U8)) => {
                        let from = mlir_scalar(&e).unwrap_or("i32");
                        self.body += &format!("  {k}_n = arith.extui {name} : {from} to i64\n");
                        format!("{k}_n")
                    }
                    _ => return,
                }
            }
            Length::Other => return,
        };
        self.body += &format!(
            "  {k}_t = arith.constant true\n  \
             {k}_s = arith.constant {size} : i64\n  \
             {k}_b = arith.muli {count}, {k}_s : i64\n  \
             llvm.intr.assume {k}_t [\"dereferenceable\"(%v{idx}, {k}_b : !llvm.ptr, i64)] : i1\n"
        );
    }

    // An inline `mlir!` block: a call to a private wrapper whose parameters are the block's
    // named inputs and whose body is its text, the way the oracle wraps one. The wrapper goes
    // after this function's text. A memref input is cast to the declared type when the
    // spellings differ (a `?` extent against a static one, a strided row against a plain one).
    pub(crate) fn op_inline_mlir(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let blk = self
            .inline_blocks
            .get(ins.imm as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let n = blk.inputs.len();
        if self.pending_args.len() < n {
            return Err(crate::emitter_gap!());
        }
        let args = self.pending_args.split_off(self.pending_args.len() - n);
        let mut operands = Vec::with_capacity(n);
        for (k, (a, (_, declared))) in args.iter().zip(&blk.inputs).enumerate() {
            let r = *a as usize;
            let name = self.names.get(r).ok_or(crate::emitter_gap!())?.clone();
            // Only a tensor is cast to the type that the block declares.
            let tensor = if self.elem_at(*a).is_some() {
                None
            } else if let Some(Some(m)) = self.mem_of.get(r) {
                Some(m.clone())
            } else if matches!(self.vec_of.get(r), Some(Some(_))) || self.is_pointer_value(r)? {
                None
            } else {
                return Err(crate::emitter_gap!());
            };
            let Some(actual) = tensor else {
                operands.push(name);
                continue;
            };
            let written = MemrefTy::from_program_text(declared);
            if written.as_ref() == Some(&actual) {
                operands.push(name);
                continue;
            }
            // The comments let `parse_emitted_module` name this input when the cast fails.
            let input = &blk.inputs[k].0;
            self.body += &format!(
                "{}{} {} input {input} | {actual} | {declared}\n",
                crate::codegen::flat::MLIR_BLOCK_START,
                blk.line,
                blk.column
            );
            let tag = format!("imc{idx}_{k}");
            let c = match written {
                Some(written) => self.cast_memref_value(&tag, &name, &actual, &written)?,
                // A type that `MemrefTy` cannot hold: MLIR checks the cast.
                None => {
                    let c = format!("%{tag}");
                    self.body += &format!("  {c} = memref.cast {name} : {actual} to {declared}\n");
                    c
                }
            };
            self.body += &format!("{}\n", crate::codegen::flat::MLIR_BLOCK_END);
            operands.push(c);
        }
        let prefix = &self.ctx.mlir_wrapper_prefix;
        assert!(
            !prefix.is_empty(),
            "an mlir! block needs EmitCtx::from_registry"
        );
        let fname = format!("{prefix}{}", self.inline_base + ins.imm as usize);
        let tys: Vec<&str> = blk.inputs.iter().map(|(_, t)| t.as_str()).collect();
        let params: Vec<String> = blk
            .inputs
            .iter()
            .map(|(nm, t)| format!("{nm}: {t}"))
            .collect();
        let ret = if blk.void {
            None
        } else {
            let gid = *self
                .types
                .get(ins.type_idx.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            if let Some(e) = elem_of_gid(gid) {
                let t = mlir_scalar(&e).ok_or(crate::emitter_gap!())?.to_string();
                self.etypes[idx] = Some(e);
                Some(t)
            } else if let Some((e, shape)) = self.ctx.tensors.get(&gid) {
                let t = tensor_memref_ty(e, shape).ok_or(crate::emitter_gap!())?;
                let text = t.to_string();
                self.mem_of[idx] = Some(t);
                Some(text)
            } else if let Some(agg) = self.ctx.aggs.get(&gid) {
                self.agg_val_of[idx] = Some(gid);
                Some(agg.struct_ty.to_string())
            } else if gid == ptr_gid() {
                self.ptr_of[idx] = true;
                Some("!llvm.ptr".to_string())
            } else if let Some((e, lanes)) = crate::hir::flatten::vector_of_gid(gid) {
                let v = VectorTy::new(&e, lanes).ok_or(crate::emitter_gap!())?;
                self.vec_of[idx] = Some(v.clone());
                Some(v.to_string())
            } else {
                return Err(crate::emitter_gap!());
            }
        };
        match &ret {
            Some(rt) => {
                let nm = format!("%v{idx}");
                self.body += &format!(
                    "  {nm} = func.call @{fname}({}) : ({}) -> {rt}\n",
                    operands.join(", "),
                    tys.join(", ")
                );
                self.names[idx] = nm;
            }
            None => {
                self.body += &format!(
                    "  func.call @{fname}({}) : ({}) -> ()\n",
                    operands.join(", "),
                    tys.join(", ")
                );
            }
        }
        let ret_sig = ret.map(|rt| format!(" -> {rt}")).unwrap_or_default();
        // The CPU copy of a kernel cannot run a block that every thread of a threadgroup runs.
        let attrs = if blk.threads {
            format!(
                " attributes {{vx.threadgroup_block = \"line {}, column {}\"}}",
                blk.line, blk.column
            )
        } else {
            String::new()
        };
        // The comments let `parse_emitted_module` find the block that an MLIR error is in.
        self.wrappers += &format!(
            "{}{} {}\nfunc.func private @{fname}({}){ret_sig}{attrs} {{\n{}\n}}\n{}\n",
            crate::codegen::flat::MLIR_BLOCK_START,
            blk.line,
            blk.column,
            params.join(", "),
            blk.body.replace("macro.yield", "return"),
            crate::codegen::flat::MLIR_BLOCK_END,
        );
        Ok(())
    }

    // Materialize a function pointer for a named function: `type_idx` is the target's GID
    // (name via `ctx.callees`, signature via `ctx.func_sigs`). Emit `func.constant @name : sig`
    // then cast the `FunctionType` value to an opaque `!llvm.ptr` (the ABI of a fn pointer),
    // tracked in `ptr_of`. (#242)
    pub(crate) fn op_func_const(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let callee = self.ctx.callees.get(&gid).ok_or(crate::emitter_gap!())?;
        let fnty = self
            .ctx
            .func_sigs
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let fc = format!("%fc{idx}");
        let nm = format!("%v{idx}");
        self.body += &format!(
            "  {fc} = func.constant {} : {fnty}\n",
            sym_ref(&callee.name)
        );
        self.body +=
            &format!("  {nm} = builtin.unrealized_conversion_cast {fc} : {fnty} to !llvm.ptr\n");
        // A C function has no body here, so the module declares it, as for a call.
        self.calls.push((callee.name.clone(), fnty));
        self.names[idx] = nm;
        self.ptr_of[idx] = true;
        Ok(())
    }

    // A differentiated call (`grad`/`vjp`/`jvp`). `type_idx` is the TARGET's GID, not a callee's:
    // the target is materialized as a function constant and handed to Enzyme's wrapper as its
    // first argument, which is the shape Enzyme recognizes. `imm` packs the argument count with
    // the mode. The wrapper itself is never defined, so it declares like any other extern.
    pub(crate) fn op_autodiff(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let target = self.ctx.callees.get(&gid).ok_or(crate::emitter_gap!())?;
        let fnty = self
            .ctx
            .func_sigs
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let ret_elem = target.ret.clone().ok_or(Decline::TypeNotModelled {
            what: "an autodiff target whose return type has no MLIR spelling",
        })?;
        let forward =
            (ins.imm >> crate::bytecode::AUTODIFF_MODE_SHIFT) == crate::bytecode::AUTODIFF_FORWARD;
        let n = (ins.imm & 0xffff_ffff) as usize;
        if self.pending_args.len() < n {
            return Err(crate::emitter_gap!());
        }
        let args = self.pending_args.split_off(self.pending_args.len() - n);
        // The function constant leads, so the wrapper's signature starts with the target's type.
        let mut arg_names = vec![format!("%fc{idx}")];
        let mut arg_types = vec![MlirTy::Function(Box::new(fnty.clone()))];
        for a in &args {
            arg_names.push(
                self.names
                    .get(*a as usize)
                    .ok_or(crate::emitter_gap!())?
                    .clone(),
            );
            // A struct is passed by value, as in a call. It is not differentiated.
            if let Some(agg_gid) = self.agg_val_of.get(*a as usize).copied().flatten() {
                let agg = self.ctx.aggs.get(&agg_gid).ok_or(crate::emitter_gap!())?;
                arg_types.push(agg.struct_ty.clone());
                continue;
            }
            let e = self.elem_at(*a).ok_or(Decline::TypeNotModelled {
                what: "an autodiff argument that is not a scalar",
            })?;
            arg_types.push(MlirTy::Scalar(
                ScalarTy::of(&e).ok_or(crate::emitter_gap!())?,
            ));
        }
        let wrapper_sig = FunctionTy {
            params: arg_types,
            ret: fnty.ret.clone(),
        };
        let wrapper = crate::codegen::enzyme_wrapper_name(forward, &target.name);
        let nm = format!("%v{idx}");
        self.body += &format!(
            "  %fc{idx} = func.constant {} : {fnty}\n",
            sym_ref(&target.name)
        );
        self.body += &format!(
            "  {nm} = func.call {}({}) : {wrapper_sig}\n",
            sym_ref(&wrapper),
            arg_names.join(", "),
        );
        self.calls.push((wrapper, wrapper_sig));
        self.names[idx] = nm;
        self.etypes[idx] = Some(ret_elem);
        Ok(())
    }

    // An indirect call through a function pointer. `operand1` is the callee `!llvm.ptr`, `imm`
    // the arg count (the tail of `pending_args`, like `Call`), and this instruction's `type_idx`
    // the scalar return type. Reconstruct the function type `(arg types)->ret` from the actual
    // args, cast the pointer to it, and `func.call_indirect`. (#242)
    pub(crate) fn op_call_indirect(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        // The result is a scalar, a pointer (the pointer GID), a struct or enum by value, a
        // tensor, or nothing for a `void` callee.
        let ret_gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let void = ins.imm & crate::hir::flatten::CALL_INDIRECT_VOID != 0;
        let reference = ins.imm & crate::hir::flatten::CALL_INDIRECT_REFERENCE != 0;
        let ret_tensor = match self.ctx.tensors.get(&ret_gid) {
            Some((elem, shape)) if !void => {
                Some(tensor_memref_ty(elem, shape).ok_or(crate::emitter_gap!())?)
            }
            _ => None,
        };
        let ret_ptr = !void && ret_gid == crate::hir::flatten::ptr_gid();
        let ret_agg = (!void && self.ctx.aggs.contains_key(&ret_gid)).then_some(ret_gid);
        let ret_elem = if void || ret_ptr || ret_agg.is_some() || ret_tensor.is_some() {
            None
        } else {
            self.ty_at(ins.type_idx.0)
        };
        let rt = match (&ret_elem, ret_agg) {
            _ if void => None,
            _ if ret_tensor.is_some() => ret_tensor.clone().map(MlirTy::Memref),
            (Some(e), _) => Some(MlirTy::Scalar(
                ScalarTy::of(e).ok_or(crate::emitter_gap!())?,
            )),
            (None, Some(gid)) => Some(
                self.ctx
                    .aggs
                    .get(&gid)
                    .ok_or(crate::emitter_gap!())?
                    .struct_ty
                    .clone(),
            ),
            (None, None) if ret_ptr => Some(MlirTy::Ptr),
            (None, None) => return Err(crate::emitter_gap!()),
        };
        let n = (ins.imm & u64::from(u32::MAX)) as usize;
        // A function that returns a statically shaped tensor writes it into a buffer that the
        // caller passes before the other arguments, as for a direct call.
        let ret_slot_ty = ret_tensor
            .clone()
            .filter(|mt| mt.has_static_shape() && !reference);
        let mut owned = ins.imm >> crate::hir::flatten::CALL_INDIRECT_OWNED;
        if ret_slot_ty.is_some() {
            owned <<= 1;
        }
        let owned = owned_args_attr(owned);
        if self.pending_args.len() < n {
            return Err(crate::emitter_gap!());
        }
        let args = self.pending_args.split_off(self.pending_args.len() - n);
        let mut arg_names = Vec::with_capacity(n);
        let mut arg_types = Vec::with_capacity(n);
        for (k, a) in args.iter().enumerate() {
            let name = self
                .names
                .get(*a as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            // A row is a strided view, and the function behind the pointer takes a plain memref.
            let (name, ty) = match self.arg_ty(*a)? {
                MlirTy::Memref(actual) => {
                    let tag = format!("pc{idx}_{k}");
                    let (name, plain) = self.plain_memref_value(&tag, name, actual)?;
                    (name, MlirTy::Memref(plain))
                }
                ty => (name, ty),
            };
            arg_names.push(name);
            arg_types.push(ty);
        }
        if let Some(slot_ty) = &ret_slot_ty {
            let slot = format!("%rs{idx}");
            self.emit_result_slot(&slot, slot_ty);
            arg_names.insert(0, slot);
            arg_types.insert(0, MlirTy::Memref(slot_ty.clone()));
        }
        let fnty = FunctionTy {
            params: arg_types,
            ret: rt.filter(|_| ret_slot_ty.is_none()),
        };
        let fnptr = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let fc = format!("%fc{idx}");
        let nm = format!("%v{idx}");
        self.body +=
            &format!("  {fc} = builtin.unrealized_conversion_cast {fnptr} : !llvm.ptr to {fnty}\n");
        if fnty.ret.is_none() {
            // MLIR forbids a result name on a call that returns nothing.
            self.body += &format!(
                "  func.call_indirect {fc}({}){owned} : {fnty}\n",
                arg_names.join(", ")
            );
            if ret_slot_ty.is_some() {
                self.names[idx] = arg_names[0].clone();
                self.mem_of[idx] = ret_slot_ty;
            }
            return Ok(());
        }
        self.body += &format!(
            "  {nm} = func.call_indirect {fc}({}){owned} : {fnty}\n",
            arg_names.join(", ")
        );
        self.names[idx] = nm;
        if ret_ptr {
            self.ptr_of[idx] = true;
        } else if ret_agg.is_some() {
            self.agg_val_of[idx] = ret_agg;
        } else if ret_tensor.is_some() {
            self.mem_of[idx] = ret_tensor;
            // A returned reference can point to an unaligned row or range.
            self.off_grid[idx] = reference;
        } else {
            self.etypes[idx] = ret_elem;
        }
        Ok(())
    }

    /// Make `slot`, the buffer that a call fills with its statically shaped result. A small one
    /// goes in the entry block, so a call in a loop reuses it. A large one goes on the heap, as
    /// a large local does, and is made at the call, because the drop of the result frees it
    /// once for each call.
    fn emit_result_slot(&mut self, slot: &str, slot_ty: &MemrefTy) {
        let elem_bytes = u64::from(slot_ty.elem().bits().div_ceil(8));
        if crate::codegen::fits_on_the_stack(slot_ty.dims(), elem_bytes) {
            self.emit_slot(&format!("  {slot} = memref.alloca() : {slot_ty}\n"));
        } else {
            self.body += &format!("  {slot} = memref.alloc() : {slot_ty}\n");
        }
    }
}

/// The `vx.owned_args` attribute of a `func.call_indirect`: the arguments, one bit each in
/// `mask`, that the callee takes by value and frees. Empty when there are none.
fn owned_args_attr(mask: u64) -> String {
    if mask == 0 {
        return String::new();
    }
    let args: Vec<String> = (0..64)
        .filter(|i| mask >> i & 1 == 1)
        .map(|i: u32| i.to_string())
        .collect();
    format!(" {{vx.owned_args = array<i32: {}>}}", args.join(", "))
}
