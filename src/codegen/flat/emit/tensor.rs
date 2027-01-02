//! Tensors: allocation, indexing, stores, and the reduction and matmul kernels.
//!
//! One `impl` block on the per-function emitter; the dispatch that reaches these
//! lives in `step`, next to the struct.

use super::super::*;

impl FnEmit<'_> {
    /// The shared-memory address-space number for the device the surrounding code runs on:
    /// the `arch:` the innermost open `vx.spawn` declared (`EmitCtx::topo_archs`). No open
    /// spawn (host code), or a topology that declares none (every built-in), names no
    /// target, and the answer is today's NVPTX 3 so the emitted MLIR does not change.
    pub(crate) fn shared_addrspace(&self) -> i32 {
        // Read only the frame's first field, the topology, so a new field in the frame does not
        // break this lookup.
        let arch_decl = self
            .spawn_stack
            .last()
            .and_then(|open| self.ctx.topo_arch(open.0));
        let arch = arch_decl.as_ref().map(|a| a.arch.as_str());
        crate::arch::address_space_for_arch(arch, crate::arch::AddressSpace::Workgroup)
    }

    /// The memory space of `m` when it is shared memory, `None` for any other. A view of shared
    /// storage stays in its space: dropping the space would make the view a generic pointer,
    /// and the PTX would address `.shared` data with global loads.
    fn shared_space_of(&self, m: &MemrefTy) -> Option<i32> {
        m.space().filter(|&s| s == self.shared_addrspace())
    }

    /// With `-fbounds-checks`, stops the program unless `ic` is a row of `base`. The check
    /// comes before the offset `ic * stride`, which can wrap to the offset of another row.
    fn check_row_index(&mut self, idx: usize, base: &str, base_memty: &MemrefTy, ic: &str) {
        if !self.ctx.bounds_checks {
            return;
        }
        let p = format!("%bc{idx}");
        self.body += &format!(
            "  {p}zero = arith.constant 0 : index
  \
             {p}rows = memref.dim {base}, {p}zero : {base_memty}
  \
             {p}ok = arith.cmpi ult, {ic}, {p}rows : index
  \
             cf.assert {p}ok, \"{}\" {{vx.bounds_check}}\n",
            crate::codegen::INDEX_OUT_OF_BOUNDS
        );
    }

    /// With `-fbounds-checks`, stops the program unless the `count` rows from row `ic` are rows
    /// of `base`: `ic <= rows` and `count <= rows - ic`, as Rust checks a slice. Both compare
    /// without a sign, so a negative start or count fails too.
    fn check_range(
        &mut self,
        idx: usize,
        base: &str,
        base_memty: &MemrefTy,
        ic: &str,
        count: &str,
    ) {
        if !self.ctx.bounds_checks {
            return;
        }
        let p = format!("%bc{idx}");
        let count = if count.parse::<i64>().is_ok() {
            self.body += &format!(
                "  {p}count = arith.constant {count} : index
"
            );
            format!("{p}count")
        } else {
            count.to_string()
        };
        self.body += &format!(
            "  {p}zero = arith.constant 0 : index
  \
             {p}rows = memref.dim {base}, {p}zero : {base_memty}
  \
             {p}starts = arith.cmpi ule, {ic}, {p}rows : index
  \
             {p}room = arith.subi {p}rows, {ic} : index
  \
             {p}fits = arith.cmpi ule, {count}, {p}room : index
  \
             {p}ok = arith.andi {p}starts, {p}fits : i1
  \
             cf.assert {p}ok, \"{}\" {{vx.bounds_check}}\n",
            crate::codegen::INDEX_OUT_OF_BOUNDS
        );
    }

    /// Sets the mark of `FnEmit::off_grid` for register `idx`, a view of the tensor in register
    /// `base`. The view starts a multiple of `step` bytes after the start of the tensor, and
    /// `None` means that the step is not known.
    fn mark_view(&mut self, idx: usize, base: usize, step: Option<i64>) {
        let base_off_grid = self.off_grid.get(base).copied().unwrap_or(true);
        self.off_grid[idx] = base_off_grid || step.is_none_or(|s| s % 16 != 0);
    }

    /// Give `val`, of memref type `src_ty`, the type `dst_ty`, and return the new value's name.
    ///
    /// A `memref.cast` is enough unless `val` is a strided view (a row, `memref<4xf32,
    /// strided<[1], offset: ?>>`) and `dst_ty` has no layout. A plain memref's offset is 0 by its
    /// type, so the code using it never reads the descriptor's offset, and a cast would hand it
    /// the start of the tensor rather than the row. Instead the descriptor's data pointer is
    /// moved to the row and its offset set to 0. The view must be contiguous: a plain memref has
    /// row-major strides. A view in a GPU memory space is refused, as its pointers are not `ptr`.
    pub(crate) fn cast_memref_value(
        &mut self,
        tag: &str,
        val: &str,
        src_ty: &MemrefTy,
        dst_ty: &MemrefTy,
    ) -> Lowered<String> {
        if src_ty == dst_ty {
            return Ok(val.to_string());
        }
        // A plain cast cannot change the memory space, so that comes first.
        let spaced;
        let (val, src_ty) = if src_ty.space() != dst_ty.space() {
            let ty = src_ty.clone().in_space(dst_ty.space());
            let c = format!("%{tag}_space");
            self.body += &format!("  {c} = memref.memory_space_cast {val} : {src_ty} to {ty}\n");
            if ty == *dst_ty {
                return Ok(c);
            }
            spaced = (c, ty);
            (spaced.0.as_str(), &spaced.1)
        } else {
            (val, src_ty)
        };
        let Some(layout) = src_ty.layout().filter(|_| dst_ty.layout().is_none()) else {
            let c = format!("%{tag}");
            self.body += &format!("  {c} = memref.cast {val} : {src_ty} to {dst_ty}\n");
            return Ok(c);
        };
        if src_ty.space().is_some() || !matches!(layout.offset, None | Some(0)) {
            return Err(crate::emitter_gap!());
        }
        let dims = src_ty.dims();
        if dims.is_empty() {
            return Err(crate::emitter_gap!());
        }
        // Each stride must be the product of the sizes after it. A row or a range of rows has a
        // last stride of 1, and is contiguous. A broadcast, or a view made from one, has a last
        // stride known only when the program runs, so the program checks its strides.
        let mut expect = Some(1i64);
        for k in (0..dims.len()).rev() {
            if let (Some(e), Some(s)) = (expect, layout.strides[k]) {
                if s != e {
                    return Err(crate::emitter_gap!());
                }
            }
            expect = expect.zip(dims[k]).map(|(e, d)| e * d);
        }
        if layout.strides.last() == Some(&None) {
            self.assert_row_major(tag, val, src_ty);
        }
        let et = src_ty.elem();
        let desc = MlirTy::Descriptor(dims.len());
        let plain = src_ty.without_layout();
        let d = format!("%{tag}_d");
        let al = format!("%{tag}_al");
        let off = format!("%{tag}_off");
        let p = format!("%{tag}_p");
        let z = format!("%{tag}_z");
        let d1 = format!("%{tag}_d1");
        let d2 = format!("%{tag}_d2");
        let r = format!("%{tag}_r");
        self.body +=
            &format!("  {d} = builtin.unrealized_conversion_cast {val} : {src_ty} to {desc}\n");
        self.body += &format!("  {al} = llvm.extractvalue {d}[1] : {desc}\n");
        self.body += &format!("  {off} = llvm.extractvalue {d}[2] : {desc}\n");
        self.body += &format!(
            "  {p} = llvm.getelementptr {al}[{off}] : (!llvm.ptr, i64) -> !llvm.ptr, {et}\n"
        );
        self.body += &format!("  {z} = llvm.mlir.constant(0 : i64) : i64\n");
        self.body += &format!("  {d1} = llvm.insertvalue {p}, {d}[1] : {desc}\n");
        self.body += &format!("  {d2} = llvm.insertvalue {z}, {d1}[2] : {desc}\n");
        self.body +=
            &format!("  {r} = builtin.unrealized_conversion_cast {d2} : {desc} to {plain}\n");
        if plain == *dst_ty {
            return Ok(r);
        }
        let c = format!("%{tag}");
        self.body += &format!("  {c} = memref.cast {r} : {plain} to {dst_ty}\n");
        Ok(c)
    }

    /// If `memty` has a strided layout, move its descriptor's data pointer to its offset and
    /// return the plain memref type, keeping its memory space. Otherwise return `val` and `memty`
    /// unchanged.
    pub(crate) fn plain_memref_value(
        &mut self,
        tag: &str,
        val: String,
        memty: MemrefTy,
    ) -> Lowered<(String, MemrefTy)> {
        let plain = memty.without_layout();
        let val = self.cast_memref_value(tag, &val, &memty, &plain)?;
        Ok((val, plain))
    }

    /// Stops the program unless the view `val`, of type `ty`, has row-major strides: each stride
    /// is the product of the sizes after it. An axis of size 1 can have any stride.
    fn assert_row_major(&mut self, tag: &str, val: &str, ty: &MemrefTy) {
        let rank = ty.rank();
        let p = format!("%{tag}_rm");
        let sizes: Vec<String> = (0..rank).map(|k| format!("{p}size{k}")).collect();
        let strides: Vec<String> = (0..rank).map(|k| format!("{p}stride{k}")).collect();
        let results = [
            vec![format!("{p}base"), format!("{p}offset")],
            sizes.clone(),
            strides.clone(),
        ];
        let base_ty = MemrefTy::new(Vec::new(), ty.elem()).in_space(ty.space());
        self.body += &format!(
            "  {} = memref.extract_strided_metadata {val} : {ty} -> {base_ty}, {}\n",
            results.concat().join(", "),
            vec!["index"; 1 + 2 * rank].join(", ")
        );
        self.body += &format!("  {p}one = arith.constant 1 : index\n");
        let mut expect = format!("{p}one");
        let mut all = String::new();
        for k in (0..rank).rev() {
            let (same, single, fine) = (
                format!("{p}same{k}"),
                format!("{p}single{k}"),
                format!("{p}fine{k}"),
            );
            self.body += &format!(
                "  {same} = arith.cmpi eq, {}, {expect} : index\n  \
                 {single} = arith.cmpi eq, {}, {p}one : index\n  \
                 {fine} = arith.ori {same}, {single} : i1\n",
                strides[k], sizes[k]
            );
            all = if all.is_empty() {
                fine
            } else {
                let both = format!("{p}all{k}");
                self.body += &format!("  {both} = arith.andi {all}, {fine} : i1\n");
                both
            };
            let next = format!("{p}expect{k}");
            self.body += &format!("  {next} = arith.muli {expect}, {} : index\n", sizes[k]);
            expect = next;
        }
        self.body += &format!(
            "  cf.assert {all}, \"{}\"\n",
            crate::codegen::VIEW_NOT_IN_ONE_BLOCK
        );
    }

    // `t.clone()`: a new buffer of the source's shape and a `memref.copy` into it. The copy reads
    // the source through its own layout, so cloning a row copies that row.
    /// `t.as_ptr()`: the address of the first element, as a bare `!llvm.ptr`. The descriptor's
    /// aligned pointer plus its offset in bytes, so a row view answers with the row's start and
    /// not the buffer's. A tensor in GPU memory is an ordinary descriptor whose pointer is the
    /// device address, so the same code hands a C function what cuBLAS expects.
    pub(crate) fn op_tensor_data_ptr(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let s = ins.operand1.0 as usize;
        let src = self.names.get(s).ok_or(crate::emitter_gap!())?.clone();
        let src_mem = self
            .mem_of
            .get(s)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let rank = src_mem.rank();
        let bytes = src_mem.elem().bits().div_ceil(8);
        let base_ty =
            MemrefTy::new(Vec::new(), src_mem.elem()).in_space(self.shared_space_of(&src_mem));
        let buf = format!("%dp{idx}_b");
        let off = format!("%dp{idx}_o");
        let rest: Vec<String> = (0..2 * rank).map(|k| format!("%dp{idx}_r{k}")).collect();
        let results = [vec![buf, off.clone()], rest].concat().join(", ");
        let index_tys = vec!["index"; 1 + 2 * rank].join(", ");
        self.body += &format!(
            "  {results} = memref.extract_strided_metadata {src} : {src_mem} -> {base_ty}, {index_tys}\n"
        );
        self.body += &format!(
            "  %dp{idx}_a = memref.extract_aligned_pointer_as_index {src} : {src_mem} -> index\n"
        );
        self.body += &format!("  %dp{idx}_e = arith.constant {bytes} : index\n");
        self.body += &format!("  %dp{idx}_m = arith.muli {off}, %dp{idx}_e : index\n");
        self.body += &format!("  %dp{idx}_s = arith.addi %dp{idx}_a, %dp{idx}_m : index\n");
        self.body += &format!("  %dp{idx}_i = arith.index_cast %dp{idx}_s : index to i64\n");
        let n = format!("%v{idx}");
        self.body += &format!("  {n} = llvm.inttoptr %dp{idx}_i : i64 to !llvm.ptr\n");
        self.names[idx] = n;
        self.ptr_of[idx] = true;
        Ok(())
    }

    // `vx.drop`: convert-vx-to-standard frees the buffer when it is on the heap.
    pub(crate) fn op_tensor_drop(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let r = ins.operand1.0 as usize;
        // A small elementwise result held in a vector register has no buffer.
        if self.vec_of.get(r).cloned().flatten().is_some() {
            return Ok(());
        }
        let name = self.names.get(r).ok_or(crate::emitter_gap!())?.clone();
        let ty = self
            .mem_of
            .get(r)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let unless = if ins.imm & crate::bytecode::TENSOR_DROP_FLAG != 0 {
            let moved = self
                .names
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?;
            format!(" unless {moved}")
        } else {
            String::new()
        };
        let placed = ins.imm >> crate::bytecode::TENSOR_DROP_PLACED_SHIFT;
        let field = match super::super::placed_device(placed, self.ctx) {
            _ if ins.imm & crate::bytecode::TENSOR_DROP_FIELD == 0 => String::new(),
            Some(device) => format!(" {{field, placed = {device} : i32}}"),
            None => " {field}".to_string(),
        };
        self.body += &format!("  vx.drop {name}{unless}{field} : {ty}\n");
        Ok(())
    }

    pub(crate) fn op_tensor_clone(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let s = ins.operand1.0 as usize;
        let src = self.names.get(s).ok_or(crate::emitter_gap!())?.clone();
        let src_mem = self
            .mem_of
            .get(s)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let n = match self.nrvo_slot(idx, &memty) {
            Some(slot) => slot,
            None => {
                let mut sizes = Vec::new();
                for (k, d) in shape.iter().enumerate() {
                    if d == DYN_DIM {
                        let c = format!("%tcl{idx}_c{k}");
                        let v = format!("%tcl{idx}_d{k}");
                        self.body += &format!("  {c} = arith.constant {k} : index\n");
                        self.body += &format!("  {v} = memref.dim {src}, {c} : {src_mem}\n");
                        sizes.push(v);
                    }
                }
                let n = format!("%v{idx}");
                self.body += &format!("  {n} = memref.alloc({}) : {memty}\n", sizes.join(", "));
                n
            }
        };
        self.body += &format!("  memref.copy {src}, {n} : {src_mem} to {memty}\n");
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }

    // Allocate a tensor buffer (`Tensor<T>([..])`): a static `memref` of the shape recovered
    // from the side table by GID. Its register is tracked in `mem_of` for later index/store.
    pub(crate) fn op_tensor_alloc(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self.ctx.tensors.get(&gid).ok_or(crate::emitter_gap!())?;
        let memty = tensor_memref_ty(elem, shape).ok_or(crate::emitter_gap!())?;
        // This is the buffer the function returns, and the caller already allocated it: build in
        // place and allocate nothing. Named return value optimization, the same move C++ and Rust
        // make. `op_ret` then returns without copying, because the value already *is* the slot.
        if let Some(slot) = self.nrvo_slot(idx, &memty) {
            self.names[idx] = slot;
            self.mem_of[idx] = Some(memty);
            return Ok(());
        }
        let n = format!("%v{idx}");
        // A `?` dimension's extent is the `Arg` before this instruction, one per `?` in order:
        // `memref.alloc(%d0, %d1)` takes them as indices.
        let dyn_count = shape.iter().filter(|d| *d == DYN_DIM).count();
        if self.pending_args.len() < dyn_count {
            return Err(crate::emitter_gap!());
        }
        let extents = self
            .pending_args
            .split_off(self.pending_args.len() - dyn_count);
        let mut sizes = Vec::with_capacity(dyn_count);
        for (k, r) in extents.iter().enumerate() {
            let v = self
                .names
                .get(*r as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            let ve = self.elem_at(*r).ok_or(crate::emitter_gap!())?;
            let vt = mlir_scalar(&ve).ok_or(crate::emitter_gap!())?;
            let cast = crate::mlir_ty::index_cast_op(&ve);
            let ix = format!("%tai{idx}_{k}");
            self.body += &format!("  {ix} = {cast} {v} : {vt} to index\n");
            sizes.push(ix);
        }
        let sizes = sizes.join(", ");
        // `operand2` may carry a memory-space dispatch id from the placement in the type (Vx#379
        // stage B). A `scope: sm` space becomes a space-3 ALLOCA: on the host that is a
        // stack slot like any other, and in the device clone materializeGpuKernels turns
        // a static space-3 alloca into `.shared` storage -- the machinery #352 built.
        // Any other space stays a plain allocation; the annotation was advisory.
        let sm = ins.operand2.0 != 0
            && self
                .ctx
                .subspaces
                .get(&(ins.operand2.0 as u64))
                .and_then(|s| s.scope.as_deref())
                == Some("sm");
        let thread = ins.operand2.0 != 0
            && self
                .ctx
                .subspaces
                .get(&(ins.operand2.0 as u64))
                .and_then(|s| s.scope.as_deref())
                == Some("thread");
        // A `scope: thread` tensor is a stack slot, and every index into it is a constant (E6033),
        // so LLVM keeps its elements in registers.
        if thread && dyn_count == 0 {
            self.emit_slot(&format!(
                "  {n} = memref.alloca() {{alignment = 16 : i64, vx.registers}} : {memty}\n"
            ));
            self.names[idx] = n;
            self.mem_of[idx] = Some(memty);
            return Ok(());
        }
        if sm {
            // Shared storage is packed by the driver from static sizes; a run-time one has none.
            if dyn_count > 0 {
                return Err(Decline::TypeNotModelled {
                    what: "a tile of run-time size in shared memory",
                });
            }
            let smty = memty.in_space(Some(self.shared_addrspace()));
            // alignment 16, explicitly. The alloca becomes a `.shared` global under
            // convert-gpu-to-nvvm, and the DRIVER packs those globals by their declared
            // alignment -- an unannotated 4-byte-aligned f32 array landed at offset
            // 0x204, and LLVM's loop vectorizer (which assumes natural vector alignment
            // when it widens a serial walk over the tile) issued a 16-byte
            // `ld.shared.v4` into it: "misaligned address", device-fatal, found by
            // compute-sanitizer on the block-per-row softmax (Vx#379 R3).
            // Entry block: a tensor declared inside a loop would otherwise take a
            // fresh stack slot per iteration and never give one back.
            // At least 16, the `alignment:` of the space, and the `aligned(N)` of the type.
            let align = self
                .ctx
                .subspaces
                .get(&(ins.operand2.0 as u64))
                .and_then(|s| s.alignment)
                .unwrap_or(0)
                .max(ins.operand1.0 as u64)
                .max(16);
            self.emit_slot(&format!(
                "  {n} = memref.alloca() {{alignment = {align} : i64}} : {smty}\n"
            ));
            self.names[idx] = n;
            self.mem_of[idx] = Some(smty);
        } else {
            // A tensor placed on a device is allocated there. One that is filled is filled on
            // the host and copied there, since the host cannot write the device's memory.
            match super::super::placed_device(ins.operand2.0 as u64, self.ctx) {
                Some(device) if !self.filled.contains(&idx) => {
                    self.body += &format!(
                        "  {n} = vx.alloc({sizes}) {{target_topology = {device} : i32}} : {memty}\n"
                    );
                }
                device => {
                    if let Some(device) = device {
                        self.copy_after_fill.insert(idx, device);
                    }
                    self.body += &format!("  {n} = memref.alloc({sizes}) : {memty}\n");
                }
            }
            self.names[idx] = n;
            self.mem_of[idx] = Some(memty);
        }
        Ok(())
    }

    /// After the fill of a tensor placed on a device: copy it there, and let the copy stand for it.
    fn copy_filled_to_device(&mut self, reg: usize, memty: &MemrefTy) {
        let Some(device) = self.copy_after_fill.remove(&reg) else {
            return;
        };
        let host = self.names[reg].clone();
        let placed = format!("{host}_placed");
        self.body += &format!(
            "  {placed} = \"vx.transfer\"({host}) <{{target_topology = {device} : i32}}> : ({memty}) -> {memty}\n"
        );
        self.names[reg] = placed;
    }

    /// A rank-1 or rank-2 view over memory the caller owns (`tensor_view_1d(ptr, len)`,
    /// `tensor_view_2d(ptr, rows, cols)`): the memref descriptor built by hand over `operand1`'s
    /// pointer -- both pointers at the storage, a zero offset, the extents as sizes, row-major
    /// strides -- and cast into memref-typed IR the way
    /// the memref-to-LLVM conversion materializes one. A `?` extent is the `Arg` before this
    /// instruction; a static one is the type's. Nothing here checks the extents against the
    /// memory: that is the caller's claim, which is why the surface form needs `unsafe`.
    // The result tensor of a view-producing op, and the source's name, memref type and static
    // sizes. A strided source, such as a row, first becomes a plain memref that starts at it,
    // unless `keep_layout`: an op that copies through the source's strides takes it as it is.
    fn view_operands(
        &mut self,
        idx: usize,
        ins: &HirInstruction,
        keep_layout: bool,
    ) -> Lowered<ViewSource> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let s = ins.operand1.0 as usize;
        let src = self.names.get(s).ok_or(crate::emitter_gap!())?.clone();
        let src_mem = self
            .mem_of
            .get(s)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let (src, src_mem) = if keep_layout {
            (src, src_mem)
        } else {
            self.plain_memref_value(&format!("vs{idx}"), src, src_mem)?
        };
        // The static extents before the first one known only at run time.
        let sizes: Vec<i64> = src_mem.dims().iter().map_while(|d| *d).collect();
        Ok(ViewSource {
            elem,
            shape,
            src,
            src_mem,
            src_sizes: sizes,
        })
    }

    // `TensorReshape`: the source buffer reinterpreted with the result's sizes and contiguous
    // strides, the way the oracle lowers `reshape`.
    pub(crate) fn op_tensor_reshape(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        if ins.imm == crate::bytecode::TENSOR_RESHAPE_BROADCAST {
            return self.op_tensor_broadcast(idx, ins);
        }
        let ViewSource {
            elem,
            shape,
            src,
            src_mem,
            ..
        } = self.view_operands(idx, ins, false)?;
        let sizes: Vec<i64> = shape
            .iter()
            .map(|d| d.parse().map_err(|_| crate::emitter_gap!()))
            .collect::<Lowered<_>>()?;
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {n} = memref.reinterpret_cast {src} to offset: [0], sizes: [{}], strides: [{}] : {src_mem} to {memty}\n",
            i64_list(&sizes),
            i64_list(&contiguous_strides(&sizes))
        );
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        self.mark_view(idx, ins.operand1.0 as usize, Some(0));
        Ok(())
    }

    /// `t.broadcast(shape)`: a view of the source with the result's sizes. The source's own
    /// strides come from its descriptor, so a row works too. An axis that repeats gets a stride
    /// of 0, so the view copies nothing. The extents line up from the right. A run-time extent of
    /// the source must be 1 or the new extent, or the program stops.
    fn op_tensor_broadcast(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let s = ins.operand1.0 as usize;
        let src = self.names.get(s).ok_or(crate::emitter_gap!())?.clone();
        let src_mem = self
            .mem_of
            .get(s)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let new_sizes: Vec<i64> = shape
            .iter()
            .map(|d| d.parse().map_err(|_| crate::emitter_gap!()))
            .collect::<Lowered<_>>()?;
        let rank = src_mem.rank();
        let skipped = new_sizes
            .len()
            .checked_sub(rank)
            .ok_or(crate::emitter_gap!())?;
        let el = ScalarTy::of(&elem).ok_or(crate::emitter_gap!())?;
        let base_ty = MemrefTy::new(Vec::new(), el).in_space(src_mem.space());
        let p = format!("%bc{idx}");
        let sizes: Vec<String> = (0..rank).map(|k| format!("{p}size{k}")).collect();
        let strides: Vec<String> = (0..rank).map(|k| format!("{p}stride{k}")).collect();
        let mut results = vec![format!("{p}base"), format!("{p}offset")];
        results.extend(sizes.iter().cloned());
        results.extend(strides.iter().cloned());
        let types = vec!["index"; 1 + 2 * rank].join(", ");
        self.body += &format!(
            "  {} = memref.extract_strided_metadata {src} : {src_mem} -> {base_ty}, {types}\n",
            results.join(", ")
        );
        self.body += &format!("  {p}zero = arith.constant 0 : index\n");
        let mut new_strides = Vec::new();
        for (j, &new) in new_sizes.iter().enumerate() {
            let Some(k) = j.checked_sub(skipped) else {
                new_strides.push(format!("{p}zero"));
                continue;
            };
            match src_mem.dims()[k] {
                Some(1) if new != 1 => new_strides.push(format!("{p}zero")),
                Some(_) => new_strides.push(strides[k].clone()),
                None => {
                    let (one, fits, ok, stride) = (
                        format!("{p}one{k}"),
                        format!("{p}fits{k}"),
                        format!("{p}ok{k}"),
                        format!("{p}repeat{k}"),
                    );
                    self.body += &format!(
                        "  {p}c1_{k} = arith.constant 1 : index\n  \
                         {p}new{k} = arith.constant {new} : index\n  \
                         {one} = arith.cmpi eq, {}, {p}c1_{k} : index\n  \
                         {fits} = arith.cmpi eq, {}, {p}new{k} : index\n  \
                         {ok} = arith.ori {one}, {fits} : i1\n  \
                         cf.assert {ok}, \"broadcast: an extent of the tensor is neither 1 nor \
                         the extent of the new shape\"\n  \
                         {stride} = arith.select {one}, {p}zero, {} : index\n",
                        sizes[k], sizes[k], strides[k]
                    );
                    new_strides.push(stride);
                }
            }
        }
        let memty = MemrefTy::new(new_sizes.iter().copied().map(Some).collect(), el)
            .strided(vec![None; new_sizes.len()], None)
            .in_space(src_mem.space());
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {n} = memref.reinterpret_cast {p}base to offset: [{p}offset], sizes: [{}], \
             strides: [{}] : {base_ty} to {memty}\n",
            i64_list(&new_sizes),
            new_strides.join(", ")
        );
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        self.mark_view(idx, ins.operand1.0 as usize, Some(0));
        Ok(())
    }

    // `TensorTranspose`: a strided view with the axes permuted, copied into a fresh contiguous
    // buffer of the result shape, the way the oracle lowers `transpose`.
    pub(crate) fn op_tensor_transpose(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let ViewSource {
            elem,
            shape,
            src,
            src_mem,
            src_sizes,
        } = self.view_operands(idx, ins, false)?;
        let rank = shape.len();
        if src_sizes.len() != rank {
            return Err(crate::emitter_gap!());
        }
        let src_strides = contiguous_strides(&src_sizes);
        let perm: Vec<usize> = (0..rank)
            .map(|i| ((ins.imm >> (4 * i)) & 0xF) as usize)
            .collect();
        if perm.iter().any(|&p| p >= rank) {
            return Err(crate::emitter_gap!());
        }
        let view_sizes: Vec<i64> = perm.iter().map(|&p| src_sizes[p]).collect();
        let view_strides: Vec<i64> = perm.iter().map(|&p| src_strides[p]).collect();
        let el = ScalarTy::of(&elem).ok_or(crate::emitter_gap!())?;
        let view_ty = MemrefTy::new(view_sizes.iter().copied().map(Some).collect(), el)
            .strided(view_strides.iter().copied().map(Some).collect(), Some(0));
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let v = format!("%tvw{idx}");
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {v} = memref.reinterpret_cast {src} to offset: [0], sizes: [{}], strides: [{}] : {src_mem} to {view_ty}\n",
            i64_list(&view_sizes),
            i64_list(&view_strides)
        );
        // A returned transpose copies out of the permuted view into the caller's buffer, which is
        // the one copy this op always needed -- it just no longer needs a buffer to make it into.
        let n = match self.nrvo_slot(idx, &memty) {
            Some(slot) => slot,
            None => {
                self.body += &format!("  {n} = memref.alloc() : {memty}\n");
                n
            }
        };
        self.body += &format!("  memref.copy {v}, {n} : {view_ty} to {memty}\n");
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }

    // `TensorPad`: a fresh buffer of the result shape filled with zeros, with the source copied
    // into it, the way the oracle lowers a `PadMode::Pad` reshape and `pad`.
    pub(crate) fn op_tensor_pad(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        // Each axis: the copy reads the source through its own strides. Flat: the source is read
        // as one block.
        let each_axis = ins.imm & crate::bytecode::TENSOR_PAD_EACH_AXIS != 0;
        let ViewSource {
            elem,
            shape,
            src,
            src_mem,
            src_sizes,
        } = self.view_operands(idx, ins, each_axis)?;
        let n: i64 = src_sizes.iter().product();
        let el = ScalarTy::of(&elem).ok_or(crate::emitter_gap!())?;
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let dst = match self.nrvo_slot(idx, &memty) {
            Some(slot) => slot,
            None => {
                let d = format!("%v{idx}");
                self.body += &format!("  {d} = memref.alloc() : {memty}\n");
                d
            }
        };
        let zero = if el.is_float() { "0.0" } else { "0" };
        // The copy goes from `from` to `to`. Flat: both seen as `n` elements in a row. Each
        // axis: the source as it is, into a view of the new buffer with the source's sizes and
        // the new buffer's strides.
        let (from, from_ty, to, to_ty) = if each_axis {
            let tgt_sizes: Vec<i64> = shape
                .iter()
                .map(|d| d.parse().map_err(|_| crate::emitter_gap!()))
                .collect::<Lowered<_>>()?;
            if tgt_sizes.len() != src_sizes.len() {
                return Err(crate::emitter_gap!());
            }
            let strides = contiguous_strides(&tgt_sizes);
            let corner_ty = MemrefTy::new(src_sizes.iter().copied().map(Some).collect(), el)
                .strided(strides.iter().copied().map(Some).collect(), Some(0));
            self.body += &format!(
                "  %tpd{idx} = memref.reinterpret_cast {dst} to offset: [0], sizes: [{}], strides: [{}] : {memty} to {corner_ty}\n",
                i64_list(&src_sizes),
                i64_list(&strides)
            );
            (src, src_mem, format!("%tpd{idx}"), corner_ty)
        } else {
            let flat_ty = MemrefTy::new(vec![Some(n)], el);
            self.body += &format!(
                "  %tps{idx} = memref.reinterpret_cast {src} to offset: [0], sizes: [{n}], strides: [1] : {src_mem} to {flat_ty}\n"
            );
            self.body += &format!(
                "  %tpd{idx} = memref.reinterpret_cast {dst} to offset: [0], sizes: [{n}], strides: [1] : {memty} to {flat_ty}\n"
            );
            (
                format!("%tps{idx}"),
                flat_ty.clone(),
                format!("%tpd{idx}"),
                flat_ty,
            )
        };
        self.body += &format!("  %z{idx} = arith.constant {zero} : {el}\n");
        self.body += &format!("  linalg.fill ins(%z{idx} : {el}) outs({dst} : {memty})\n");
        self.body += &format!("  memref.copy {from}, {to} : {from_ty} to {to_ty}\n");
        self.names[idx] = dst;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }

    // `TensorMap`: a fresh buffer of the source's shape and the function's result type, each
    // element the closure adapter or the named function applied to the source's, as a
    // `linalg.generic` over the two, the way the oracle lowers `map`. A `?` extent is read off
    // the source.
    pub(crate) fn op_tensor_map(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let el = mlir_scalar(&elem).ok_or(crate::emitter_gap!())?;
        let s = ins.operand1.0 as usize;
        let src = self.names.get(s).ok_or(crate::emitter_gap!())?.clone();
        let src_mem = self
            .mem_of
            .get(s)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let env = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let callee_gid = *self
            .types
            .get(ins.imm as usize)
            .ok_or(crate::emitter_gap!())?;
        let callee = self
            .ctx
            .callees
            .get(&callee_gid)
            .ok_or(crate::emitter_gap!())?;
        let sig = self
            .ctx
            .func_sigs
            .get(&callee_gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let name = callee.name.clone();
        let mut sizes: Vec<String> = Vec::new();
        for (k, d) in shape.iter().enumerate() {
            if d == DYN_DIM {
                let c = format!("%tmc{idx}_{k}");
                let sz = format!("%tms{idx}_{k}");
                self.body += &format!("  {c} = arith.constant {k} : index\n");
                self.body += &format!("  {sz} = memref.dim {src}, {c} : {src_mem}\n");
                sizes.push(sz);
            }
        }
        // A returned map writes its elements straight into the caller's buffer.
        let n = match self.nrvo_slot(idx, &memty) {
            Some(slot) => slot,
            None => {
                let n = format!("%v{idx}");
                self.body += &format!("  {n} = memref.alloc({}) : {memty}\n", sizes.join(", "));
                n
            }
        };
        let dims: Vec<String> = (0..shape.len()).map(|i| format!("d{i}")).collect();
        let map = format!("affine_map<({0}) -> ({0})>", dims.join(", "));
        let iters: Vec<&str> = shape.iter().map(|_| "\"parallel\"").collect();
        self.body += &format!(
            "  linalg.generic {{indexing_maps = [{map}, {map}], iterator_types = [{}]}} ins({src} : {src_mem}) outs({n} : {memty}) {{\n",
            iters.join(", ")
        );
        // The closure takes an element of the source and returns one of the result. A closure's
        // adapter takes its environment first. A named function takes the element alone.
        let in_el = src_mem.elem().to_string();
        let call_args = if sig.params.len() == 1 {
            format!("%tmi{idx}")
        } else {
            format!("{env}, %tmi{idx}")
        };
        self.body += &format!("  ^bb0(%tmi{idx}: {in_el}, %tmo{idx}: {el}):\n");
        self.body += &format!(
            "    %tmr{idx} = func.call {}({call_args}) : {sig}\n",
            sym_ref(&name)
        );
        self.body += &format!("    linalg.yield %tmr{idx} : {el}\n  }}\n");
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }

    // `TensorCast`: a fresh buffer of the source's shape, each element of the source cast to the
    // result's element type, as a `linalg.generic`. A `?` extent is read off the source.
    pub(crate) fn op_tensor_cast(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let dst = mlir_scalar(&elem).ok_or(crate::emitter_gap!())?;
        let s = ins.operand1.0 as usize;
        // A slice value from an elementwise operation is a vector, not a buffer.
        if let Some(src_vec) = self.vec_of.get(s).cloned().flatten() {
            return self.cast_vector(idx, ins, &elem, &src_vec);
        }
        let src = self.names.get(s).ok_or(crate::emitter_gap!())?.clone();
        let src_mem = self
            .mem_of
            .get(s)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        // The sign of an integer element, which its memref does not keep, comes from the type
        // of the instruction that made the operand.
        let src_ty = self
            .reg_type
            .get(s)
            .copied()
            .flatten()
            .and_then(|gid| self.ctx.tensors.get(&gid))
            .map(|(e, _)| e.clone())
            .or_else(|| Some(src_mem.elem().element()).filter(|e| e.is_float()))
            .filter(|e| !e.is_narrow_float() && !elem.is_narrow_float())
            .ok_or(crate::emitter_gap!())?;
        let src_el = mlir_scalar(&src_ty).ok_or(crate::emitter_gap!())?;
        let mut sizes: Vec<String> = Vec::new();
        for (k, d) in shape.iter().enumerate() {
            if d == DYN_DIM {
                let c = format!("%tcc{idx}_{k}");
                let sz = format!("%tcs{idx}_{k}");
                self.body += &format!("  {c} = arith.constant {k} : index\n");
                self.body += &format!("  {sz} = memref.dim {src}, {c} : {src_mem}\n");
                sizes.push(sz);
            }
        }
        let n = match self.nrvo_slot(idx, &memty) {
            Some(slot) => slot,
            None => {
                let n = format!("%v{idx}");
                self.body += &format!("  {n} = memref.alloc({}) : {memty}\n", sizes.join(", "));
                n
            }
        };
        let dims: Vec<String> = (0..shape.len()).map(|i| format!("d{i}")).collect();
        let map = format!("affine_map<({0}) -> ({0})>", dims.join(", "));
        let iters: Vec<&str> = shape.iter().map(|_| "\"parallel\"").collect();
        self.body += &format!(
            "  linalg.generic {{indexing_maps = [{map}, {map}], iterator_types = [{}]}} ins({src} : {src_mem}) outs({n} : {memty}) {{\n",
            iters.join(", ")
        );
        let i = format!("%tci{idx}");
        self.body += &format!("  ^bb0({i}: {src_el}, %tco{idx}: {dst}):\n");
        // Each element converts as one number does.
        let out = element_cast_text(&mut self.body, &format!("%tcx{idx}"), &i, &src_ty, &elem)?;
        self.body += &format!("    linalg.yield {out} : {dst}\n  }}\n");
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        Ok(())
    }

    // `TensorReduce`: every element combined with the closure adapter into one scalar, starting
    // from the preceding `Arg`. The accumulator is a rank-0 buffer the `linalg.generic` reduces
    // into. `vx.reassoc` marks it for `vx-reorderable-reductions`, which lets the closure's
    // arithmetic happen in any order, as `reduce` allows.
    pub(crate) fn op_tensor_reduce(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let result_gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let elem = elem_of_gid(result_gid).ok_or(crate::emitter_gap!())?;
        let el = mlir_scalar(&elem).ok_or(crate::emitter_gap!())?;
        let init_reg = self.pending_args.pop().ok_or(crate::emitter_gap!())?;
        let init = self
            .names
            .get(init_reg as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let s = ins.operand1.0 as usize;
        let src = self.names.get(s).ok_or(crate::emitter_gap!())?.clone();
        let src_mem = self
            .mem_of
            .get(s)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let rank = src_mem.rank();
        let env = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let callee_gid = *self
            .types
            .get(ins.imm as usize)
            .ok_or(crate::emitter_gap!())?;
        let callee = self
            .ctx
            .callees
            .get(&callee_gid)
            .ok_or(crate::emitter_gap!())?;
        let sig = self
            .ctx
            .func_sigs
            .get(&callee_gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let name = callee.name.clone();
        let acc = format!("%tra{idx}");
        self.body += &format!("  {acc} = memref.alloca() : memref<{el}>\n");
        self.body += &format!("  memref.store {init}, {acc}[] : memref<{el}>\n");
        let dims: Vec<String> = (0..rank).map(|i| format!("d{i}")).collect();
        let in_map = format!("affine_map<({0}) -> ({0})>", dims.join(", "));
        let out_map = format!("affine_map<({}) -> ()>", dims.join(", "));
        let iters: Vec<&str> = (0..rank).map(|_| "\"reduction\"").collect();
        self.body += &format!(
            "  linalg.generic {{indexing_maps = [{in_map}, {out_map}], iterator_types = [{}]}} ins({src} : {src_mem}) outs({acc} : memref<{el}>) attrs = {{vx.reassoc}} {{\n",
            iters.join(", ")
        );
        self.body += &format!("  ^bb0(%tri{idx}: {el}, %tro{idx}: {el}):\n");
        self.body += &format!(
            "    %trr{idx} = func.call {}({env}, %tro{idx}, %tri{idx}) : {sig}\n",
            sym_ref(&name)
        );
        self.body += &format!("    linalg.yield %trr{idx} : {el}\n  }}\n");
        let n = format!("%v{idx}");
        self.body += &format!("  {n} = memref.load {acc}[] : memref<{el}>\n");
        self.names[idx] = n;
        self.etypes[idx] = Some(elem);
        Ok(())
    }

    pub(crate) fn op_tensor_view(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&gid)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let rank = shape.len();
        if rank != 1 && rank != 2 {
            return Err(crate::emitter_gap!());
        }
        let memty = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        let p = ins.operand1.0 as usize;
        if !self.ptr_of.get(p).copied().unwrap_or(false) {
            return Err(crate::emitter_gap!());
        }
        let ptr = self.names.get(p).ok_or(crate::emitter_gap!())?.clone();
        let dyn_count = shape.iter().filter(|d| *d == DYN_DIM).count();
        if self.pending_args.len() < dyn_count {
            return Err(crate::emitter_gap!());
        }
        let extents = self
            .pending_args
            .split_off(self.pending_args.len() - dyn_count);
        let mut ext = extents.into_iter();
        let mut dims_i64: Vec<String> = Vec::with_capacity(rank);
        for (k, d) in shape.iter().enumerate() {
            let v = format!("%tv{idx}_{k}");
            if d == DYN_DIM {
                let r = ext.next().ok_or(crate::emitter_gap!())?;
                let a = self
                    .names
                    .get(r as usize)
                    .ok_or(crate::emitter_gap!())?
                    .clone();
                let at = ScalarTy::of(&self.elem_at(r).ok_or(crate::emitter_gap!())?)
                    .ok_or(crate::emitter_gap!())?;
                if at == ScalarTy::Int(64) {
                    dims_i64.push(a);
                    continue;
                }
                self.body += &format!("  {v} = arith.extsi {a} : {at} to i64\n");
            } else {
                self.body += &format!("  {v} = arith.constant {d} : i64\n");
            }
            dims_i64.push(v);
        }
        let zero = format!("%tvz{idx}");
        let one = format!("%tvo{idx}");
        self.body += &format!("  {zero} = arith.constant 0 : i64\n");
        self.body += &format!("  {one} = arith.constant 1 : i64\n");
        let dty =
            format!("!llvm.struct<(ptr, ptr, i64, array<{rank} x i64>, array<{rank} x i64>)>");
        let mut d = format!("%tvd{idx}_0");
        self.body += &format!("  {d} = llvm.mlir.undef : {dty}\n");
        // Fields in order: allocated, aligned, offset, sizes, strides. Row-major, so a row
        // stride is the column count and the last stride 1.
        let fields: Vec<(&str, &str)> = if rank == 1 {
            vec![
                (&ptr, "0"),
                (&ptr, "1"),
                (&zero, "2"),
                (&dims_i64[0], "3, 0"),
                (&one, "4, 0"),
            ]
        } else {
            vec![
                (&ptr, "0"),
                (&ptr, "1"),
                (&zero, "2"),
                (&dims_i64[0], "3, 0"),
                (&dims_i64[1], "3, 1"),
                (&dims_i64[1], "4, 0"),
                (&one, "4, 1"),
            ]
        };
        for (k, (val, pos)) in fields.iter().enumerate() {
            let nd = format!("%tvd{idx}_{}", k + 1);
            self.body += &format!("  {nd} = llvm.insertvalue {val}, {d}[{pos}] : {dty}\n");
            d = nd;
        }
        let n = format!("%v{idx}");
        self.body +=
            &format!("  {n} = builtin.unrealized_conversion_cast {d} : {dty} to {memty}\n");
        self.names[idx] = n;
        self.mem_of[idx] = Some(memty);
        // A pointer gives only the alignment of its element.
        self.off_grid[idx] = true;
        Ok(())
    }

    /// Zero a freshly allocated tensor (`Tensor<T, [..]>::new()`): `linalg.fill` with a zero of
    /// the element type, which is the fill `MatmulInto` already emits before it accumulates.
    ///
    /// Integer elements are spelled with an integer zero rather than declined -- `linalg.fill`
    /// writes the value it is given, so there is no integer semantics to improvise here, unlike
    /// the multiply-accumulate `MatmulInto` guards against.
    pub(crate) fn op_tensor_zero(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let t = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let et = memty.elem();
        let zero = if et.is_float() { "0.0" } else { "0" };
        self.body += &format!("  %z{idx} = arith.constant {zero} : {et}\n");
        self.body += &format!("  linalg.fill ins(%z{idx} : {et}) outs({t} : {memty})\n");
        self.copy_filled_to_device(ins.operand1.0 as usize, &memty);
        Ok(())
    }

    /// Fill a freshly allocated tensor with a value (`Tensor<T, [..]>::fill(v)`): `linalg.fill`
    /// with the value the source wrote, where `TensorZero` supplies a zero of its own.
    pub(crate) fn op_tensor_fill(&mut self, _idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let t = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let et = memty.elem();
        let v = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        self.body += &format!("  linalg.fill ins({v} : {et}) outs({t} : {memty})\n");
        self.copy_filled_to_device(ins.operand1.0 as usize, &memty);
        Ok(())
    }

    // The runtime extent of one dimension: `memref.dim %t, %k` (`t.shape[k]`). The index
    // operand arrives as a scalar and is cast to `index`; the result is cast back to `i32`,
    // the type the checker gives the expression.
    pub(crate) fn op_tensor_dim(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let t = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let k = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let ke = self.elem_at(ins.operand2.0).ok_or(crate::emitter_gap!())?;
        let kt = mlir_scalar(&ke).ok_or(crate::emitter_gap!())?;
        let kcast = crate::mlir_ty::index_cast_op(&ke);
        let ki = format!("%tdi{idx}");
        let d = format!("%tdd{idx}");
        let n = format!("%v{idx}");
        self.body += &format!("  {ki} = {kcast} {k} : {kt} to index\n");
        self.body += &format!("  {d} = memref.dim {t}, {ki} : {memty}\n");
        self.body += &format!("  {n} = arith.index_cast {d} : index to i32\n");
        self.names[idx] = n;
        self.etypes[idx] = Some(ElementType::I32);
        Ok(())
    }

    // Read a rank-0 tensor's element: `memref.load %t[]`. Only rank-0 bases emit this
    // (flatten's `read_rank0`); anything shaped is a wrong stream and declines.
    pub(crate) fn op_tensor_load(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let src = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let memty = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        if memty.rank() != 0 {
            return Err(crate::emitter_gap!());
        }
        let e = elem_of_gid(
            *self
                .types
                .get(ins.type_idx.0 as usize)
                .ok_or(crate::emitter_gap!())?,
        )
        .ok_or(crate::emitter_gap!())?;
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {n} = memref.load {src}[] : {memty}
"
        );
        self.names[idx] = n;
        self.etypes[idx] = Some(e);
        Ok(())
    }

    // Index a tensor along its outermost dimension. `operand1` is the base tensor (memref),
    // `operand2` the index (`arith.index_cast` to `index`). A scalar-element result
    // (`type_idx` is a scalar GID) is a value read (`imm = 0` → `memref.load`) or an element
    // *place* (`imm = 1` → recorded for the following `TensorStore`). A sub-view result (a
    // tensor GID) rank-reduces the base to a row via `memref.reinterpret_cast` (contiguous
    // base only; a further sub-view of a strided row is deferred).
    /// `&t[i]`: the element's address. A rank-1 memref puts element `i` at
    /// `aligned + (offset + i * stride) * size`, which covers a strided row as well.
    pub(crate) fn op_tensor_element_address(
        &mut self,
        idx: usize,
        ins: &HirInstruction,
    ) -> Lowered<()> {
        let (base, ic, memty, _) = self
            .place_of
            .get(ins.operand1.0 as usize)
            .cloned()
            .flatten()
            .ok_or(crate::emitter_gap!())?;
        let et = memty.elem();
        let bytes = match et {
            ScalarTy::Int(1 | 8) => 1,
            ScalarTy::Int(16) | ScalarTy::F16 | ScalarTy::BF16 => 2,
            ScalarTy::Int(32) | ScalarTy::F32 => 4,
            ScalarTy::Int(64) | ScalarTy::F64 => 8,
            _ => return Err(crate::emitter_gap!()),
        };
        let aligned = format!("%ea{idx}");
        let meta = format!("%em{idx}");
        let scaled = format!("%es{idx}");
        let at = format!("%eo{idx}");
        let size = format!("%ez{idx}");
        let byte_offset = format!("%eb{idx}");
        let address = format!("%ed{idx}");
        let as_int = format!("%ei{idx}");
        let n = format!("%v{idx}");
        self.body += &format!(
            "  {aligned} = memref.extract_aligned_pointer_as_index {base} : {memty} -> index\n"
        );
        self.body += &format!(
            "  {meta}:4 = memref.extract_strided_metadata {base} : {memty} -> {}, index, index, index\n",
            MemrefTy::new(Vec::new(), et)
        );
        self.body += &format!("  {scaled} = arith.muli {ic}, {meta}#3 : index\n");
        self.body += &format!("  {at} = arith.addi {meta}#1, {scaled} : index\n");
        self.body += &format!("  {size} = arith.constant {bytes} : index\n");
        self.body += &format!("  {byte_offset} = arith.muli {at}, {size} : index\n");
        self.body += &format!("  {address} = arith.addi {aligned}, {byte_offset} : index\n");
        self.body += &format!("  {as_int} = arith.index_cast {address} : index to i64\n");
        self.body += &format!("  {n} = llvm.inttoptr {as_int} : i64 to !llvm.ptr\n");
        self.names[idx] = n;
        self.ptr_of[idx] = true;
        Ok(())
    }

    pub(crate) fn op_tensor_index(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let result_gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let base = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // A rank-1 elementwise result is a vector value, not a buffer: read an element
        // straight out of it. There is nothing to store into.
        if let (Some(Some(vecty)), Some(e), false) = (
            self.vec_of.get(ins.operand1.0 as usize).cloned(),
            elem_of_gid(result_gid),
            ins.imm & 1 == 1,
        ) {
            let ie = self.elem_at(ins.operand2.0).ok_or(crate::emitter_gap!())?;
            let imt = mlir_scalar(&ie).ok_or(crate::emitter_gap!())?;
            let icast = crate::mlir_ty::index_cast_op(&ie);
            let et = mlir_scalar(&e).ok_or(crate::emitter_gap!())?;
            let iname = self
                .names
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            let ic = format!("%ic{idx}");
            let n = format!("%v{idx}");
            self.body += &format!("  {ic} = {icast} {iname} : {imt} to index\n");
            self.body += &format!("  {n} = vector.extract {base}[{ic}] : {et} from {vecty}\n");
            self.names[idx] = n;
            self.etypes[idx] = Some(e);
            return Ok(());
        }
        let base_memty = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let ie = self.elem_at(ins.operand2.0).ok_or(crate::emitter_gap!())?;
        let imt = mlir_scalar(&ie).ok_or(crate::emitter_gap!())?;
        let icast = crate::mlir_ty::index_cast_op(&ie);
        let iname = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let ic = format!("%ic{idx}");
        self.body += &format!("  {ic} = {icast} {iname} : {imt} to index\n");

        let checked =
            self.ctx.bounds_checks && ins.imm & crate::bytecode::TENSOR_BOUNDS_CHECKED != 0;
        if let Some(e) = elem_of_gid(result_gid) {
            // Scalar element: a value read or a store place (works on a contiguous or a
            // strided-row base — `memref.load`/`store` handle both).
            if ins.imm & 1 == 1 {
                self.place_of[idx] = Some((base, ic, base_memty, checked));
            } else {
                let n = format!("%v{idx}");
                let mut attrs = lane_own_attrs(ins.imm);
                if checked {
                    attrs.push("vx.bounds_checked".to_string());
                }
                let attrs = if attrs.is_empty() {
                    String::new()
                } else {
                    format!(" {{{}}}", attrs.join(", "))
                };
                self.body += &format!("  {n} = memref.load {base}[{ic}]{attrs} : {base_memty}\n");
                self.names[idx] = n;
                self.etypes[idx] = Some(e);
            }
        } else {
            // Row sub-view: reinterpret the contiguous base as the row at flat offset
            // `index * product(row dims)`, with row-major strides over the remaining dims.
            self.mark_view(idx, ins.operand1.0 as usize, row_step_bytes(&base_memty));
            if !checked {
                self.check_row_index(idx, &base, &base_memty, &ic);
            }
            // A row of a row: the base is already a strided view, so its own offset, sizes and
            // strides come back through `memref.extract_strided_metadata`, and the next row is
            // that offset plus the index times the leading stride.
            if base_memty.layout().is_some() {
                return self.strided_row(idx, &base, &base_memty, &ic, checked);
            }
            let (elem, shape) = self
                .ctx
                .tensors
                .get(&result_gid)
                .ok_or(crate::emitter_gap!())?;
            let et = ScalarTy::of(elem).ok_or(crate::emitter_gap!())?;
            // A row with a run-time extent anywhere: each `?` size is read off the base with
            // `memref.dim`, the strides are the row-major products, and the offset is the index
            // times the row's element count. A static position stays a literal in the type.
            if shape.iter().any(|d| d == DYN_DIM) {
                return self.dynamic_row(idx, &base, &base_memty, &ic, result_gid, checked);
            }
            let dims: Vec<i64> = shape
                .iter()
                .map(|d| d.parse::<i64>().ok())
                .collect::<Option<_>>()
                .ok_or(Decline::TypeNotModelled {
                    what: "a row whose extents are not all literals",
                })?;
            let stride0: i64 = dims.iter().product();
            let mut strides = vec![1i64; dims.len()];
            for i in (0..dims.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * dims[i + 1];
            }
            let off = if stride0 == 1 {
                ic.clone()
            } else {
                let cst = format!("%cs{idx}");
                let o = format!("%off{idx}");
                self.body += &format!("  {cst} = arith.constant {stride0} : index\n");
                self.body += &format!("  {o} = arith.muli {ic}, {cst} : index\n");
                o
            };
            let sizes_s = join_i64(&dims);
            let strides_s = join_i64(&strides);
            let result_ty = MemrefTy::new(dims.iter().copied().map(Some).collect(), et)
                .strided(strides.iter().copied().map(Some).collect(), None)
                .in_space(self.shared_space_of(&base_memty));
            let n = format!("%v{idx}");
            let checked_attr = if checked { " {vx.bounds_checked}" } else { "" };
            self.body += &format!(
                "  {n} = memref.reinterpret_cast {base} to offset: [{off}], sizes: [{sizes_s}], strides: [{strides_s}]{checked_attr} : {base_memty} to {result_ty}\n"
            );
            self.names[idx] = n;
            self.mem_of[idx] = Some(result_ty);
        }
        Ok(())
    }

    /// `q[a..b]`: rows `a` to `b - 1` of a tensor, as a view of the same memory. `operand1` is
    /// the tensor and `operand2` is `a`. The result type holds the number of rows, or with `imm` 1
    /// the last `Arg` gives it. Each other
    /// size and each stride is the tensor's: a literal where its type has one, else a value read
    /// from the tensor. The offset is the tensor's own offset plus `a` rows. The cast reads the
    /// tensor itself, so `-fbounds-checks` checks the range against it.
    pub(crate) fn op_tensor_range(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let result_gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let base = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        // A one-dimensional result of arithmetic stays in a vector register, with no memory.
        if matches!(self.vec_of.get(ins.operand1.0 as usize), Some(Some(_))) {
            return Err(Decline::TypeNotModelled {
                what: "a range of a one-dimensional result that is kept in registers",
            });
        }
        let base_memty = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let et = base_memty.elem();
        let dims = base_memty.dims().to_vec();
        let rank = dims.len();
        let mut rows = self
            .ctx
            .tensors
            .get(&result_gid)
            .and_then(|(_, shape)| shape.first().cloned())
            .ok_or(crate::emitter_gap!())?;
        let checked =
            self.ctx.bounds_checks && ins.imm & crate::bytecode::TENSOR_BOUNDS_CHECKED != 0;
        if ins.imm & 1 != 0 {
            let count = self.pending_args.pop().ok_or(crate::emitter_gap!())?;
            let ce = self.elem_at(count).ok_or(crate::emitter_gap!())?;
            let ct = mlir_scalar(&ce).ok_or(crate::emitter_gap!())?;
            let cast = crate::mlir_ty::index_cast_op(&ce);
            let value = self
                .names
                .get(count as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            rows = format!("%rgn{idx}");
            self.body += &format!("  {rows} = {cast} {value} : {ct} to index\n");
        }
        // The strides of the tensor as its type gives them: from its layout, or row-major when
        // it has none.
        let layout = base_memty.layout().is_some();
        let strides: Vec<Option<i64>> = match base_memty.layout() {
            Some(l) => l.strides.clone(),
            None => {
                let mut s = vec![Some(1); rank];
                for k in (0..rank.saturating_sub(1)).rev() {
                    s[k] = s[k + 1].zip(dims[k + 1]).map(|(a, b)| a * b);
                }
                s
            }
        };
        if rank == 0 {
            return Err(crate::emitter_gap!());
        }
        let space = self.shared_space_of(&base_memty);
        // The offset of a view, and each size or stride that is `?` in the type, come from the
        // descriptor of the tensor: result 1 is the offset, then the sizes, then the strides.
        let meta = format!("%rgm{idx}");
        if layout || dims.iter().chain(&strides).any(Option::is_none) {
            self.body += &format!(
                "  {meta}:{} = memref.extract_strided_metadata {base} : {base_memty} -> {}, {}\n",
                2 + 2 * rank,
                MemrefTy::new(Vec::new(), et).in_space(space),
                vec!["index"; 1 + 2 * rank].join(", ")
            );
        }
        let value = |n: Option<i64>, result: usize| match n {
            Some(n) => n.to_string(),
            None => format!("{meta}#{result}"),
        };
        let ie = self.elem_at(ins.operand2.0).ok_or(crate::emitter_gap!())?;
        let imt = mlir_scalar(&ie).ok_or(crate::emitter_gap!())?;
        let icast = crate::mlir_ty::index_cast_op(&ie);
        let start = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let ic = format!("%ic{idx}");
        self.body += &format!("  {ic} = {icast} {start} : {imt} to index\n");
        if !checked {
            self.check_range(idx, &base, &base_memty, &ic, &rows);
        }
        let row_stride = match strides[0] {
            None => value(None, 2 + rank),
            Some(s) => {
                let c = format!("%rgc{idx}");
                self.body += &format!("  {c} = arith.constant {s} : index\n");
                c
            }
        };
        let mut off = format!("%rgo{idx}");
        self.body += &format!("  {off} = arith.muli {ic}, {row_stride} : index\n");
        // The ends of a range are literals, so the compiler knows the bytes before its first row.
        let skipped = self
            .int_consts
            .get(&(ins.operand2.0 as usize))
            .zip(strides[0])
            .map(|(&start, stride)| start * stride * elem_bytes(et));
        self.mark_view(idx, ins.operand1.0 as usize, skipped);
        if layout {
            let o = format!("%rga{idx}");
            self.body += &format!("  {o} = arith.addi {meta}#1, {off} : index\n");
            off = o;
        }
        let sizes: Vec<String> = std::iter::once(rows.clone())
            .chain((1..rank).map(|k| value(dims[k], 2 + k)))
            .collect();
        let stride_values: Vec<String> =
            (0..rank).map(|k| value(strides[k], 2 + rank + k)).collect();
        let result_dims = std::iter::once(rows.parse::<i64>().ok())
            .chain(dims[1..].iter().copied())
            .collect();
        let result_ty = MemrefTy::new(result_dims, et)
            .strided(strides, None)
            .in_space(space);
        let n = format!("%v{idx}");
        let checked_attr = if checked { " {vx.bounds_checked}" } else { "" };
        self.body += &format!(
            "  {n} = memref.reinterpret_cast {base} to offset: [{off}], sizes: [{}], strides: [{}]{checked_attr} : {base_memty} to {result_ty}\n",
            sizes.join(", "),
            stride_values.join(", ")
        );
        self.names[idx] = n;
        self.mem_of[idx] = Some(result_ty);
        Ok(())
    }

    /// The rank-1 row of a rank-2 dynamically shaped tensor. Its extent is not a number to
    /// compute with, so it is read off the base with `memref.dim` and the flat offset is
    /// computed against that value. The stride is 1: a row of a row-major rank-2 is contiguous
    /// whatever its length.
    fn dynamic_row(
        &mut self,
        idx: usize,
        base: &str,
        base_memty: &MemrefTy,
        ic: &str,
        result_gid: TypeId,
        checked: bool,
    ) -> Lowered<()> {
        let (elem, shape) = self
            .ctx
            .tensors
            .get(&result_gid)
            .ok_or(crate::emitter_gap!())?;
        let et = ScalarTy::of(elem).ok_or(crate::emitter_gap!())?;
        // Sizes: a literal stays one; a `?` is `memref.dim` of the base at that position, which
        // is one deeper than in the row (the outermost dimension is the one being indexed).
        let mut sizes: Vec<String> = Vec::with_capacity(shape.len());
        for (k, d) in shape.iter().enumerate() {
            if d == DYN_DIM {
                let c = format!("%rdc{idx}_{k}");
                let s = format!("%rds{idx}_{k}");
                self.body += &format!("  {c} = arith.constant {} : index\n", k + 1);
                self.body += &format!("  {s} = memref.dim {base}, {c} : {base_memty}\n");
                sizes.push(s);
            } else {
                sizes.push(d.clone());
            }
        }
        // Strides, row-major from the back: the last is 1, each other is the next stride
        // times the next size. A product of literals stays a literal.
        let r = shape.len();
        let mut strides: Vec<String> = vec!["1".to_string(); r];
        for k in (0..r.saturating_sub(1)).rev() {
            let (a, b) = (strides[k + 1].clone(), sizes[k + 1].clone());
            strides[k] = self.mul_extent(&a, &b, &format!("%rdt{idx}_{k}"));
        }
        // Offset: the index times the row's element count.
        let count = self.mul_extent(&strides[0], &sizes[0], &format!("%rdn{idx}"));
        let off = self.mul_extent(ic, &count, &format!("%rdo{idx}"));
        // A size or a stride is a number, or the name of a value known only at run time.
        let in_type = |v: &String| v.parse::<i64>().ok();
        let result_ty = MemrefTy::new(sizes.iter().map(in_type).collect(), et)
            .strided(strides.iter().map(in_type).collect(), None);
        let n = format!("%v{idx}");
        let checked_attr = if checked { " {vx.bounds_checked}" } else { "" };
        self.body += &format!(
            "  {n} = memref.reinterpret_cast {base} to offset: [{off}], sizes: [{}], strides: [{}]{checked_attr} : {base_memty} to {result_ty}\n",
            sizes.join(", "),
            strides.join(", ")
        );
        self.names[idx] = n;
        self.mem_of[idx] = Some(result_ty);
        Ok(())
    }

    /// Index a strided row along its outermost dimension. The base type spells its sizes and
    /// strides (`memref<AxBx..xet, strided<[s0, s1, ..], offset: ?>>`), so the result's are
    /// those with the first dropped, a literal staying a literal and a `?` taking the value
    /// `extract_strided_metadata` hands back; the offset is the base's plus `index * s0`.
    fn strided_row(
        &mut self,
        idx: usize,
        base: &str,
        base_memty: &MemrefTy,
        ic: &str,
        checked: bool,
    ) -> Lowered<()> {
        let dims = base_memty.dims();
        let strides = &base_memty.layout().ok_or(crate::emitter_gap!())?.strides;
        let rank = dims.len();
        if rank < 2 {
            return Err(crate::emitter_gap!());
        }
        let meta_ty =
            MemrefTy::new(Vec::new(), base_memty.elem()).in_space(self.shared_space_of(base_memty));
        let buf = format!("%srb{idx}");
        let off = format!("%sro{idx}");
        let sizes: Vec<String> = (0..rank).map(|k| format!("%srs{idx}_{k}")).collect();
        let strs: Vec<String> = (0..rank).map(|k| format!("%srt{idx}_{k}")).collect();
        let results = [vec![buf.clone(), off.clone()], sizes.clone(), strs.clone()]
            .concat()
            .join(", ");
        let index_tys = vec!["index"; 1 + 2 * rank].join(", ");
        self.body += &format!(
            "  {results} = memref.extract_strided_metadata {base} : {base_memty} -> {meta_ty}, {index_tys}\n"
        );
        let step = format!("%srm{idx}");
        let new_off = format!("%srn{idx}");
        self.body += &format!("  {step} = arith.muli {ic}, {} : index\n", strs[0]);
        self.body += &format!("  {new_off} = arith.addi {off}, {step} : index\n");
        let pick = |n: Option<i64>, ssa: &String| n.map_or_else(|| ssa.clone(), |n| n.to_string());
        let size_ops: Vec<String> = (1..rank).map(|k| pick(dims[k], &sizes[k])).collect();
        let stride_ops: Vec<String> = (1..rank).map(|k| pick(strides[k], &strs[k])).collect();
        let result_ty = MemrefTy::new(dims[1..].to_vec(), base_memty.elem())
            .strided(strides[1..].to_vec(), None)
            .in_space(meta_ty.space());
        let n = format!("%v{idx}");
        let checked_attr = if checked { " {vx.bounds_checked}" } else { "" };
        self.body += &format!(
            "  {n} = memref.reinterpret_cast {buf} to offset: [{new_off}], sizes: [{}], strides: [{}]{checked_attr} : {meta_ty} to {result_ty}\n",
            size_ops.join(", "),
            stride_ops.join(", ")
        );
        self.names[idx] = n;
        self.mem_of[idx] = Some(result_ty);
        Ok(())
    }

    /// The product of two extents, each a literal or an `index` SSA name: a literal when both
    /// are, otherwise an `arith.muli` with any literal operand materialized first.
    fn mul_extent(&mut self, a: &str, b: &str, name: &str) -> String {
        if let (Ok(x), Ok(y)) = (a.parse::<i64>(), b.parse::<i64>()) {
            return (x * y).to_string();
        }
        // A unit factor contributes nothing; a rank-1 row's element count is its width.
        if a == "1" {
            return b.to_string();
        }
        if b == "1" {
            return a.to_string();
        }
        let operand = |v: &str, tag: &str, body: &mut String| -> String {
            if v.starts_with('%') {
                v.to_string()
            } else {
                let c = format!("{name}{tag}");
                *body += &format!("  {c} = arith.constant {v} : index\n");
                c
            }
        };
        let a = operand(a, "a", &mut self.body);
        let b = operand(b, "b", &mut self.body);
        self.body += &format!("  {name} = arith.muli {a}, {b} : index\n");
        name.to_string()
    }

    // `matmul_into(&mut dst, &a, &b)` (no result): `linalg.fill` + `linalg.matmul` on the
    // three whole-tensor memrefs, the same pair the AST path builds -- and the exact shape
    // `kernelKindOf` classifies, so a spawn whose whole job is this op still routes to
    // cuBLAS. The destination register rides the imm (see `Opcode::MatmulInto`).
    // `a @ b`: a matmul producing a fresh tensor, as against `MatmulInto`'s write into a buffer
    // the caller owns. `type_idx` is the result's own GID -- the flattener sizes it `[m, n]` from
    // the two operands -- so the destination is allocated here and then filled by the same pair of
    // ops `MatmulInto` emits.
    pub(crate) fn op_matmul(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let ma = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let b = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let mb = self
            .mem_of
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let gid = *self
            .types
            .get(ins.type_idx.0 as usize)
            .ok_or(crate::emitter_gap!())?;
        let (elem, shape) = self.ctx.tensors.get(&gid).ok_or(crate::emitter_gap!())?;
        let (elem, shape) = (elem.clone(), shape.clone());
        let md = tensor_memref_ty(&elem, &shape).ok_or(crate::emitter_gap!())?;
        // Floats only, on the same terms as `MatmulInto`: linalg's integer semantics are not
        // improvised here.
        let et = ScalarTy::of(&elem).ok_or(crate::emitter_gap!())?;
        if !matches!(
            et,
            ScalarTy::F32 | ScalarTy::F64 | ScalarTy::F16 | ScalarTy::BF16
        ) {
            return Err(crate::emitter_gap!());
        }
        // A `?` extent of the result is read off the operand it comes from: the rows of the
        // left operand, the columns of the right.
        let mut sizes: Vec<String> = Vec::new();
        for (k, d) in shape.iter().enumerate() {
            if d == DYN_DIM {
                let (src, sm) = if k == 0 { (&a, &ma) } else { (&b, &mb) };
                let c = format!("%mmc{idx}_{k}");
                let sz = format!("%mms{idx}_{k}");
                self.body += &format!("  {c} = arith.constant {k} : index\n");
                self.body += &format!("  {sz} = memref.dim {src}, {c} : {sm}\n");
                sizes.push(sz);
            }
        }
        // A returned product accumulates straight into the caller's buffer -- the biggest of the
        // buffers this saves, since a matmul result is the whole output matrix.
        let n = match self.nrvo_slot(idx, &md) {
            Some(slot) => slot,
            None => {
                let n = format!("%v{idx}");
                self.body += &format!("  {n} = memref.alloc({}) : {md}\n", sizes.join(", "));
                n
            }
        };
        self.body += &format!("  %mz{idx} = arith.constant 0.0 : {et}\n");
        self.body += &format!("  linalg.fill ins(%mz{idx} : {et}) outs({n} : {md})\n");
        self.body += &format!("  linalg.matmul ins({a}, {b} : {ma}, {mb}) outs({n} : {md})\n");
        self.names[idx] = n;
        self.mem_of[idx] = Some(md);
        Ok(())
    }

    pub(crate) fn op_matmul_into(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        let a = self
            .names
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let ma = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let b = self
            .names
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let mb = self
            .mem_of
            .get(ins.operand2.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        let dst = self
            .names
            .get(ins.imm as usize)
            .ok_or(crate::emitter_gap!())?
            .clone();
        let md = self
            .mem_of
            .get(ins.imm as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
            .ok_or(crate::emitter_gap!())?;
        // Floats only -- an int matmul declines the program to the AST path rather than
        // improvising linalg's integer semantics here. The half-precision pair is in (Vx#320):
        // the routed backend runs them through cublasGemmEx with f32 accumulation, and the host
        // fallback's linalg lowers them like any float -- restricting to f32 here silently
        // evicted every f16 program from the flat path, prover and all.
        let et = md.elem();
        if !matches!(
            et,
            ScalarTy::F32 | ScalarTy::F64 | ScalarTy::F16 | ScalarTy::BF16
        ) {
            return Err(crate::emitter_gap!());
        }
        self.body += &format!("  %mz{idx} = arith.constant 0.0 : {et}\n");
        self.body += &format!("  linalg.fill ins(%mz{idx} : {et}) outs({dst} : {md})\n");
        self.body += &format!("  linalg.matmul ins({a}, {b} : {ma}, {mb}) outs({dst} : {md})\n");
        Ok(())
    }

    // Store into a tensor place (no result). A scalar-element place (an `imm = 1`
    // `TensorIndex`) → `memref.store`; a row/sub-view place (an `imm = 0` `TensorIndex`, a row
    // memref in `mem_of`) takes an elementwise vector value → `vector.store`.
    pub(crate) fn op_tensor_store(&mut self, idx: usize, ins: &HirInstruction) -> Lowered<()> {
        if let Some((base, ic, memty, checked)) = self
            .place_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
        {
            let vreg = ins.operand2.0;
            let mut val = self
                .names
                .get(vreg as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            // Coerce the stored scalar to the tensor's element type when they differ — a
            // default-`f32` float literal `1.0` stored into a `bf16` tensor becomes
            // `arith.truncf`, `f32 -> f64` becomes `arith.extf`, etc. The AST path does the
            // same via `coerce_type` before its `memref.store`; without it the store is
            // ill-typed (`f32` value into a `memref<..xbf16>`).
            if let Some(src_e) = self.elem_at(vreg) {
                let tgt_s = memty.elem();
                match cast_op(&src_e, &tgt_s.element()) {
                    Some("") => {} // same MLIR type: no conversion
                    Some(op) => {
                        let c = format!("%tsc{idx}");
                        self.body += &format!(
                            "  {c} = {op} {val} : {} to {tgt_s}\n",
                            mlir_scalar(&src_e).ok_or(crate::emitter_gap!())?
                        );
                        val = c;
                    }
                    None => return Err(crate::emitter_gap!()), // unmodelled conversion -> decline (AST oracle)
                }
            }
            // docs/lane_reductions.md: the device copy of a kernel keeps this lane's element in a
            // register.
            let row = ins.imm >> crate::bytecode::LANE_ROW_SHIFT;
            let mut attrs = match ins.imm & 3 {
                crate::bytecode::TENSOR_STORE_BLOCK_LANE_ELEMENT => {
                    vec!["vx.lane_element = \"block\"".to_string()]
                }
                crate::bytecode::TENSOR_STORE_SUBGROUP_LANE_ELEMENT if row > 0 => vec![
                    "vx.lane_element = \"subgroup\"".to_string(),
                    format!("vx.lane_row = {row} : i64"),
                ],
                crate::bytecode::TENSOR_STORE_SUBGROUP_LANE_ELEMENT => {
                    vec!["vx.lane_element = \"subgroup\"".to_string()]
                }
                _ => Vec::new(),
            };
            attrs.extend(lane_own_attrs(ins.imm));
            if checked {
                attrs.push("vx.bounds_checked".to_string());
            }
            let lane = if attrs.is_empty() {
                String::new()
            } else {
                format!(" {{{}}}", attrs.join(", "))
            };
            self.body += &format!("  memref.store {val}, {base}[{ic}]{lane} : {memty}\n");
        } else if let Some(rowty) = self
            .mem_of
            .get(ins.operand1.0 as usize)
            .ok_or(crate::emitter_gap!())?
            .clone()
        {
            let dst = self
                .names
                .get(ins.operand1.0 as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            // A rank-0 tensor (`memref<el>`, no dims): the stored value is the scalar itself,
            // written with an empty index list. Elements are identical by the checker's
            // scalar-into-tensor rule (Vx#396); anything else declines.
            if rowty.rank() == 0 {
                let vreg = ins.operand2.0;
                let val = self
                    .names
                    .get(vreg as usize)
                    .ok_or(crate::emitter_gap!())?
                    .clone();
                let same_elem = self
                    .elem_at(vreg)
                    .is_some_and(|src_e| ScalarTy::of(&src_e) == Some(rowty.elem()));
                if !same_elem {
                    return Err(crate::emitter_gap!());
                }
                self.body += &format!(
                    "  memref.store {val}, {dst}[] : {rowty}
"
                );
                return Ok(());
            }
            let vecname = self
                .names
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            let vec_rec = self
                .vec_of
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?
                .clone();
            let c0 = format!("%sc{idx}");
            if let Some(vecty) = vec_rec {
                let off = self
                    .off_grid
                    .get(ins.operand1.0 as usize)
                    .copied()
                    .unwrap_or(true);
                let al = vector_align_attr(&vecty, off);
                self.body += &format!("  {c0} = arith.constant 0 : index\n");
                self.body +=
                    &format!("  vector.store {vecname}, {dst}[{c0}]{al} : {rowty}, {vecty}\n");
            } else if let Some(srcty) = self
                .mem_of
                .get(ins.operand2.0 as usize)
                .ok_or(crate::emitter_gap!())?
                .clone()
            {
                // A tensor into a row of a larger tensor, `acc[w] = acc[w] + p` or `m[0] = [10.0,
                // ..]`: a copy into the row's view. The checker matched the shapes and the
                // element types.
                if srcty.rank() == 0 {
                    return Err(crate::emitter_gap!());
                }
                self.body += &format!("  memref.copy {vecname}, {dst} : {srcty} to {rowty}\n");
            } else {
                return Err(crate::emitter_gap!());
            }
        } else {
            return Err(crate::emitter_gap!());
        }
        Ok(())
    }
}

/// What a view-producing op reinterprets: the result tensor, and the source's name, memref type
/// and static sizes.
struct ViewSource {
    elem: ElementType,
    shape: Vec<String>,
    src: String,
    src_mem: MemrefTy,
    src_sizes: Vec<i64>,
}

/// Row-major strides for static sizes: the last axis is unit.
fn contiguous_strides(sizes: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; sizes.len()];
    for i in (0..sizes.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * sizes[i + 1];
    }
    strides
}

fn i64_list(v: &[i64]) -> String {
    v.iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The `vx.lane_own` and `vx.lanes` attributes of an element access whose `imm` has
/// `LANE_OWN_SUBGROUP` or `LANE_OWN_WHOLE` (docs/lane_reductions.md).
fn lane_own_attrs(imm: u64) -> Vec<String> {
    let form = if imm & crate::bytecode::LANE_OWN_SUBGROUP != 0 {
        "subgroup"
    } else if imm & crate::bytecode::LANE_OWN_WHOLE != 0 {
        "whole"
    } else {
        return Vec::new();
    };
    let lanes = (imm >> crate::bytecode::LANE_OWN_LANES_SHIFT)
        & ((1 << (crate::bytecode::LANE_ROW_SHIFT - crate::bytecode::LANE_OWN_LANES_SHIFT)) - 1);
    vec![
        format!("vx.lane_own = \"{form}\""),
        format!("vx.lanes = {lanes} : i64"),
    ]
}

/// The bytes of one element of type `et` in memory.
fn elem_bytes(et: ScalarTy) -> i64 {
    i64::from(et.bits().div_ceil(8))
}

/// The bytes from one row of a tensor of type `ty` to the next, when the type gives them.
fn row_step_bytes(ty: &MemrefTy) -> Option<i64> {
    let stride = match ty.layout() {
        Some(layout) => *layout.strides.first()?,
        None => ty.dims().get(1..)?.iter().copied().product(),
    }?;
    Some(stride * elem_bytes(ty.elem()))
}
