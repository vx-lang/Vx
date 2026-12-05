use super::*;
use crate::syntax;
use crate::syntax::*;
use melior::ir::{
    attribute::{FlatSymbolRefAttribute, IntegerAttribute, StringAttribute},
    operation::OperationBuilder,
    Identifier, Type, Value,
};

impl<'c> LowerToMelior<'c> for syntax::SpawnOnExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    /// A block: a `let` in it hides an outer variable of the same name only until it ends.
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let depth = gen.open_block();
        let lowered = lower_spawn_region(self, gen, block);
        gen.close_blocks_to(depth);
        lowered
    }
}

fn lower_spawn_region<'c>(
    this: &syntax::SpawnOnExpr,
    gen: &mut MeliorGenerator<'c>,
    block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError> {
    // A region whose `across` loops run on blocks and lanes. The host computes its launch shape
    // before the region starts.
    gen.spawns += 1;
    let mapped = super::across::mapped_lanes(this);
    let (shape, tail, block) = match mapped {
        Some(lanes) => {
            let (shape, block) = super::across::launch_shape(gen, &this.stmts, lanes, block)?;
            // The count of the passes of a nest of blocks with code after it.
            let (tail, block) = super::across::lower_count(gen, this, block)?;
            (Some(shape), tail, block)
        }
        None => (None, None, block),
    };
    let count = tail.as_ref().map(|t| t.count);
    let location = gen.loc();
    let region = melior::ir::Region::new();
    let mut body_block = region.append_block(melior::ir::Block::new(&[]));
    let outer_map = std::mem::replace(
        &mut gen.across_map,
        mapped.map(|lanes| super::across::AcrossMap {
            lanes,
            tail,
            ..Default::default()
        }),
    );
    super::across::alloc_flag(gen, body_block)?;
    if let Some(shape) = &shape {
        super::across::emit_launch_shape(gen, body_block, shape)?;
    }
    let prev_in_spawn = gen.in_spawn;
    gen.in_spawn = true;

    // Whether anything is waiting on a value from this region. A spawn in
    // statement position is asked for `none`, and its tail expression is
    // then the last thing the region does rather than something it returns
    // -- which is what a trailing `if` is. Reading it as a result gave the
    // region a `vx.yield` of the condition against a declared result type of
    // `none`, a mismatch nothing looked at because the result went unused.
    let wants_value = gen.expected_type != Some(gen.none_ty);

    // Transport host-proven `assert` facts into the device kernel as
    // `llvm.intr.assume` certificates before the body is lowered, so they dominate
    // the guard they let the device backend fold. Host targets get nothing (the
    // relation never crossed a launch boundary). Off unless `--emit-seam-certs`.
    let is_device = !matches!(
        this.top,
        Topology::CPU | Topology::CpuAvx512 | Topology::CpuNeon | Topology::Current
    );
    if gen.emit_seam_certs && is_device {
        body_block =
            super::seam_cert::emit_seam_certificates(gen, &this.stmts, &this.ret, body_block)?;
    }

    // The multiple-of facts of the tensor parameters this region reads, assumed at the
    // entry of the kernel body.
    if is_device {
        assume_mult_of_params(gen, this, body_block)?;
    }

    // How the region's loop runs, as the checker decided and recorded on the statement. The
    // checker is the one authority: reading the record here is what keeps this code generator
    // and the W1033 warning from disagreeing.
    let (one_loop, two_level_trip) = match &this.split {
        syntax::SpawnSplit::Flat { index, trip } => (Some((*index, *trip)), None),
        syntax::SpawnSplit::TwoLevel {
            block,
            threads,
            trip,
        } => (
            None,
            Some(crate::hir::check::parallel::TwoLevelPlan {
                block: *block,
                threads: threads.clone(),
                trip: *trip,
            }),
        ),
        // A region with no recorded decision was never checked. That is a compiler bug, so a
        // debug build stops; a release build runs the loop on one thread like the other answers
        // that offer no split.
        syntax::SpawnSplit::NotRecorded => {
            debug_assert!(
                false,
                "a `spawn` region reached the code generator without a recorded split"
            );
            (None, None)
        }
        syntax::SpawnSplit::NotOffered | syntax::SpawnSplit::Serial { .. } => (None, None),
    };
    let outer_plan = std::mem::take(&mut gen.two_level_plan);
    let two_level_trip = two_level_trip.map(|plan| {
        let trip = plan.trip;
        gen.two_level_plan = Some(plan);
        trip
    });
    let (arch, _, _) = crate::arch::topology_arch_and_chip(&this.top, &gen.topologies);
    gen.spawn_arches.push(arch);
    // A `&mut Tensor` parameter is a slot that holds the tensor. A SPIR-V kernel cannot take a
    // memref of memrefs or a memref with a memory space. So the region reads the tensor, loaded
    // here, before the region, with no memory space, as the flat code generator gives it. Every
    // device kernel takes the tensor, so that it gets the marks of the tensor and its manifest
    // describes the tensor and not the slot.
    let spirv = gen.in_spirv_region();
    let mut outer_slots = Vec::new();
    if spirv || is_device {
        use melior::ir::r#type::{MemRefType, ShapedTypeLike, TypeLike};
        // `gen.env` is a hash map, so its order changes from run to run. Sort the parameters by
        // their position, so that the loads come out in the same order on every run.
        let mut params: Vec<_> = gen
            .env
            .iter()
            .filter_map(|(name, (v, t))| {
                let arg = melior::ir::block::BlockArgument::try_from(*v).ok()?;
                let slot = MemRefType::try_from(*t).ok()?;
                (slot.rank() == 0 && slot.element().is_mem_ref())
                    .then(|| (arg.argument_number(), name.clone(), (*v, *t)))
            })
            .collect();
        params.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
        let params = params.into_iter().map(|(_, name, entry)| (name, entry));
        for (name, (slot, slot_ty)) in params {
            let slot_memref = melior::ir::r#type::MemRefType::try_from(slot_ty)
                .map_err(|_| LowerError::from(format!("not a memref: {slot_ty}")))?;
            let inner = melior::ir::r#type::ShapedTypeLike::element(&slot_memref);
            let loaded: Value = block
                .append_operation(
                    OperationBuilder::new("memref.load", location)
                        .add_operands(&[slot])
                        .add_results(&[inner])
                        .build()?,
                )
                .result(0)?
                .into();
            let plain_str = memref_in_space_of(&inner.to_string(), "memref<f32>")
                .ok_or_else(|| LowerError::from(format!("not a memref: {inner}")))?;
            let plain = Type::parse(gen.context, &plain_str)
                .ok_or_else(|| LowerError::ParseType(plain_str.clone()))?;
            let (loaded, ty) = if spirv {
                (cast_memref(gen, &block, loaded, inner, plain)?, plain)
            } else {
                (loaded, inner)
            };
            gen.env.insert(name.clone(), (loaded, ty));
            outer_slots.push((name, (slot, slot_ty)));
        }
    }
    for (i, stmt) in this.stmts.iter().enumerate() {
        // The last pass of the nest of blocks runs the code after the nest.
        if super::across::runs_after_the_nest(gen, stmt) {
            continue;
        }
        gen.mark_next_for = one_loop.is_some_and(|(loop_at, _)| loop_at == i);
        if let Some(b) = gen.generate_statement(stmt, body_block)? {
            body_block = b;
        }
    }
    gen.mark_next_for = false;
    gen.two_level_plan = outer_plan;

    let mut result_types = vec![];
    let mut ret_val = None;

    // The region's tail expression -- its value is the region's value. The
    // block it hands back is where the terminator has to go: an `if` (or a
    // `match`, or anything else that branches) leaves the insertion point in
    // a fresh merge block, and appending `vx.yield` to the block we started
    // in would put it after that block's `cf.cond_br`. That is invalid IR
    // rather than a wrong answer, and it is why a spawn whose last statement
    // is an `if` did not compile: the parser reads a trailing `if` as the
    // tail expression whether or not a semicolon follows it, so
    // `spawn on(...) { ...; if c { o[0][0] = 1.0; } }` came through here.
    if let Some(r) = &this.ret {
        let (val, ty, tail_block) = gen.generate_expr(r, body_block)?;
        body_block = tail_block;
        if wants_value {
            result_types.push(ty);
            ret_val = Some(val);
        }
    }

    let mut needs_yield = true;
    if let Some(syntax::Statement::Return(_)) = this.stmts.last() {
        needs_yield = false;
    }

    if needs_yield {
        let mut yield_builder = OperationBuilder::new("vx.yield", location);
        if let Some(v) = ret_val {
            yield_builder = yield_builder.add_operands(&[v]);
        }
        let yield_op = yield_builder
            .build()
            .expect("Failed to build vx.yield operation");
        body_block.append_operation(yield_op);
    }

    gen.in_spawn = prev_in_spawn;
    gen.spawn_arches.pop();
    gen.across_map = outer_map;
    for (name, entry) in outer_slots {
        gen.env.insert(name, entry);
    }

    let topology_id = topology_to_i32(&this.top);
    let top_attr = IntegerAttribute::new(gen.i32_ty, topology_id as i64).into();

    // The topology's declared spelling, alongside its id.
    //
    // The id is a hash for a name declared in a machine file --
    // `1000 + fnv32(name) % 1000` -- so it is one-way and only 1000 wide. A plugin holding
    // `topo=1113` cannot recover `DecodeWorker`, so it cannot look the worker up in a fleet
    // manifest and discover where it lives, which is the whole of resolving a placement to a
    // machine (#348). Two names can also collide onto one id, and nothing would notice.
    //
    // Carrying the name makes it the identity and the id an optimisation. It costs a few bytes
    // per kernel and lets the compiler stay out of the business of knowing endpoints: the
    // program names a role, the machine file says what the role is, and the plugin maps the
    // name to an address.
    let name_attr =
        melior::ir::attribute::StringAttribute::new(gen.context, &this.top.display_name()).into();

    let mut spawn_builder = OperationBuilder::new("vx.spawn", location)
        .add_attributes(&[
            (Identifier::new(gen.context, "topology"), top_attr),
            (Identifier::new(gen.context, "topology_name"), name_attr),
        ])
        .add_regions([region]);
    // The line and the file of the `spawn`, which a runtime error names.
    spawn_builder = spawn_builder.add_attributes(&[(
        Identifier::new(gen.context, "vx.line"),
        IntegerAttribute::new(gen.i64_ty, this.span.line as i64).into(),
    )]);
    if let Some(file) = &gen.function_file {
        spawn_builder = spawn_builder.add_attributes(&[(
            Identifier::new(gen.context, "vx.file"),
            melior::ir::attribute::StringAttribute::new(gen.context, file).into(),
        )]);
    }

    // What the proofs found, as the flat code generator writes it: the trip of the loop, and for
    // a loop of blocks, the widest loop of threads and whether a barrier is in a thread loop.
    let unit = melior::ir::Attribute::unit(gen.context);
    if shape.is_some() {
        spawn_builder =
            spawn_builder.add_attributes(&[(Identifier::new(gen.context, "vx.across"), unit)]);
    }
    let trip_attr = |n: u64| IntegerAttribute::new(gen.i64_ty, n as i64).into();
    if let Some((_, trip)) = one_loop {
        spawn_builder = spawn_builder.add_attributes(&[(
            Identifier::new(gen.context, "vx_parallel_trip"),
            trip_attr(trip),
        )]);
    }
    if let Some(imm) = two_level_trip.filter(|imm| imm & 0xffff_ffff > 0) {
        let threads = match (imm >> 32) & 0xffff {
            0 => 128,
            n => n,
        };
        spawn_builder = spawn_builder.add_attributes(&[
            (
                Identifier::new(gen.context, "vx_parallel_trip"),
                trip_attr(imm & 0xffff_ffff),
            ),
            (Identifier::new(gen.context, "vx_parallel_two_level"), unit),
            (
                Identifier::new(gen.context, "vx_parallel_threads"),
                trip_attr(threads),
            ),
        ]);
        if imm & crate::hir::flatten::SPAWN_COOP != 0 {
            spawn_builder = spawn_builder
                .add_attributes(&[(Identifier::new(gen.context, "vx_parallel_coop"), unit)]);
        }
    }

    // The arch travels on the spawn on both paths, so the device pipeline is chosen
    // from the topology's descriptor rather than from its dispatch-id band. A declared
    // topology reads it from the machine file; a built-in reads it from the built-in table.
    let (desc_arch, desc_chip, desc_offload) =
        crate::arch::topology_arch_and_chip(&this.top, &gen.topologies);
    if let Some(arch) = &desc_arch {
        let arch_attr =
            melior::ir::attribute::StringAttribute::new(gen.context, arch.as_ref()).into();
        spawn_builder =
            spawn_builder.add_attributes(&[(Identifier::new(gen.context, "arch"), arch_attr)]);
    }
    if let Some(chip) = &desc_chip {
        let chip_attr =
            melior::ir::attribute::StringAttribute::new(gen.context, chip.as_ref()).into();
        spawn_builder =
            spawn_builder.add_attributes(&[(Identifier::new(gen.context, "chip"), chip_attr)]);
    }
    if let Some(bytes) = match &this.top {
        crate::syntax::Topology::Custom(name, _) => gen
            .topologies
            .get(name)
            .and_then(|d| crate::arch::shared_memory_capacity(d, gen.memories.values())),
        _ => None,
    } {
        let bytes_attr = melior::ir::attribute::IntegerAttribute::new(
            melior::ir::r#type::IntegerType::new(gen.context, 64).into(),
            bytes as i64,
        );
        spawn_builder = spawn_builder.add_attributes(&[(
            Identifier::new(gen.context, "shared_bytes"),
            bytes_attr.into(),
        )]);
    }
    // Whether the fleet may run it on a worker of another node. A built-in has no mark.
    if let Some(offload) = desc_offload {
        let offload_attr = melior::ir::attribute::BoolAttribute::new(gen.context, offload);
        spawn_builder = spawn_builder
            .add_attributes(&[(Identifier::new(gen.context, "offload"), offload_attr.into())]);
    }

    // Topology → plugin selection: if a hardware plugin claims this topology, record its
    // identity on the op so the emitted IR reflects which backend owns the region (a
    // later lowering / the runtime dispatcher can route on it). This is the point where
    // the `VxHardwarePlugin` trait is actually consulted during compilation.
    if let Some(plugin) = crate::plugin::plugin_for(topology_id as u32) {
        let plugin_attr =
            melior::ir::attribute::StringAttribute::new(gen.context, &plugin.plugin_name()).into();
        spawn_builder =
            spawn_builder.add_attributes(&[(Identifier::new(gen.context, "plugin"), plugin_attr)]);
    }

    if !result_types.is_empty() {
        spawn_builder = spawn_builder.add_results(&result_types);
    }

    if let Some(maxnreg) = this.max_registers {
        let maxnreg_attr =
            melior::ir::attribute::IntegerAttribute::new(gen.i32_ty, maxnreg as i64).into();
        spawn_builder = spawn_builder
            .add_attributes(&[(Identifier::new(gen.context, "vx.maxnreg"), maxnreg_attr)]);
    }

    let spawn_op = spawn_builder.build()?;
    let spawn_ref = block.append_operation(spawn_op);
    if let Some(count) = count {
        gen.emit_drop(count, None, None, block)?;
    }

    if !needs_yield {
        let mut ret_builder = OperationBuilder::new("func.return", location);
        if !result_types.is_empty() {
            ret_builder = ret_builder.add_operands(&[spawn_ref.result(0)?.into()]);
        }
        let ret_op = ret_builder.build()?;
        block.append_operation(ret_op);
    }

    if !result_types.is_empty() {
        Ok((spawn_ref.result(0)?.into(), result_types[0], block))
    } else {
        let _none_ty = gen.none_ty;
        let dummy_op = OperationBuilder::new("arith.constant", location)
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                IntegerAttribute::new(Type::index(gen.context), 0).into(),
            )])
            .add_results(&[Type::index(gen.context)])
            .build()?;
        let dummy_ref = block.append_operation(dummy_op);
        Ok((dummy_ref.result(0)?.into(), Type::index(gen.context), block))
    }
}

impl<'c> LowerToMelior<'c> for syntax::TransferExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let (mut src_val, mut src_ty, block) = gen.generate_expr(&self.expr, block)?;
        let location = gen.loc();
        // `&g` is the slot that holds g's memref, so the transfer reads the tensor out of it. The
        // type of the lowered value says so, also for `&view` of a view of raw memory.
        src_val = super::expr::load_tensor_slot(gen, &block, src_val, &mut src_ty)?;

        // Static byte size of the transferred tile, for the SS2 sub-space bump allocator.
        let tile_bytes = gen.infer_ast_type(&self.expr).and_then(|ty| {
            let inner = match ty {
                syntax::Type::Pinned(b, _) | syntax::Type::Ref(b, _) => *b,
                other => other,
            };
            match inner {
                syntax::Type::Tensor(e, d, _) => crate::hir::memory::static_tensor_bytes(&e, &d),
                _ => None,
            }
        });

        // Map memory space to its canonical topology's dispatch id (single source of truth
        // in `arch`, adjacent to `topology_dispatch_id` so the two mappings stay in sync).
        //
        // A space that declares `node: N` is given its NUMA band id instead. The name-derived
        // id says which space; the backend needs to know which NODE, and cannot recover that
        // from an FNV hash. This is the one place the two differ, and it is deliberate: the
        // hash identifies a space, and a NUMA domain has to be acted on rather than identified.
        //
        // A node too large for the band keeps the hash, so the allocation lands wherever
        // first-touch puts it -- the behaviour before any of this, rather than an id that would
        // alias onto a slice.
        let target_topology_id = gen
            .memories
            .get(&self.space)
            .and_then(|d| d.numa_node)
            .and_then(crate::arch::numa_dispatch_id)
            .unwrap_or_else(|| crate::arch::memory_space_dispatch_id(&self.space));

        let top_attr = IntegerAttribute::new(gen.i32_ty, target_topology_id as i64).into();

        // Where the data is *now*, which is a different question from where it is going and one
        // only this stage can answer cheaply. A placed tensor's type is `Pinned(_, topology)`, so
        // the checker has already decided this; the backend would otherwise have to re-derive it
        // by walking use-def edges back to the transfer that did the placing, and that walk ends
        // at the first variable the value was bound to -- every `let` is an `alloca` and a store,
        // and the read is a load whose operand is the slot. The way home was compiled into a
        // `memcpy` from device memory for exactly that reason (#321, #348).
        let source_topology_id = gen
            .infer_ast_type(&self.expr)
            .map_or(0, |ty| crate::arch::source_topology_id(&ty));

        use melior::ir::operation::OperationLike;
        let mut target_ty = src_ty;
        let src_ty_str = src_ty.to_string();
        if src_ty_str.starts_with("memref<") && src_ty_str.ends_with(">") {
            let inner_str = if src_ty_str.contains(", ") {
                src_ty_str[7..src_ty_str.rfind(", ").unwrap()].to_string()
            } else {
                src_ty_str[7..src_ty_str.len() - 1].to_string()
            };
            let target_ty_str = format!("memref<{}>", inner_str);
            target_ty = Type::parse(gen.context, &target_ty_str).unwrap_or(src_ty);
        }
        // The result is the placed TILE, and the tile's shape is a static fact of the
        // AST type even though this path's memrefs are dynamically shaped (`?x?`). A
        // static result type is what makes the SMEM alloca static downstream, and a
        // static space-3 alloca is what the device clone can promote to real `.shared`
        // storage -- the dynamic one is refused outright (#353; the A100
        // ILLEGAL_ADDRESS fault is why the refusal exists). Shapes that stay genuinely
        // dynamic keep the dynamic type and keep the refusal.
        //
        // The SOURCE is cast to match. Making the result static alone types the
        // lowering's own `memref.copy` with a dynamic source and a static destination,
        // which is not a copy MLIR accepts -- `cpu_vector_transfer.vx` stopped lowering
        // on exactly that, a host transfer of a locally allocated `Tensor<f32>([4])`.
        let mut static_target: Option<Type<'c>> = None;
        if let Some(ty) = gen.infer_ast_type(&self.expr) {
            let inner = match ty {
                syntax::Type::Pinned(b, _) | syntax::Type::Ref(b, _) => *b,
                other => other,
            };
            if let syntax::Type::Tensor(e, dims, _) = inner {
                let static_dims: Vec<u64> = dims
                    .iter()
                    .filter_map(|d| d.literal().and_then(|v| v.parse().ok()))
                    .collect();
                if static_dims.len() == dims.len() && !dims.is_empty() {
                    let elem = match e {
                        ElementType::F16 => Some("f16"),
                        ElementType::F32 => Some("f32"),
                        ElementType::F64 => Some("f64"),
                        ElementType::BF16 => Some("bf16"),
                        ElementType::I8 | ElementType::U8 => Some("i8"),
                        ElementType::I16 | ElementType::U16 => Some("i16"),
                        ElementType::I32 | ElementType::U32 => Some("i32"),
                        ElementType::I64 | ElementType::U64 | ElementType::USize => Some("i64"),
                        _ => None,
                    };
                    if let Some(elem) = elem {
                        let shape = static_dims
                            .iter()
                            .map(|d| d.to_string())
                            .collect::<Vec<_>>()
                            .join("x");
                        if let Some(t) =
                            Type::parse(gen.context, &format!("memref<{shape}x{elem}>"))
                        {
                            target_ty = t;
                            static_target = Some(t);
                        }
                    }
                }
            }
        }

        // Reconcile the operand with the static result: `memref.cast` is exactly the
        // dynamic-to-static reconciliation, and the AST type is the authority for the
        // shape it asserts.
        if let Some(t) = static_target {
            if src_ty != t {
                src_val = crate::codegen::lower::cast_memref(gen, &block, src_val, src_ty, t)?;
            }
        }

        let mut transfer_builder = OperationBuilder::new("vx.transfer", location)
            .add_operands(&[src_val])
            .add_attributes(&[(Identifier::new(gen.context, "target_topology"), top_attr)]);

        if source_topology_id != 0 {
            let src_attr = IntegerAttribute::new(gen.i32_ty, source_topology_id as i64).into();
            transfer_builder = transfer_builder
                .add_attributes(&[(Identifier::new(gen.context, "source_topology"), src_attr)]);
        }

        // The bandwidth-derived roofline cost (set by sema when the memory hierarchy declares
        // bandwidths). Emitting it makes the paper's data-movement cost visible in the IR.
        // i64, not i32: a picosecond-resolution time cost overflows i32 at 4.3 ms, which any
        // multi-gigabyte host transfer exceeds.
        if let Some(cost) = self.cost {
            let cost_attr = IntegerAttribute::new(gen.i64_ty, cost as i64).into();
            transfer_builder = transfer_builder
                .add_attributes(&[(Identifier::new(gen.context, "cost"), cost_attr)]);
        }
        if self.shared {
            let unit = melior::ir::attribute::Attribute::unit(gen.context);
            transfer_builder =
                transfer_builder.add_attributes(&[(Identifier::new(gen.context, "shared"), unit)]);
        }
        if self.read_only_source {
            let unit = melior::ir::attribute::Attribute::unit(gen.context);
            transfer_builder = transfer_builder
                .add_attributes(&[(Identifier::new(gen.context, "read_only_source"), unit)]);
        }
        if self.source_borrowed_for_call {
            let unit = melior::ir::attribute::Attribute::unit(gen.context);
            transfer_builder = transfer_builder.add_attributes(&[(
                Identifier::new(gen.context, "source_borrowed_for_call"),
                unit,
            )]);
        }

        // Sub-space descriptor as IR metadata (SS1, subspace_scheduling.md): the target space name
        // plus, when declared, its containment/granule/capacity/scope. A later vx.* pass reads this
        // to schedule tiles into sub-spaces (TMEM/SMEM); it does not affect lowering.
        transfer_builder = transfer_builder.add_attributes(&[(
            Identifier::new(gen.context, "space"),
            StringAttribute::new(gen.context, &self.space.name()).into(),
        )]);
        let mut granule_bytes: Option<u64> = None;
        if let Some(decl) = gen.memories.get(&self.space) {
            if let Some(parent) = &decl.parent {
                transfer_builder = transfer_builder.add_attributes(&[(
                    Identifier::new(gen.context, "within"),
                    StringAttribute::new(gen.context, &parent.name()).into(),
                )]);
            }
            if let Some(g) = &decl.granule {
                granule_bytes = Some(g.0);
                transfer_builder = transfer_builder.add_attributes(&[(
                    Identifier::new(gen.context, "granule"),
                    IntegerAttribute::new(gen.i64_ty, g.0 as i64).into(),
                )]);
            }
            if let Some(c) = &decl.capacity {
                transfer_builder = transfer_builder.add_attributes(&[(
                    Identifier::new(gen.context, "capacity"),
                    IntegerAttribute::new(gen.i64_ty, c.0 as i64).into(),
                )]);
            }
            if let Some(scope) = &decl.scope {
                let scope_str = match scope {
                    syntax::Scope::Device => "device",
                    syntax::Scope::Sm => "sm",
                    syntax::Scope::Cta => "cta",
                    syntax::Scope::Thread => "thread",
                };
                transfer_builder = transfer_builder.add_attributes(&[(
                    Identifier::new(gen.context, "scope"),
                    StringAttribute::new(gen.context, scope_str).into(),
                )]);
            }

            // Whether the host can reach this space without being told to move
            // anything. `explicit` means it cannot: the bytes are somewhere only
            // an explicit transfer reaches, which on a discrete GPU is device
            // memory the CPU cannot load from at all.
            //
            // Every other field here is descriptive, and this one is not -- it
            // decides whether a kernel that fails to route may fall back to the
            // host. Without it in the IR, `vx.spawn` lowering could see that a
            // region was placed on a device and that its kernel was
            // unclassifiable, and still not know that running it here would
            // dereference device memory. That combination segmentation-faults
            // inside the outlined kernel on a real GPU (#251, #348), and the
            // fact needed to reject it at compile time was being dropped one
            // stage before the place that needed it.
            let managed_str = match decl.managed {
                syntax::Management::Explicit => "explicit",
                syntax::Management::Cached => "cached",
            };
            transfer_builder = transfer_builder.add_attributes(&[(
                Identifier::new(gen.context, "managed"),
                StringAttribute::new(gen.context, managed_str).into(),
            )]);
        }

        // SS2 — schedule the tile into the sub-space: a granule-rounded bump allocation. When the
        // target sub-space declares a `granule` and the tile size is statically known, assign the
        // next free `offset` (bytes) and `slots` (granule count) within the space and advance the
        // per-function cursor. Later passes / a device backend read these to place the tile.
        if let (Some(granule), Some(bytes)) = (granule_bytes, tile_bytes) {
            if granule > 0 {
                let rounded = bytes.div_ceil(granule) * granule;
                let offset = *gen.subspace_offsets.entry(self.space.clone()).or_insert(0);
                gen.subspace_offsets
                    .insert(self.space.clone(), offset + rounded);
                transfer_builder = transfer_builder.add_attributes(&[
                    (
                        Identifier::new(gen.context, "offset"),
                        IntegerAttribute::new(gen.i64_ty, offset as i64).into(),
                    ),
                    (
                        Identifier::new(gen.context, "slots"),
                        IntegerAttribute::new(gen.i64_ty, (rounded / granule) as i64).into(),
                    ),
                ]);
            }
        }

        // #353: a site sema matched to a user lowering keeps the builtin's
        // allocation half -- the alloca, the offsets, the space propagation all hang
        // off the vx.transfer op -- and skips its copy and barrier: `user_lowered`
        // is the C++ side's signal. The body is then inlined right here with its
        // (src, dst) parameters bound to the source value and the placed tile.
        // Inlined, not called: a func.call inside the kernel region silently costs
        // the kernel its device twin (`isDeviceLowerableDialect` excludes func).
        let user_lowering = self.lowering.as_ref().and_then(|(f, t, topo)| {
            gen.transfer_impls
                .get(&(f.name(), t.name(), topo.clone()))
                .cloned()
        });
        if user_lowering.is_some() {
            transfer_builder = transfer_builder.add_attributes(&[(
                Identifier::new(gen.context, "user_lowered"),
                melior::ir::attribute::Attribute::unit(gen.context),
            )]);
        }

        // A `transfer_async`: a device copies in the background until a use of the tensor.
        if self.is_async {
            transfer_builder = transfer_builder.add_attributes(&[(
                Identifier::new(gen.context, "async"),
                melior::ir::attribute::Attribute::unit(gen.context),
            )]);
        }

        let transfer_op = transfer_builder
            .add_results(&[target_ty])
            .build()
            .expect("Failed to build vx.transfer operation");

        let result_val: Value<'c, 'c> = transfer_op.result(0)?.into();
        block.append_operation(transfer_op);

        let mut block = block;
        if let Some(body_fn) = user_lowering {
            // The body is another function's code pasted into this one's scope, and the
            // generator's name maps are FLAT -- no scoping, no shadowing, no unwind.
            // Snapshot all three and restore them wholesale rather than hand-saving the
            // two parameter names: a `let` in the body must not outlive it, the body's
            // loop variable must not clobber the site's, and `allocs` must not go on
            // claiming a name is behind an alloca after that name means something else
            // again. Every one of those was reproduced before this snapshot existed --
            // a silently wrong answer, an out-of-bounds store, and an ICE respectively.
            let saved_env = gen.env.clone();
            let saved_ast_env = gen.ast_env.clone();
            let saved_allocs = gen.allocs.clone();
            let saved_returned = gen.has_returned;
            // An `assert` in the body is a fact about the body, not about the rest of the caller.
            let saved_facts = gen.assert_facts.len();

            let src_sym = body_fn.params[0].0.clone();
            let dst_sym = body_fn.params[1].0.clone();
            gen.env.insert(src_sym.clone(), (src_val, src_ty));
            gen.env.insert(dst_sym.clone(), (result_val, target_ty));
            gen.ast_env
                .insert(src_sym.clone(), body_fn.params[0].1.clone());
            gen.ast_env
                .insert(dst_sym.clone(), body_fn.params[1].1.clone());
            // The tiles are values here, not alloca slots. A stale `allocs` entry from
            // a same-named binding at the site makes every read of the tile dereference
            // it.
            gen.allocs.remove(src_sym.as_ref());
            gen.allocs.remove(dst_sym.as_ref());

            for stmt in &body_fn.body {
                // The trailing `return` exists because every Vx function returns; an
                // inlined lowering returns nothing (the placed tile is the transfer's
                // own result). A return anywhere else would return from the CALLER --
                // refused in the checker, not here (E6021).
                if matches!(stmt, syntax::Statement::Return(_)) {
                    continue;
                }
                if let Some(next) = gen.generate_statement(stmt, block)? {
                    block = next;
                }
            }

            gen.env = saved_env;
            gen.ast_env = saved_ast_env;
            gen.allocs = saved_allocs;
            gen.has_returned = saved_returned;
            gen.assert_facts.truncate(saved_facts);
        }

        Ok((result_val, target_ty, block))
    }
}

/// Lowers the arguments of `grad`, `vjp` or `jvp`. Each scalar argument takes the type of its
/// parameter, as in an ordinary call, because Enzyme does not convert them.
fn lower_autodiff_args<'c>(
    gen: &mut MeliorGenerator<'c>,
    args: &[Expr],
    param_tys: &[Type<'c>],
    block: melior::ir::BlockRef<'c, 'c>,
    arg_vals: &mut Vec<Value<'c, 'c>>,
    enzyme_arg_types: &mut Vec<Type<'c>>,
) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
    assert_eq!(args.len(), param_tys.len());
    let mut current_b = block;
    for (arg, &param_ty) in args.iter().zip(param_tys) {
        let prev_expected = gen.expected_type;
        gen.expected_type = Some(param_ty);
        let (mut v, ty, new_b) = gen.generate_expr(arg, current_b)?;
        gen.expected_type = prev_expected;
        current_b = new_b;
        if ty != param_ty && !gen.is_memref(&ty) && !gen.is_memref(&param_ty) {
            v = gen.coerce_type(&current_b, v, ty, param_ty)?;
            enzyme_arg_types.push(param_ty);
        } else {
            enzyme_arg_types.push(ty);
        }
        arg_vals.push(v);
    }
    Ok(current_b)
}

impl<'c> LowerToMelior<'c> for GradExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let GradExpr {
            target_fn,
            args,
            span: _,
        } = self;
        let (ret_ty, orig_arg_types) = gen
            .functions
            .get(target_fn)
            .cloned()
            .expect("Function not found");

        let fn_ty = melior::ir::r#type::FunctionType::new(gen.context, &orig_arg_types, &[ret_ty]);
        let const_op = OperationBuilder::new("func.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                FlatSymbolRefAttribute::new(gen.context, target_fn).into(),
            )])
            .add_results(&[fn_ty.into()])
            .build()?;
        let const_ref = block.append_operation(const_op);
        let target_fn_val = const_ref.result(0)?.into();

        let mut arg_vals = vec![target_fn_val];
        let mut enzyme_arg_types = vec![fn_ty.into()];

        let current_b = lower_autodiff_args(
            gen,
            args,
            &orig_arg_types,
            block,
            &mut arg_vals,
            &mut enzyme_arg_types,
        )?;

        let enzyme_name = emit_enzyme_decl(gen, "grad", target_fn, &enzyme_arg_types, ret_ty);

        let name_attr = FlatSymbolRefAttribute::new(gen.context, &enzyme_name);
        let call_op = OperationBuilder::new("func.call", gen.loc())
            .add_operands(&arg_vals)
            .add_results(&[ret_ty])
            .add_attributes(&[(Identifier::new(gen.context, "callee"), name_attr.into())])
            .build()?;

        let call_ref = current_b.append_operation(call_op);
        Ok((call_ref.result(0)?.into(), ret_ty, current_b))
    }
}

impl<'c> LowerToMelior<'c> for VjpExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let VjpExpr {
            target_fn,
            args,
            cotangent,
            span: _,
        } = self;
        let (ret_ty, orig_arg_types) = gen
            .functions
            .get(target_fn)
            .cloned()
            .expect("Function not found");

        let fn_ty = melior::ir::r#type::FunctionType::new(gen.context, &orig_arg_types, &[ret_ty]);
        let const_op = OperationBuilder::new("func.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                FlatSymbolRefAttribute::new(gen.context, target_fn).into(),
            )])
            .add_results(&[fn_ty.into()])
            .build()?;
        let const_ref = block.append_operation(const_op);
        let target_fn_val = const_ref.result(0)?.into();

        let mut arg_vals = vec![target_fn_val];
        let mut enzyme_arg_types = vec![fn_ty.into()];

        let current_b = lower_autodiff_args(
            gen,
            args,
            &orig_arg_types,
            block,
            &mut arg_vals,
            &mut enzyme_arg_types,
        )?;

        // For a scalar VJP in Enzyme, we just compute the gradient (implicitly seed=1.0)
        // and then multiply by the cotangent seed.
        let enzyme_name = emit_enzyme_decl(gen, "grad", target_fn, &enzyme_arg_types, ret_ty);

        let name_attr = FlatSymbolRefAttribute::new(gen.context, &enzyme_name);
        let call_op = OperationBuilder::new("func.call", gen.loc())
            .add_operands(&arg_vals)
            .add_results(&[ret_ty])
            .add_attributes(&[(Identifier::new(gen.context, "callee"), name_attr.into())])
            .build()?;

        let call_ref = current_b.append_operation(call_op);
        let grad_val = call_ref.result(0)?.into();

        let (c_val, _, current_b) = gen.generate_expr(cotangent, current_b)?;

        // Multiply grad by cotangent
        let is_float = ret_ty.to_string().contains("f32")
            || ret_ty.to_string().contains("f64")
            || ret_ty.to_string().contains("f16")
            || ret_ty.to_string().contains("bf16");
        let op_name = if is_float { "arith.mulf" } else { "arith.muli" };
        let mul_op = OperationBuilder::new(op_name, gen.loc())
            .add_operands(&[grad_val, c_val])
            .add_results(&[ret_ty])
            .build()?;
        let mul_ref = current_b.append_operation(mul_op);

        Ok((mul_ref.result(0)?.into(), ret_ty, current_b))
    }
}

impl<'c> LowerToMelior<'c> for JvpExpr {
    type Output = Result<(Value<'c, 'c>, Type<'c>, melior::ir::BlockRef<'c, 'c>), LowerError>;
    fn lower(
        &self,
        gen: &mut MeliorGenerator<'c>,
        block: melior::ir::BlockRef<'c, 'c>,
    ) -> Self::Output {
        let JvpExpr {
            target_fn,
            args,
            tangent,
            span: _,
        } = self;
        let (ret_ty, orig_arg_types) = gen
            .functions
            .get(target_fn)
            .cloned()
            .expect("Function not found");

        let fn_ty = melior::ir::r#type::FunctionType::new(gen.context, &orig_arg_types, &[ret_ty]);
        let const_op = OperationBuilder::new("func.constant", gen.loc())
            .add_attributes(&[(
                Identifier::new(gen.context, "value"),
                FlatSymbolRefAttribute::new(gen.context, target_fn).into(),
            )])
            .add_results(&[fn_ty.into()])
            .build()?;
        let const_ref = block.append_operation(const_op);
        let target_fn_val = const_ref.result(0)?.into();

        let mut arg_vals = vec![target_fn_val];
        let mut enzyme_arg_types = vec![fn_ty.into()];

        let current_b = lower_autodiff_args(
            gen,
            args,
            &orig_arg_types,
            block,
            &mut arg_vals,
            &mut enzyme_arg_types,
        )?;

        let (t_val, t_ty, current_b) = gen.generate_expr(tangent, current_b)?;
        arg_vals.push(t_val);
        enzyme_arg_types.push(t_ty);

        // Enzyme intercepts `__enzyme_fwddiff` for forward mode.
        let enzyme_name = emit_enzyme_decl(gen, "fwddiff", target_fn, &enzyme_arg_types, ret_ty);

        let name_attr = FlatSymbolRefAttribute::new(gen.context, &enzyme_name);
        let call_op = OperationBuilder::new("func.call", gen.loc())
            .add_operands(&arg_vals)
            .add_results(&[ret_ty])
            .add_attributes(&[(Identifier::new(gen.context, "callee"), name_attr.into())])
            .build()?;

        let call_ref = current_b.append_operation(call_op);
        Ok((call_ref.result(0)?.into(), ret_ty, current_b))
    }
}

/// The `?n` facts of the tensor parameters this region reads, assumed at the entry of the
/// kernel body, in parameter order. Only names the region reads: an assume for a tensor the
/// body never touches would make the kernel take an operand it did not need.
fn assume_mult_of_params<'c>(
    gen: &mut MeliorGenerator<'c>,
    this: &syntax::SpawnOnExpr,
    body_block: melior::ir::BlockRef<'c, 'c>,
) -> Result<(), LowerError> {
    let mut used = std::collections::HashSet::new();
    for s in &this.stmts {
        super::seam_cert::collect_stmt_idents(s, &mut used);
    }
    if let Some(r) = &this.ret {
        super::seam_cert::collect_expr_idents(r, &mut used);
    }
    // Cloned out of `gen` so the loop below can reach `gen.env` while the names are held.
    let candidates: Vec<(crate::symbol::Symbol, Vec<(usize, u64)>)> = gen
        .extent_mults
        .iter()
        .filter(|(name, _)| {
            used.contains(name.as_ref())
                && gen
                    .ast_env
                    .get(name)
                    .and_then(tensor_dims_of)
                    .is_some_and(|dims| dims.iter().any(|d| matches!(d, syntax::Dim::Dyn(_))))
        })
        .cloned()
        .collect();
    for (name, mults) in candidates {
        let Some(&(val, mlir_ty)) = gen.env.get(&name) else {
            continue;
        };
        super::assume_extents_are_multiples(gen, val, mlir_ty, &mults, body_block)?;
    }
    Ok(())
}
