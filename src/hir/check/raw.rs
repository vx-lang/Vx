//===- check/raw.rs - The raw:: transfer-lowering primitives ----*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The eight `raw::` primitives an `impl transfer` lowering is written in, and the
// obligations each one carries (Vx#353; the table lives in
// docs/custom_transfer_contract.md). The primitives are *indexed, not addressed*:
// every one takes a typed tile plus an element index, none takes or produces an
// address. That single restriction is what keeps the contract's placement and
// visibility constraints -- placement and space visibility -- mechanically checkable.
//
// Discharge follows the contract doc's split exactly:
//   * bounds        -> the existing `SmtProver` (`prove_expr`), refused when
//                      unprovable unless inside `unsafe`, which records the
//                      asserted obligation instead -- the same standing an
//                      unverified `spec:` figure has;
//   * spaces        -> a table lookup against the declaring topologies'
//                      `visible:` lists (no prover);
//   * exclusivity   -> the borrow checker, unchanged (`&mut` on the store side);
//   * capability    -> a machine-file lookup: `raw::async_copy` is legal only
//                      when a declared topology edge carries `copy_engine`;
//   * barrier shape -> a conservative control-flow check: `raw::barrier()` is
//                      legal only as a top-level statement of the body;
//   * async order   -> a forward walk whose reject is the seam obligation
//                      (an unwaited copy that gets read = a reachable stale
//                      read, the same fact `hir/seam.rs` refuses).
//
// Everything here runs on the surface AST. The walkers match `Expr` and
// `Statement` exhaustively -- no catch-all arm -- so adding a syntax node the
// walk does not know about fails the build instead of silently skipping a
// `raw::` call nested inside it.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use super::vec_elements::VecChange;
use crate::diagnostic::{DiagnosticCode, SourceSpan};
use crate::hir::check_state::Fact;
use crate::syntax::expr::{Expr, FunctionCallExpr, LogicalOpExpr, NumberExpr, RelationalOpExpr};
use crate::syntax::stmt::Statement;
use crate::syntax::{Dim, LogicalOp, RelationalOp, Span};

/// The eight primitive names, for the unknown-name diagnostic.
const RAW_PRIMITIVES: &[&str] = &[
    "extent",
    "lane",
    "lanes",
    "load",
    "store",
    "barrier",
    "async_copy",
    "async_wait",
];

/// What a tile argument resolved to: its element type and, when every declared
/// dimension is a literal, its element count.
struct TileInfo {
    elem: crate::syntax::ElementType,
    static_extent: Option<u64>,
    name: crate::symbol::Symbol,
}

impl<'a> TypeChecker<'a> {
    /// Type one `raw::<prim>` call. Called from `resolve_intrinsic_function`, so this
    /// runs before any user-code lookup: the `raw::` prefix is reserved whether or not
    /// the call is legal where it appears.
    pub(crate) fn check_raw_primitive(
        &mut self,
        prim: &str,
        args: &[Expr],
        arg_types: &[Type],
        call_span: Span,
    ) -> Type {
        let unit = || Type::Struct("void".into(), None);
        let i64_ty = Type::Scalar(crate::syntax::ElementType::I64);
        let span = Some(SourceSpan::from_ast_span(&call_span));

        // A speculative probe (a method-call rewrite trying shapes) must not emit
        // diagnostics or run prover obligations -- it would double every error at the
        // real check. Answer with the primitive's type and nothing else.
        if self.speculating {
            return match prim {
                "extent" | "lane" | "lanes" => i64_ty,
                "load" => arg_types
                    .first()
                    .and_then(|t| Self::as_tensor_operand(t).map(|(e, _, _)| e.clone()))
                    .map(Type::Scalar)
                    .unwrap_or_else(unit),
                _ => unit(),
            };
        }

        // A closure runs when it is called, not when the lowering runs, so a primitive
        // inside one escapes every whole-body guarantee (barrier reachability, the async
        // walk). Refused at typing -- the only place that reliably sees closure bodies,
        // since they are lifted out before the whole-body scan runs.
        if !self.mono.closure_captures_stack.is_empty() {
            self.errors.error_with_code(
                DiagnosticCode::E6017,
                format!(
                    "`raw::{prim}` cannot be used inside a closure: a lowering's moves \
                     must run when the lowering runs"
                ),
                span,
            );
            return unit();
        }

        // The floor property: outside an `impl Transfer` body the names do not resolve.
        let Some((from, to, machine)) = self.seam.lowering_edge.clone() else {
            self.errors.error_with_code(
                DiagnosticCode::E6017,
                format!(
                    "`raw::{prim}` is a transfer-lowering primitive; it is only legal inside \
                     an `impl transfer` body (docs/custom_transfer_contract.md)"
                ),
                span,
            );
            return unit();
        };

        let arity = |n: usize, checker: &mut Self| {
            if args.len() != n {
                checker.errors.error_with_code(
                    DiagnosticCode::E6017,
                    format!("`raw::{prim}` expects {n} argument(s), got {}", args.len()),
                    Some(SourceSpan::from_ast_span(&call_span)),
                );
                false
            } else {
                true
            }
        };

        match prim {
            "extent" => {
                if arity(1, self) {
                    self.raw_tile_arg(prim, &args[0], &arg_types[0], false, &call_span);
                }
                i64_ty
            }
            "lane" | "lanes" => {
                arity(0, self);
                i64_ty
            }
            "load" => {
                if !arity(2, self) {
                    return unit();
                }
                self.raw_index_arg(prim, &arg_types[1], &call_span);
                match self.raw_tile_arg(prim, &args[0], &arg_types[0], false, &call_span) {
                    Some(tile) => {
                        let elem = tile.elem.clone();
                        self.raw_bounds_obligation(prim, &args[1], &[tile], &call_span);
                        Type::Scalar(elem)
                    }
                    None => unit(),
                }
            }
            "store" => {
                if !arity(3, self) {
                    return unit();
                }
                self.raw_index_arg(prim, &arg_types[1], &call_span);
                if let Some(tile) =
                    self.raw_tile_arg(prim, &args[0], &arg_types[0], true, &call_span)
                {
                    // #240 identical-only assignability: the stored value must be exactly the
                    // tile's element type, no widening.
                    if arg_types[2] != Type::Scalar(tile.elem.clone()) {
                        self.errors.error_with_code(
                            DiagnosticCode::E6017,
                            format!(
                                "`raw::store` writes a {:?} tile but the value has type {:?}",
                                tile.elem, arg_types[2]
                            ),
                            Some(SourceSpan::from_ast_span(&call_span)),
                        );
                    }
                    self.raw_bounds_obligation(prim, &args[1], &[tile], &call_span);
                }
                unit()
            }
            "barrier" => {
                arity(0, self);
                unit()
            }
            "async_copy" => {
                if !arity(3, self) {
                    return unit();
                }
                self.raw_index_arg(prim, &arg_types[2], &call_span);
                // Capability, not choice: THIS lowering's machine must declare the engine on
                // its own edge. Another machine declaring `copy_engine` on a like-named edge
                // is another machine's hardware -- the lookup used to scan every declared
                // topology, so one machine's declaration armed every machine's lowerings for
                // that edge pair (found by review, Vx#353). Absence of the declaration IS
                // absence of the capability.
                if !self.edge_has_copy_engine(&from, &to, &machine) {
                    self.errors.error_with_code(
                        DiagnosticCode::E6020,
                        format!(
                            "`raw::async_copy` needs a copy engine on {} -> {}, and \
                             Topology::{} does not declare one there. Add `copy_engine` to \
                             {}'s own edge (`transfer Memory::{} -> Memory::{} copy_engine`) \
                             if its hardware has the engine -- another machine declaring it \
                             on a like-named edge is not this machine's capability",
                            from.name(),
                            to.name(),
                            machine,
                            machine,
                            from.name(),
                            to.name()
                        ),
                        Some(SourceSpan::from_ast_span(&call_span)),
                    );
                }
                let dst = self.raw_tile_arg(prim, &args[0], &arg_types[0], true, &call_span);
                let src = self.raw_tile_arg(prim, &args[1], &arg_types[1], false, &call_span);
                let tiles: Vec<TileInfo> = dst.into_iter().chain(src).collect();
                if !tiles.is_empty() {
                    self.raw_bounds_obligation(prim, &args[2], &tiles, &call_span);
                }
                unit()
            }
            "async_wait" => {
                arity(0, self);
                unit()
            }
            _ => {
                self.errors.error_with_code(
                    DiagnosticCode::E6017,
                    format!(
                        "unknown primitive `raw::{prim}`; the primitive set is raw::{{{}}}",
                        RAW_PRIMITIVES.join(", ")
                    ),
                    span,
                );
                unit()
            }
        }
    }

    /// A tile argument must be a bare identifier (indexed, not addressed: no expression
    /// computes a tile) whose type peels to a tensor. `need_mut` additionally demands the
    /// `&mut` the store side of the contract requires -- exclusivity itself stays the
    /// borrow checker's job.
    fn raw_tile_arg(
        &mut self,
        prim: &str,
        arg: &Expr,
        arg_ty: &Type,
        need_mut: bool,
        call_span: &Span,
    ) -> Option<TileInfo> {
        let span = Some(SourceSpan::from_ast_span(call_span));
        let Expr::Identifier(id) = arg else {
            self.errors.error_with_code(
                DiagnosticCode::E6017,
                format!(
                    "the tile argument of `raw::{prim}` must be a bare name -- the primitives \
                     are indexed, not addressed, so no expression can compute a tile"
                ),
                span,
            );
            return None;
        };
        // The name must be one of the lowering's own parameters. A local alias
        // (`let d2 = dst`) would carry the same tensor type but a different name, and a
        // different name is invisible to the async-discipline walk -- reviewed and
        // reproduced: the alias read an in-flight destination without a diagnostic.
        // Locals also have no place in the edge's space mapping (a stack array is in
        // neither `from` nor `to`).
        if !self.seam.lowering_params.contains(&id.name) {
            self.errors.error_with_code(
                DiagnosticCode::E6017,
                format!(
                    "`{}` is not a parameter of this lowering; `raw::{prim}` moves only \
                     the tiles the transfer is given, not local copies or aliases",
                    id.name
                ),
                span,
            );
            return None;
        }
        if need_mut && !matches!(arg_ty, Type::Borrow { is_mut: true, .. }) {
            self.errors.error_with_code(
                DiagnosticCode::E6017,
                format!(
                    "`raw::{prim}` writes into `{}`, which must be held by `&mut`",
                    id.name
                ),
                span.clone(),
            );
        }
        let Some((elem, dims, _)) = Self::as_tensor_operand(arg_ty) else {
            self.errors.error_with_code(
                DiagnosticCode::E6017,
                format!(
                    "`{}` is not a tile: `raw::{prim}` needs a tensor-typed parameter, \
                     got {:?}",
                    id.name, arg_ty
                ),
                span,
            );
            return None;
        };
        Some(TileInfo {
            elem: elem.clone(),
            static_extent: Self::static_extent_of_dims(dims),
            name: id.name.clone(),
        })
    }

    /// The element count when every declared dimension is a literal; `None` otherwise.
    fn static_extent_of_dims(dims: &[Dim]) -> Option<u64> {
        let mut product: u64 = 1;
        for d in dims {
            let v: u64 = d.literal()?.parse().ok()?;
            product = product.checked_mul(v)?;
        }
        Some(product)
    }

    /// Indices are integers. Both i32 and i64 are accepted -- a bare literal defaults to
    /// i32 (#240) and the extent-driven form `for i in 0..raw::extent(t)` binds i64, and
    /// rejecting either would force a cast that proves nothing.
    fn raw_index_arg(&mut self, prim: &str, ty: &Type, call_span: &Span) {
        use crate::syntax::ElementType::*;
        if !matches!(ty, Type::Scalar(I32) | Type::Scalar(I64)) {
            self.errors.error_with_code(
                DiagnosticCode::E6017,
                format!("the index of `raw::{prim}` must be an integer, got {ty:?}"),
                Some(SourceSpan::from_ast_span(call_span)),
            );
        }
    }

    /// Discharge `0 <= i < extent(t)` for every tile the call touches, through the same
    /// `prove_expr` refutation loop `Verified<T>` uses. Unprovable is an error -- unless
    /// the call sits in an `unsafe` block, which records the asserted obligation as a
    /// warning instead, the same standing an unverified `spec:` figure has. Note the
    /// prover fails CLOSED when z3 is absent (Vx#374): the obligation is reported as
    /// undischarged rather than quietly treated as proved.
    fn raw_bounds_obligation(
        &mut self,
        prim: &str,
        index: &Expr,
        tiles: &[TileInfo],
        call_span: &Span,
    ) {
        let span = Some(SourceSpan::from_ast_span(call_span));
        // No pre-check that z3 exists. There was one, and it was written when the prover failed
        // OPEN without a solver -- a missing z3 turned every bounds obligation into a silent yes,
        // so this warned once per obligation to keep that visible. Vx#374 made the prover fail
        // CLOSED, which reports a missing solver itself and reports it accurately, so the guard
        // now compensates for behaviour that no longer exists. It also cost a `z3 --version`
        // spawn per obligation unless cached, and the cache was a process-global (Vx#381).
        let idx = self.fold_raw_extent(index);
        for tile in tiles {
            let Some(extent) = tile.static_extent else {
                let msg = format!(
                    "the extent of `{}` is not static, so the bounds of `raw::{prim}` \
                     cannot be proven",
                    tile.name
                );
                self.unsafe_op_seen = true;
                if self.in_unsafe_block {
                    self.errors
                        .push_warning(format!("{msg}; asserted, not proven (unsafe)"));
                } else {
                    self.errors
                        .error_with_code(DiagnosticCode::E6018, msg, span.clone());
                }
                continue;
            };
            let obligation = Expr::LogicalOp(LogicalOpExpr {
                lhs: Box::new(Expr::RelationalOp(RelationalOpExpr {
                    lhs: Box::new(idx.clone()),
                    op: RelationalOp::Ge,
                    rhs: Box::new(Self::number_expr(0)),
                    span: Span::default(),
                    operand_ty: None,
                })),
                op: LogicalOp::And,
                rhs: Box::new(Expr::RelationalOp(RelationalOpExpr {
                    lhs: Box::new(idx.clone()),
                    op: RelationalOp::Lt,
                    rhs: Box::new(Self::number_expr(extent as i64)),
                    span: Span::default(),
                    operand_ty: None,
                })),
                span: Span::default(),
            });
            if self.prove_expr(&obligation) {
                continue;
            }
            let msg = format!(
                "cannot prove the index of `raw::{prim}` stays inside `{}` \
                 (needs 0 <= index < {extent})",
                tile.name
            );
            self.unsafe_op_seen = true;
            if self.in_unsafe_block {
                self.errors
                    .push_warning(format!("{msg}; asserted, not proven (unsafe)"));
            } else {
                self.errors.error_with_code(
                    DiagnosticCode::E6018,
                    format!(
                        "{msg}. Prove it with a loop bound or invariant, or assert it \
                             in an `unsafe` block"
                    ),
                    span.clone(),
                );
            }
        }
    }

    fn number_expr(v: i64) -> Expr {
        Expr::Number(NumberExpr {
            written: None,
            value: v.to_string().into(),
            ty: None,
            span: Span::default(),
        })
    }

    /// Replace `raw::extent(t)` with its literal element count wherever `t` is in scope
    /// with a statically shaped tensor type. The prover cannot lower a function call, so
    /// without this fold every fact and obligation mentioning an extent is unprovable.
    /// Only the operator shapes facts are built from are walked; anything else is
    /// returned as written.
    pub(crate) fn fold_raw_extent(&self, e: &Expr) -> Expr {
        match e {
            Expr::FunctionCall(fc) if fc.name.as_ref() == "raw::extent" && fc.args.len() == 1 => {
                if let Expr::Identifier(id) = &fc.args[0] {
                    if let Some((ty, _)) = self.lookup(id.name.as_ref()) {
                        if let Some((_, dims, _)) = Self::as_tensor_operand(ty) {
                            if let Some(n) = Self::static_extent_of_dims(dims) {
                                return Self::number_expr(n as i64);
                            }
                        }
                    }
                }
                e.clone()
            }
            // Each operator is built from its folded operands. A clone of the operator first
            // would copy its whole subtree at every level.
            Expr::BinaryOp(b) => Expr::BinaryOp(BinaryOpExpr {
                lhs: Box::new(self.fold_raw_extent(&b.lhs)),
                op: b.op.clone(),
                rhs: Box::new(self.fold_raw_extent(&b.rhs)),
                span: b.span,
                operand_ty: b.operand_ty.clone(),
            }),
            Expr::RelationalOp(r) => Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(self.fold_raw_extent(&r.lhs)),
                op: r.op.clone(),
                rhs: Box::new(self.fold_raw_extent(&r.rhs)),
                span: r.span,
                operand_ty: r.operand_ty.clone(),
            }),
            Expr::LogicalOp(l) => Expr::LogicalOp(LogicalOpExpr {
                lhs: Box::new(self.fold_raw_extent(&l.lhs)),
                op: l.op.clone(),
                rhs: Box::new(self.fold_raw_extent(&l.rhs)),
                span: l.span,
            }),
            Expr::UnaryOp(u) => Expr::UnaryOp(UnaryOpExpr {
                op: u.op.clone(),
                expr: Box::new(self.fold_raw_extent(&u.expr)),
                span: u.span,
            }),
            _ => e.clone(),
        }
    }

    /// Does `machine`'s own declaration of the edge `from -> to` carry a copy engine?
    ///
    /// Scoped to one topology on purpose. The unscoped form ("does ANY declared topology's
    /// edge carry it") let a lowering for Hopper use `raw::async_copy` because Ampere
    /// declared `copy_engine` on its own like-named edge -- one machine's capability arming
    /// another machine's code, which is the conflation the `for Topology::X` clause exists
    /// to remove.
    pub(crate) fn edge_has_copy_engine(
        &self,
        from: &crate::syntax::MemorySpace,
        to: &crate::syntax::MemorySpace,
        machine: &str,
    ) -> bool {
        self.env
            .topologies
            .values()
            .filter(|t| t.name.as_ref() == machine)
            .any(|t| {
                t.descriptor
                    .transfers
                    .iter()
                    .any(|e| &e.from == from && &e.to == to && e.copy_engine)
            })
    }

    /// The whole-body half of the lowering obligations, run once after every lowering body has
    /// been type-checked (the per-call-site half lives in `check_raw_primitive`). Checks,
    /// per `impl transfer from -> to`:
    ///
    ///   * the edge exists on some declared topology (warning if not: the lowering is
    ///     carried but nothing can execute it), and every topology that declares it can
    ///     see both endpoint spaces (E6022, the space-visibility constraint);
    ///   * `raw::barrier()` appears only as a top-level statement (E6019) and never
    ///     inside a closure (E6017);
    ///   * async-copy discipline: no read or write of a destination while a copy into it
    ///     is outstanding, no copies leaking past the body or a loop iteration (E6021);
    ///   * a body that publishes (stores or async-copies) in a lowering for a
    ///     synchronizing edge ends with `raw::barrier()` (E6021) -- the syntactic form
    ///     of the seam obligation: without the trailing barrier the transfer is
    ///     `Relaxed {{ published }}` and `hir/seam.rs`'s stale read is reachable.
    pub fn check_transfer_impl_bodies(&mut self, impls: &[crate::syntax::TransferImplDecl]) {
        // An error with no place of its own points at the lowering.
        let outside = self.errors.here();
        for t in impls {
            self.errors.point_at(&t.place, &outside);
            // The topology this lowering is FOR, and its declaration of this edge. Before the
            // `for` clause existed this had to search every declared topology for one that
            // declared the edge, and then hold every one of them to the visibility rule --
            // including machines the lowering was never written for. Now it names its machine,
            // so the check applies to that machine.
            let declaring: Vec<(
                &crate::symbol::Symbol,
                &Vec<crate::syntax::MemorySpace>,
                &crate::arch::TransferEdge,
            )> = self
                .env
                .topologies
                .values()
                .filter(|topo| topo.name.as_ref() == t.topology.display_name())
                .flat_map(|topo| {
                    topo.descriptor
                        .transfers
                        .iter()
                        .filter(|e| e.from == t.from && e.to == t.to)
                        .map(move |e| (&topo.name, &topo.descriptor.visibility, e))
                })
                .collect();

            // The whole-body checks and the edge-level checks below apply to lowerings
            // written against the primitives. A body predating them that never says `raw::` is
            // carried code -- warning it (or refusing its edge) would fail every
            // existing program the moment a fleet file declares the edge.
            let scans: Vec<RawScan> = t
                .methods
                .iter()
                .map(|f| {
                    let mut scan = RawScan::default();
                    scan_stmts(&f.body, false, &mut scan);
                    scan
                })
                .collect();
            let uses_raw = scans.iter().any(|s| !s.calls.is_empty());

            if uses_raw && declaring.is_empty() {
                self.errors.push_warning(format!(
                    "`impl Transfer<Memory::{}, Memory::{}> for Topology::{}` matches no declared \
                     topology edge; the lowering is carried but nothing can execute it",
                    t.from.name(),
                    t.to.name(),
                    t.topology.display_name()
                ));
            }
            if uses_raw {
                for (topo_name, vis, _) in &declaring {
                    for space in [&t.from, &t.to] {
                        // The host side of a host link is exempt: every declared topology
                        // reaches CPU_DRAM by construction (the unified-memory rule in
                        // `arch.rs::is_type_accessible`), and the shipped fleet files all
                        // declare host edges without listing CPU_DRAM as visible.
                        if matches!(space, crate::syntax::MemorySpace::CPUDRAM) {
                            continue;
                        }
                        if !vis.contains(space) {
                            self.errors.error_with_code(
                                DiagnosticCode::E6022,
                                format!(
                                    "topology {} declares the edge {} -> {} but cannot see \
                                     Memory::{}; a lowering for this edge would run on a \
                                     part that cannot address the space it moves bytes \
                                     through (the space-visibility constraint)",
                                    topo_name,
                                    t.from.name(),
                                    t.to.name(),
                                    space.name()
                                ),
                                None,
                            );
                        }
                    }
                }
            }
            // The body requires a trailing barrier only when some declaring topology grades
            // the edge synchronizing (the default). An edge every topology declares relaxed
            // has opted out of the visibility guarantee -- and gets the seam engine's
            // W1027 treatment at the declaration instead.
            let edge_requires_sync =
                declaring.is_empty() || declaring.iter().any(|(_, _, e)| e.sync);

            for (f, scan) in t.methods.iter().zip(&scans) {
                if scan.calls.is_empty() {
                    continue; // Not written against the primitives (yet); it predates them.
                }

                for (name, span, in_closure) in &scan.calls {
                    if *in_closure {
                        self.errors.error_with_code(
                            DiagnosticCode::E6017,
                            format!(
                                "`{name}` cannot appear inside a closure: a lowering's \
                                 moves must run when the lowering runs"
                            ),
                            Some(SourceSpan::from_ast_span(span)),
                        );
                    }
                }

                // "Top level" sees through `unsafe { }`: wrapping the body in unsafe is
                // the documented escape for unprovable bounds, and it must not demote the
                // barrier inside it to "under control flow".
                let top = top_level_view(&f.body);

                // Every barrier must be one of the body's own top-level statements.
                let top_level_barriers: Vec<*const Expr> = top
                    .iter()
                    .filter_map(|s| match s {
                        Statement::ExprStmt(es) if is_raw_call(&es.expr, "raw::barrier") => {
                            Some(&es.expr as *const Expr)
                        }
                        _ => None,
                    })
                    .collect();
                for (ptr, span) in &scan.barriers {
                    if !top_level_barriers.contains(ptr) {
                        self.errors.error_with_code(
                            DiagnosticCode::E6019,
                            "`raw::barrier()` must be reachable by every lane, and inside \
                             an `if`, `match`, or loop the compiler cannot guarantee \
                             that. Move the barrier to the top level of the body"
                                .to_string(),
                            Some(SourceSpan::from_ast_span(span)),
                        );
                    }
                }

                // A publishing lowering on a synchronizing edge has ONE exit, at the
                // bottom, past the barrier. An early return would leave a path that
                // publishes and exits unsynchronized -- and if the exit is taken by some
                // lanes only, the remaining lanes wait at a barrier the exited lanes
                // never reach. Reviewed and reproduced before this check existed.
                let final_return: Option<*const Statement> = match top.last() {
                    Some(s @ Statement::Return(_)) => Some(*s as *const Statement),
                    _ => None,
                };
                // Unconditional, for every lowering on every edge grade: the body is
                // INLINED at the transfer site, so a `return` anywhere but the bottom
                // returns from the function that contains the transfer. Reproduced
                // before this dropped its edge-grade guard: a lowering on a `relaxed`
                // edge returned 7 out of `main`, skipping the rest of the program, and
                // the same shape inside a kernel produced invalid IR. On a
                // synchronizing edge the rule is also what keeps every path past the
                // trailing barrier.
                for (ptr, span) in &scan.returns {
                    if Some(*ptr) != final_return {
                        self.errors.error_with_code(
                            DiagnosticCode::E6021,
                            "`return` before the end of a lowering: the body is inlined \
                             at the transfer site, so this would return from whatever \
                             function performs the transfer. A lowering returns once, \
                             at the bottom"
                                .to_string(),
                            Some(SourceSpan::from_ast_span(span)),
                        );
                    }
                }

                // Forward walk for the async discipline. Early exits are real exits: a
                // `return` records its in-flight state, and the leak check below unions
                // every way out of the body.
                let mut state = DiscState::default();
                let mut cx = WalkCx::default();
                self.discipline_stmts(&f.body, &mut state, &mut cx);
                let mut leaks = state.outstanding;
                for exit in cx.fn_exits {
                    for (tile, span) in exit {
                        leaks.entry(tile).or_insert(span);
                    }
                }
                for (tile, span) in &leaks {
                    self.errors.error_with_code(
                        DiagnosticCode::E6021,
                        format!(
                            "`raw::async_copy` into `{tile}` has no matching \
                             `raw::async_wait` on some path out of the body; the copy \
                             may still be in flight when the transfer returns"
                        ),
                        Some(SourceSpan::from_ast_span(span)),
                    );
                }

                // The trailing synchronization grade (the visibility clause, syntactic form).
                if edge_requires_sync && scan.publishes {
                    // Every Vx function ends with a `return` (the language has no void
                    // functions), and a return carries no synchronization -- the barrier
                    // is the last statement BEFORE it. The return's own expression must
                    // not publish either: it runs after the barrier.
                    let mut it = top.iter().rev();
                    let mut last = it.next();
                    let mut return_publishes = false;
                    if let Some(Statement::Return(r)) = last {
                        let mut ret_scan = RawScan::default();
                        if let Some(e) = &r.expr {
                            scan_expr(e, false, &mut ret_scan);
                        }
                        return_publishes = ret_scan.publishes;
                        last = it.next();
                    }
                    let ends_with_barrier = !return_publishes
                        && matches!(
                            last,
                            Some(Statement::ExprStmt(es)) if is_raw_call(&es.expr, "raw::barrier")
                        );
                    if !ends_with_barrier {
                        let anchor = top.last().map(|s| SourceSpan::from_ast_span(&stmt_span(s)));
                        self.errors.error_with_code(
                            DiagnosticCode::E6021,
                            format!(
                                "lowering `{}` for the synchronizing edge {} -> {} writes \
                                 the destination but does not end with `raw::barrier()`, \
                                 so another lane can read stale data (the transfer \
                                 visibility rule). Add the barrier as the last statement \
                                 before the return, or declare the edge `relaxed` in the \
                                 machine file",
                                f.name,
                                t.from.name(),
                                t.to.name()
                            ),
                            anchor,
                        );
                    }
                }
            }
        }
        self.errors.point_back(outside);
    }

    /// The forward walk: statements in order, branches joined by union, and every way
    /// OUT of a block modeled -- a `return` snapshots its in-flight state for the
    /// end-of-body leak check, a `break` snapshots it for the loop-exit join, and a
    /// `continue` feeds the next iteration. Reviewed and reproduced: without these,
    /// a lane-guarded early return carried an unwaited copy straight past every check.
    fn discipline_stmts(&mut self, stmts: &[Statement], st: &mut DiscState, cx: &mut WalkCx) {
        for s in stmts {
            match s {
                Statement::LetDecl(l) => self.discipline_expr(&l.expr, st, cx),
                Statement::Return(r) => {
                    if let Some(e) = &r.expr {
                        self.discipline_expr(e, st, cx);
                    }
                    cx.fn_exits.push(st.outstanding.clone());
                }
                Statement::ExprStmt(e) => self.discipline_expr(&e.expr, st, cx),
                Statement::Assign(a) => {
                    self.discipline_expr(&a.rhs, st, cx);
                    self.discipline_expr(&a.lhs, st, cx);
                }
                Statement::CompoundAssign(c) => {
                    self.discipline_expr(&c.rhs, st, cx);
                    self.discipline_expr(&c.lhs, st, cx);
                }
                Statement::Assert(a) => self.discipline_expr(&a.expr, st, cx),
                Statement::ForLoop(fl) => {
                    self.discipline_expr(&fl.iterable, st, cx);
                    self.discipline_loop_body(&fl.body, st, cx);
                }
                Statement::Loop(lp) => {
                    self.discipline_loop_body(&lp.body, st, cx);
                }
                Statement::Break(_) => {
                    if let Some(frame) = cx.break_exits.last_mut() {
                        frame.push(st.outstanding.clone());
                    }
                }
                Statement::Continue(_) => {
                    if let Some(frame) = cx.continue_heads.last_mut() {
                        frame.push(st.outstanding.clone());
                    }
                }
                Statement::MacroCall(_) => {} // Expanded before checking; nothing survives here.
                Statement::Drop(_) | Statement::Error(_) => {}
            }
        }
    }

    /// Copies MAY stay outstanding across loop iterations -- issuing one copy per
    /// iteration and waiting once after the loop is exactly how a copy engine is used
    /// (Ampere's commit-group pattern). What a loop must not do is READ a destination a
    /// previous iteration left in flight, so the body is walked twice: the second pass
    /// starts from the first pass's exit state (with `continue` paths unioned in), which
    /// is where a read at the top of iteration N+1 meets a copy issued at the bottom of
    /// iteration N. The reported-site set keeps the repeat walk from doubling every
    /// diagnostic. The state after the loop is the union of every way out: the natural
    /// exit, every `break` snapshot, and the entry state (the loop may run zero times).
    fn discipline_loop_body(&mut self, body: &[Statement], st: &mut DiscState, cx: &mut WalkCx) {
        let entry = st.clone();
        cx.break_exits.push(Vec::new());
        cx.continue_heads.push(Vec::new());
        self.discipline_stmts(body, st, cx);
        for head in cx.continue_heads.last().cloned().unwrap_or_default() {
            for (tile, span) in head {
                st.outstanding.entry(tile).or_insert(span);
            }
        }
        self.discipline_stmts(body, st, cx);
        let breaks = cx.break_exits.pop().unwrap_or_default();
        cx.continue_heads.pop();
        for exit in breaks {
            for (tile, span) in exit {
                st.outstanding.entry(tile).or_insert(span);
            }
        }
        for (tile, span) in entry.outstanding {
            st.outstanding.entry(tile).or_insert(span);
        }
    }

    /// Expression half of the walk: recurse in evaluation order, apply each `raw::` call's
    /// effect, and join branches by union.
    fn discipline_expr(&mut self, e: &Expr, st: &mut DiscState, cx: &mut WalkCx) {
        match e {
            Expr::FunctionCall(fc) => {
                for a in &fc.args {
                    self.discipline_expr(a, st, cx);
                }
                self.apply_call_effect(fc, st);
            }
            Expr::If(ifx) => {
                self.discipline_expr(&ifx.cond, st, cx);
                let mut then_st = st.clone();
                self.discipline_stmts(&ifx.then_block, &mut then_st, cx);
                let mut else_st = st.clone();
                if let Some(eb) = &ifx.else_block {
                    self.discipline_stmts(eb, &mut else_st, cx);
                }
                *st = then_st.union(else_st);
            }
            Expr::Match(m) => {
                self.discipline_expr(&m.expr, st, cx);
                let entry = st.clone();
                let mut joined: Option<DiscState> = None;
                for arm in &m.arms {
                    let mut arm_st = entry.clone();
                    self.discipline_stmts(&arm.body, &mut arm_st, cx);
                    joined = Some(match joined {
                        None => arm_st,
                        Some(j) => j.union(arm_st),
                    });
                }
                if let Some(j) = joined {
                    *st = j;
                }
            }
            Expr::UnsafeBlock(u) => {
                self.discipline_stmts(&u.stmts, st, cx);
                if let Some(r) = &u.ret {
                    self.discipline_expr(r, st, cx);
                }
            }
            Expr::TaskBlock(u) => {
                self.discipline_stmts(&u.stmts, st, cx);
                if let Some(r) = &u.ret {
                    self.discipline_expr(r, st, cx);
                }
            }
            Expr::ComptimeBlock(c) => {
                self.discipline_stmts(&c.stmts, st, cx);
                if let Some(r) = &c.ret {
                    self.discipline_expr(r, st, cx);
                }
            }
            Expr::SpawnOn(sp) => {
                self.discipline_stmts(&sp.stmts, st, cx);
                if let Some(r) = &sp.ret {
                    self.discipline_expr(r, st, cx);
                }
            }
            // Closures are refused outright by the scan (E6017), so their bodies are not
            // part of the discipline.
            Expr::Closure(_) => {}
            Expr::EnumVariant(ev) => {
                for a in ev.payload.iter().flatten() {
                    self.discipline_expr(a, st, cx);
                }
            }
            Expr::Transfer(tr) => self.discipline_expr(&tr.expr, st, cx),
            Expr::IndirectCall(ic) => {
                self.discipline_expr(&ic.callee, st, cx);
                for a in &ic.args {
                    self.discipline_expr(a, st, cx);
                }
            }
            Expr::Array(a) => {
                for el in &a.elements {
                    self.discipline_expr(el, st, cx);
                }
            }
            Expr::MemberAccess(m) => self.discipline_expr(&m.base, st, cx),
            Expr::IndexAccess(ix) => {
                self.discipline_expr(&ix.base, st, cx);
                self.discipline_expr(&ix.index, st, cx);
            }
            Expr::MethodCall(mc) => {
                self.discipline_expr(&mc.base, st, cx);
                for a in &mc.args {
                    self.discipline_expr(a, st, cx);
                }
            }
            Expr::BinaryOp(b) => {
                self.discipline_expr(&b.lhs, st, cx);
                self.discipline_expr(&b.rhs, st, cx);
            }
            Expr::RelationalOp(r) => {
                self.discipline_expr(&r.lhs, st, cx);
                self.discipline_expr(&r.rhs, st, cx);
            }
            Expr::LogicalOp(l) => {
                self.discipline_expr(&l.lhs, st, cx);
                self.discipline_expr(&l.rhs, st, cx);
            }
            Expr::UnaryOp(u) => self.discipline_expr(&u.expr, st, cx),
            Expr::Borrow(b) => self.discipline_expr(&b.expr, st, cx),
            Expr::Dereference(d) => self.discipline_expr(&d.expr, st, cx),
            Expr::StructInit(si) => {
                for (_, fe) in &si.fields {
                    self.discipline_expr(fe, st, cx);
                }
            }
            Expr::Range(r) => {
                self.discipline_expr(&r.start, st, cx);
                self.discipline_expr(&r.end, st, cx);
            }
            Expr::Grad(g) => {
                for a in &g.args {
                    self.discipline_expr(a, st, cx);
                }
            }
            Expr::Vjp(v) => {
                for a in &v.args {
                    self.discipline_expr(a, st, cx);
                }
                self.discipline_expr(&v.cotangent, st, cx);
            }
            Expr::Jvp(j) => {
                for a in &j.args {
                    self.discipline_expr(a, st, cx);
                }
                self.discipline_expr(&j.tangent, st, cx);
            }
            Expr::VecMacro(v) => {
                for el in &v.elements {
                    self.discipline_expr(el, st, cx);
                }
            }
            Expr::AsCast(c) => self.discipline_expr(&c.expr, st, cx),
            Expr::Print(p) => {
                for a in &p.args {
                    self.discipline_expr(a, st, cx);
                }
            }
            Expr::Println(p) => {
                for a in &p.args {
                    self.discipline_expr(a, st, cx);
                }
            }
            Expr::InlineMlir(im) => {
                for (_, ie, _) in &im.inputs {
                    self.discipline_expr(ie, st, cx);
                }
                for cl in &im.clobbers {
                    self.discipline_expr(cl, st, cx);
                }
            }
            Expr::Identifier(_)
            | Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::TransferPredicate(_)
            | Expr::MemorySpace(_)
            | Expr::Topology(_)
            | Expr::MacroCall(_)
            | Expr::SizeOf(_) => {}
        }
    }

    /// One `raw::` call's effect on the async state.
    fn apply_call_effect(&mut self, fc: &FunctionCallExpr, st: &mut DiscState) {
        let name = fc.name.as_ref();
        let tile_name = |i: usize| -> Option<crate::symbol::Symbol> {
            match fc.args.get(i) {
                Some(Expr::Identifier(id)) => Some(id.name.clone()),
                _ => None,
            }
        };
        match name {
            "raw::async_copy" => {
                if let Some(dst) = tile_name(0) {
                    st.outstanding.insert(dst, fc.span);
                }
                if let Some(src) = tile_name(1) {
                    st.outstanding_src.insert(src, fc.span);
                }
            }
            "raw::async_wait" => {
                st.outstanding.clear();
                st.outstanding_src.clear();
            }
            "raw::load" | "raw::store" => {
                if let Some(t) = tile_name(0) {
                    if name == "raw::store"
                        && st.outstanding_src.contains_key(&t)
                        && st
                            .reported
                            .borrow_mut()
                            .insert((fc.span.line, fc.span.column))
                    {
                        self.errors.error_with_code(
                            DiagnosticCode::E6021,
                            format!(
                                "`{t}` is written while it is the source of an in-flight \
                                 `raw::async_copy`; the engine is still reading it, so \
                                 `raw::async_wait()` must come first"
                            ),
                            Some(SourceSpan::from_ast_span(&fc.span)),
                        );
                    }
                    if st.outstanding.contains_key(&t)
                        && st
                            .reported
                            .borrow_mut()
                            .insert((fc.span.line, fc.span.column))
                    {
                        let verb = if name == "raw::load" {
                            "read"
                        } else {
                            "written"
                        };
                        self.errors.error_with_code(
                            DiagnosticCode::E6021,
                            format!(
                                "`{t}` is {verb} while a `raw::async_copy` into it is \
                                 still outstanding; `raw::async_wait()` must come first \
                                 (its contents are unspecified until the wait)"
                            ),
                            Some(SourceSpan::from_ast_span(&fc.span)),
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

/// The async-discipline state: destination tiles with an outstanding copy, keyed to the
/// span of the `async_copy` that started it (so the leak diagnostic points at the copy).
/// `reported` is shared across clones (branch states, the loop's second pass) so one
/// hazard site is diagnosed once no matter how many paths reach it.
#[derive(Default, Clone)]
struct DiscState {
    outstanding: std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Span>,
    /// Source tiles of in-flight copies: the engine is READING these, so the program
    /// must not write them until the wait (reading them is fine).
    outstanding_src: std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Span>,
    reported: std::rc::Rc<std::cell::RefCell<std::collections::HashSet<(usize, usize)>>>,
}

impl DiscState {
    /// Branch join: outstanding on either path is outstanding after it.
    fn union(mut self, other: DiscState) -> DiscState {
        for (k, v) in other.outstanding {
            self.outstanding.entry(k).or_insert(v);
        }
        for (k, v) in other.outstanding_src {
            self.outstanding_src.entry(k).or_insert(v);
        }
        self
    }
}

/// The ways out of the walk: `return` snapshots feed the end-of-body leak check;
/// `break`/`continue` snapshots feed the enclosing loop's joins. One frame per loop
/// nesting level.
#[derive(Default)]
struct WalkCx {
    fn_exits: Vec<std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Span>>,
    break_exits: Vec<Vec<std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Span>>>,
    continue_heads: Vec<Vec<std::collections::HashMap<crate::symbol::Symbol, crate::syntax::Span>>>,
}

/// Is this lowering body written against the `raw::` primitives?
///
/// The whole-body contract in `check_transfer_impl_bodies` -- the trailing barrier, the
/// early-return refusal, the async discipline -- is skipped for a body with no `raw::` call,
/// because such bodies predate the primitives and are CARRIED rather than emitted. So a body
/// that answers `false` here must never be emitted: doing so takes the skip and the emission
/// both, and the emitted transfer ends up with no barrier from either source.
pub(crate) fn body_uses_raw(body: &[Statement]) -> bool {
    let mut scan = RawScan::default();
    scan_stmts(body, false, &mut scan);
    !scan.calls.is_empty()
}

/// What one deep scan of a body collects.
#[derive(Default)]
struct RawScan {
    /// Every `raw::` call: name, span, and whether a closure encloses it.
    calls: Vec<(crate::symbol::Symbol, crate::syntax::Span, bool)>,
    /// Every `raw::barrier` call, identified by node address so the top-level check can
    /// tell the body's own statements from occurrences nested anywhere deeper.
    barriers: Vec<(*const Expr, crate::syntax::Span)>,
    /// Does the body write at all (store or async_copy)? A read-only body publishes
    /// nothing and needs no trailing barrier.
    publishes: bool,
    /// Every `return` statement, by node address and span. The whole-body pass allows
    /// exactly one, at the bottom of a publishing lowering on a synchronizing edge.
    returns: Vec<(*const Statement, crate::syntax::Span)>,
}

/// Is `e` exactly a call to `name`?
fn is_raw_call(e: &Expr, name: &str) -> bool {
    matches!(e, Expr::FunctionCall(fc) if fc.name.as_ref() == name)
}

/// Deep scan over statements. `depth` counts nested statement blocks (0 = the body's own
/// statement list); `in_closure` is sticky below a closure literal.
fn scan_stmts(stmts: &[Statement], in_closure: bool, out: &mut RawScan) {
    for s in stmts {
        match s {
            Statement::LetDecl(l) => scan_expr(&l.expr, in_closure, out),
            Statement::Return(r) => {
                out.returns.push((s as *const Statement, r.span));
                if let Some(e) = &r.expr {
                    scan_expr(e, in_closure, out);
                }
            }
            Statement::ExprStmt(e) => scan_expr(&e.expr, in_closure, out),
            Statement::Assign(a) => {
                scan_expr(&a.lhs, in_closure, out);
                scan_expr(&a.rhs, in_closure, out);
            }
            Statement::CompoundAssign(c) => {
                scan_expr(&c.lhs, in_closure, out);
                scan_expr(&c.rhs, in_closure, out);
            }
            Statement::Assert(a) => scan_expr(&a.expr, in_closure, out),
            Statement::ForLoop(fl) => {
                scan_expr(&fl.iterable, in_closure, out);
                for inv in &fl.invariants {
                    scan_expr(inv, in_closure, out);
                }
                scan_stmts(&fl.body, in_closure, out);
            }
            Statement::Loop(lp) => {
                for inv in &lp.invariants {
                    scan_expr(inv, in_closure, out);
                }
                scan_stmts(&lp.body, in_closure, out);
            }
            Statement::Break(_) | Statement::Continue(_) | Statement::Drop(_) => {}
            Statement::MacroCall(_) => {}
            Statement::Error(_) => {}
        }
    }
}

/// Deep scan over one expression. Matches every `Expr` variant -- no catch-all -- so a
/// new syntax node cannot silently hide a `raw::` call from the whole-body checks.
fn scan_expr(e: &Expr, in_closure: bool, out: &mut RawScan) {
    match e {
        Expr::FunctionCall(fc) => {
            let name = fc.name.as_ref();
            if let Some(prim) = name.strip_prefix("raw::") {
                out.calls.push((fc.name.clone(), fc.span, in_closure));
                if prim == "barrier" {
                    out.barriers.push((e as *const Expr, fc.span));
                }
                if prim == "store" || prim == "async_copy" {
                    out.publishes = true;
                }
            }
            for a in &fc.args {
                scan_expr(a, in_closure, out);
            }
        }
        Expr::If(ifx) => {
            scan_expr(&ifx.cond, in_closure, out);
            scan_stmts(&ifx.then_block, in_closure, out);
            if let Some(eb) = &ifx.else_block {
                scan_stmts(eb, in_closure, out);
            }
        }
        Expr::Match(m) => {
            scan_expr(&m.expr, in_closure, out);
            for arm in &m.arms {
                scan_stmts(&arm.body, in_closure, out);
            }
        }
        Expr::UnsafeBlock(u) => {
            scan_stmts(&u.stmts, in_closure, out);
            if let Some(r) = &u.ret {
                scan_expr(r, in_closure, out);
            }
        }
        Expr::TaskBlock(u) => {
            scan_stmts(&u.stmts, in_closure, out);
            if let Some(r) = &u.ret {
                scan_expr(r, in_closure, out);
            }
        }
        Expr::ComptimeBlock(c) => {
            scan_stmts(&c.stmts, in_closure, out);
            if let Some(r) = &c.ret {
                scan_expr(r, in_closure, out);
            }
        }
        Expr::SpawnOn(sp) => {
            scan_stmts(&sp.stmts, in_closure, out);
            if let Some(r) = &sp.ret {
                scan_expr(r, in_closure, out);
            }
        }
        Expr::Closure(cl) => scan_expr(&cl.body, true, out),
        Expr::EnumVariant(ev) => {
            for a in ev.payload.iter().flatten() {
                scan_expr(a, in_closure, out);
            }
        }
        Expr::Transfer(tr) => scan_expr(&tr.expr, in_closure, out),
        Expr::IndirectCall(ic) => {
            scan_expr(&ic.callee, in_closure, out);
            for a in &ic.args {
                scan_expr(a, in_closure, out);
            }
        }
        Expr::Array(a) => {
            for el in &a.elements {
                scan_expr(el, in_closure, out);
            }
        }
        Expr::MemberAccess(m) => scan_expr(&m.base, in_closure, out),
        Expr::IndexAccess(ix) => {
            scan_expr(&ix.base, in_closure, out);
            scan_expr(&ix.index, in_closure, out);
        }
        Expr::MethodCall(mc) => {
            scan_expr(&mc.base, in_closure, out);
            for a in &mc.args {
                scan_expr(a, in_closure, out);
            }
        }
        Expr::BinaryOp(b) => {
            scan_expr(&b.lhs, in_closure, out);
            scan_expr(&b.rhs, in_closure, out);
        }
        Expr::RelationalOp(r) => {
            scan_expr(&r.lhs, in_closure, out);
            scan_expr(&r.rhs, in_closure, out);
        }
        Expr::LogicalOp(l) => {
            scan_expr(&l.lhs, in_closure, out);
            scan_expr(&l.rhs, in_closure, out);
        }
        Expr::UnaryOp(u) => scan_expr(&u.expr, in_closure, out),
        Expr::Borrow(b) => scan_expr(&b.expr, in_closure, out),
        Expr::Dereference(d) => scan_expr(&d.expr, in_closure, out),
        Expr::StructInit(si) => {
            for (_, fe) in &si.fields {
                scan_expr(fe, in_closure, out);
            }
        }
        Expr::Range(r) => {
            scan_expr(&r.start, in_closure, out);
            scan_expr(&r.end, in_closure, out);
        }
        Expr::Grad(g) => {
            for a in &g.args {
                scan_expr(a, in_closure, out);
            }
        }
        Expr::Vjp(v) => {
            for a in &v.args {
                scan_expr(a, in_closure, out);
            }
            scan_expr(&v.cotangent, in_closure, out);
        }
        Expr::Jvp(j) => {
            for a in &j.args {
                scan_expr(a, in_closure, out);
            }
            scan_expr(&j.tangent, in_closure, out);
        }
        Expr::VecMacro(v) => {
            for el in &v.elements {
                scan_expr(el, in_closure, out);
            }
        }
        Expr::AsCast(c) => scan_expr(&c.expr, in_closure, out),
        Expr::Print(p) => {
            for a in &p.args {
                scan_expr(a, in_closure, out);
            }
        }
        Expr::Println(p) => {
            for a in &p.args {
                scan_expr(a, in_closure, out);
            }
        }
        Expr::InlineMlir(im) => {
            for (_, ie, _) in &im.inputs {
                scan_expr(ie, in_closure, out);
            }
            for cl in &im.clobbers {
                scan_expr(cl, in_closure, out);
            }
        }
        Expr::Identifier(_)
        | Expr::Number(_)
        | Expr::StringLiteral(_)
        | Expr::TransferPredicate(_)
        | Expr::MemorySpace(_)
        | Expr::Topology(_)
        | Expr::MacroCall(_)
        | Expr::SizeOf(_) => {}
    }
}

impl<'a> TypeChecker<'a> {
    /// Overwrite every recorded prover fact that mentions `name` with `0 == 0`.
    /// Called when `name` is rebound (a shadowing `let`, a loop induction variable, an assignment):
    /// facts are keyed by bare symbol name, so a fact about the OUTER binding would
    /// otherwise keep "proving" things about the inner one -- reviewed and reproduced
    /// as a forged out-of-bounds proof. Overwritten in place rather than removed so
    /// the scope-exit truncation (`constraints.truncate(prev_len)`) keeps its meaning.
    pub(crate) fn neutralize_facts_mentioning(&mut self, name: &str) {
        self.pointer_facts.forget(name);
        self.forget_value_facts_about(name);
    }

    /// Overwrite each prover fact that names `name`, as `neutralize_facts_mentioning` does, but
    /// keep the pointer facts.
    pub(crate) fn forget_value_facts_about(&mut self, name: &str) {
        // In `0 <= n && n <= v.len()`, a change of `v` leaves `0 <= n` true.
        self.end_the_parts_of_facts_about(name, &|part| !expr_mentions(part, name));
    }

    /// Ends each part of an `&&` of a fact about `name` for which `stays` is false.
    pub(crate) fn end_the_parts_of_facts_about(
        &mut self,
        name: &str,
        stays: &dyn Fn(&Expr) -> bool,
    ) {
        let mut ended = None;
        self.consteval.constraints.rewrite_naming(name, |fact| {
            if !fact.mentions(name) {
                return None;
            }
            Some(match parts_that_stay(fact, stays) {
                Some(kept) => Fact::new(kept),
                None => ended.get_or_insert_with(|| Fact::new(no_fact())).clone(),
            })
        });
    }

    /// At the end of a scope, before its variables end. Each fact that the prover models about an
    /// integer variable of the scope keeps the value under a new name, `$gone_N`, so that
    /// `c.cap == n` still says what `c.cap` is. The caller ends the other facts.
    pub(crate) fn rename_the_integers_of_a_scope<'v>(
        &mut self,
        vars: impl IntoIterator<Item = (crate::hir::prover::Var, &'v Type)>,
    ) {
        for (x, ty) in vars {
            let int = match ty {
                Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool => e,
                _ => continue,
            };
            let place = Expr::Identifier(IdentifierExpr {
                name: x.name.clone(),
                span: Span::default(),
                local: x.local,
            });
            let old_values = &mut self.old_values;
            let mut vars = None;
            self.consteval.constraints.rewrite_naming(&x.name, |c| {
                if !c.mentions_var(&x) || !crate::hir::prover::is_modelled(c) {
                    return None;
                }
                let vars = vars.get_or_insert_with(|| {
                    let gone = old_values.new_gone_name(int, &place);
                    [(x.clone(), gone)]
                });
                Some(Fact::new(crate::hir::prover::substitute_vars(c, vars)))
            });
        }
    }

    /// Ends each fact that names a variable of `vars`.
    pub(crate) fn forget_value_facts_about_vars(&mut self, vars: &[crate::hir::prover::Var]) {
        let mut ended = None;
        let is_one = |name: &str| vars.iter().any(|v| v.name.as_ref() == name);
        self.consteval
            .constraints
            .rewrite_naming_any(is_one, |fact| {
                let ended = ended.get_or_insert_with(|| Fact::new(no_fact()));
                vars.iter()
                    .any(|v| fact.mentions_var(v))
                    .then(|| ended.clone())
            });
    }

    /// Before an assignment to the integer variable `place`: gives the old value a new name,
    /// `$old_N`, in each fact, so the facts about it stay true, such as `y == x` after
    /// `let y = x; x = 0;`. A fact that still names `x` after the rename ends. Returns the
    /// renaming, or `None` when the assignment must end the facts as any other change does.
    pub(crate) fn name_the_old_value(
        &mut self,
        place: &Expr,
        ty: &Type,
    ) -> Option<std::collections::HashMap<crate::symbol::Symbol, Expr>> {
        let Expr::Identifier(id) = place else {
            return None;
        };
        let int = match ty {
            Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool => e,
            _ => return None,
        };
        // A change inside a call ends the facts after the call, which would end this fact too.
        if !self.fact_change_frames.is_empty() {
            return None;
        }
        let place = self.with_local_ids(place.clone());
        let Expr::Identifier(x) = &place else {
            unreachable!("a name stays a name");
        };
        let x = crate::hir::prover::Var::of(x);
        let old = self.old_values.new_name(int, &place);
        let names = std::collections::HashMap::from([(id.name.clone(), old.clone())]);
        let vars = [(x.clone(), old)];
        // Only a fact that names `x` changes, so a long run of assignments does not copy every
        // fact at each one.
        self.consteval.constraints.rewrite_naming(&x.name, |c| {
            if !c.mentions_var(&x) {
                return None;
            }
            let renamed = Fact::new(crate::hir::prover::substitute_vars(c, &vars));
            Some(match renamed.mentions_var(&x) {
                true => Fact::new(no_fact()),
                false => renamed,
            })
        });
        Some(names)
    }

    /// Before an assignment of `value` to an integer field such as `c.n`: as `name_the_old_value`
    /// does for a variable, gives the old value of the field a new name in each fact. A fact about
    /// another field, such as `c.cap`, stays true. A fact that names `c` in another way ends.
    /// Returns the fact `c.n == value`, with the old value on the right, or `None` inside when the
    /// prover cannot model `value`. `None` when the write must end each fact about `c`.
    pub(crate) fn name_the_old_value_of_a_field(
        &mut self,
        place: &Expr,
        ty: &Type,
        value: &Expr,
    ) -> Option<Option<Expr>> {
        let place = self.with_local_ids(place.clone());
        let (root, path) = field_var_path(&place).filter(|(_, path)| !path.is_empty())?;
        let int = match ty {
            Type::Scalar(e) if e.int_bits().is_some() && *e != ElementType::Bool => e,
            _ => return None,
        };
        // A change inside a call ends the facts after the call, and a raw pointer keeps no facts.
        if !self.fact_change_frames.is_empty()
            || matches!(
                self.lookup(root.name.as_ref()),
                Some((Type::Pointer(..), _))
            )
        {
            return None;
        }
        let old = self.old_values.new_name(int, &place);
        self.consteval.constraints.rewrite_naming(&root.name, |c| {
            if !c.mentions_var(&root) {
                return None;
            }
            let renamed = Fact::new(substitute_field(c, &root, &path, &old));
            Some(match names_more_than_other_fields(&renamed, &root, &path) {
                true => Fact::new(no_fact()),
                false => renamed,
            })
        });
        self.pointer_facts.forget(root.name.as_ref());
        let fact = crate::hir::prover::is_modelled(value).then(|| {
            Expr::RelationalOp(RelationalOpExpr {
                lhs: Box::new(place.clone()),
                op: RelationalOp::Eq,
                rhs: Box::new(substitute_field(value, &root, &path, &old)),
                span: Span::default(),
                operand_ty: None,
            })
        });
        Some(fact)
    }

    /// A write to the field `place` that is not a number, such as `self.data = p`, a write behind
    /// the field, such as `self.data[i] = x`, or a `&mut` borrow of either. The facts that read
    /// that field end, and the facts about the other fields stay. Returns `false` when the rule
    /// does not apply: then each fact about the variable ends.
    pub(crate) fn end_the_facts_of_a_field(&mut self, place: &Expr) -> bool {
        let (field, behind) = match place {
            Expr::IndexAccess(i) => (&*i.base, true),
            Expr::Dereference(d) => (&*d.expr, true),
            place => (place, false),
        };
        let Some((root, path)) =
            field_path_through_derefs(field).filter(|(_, path)| !path.is_empty())
        else {
            return false;
        };
        if !self.fact_change_frames.is_empty()
            || matches!(self.lookup(root.as_ref()), Some((Type::Pointer(..), _)))
        {
            return false;
        }
        self.end_the_facts_that_read(&self.var(&root), &path);
        if !behind {
            self.pointer_facts.forget(root.as_ref());
        }
        true
    }

    /// Ends each fact that reads the field `path` of `root`, or reads `root` in another way than
    /// through its other fields.
    fn end_the_facts_that_read(
        &mut self,
        root: &crate::hir::prover::Var,
        path: &[crate::symbol::Symbol],
    ) {
        let mut ended = None;
        self.consteval.constraints.rewrite_naming(&root.name, |c| {
            (c.mentions_var(root) && names_more_than_other_fields(c, root, path))
                .then(|| ended.get_or_insert_with(|| Fact::new(no_fact())).clone())
        });
    }

    /// The fact `place == value` after `name_the_old_value` gave the old value its new name in
    /// `names`. In `x = x + 1`, the `x` on the right is the old value.
    pub(crate) fn fact_of_an_assignment(
        place: &Expr,
        value: &Expr,
        names: &std::collections::HashMap<crate::symbol::Symbol, Expr>,
    ) -> Option<Expr> {
        if !crate::hir::prover::is_modelled(value) {
            return None;
        }
        Some(Expr::RelationalOp(RelationalOpExpr {
            lhs: Box::new(place.clone()),
            op: RelationalOp::Eq,
            rhs: Box::new(crate::hir::prover::substitute_names(value, names)),
            span: Span::default(),
            operand_ty: None,
        }))
    }

    /// Overwrite each fact that names a variable that the loop `body` can change. The checker
    /// makes one pass over the body, so a fact may stay only when it holds at the start of each
    /// pass.
    /// A write through a raw pointer, as in `p[i] = x`, changes the memory behind `p`, and `p`
    /// keeps its value, as at a write outside a loop. A loop that changes a `Vec` only by writes
    /// `v[i] = x` keeps the facts about `v.len`.
    pub(crate) fn neutralize_facts_a_loop_writes(
        &mut self,
        body: &[Statement],
        writes: &BodyWrites<'_>,
    ) {
        let is_pointer =
            |this: &Self, name: &str| matches!(this.lookup(name), Some((Type::Pointer(..), _)));
        let mut changed = std::collections::HashSet::new();
        let mut behind = std::collections::HashSet::new();
        let mut direct = std::collections::HashSet::new();
        let mut not_only_elements = std::collections::HashSet::new();
        let mut through_a_raw_pointer = false;
        let locals = self.raw_pointers_of_a_body(body);
        walk_body_scoped(
            body,
            &mut ShadowedNames::default(),
            &mut |visit, _| match visit {
                Visit::Stmt(Statement::Assign(a)) => {
                    through_a_raw_pointer |= self.a_write_through_a_pointer(&a.lhs, &locals);
                }
                Visit::Stmt(Statement::CompoundAssign(c)) => {
                    through_a_raw_pointer |= self.a_write_through_a_pointer(&c.lhs, &locals);
                }
                Visit::Expr(e) => {
                    through_a_raw_pointer |=
                        self.a_call_can_write_through_a_raw_pointer(e, &locals);
                }
                _ => {}
            },
        );
        for write in &writes.writes {
            let name = write.name.to_string();
            let (place, through) = match write.kind {
                BodyWriteKind::Assign { place, through } => (Some(place), through),
                BodyWriteKind::MutBorrow | BodyWriteKind::Clobber => (None, false),
            };
            if !place.is_some_and(|p| self.is_an_element_of_a_vec(p)) {
                not_only_elements.insert(name.clone());
            }
            direct.insert(name.clone());
            if through && is_pointer(self, &name) {
                behind.insert(name);
            } else {
                changed.insert(name);
            }
        }
        let (calls_change, calls_write_behind, calls_change_otherwise) =
            self.names_calls_in_a_body_can_change(body);
        not_only_elements.extend(calls_change_otherwise);
        not_only_elements.extend(calls_write_behind.iter().cloned());
        // A variable that only calls change keeps its invariant at each pass, when the invariant
        // holds where the loop starts: each call gives it back.
        let only_calls: std::collections::BTreeSet<String> = calls_change
            .iter()
            .chain(&calls_write_behind)
            .filter(|n| !direct.contains(*n))
            .cloned()
            .collect();
        let keeps_none = self.file_has_a_function_without_invariant();
        let keep: Vec<String> = only_calls
            .into_iter()
            .filter(|_| !keeps_none)
            .filter(|n| self.invariants_of_hold(n))
            .collect();
        changed.extend(calls_change);
        behind.extend(calls_write_behind);
        for name in behind.difference(&changed) {
            self.neutralize_facts_behind(name);
        }
        for name in changed {
            if not_only_elements.contains(&name) {
                self.neutralize_facts_mentioning(&name);
            } else {
                self.end_the_element_facts_of(&name);
            }
        }
        if through_a_raw_pointer {
            self.end_the_facts_that_a_raw_pointer_can_change();
        }
        for name in &keep {
            self.assume_invariants_of(name);
        }
        // The loop gives the invariants back after it, too.
        self.invariants_a_loop_keeps = keep;
    }

    /// The variables that a call in `body` can change, among those that a fact names: the root
    /// of a receiver whose method takes `&mut self`. A method that the checker cannot find counts
    /// as one that takes `&mut self`. Then the root of each argument that the callee can write
    /// through, which keeps its value. Then the receivers of a call other than `v.set(i, x)` on a
    /// `Vec`, which writes only an element.
    fn names_calls_in_a_body_can_change(
        &mut self,
        body: &[Statement],
    ) -> (
        std::collections::HashSet<String>,
        std::collections::HashSet<String>,
        std::collections::HashSet<String>,
    ) {
        let mut in_facts = std::collections::HashSet::new();
        for fact in &self.consteval.constraints {
            crate::syntax::visit_expr(fact, &mut |e| {
                if let Expr::Identifier(id) = e {
                    in_facts.insert(id.name.to_string());
                }
            });
        }
        let mut changed = std::collections::HashSet::new();
        let mut behind = std::collections::HashSet::new();
        let mut receivers = Vec::new();
        crate::syntax::visit_exprs(body, &mut |e| {
            let args: &[Expr] = match e {
                Expr::FunctionCall(fc) => &fc.args,
                Expr::IndirectCall(ic) => &ic.args,
                Expr::MethodCall(m) => &m.args,
                _ => &[],
            };
            for arg in args {
                if let Some((root, _)) = Self::arg_reborrow_base(arg) {
                    if in_facts.contains(&root) && self.callee_can_write_through(arg, None) {
                        behind.insert(root);
                    }
                }
            }
            if let Expr::MethodCall(m) = e {
                if let Some((root, _)) = Self::arg_reborrow_base(&m.base) {
                    if in_facts.contains(&root) {
                        let ty = self.check_expr_type_probe(&m.base);
                        let sets_an_element = self.vec_element_write(e).is_some();
                        receivers.push((ty, m.method_name.clone(), root, sets_an_element));
                    }
                }
            }
        });
        let mut otherwise = std::collections::HashSet::new();
        let speculating = std::mem::replace(&mut self.speculating, true);
        for (ty, method, root, sets_an_element) in receivers {
            let mut mapping = std::collections::HashMap::new();
            let takes_mut_self = match self.resolve_method_in_impls(&ty, &method, &mut mapping) {
                Some((f, _)) => matches!(
                    f.params.first(),
                    Some((
                        _,
                        Type::Borrow { is_mut: true, .. } | Type::Pointer(_, _, true)
                    ))
                ),
                None => true,
            };
            if takes_mut_self {
                if !sets_an_element {
                    otherwise.insert(root.clone());
                }
                changed.insert(root);
            }
        }
        self.speculating = speculating;
        (changed, behind, otherwise)
    }

    /// Code can change `place`, so the facts about its variable end. Inside a call they end after
    /// the call is checked, because the `requires` of the call holds before the call runs. A
    /// later write through a reference needs no rule: the `&mut` that made the reference ended
    /// the facts, and the borrow checker refuses a read that could start a new one.
    pub(crate) fn note_a_change_to(&mut self, place: &Expr) {
        if let Some((root, _)) = Self::arg_reborrow_base(place) {
            self.note_a_change_to_variable(root);
        } else if let Some((root, true)) = Self::place_root_through(place) {
            // `&mut *c` and `&mut (*c).n` change what `c` points at.
            self.note_a_change_behind(root.to_string());
        }
    }

    /// The callee can change the memory behind the argument `name`, but not the argument: the
    /// facts about `name` end, and its pointer value stays.
    fn neutralize_facts_behind(&mut self, name: &str) {
        let value = self.pointer_facts.entry_of(name);
        self.neutralize_facts_mentioning(name);
        self.note_pointer_value(name, value);
    }

    /// A write through a raw pointer can change an element of any tensor or `Vec`, because
    /// `as_mut_ptr` gives the address of the elements and keeps no borrow. So each part of a fact
    /// that reads an element ends. A part with a call that gets more than numbers ends too,
    /// because the next proof reads the elements again through the call. `v.len` stays.
    pub(crate) fn end_the_facts_that_a_raw_pointer_can_change(&mut self) {
        let ended = Fact::new(no_fact());
        for at in 0..self.consteval.constraints.len() {
            let Some(fact) = self.consteval.constraints.get(at) else {
                continue;
            };
            let elements = self.vec_reads_as_elements(fact);
            let stays = |part: &Expr| !self.reads_what_a_raw_pointer_can_change(part);
            if stays(&elements) {
                continue;
            }
            let kept = parts_that_stay(&elements, &stays).map_or_else(|| ended.clone(), Fact::new);
            self.consteval.constraints.set(at, kept);
        }
    }

    /// Whether `e` reads an element, reads through a pointer, names a whole tensor or `Vec`, as
    /// `u == t` does, or calls a function with an argument that is not a number. A name that the
    /// prover made, such as the old value `$tensor_N`, does not change.
    fn reads_what_a_raw_pointer_can_change(&self, e: &Expr) -> bool {
        let whole = |e: &Expr| {
            let mut ty = self.check_expr_type_probe(e);
            while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = ty {
                ty = *inner;
            }
            matches!(ty, Type::Tensor(..)) || self.is_the_vec_type_of_std(&ty)
        };
        let reads = |e: &Expr| self.reads_what_a_raw_pointer_can_change(e);
        match e {
            Expr::IndexAccess(_)
            | Expr::Dereference(_)
            | Expr::MethodCall(_)
            | Expr::IndirectCall(_) => true,
            Expr::Identifier(id) => !id.name.starts_with('$') && whole(e),
            // A field of a variable, such as `v.len` or `self.vec.len`, is not an element.
            Expr::MemberAccess(m) => whole(e) || (field_path(&m.base).is_none() && reads(&m.base)),
            // `$all` and the other calls that the prover makes hold their parts as arguments.
            Expr::FunctionCall(c) if c.name.starts_with('$') => c.args.iter().any(reads),
            Expr::FunctionCall(c) => {
                (c.args.iter()).any(|a| !matches!(self.check_expr_type_probe(a), Type::Scalar(_)))
            }
            Expr::BinaryOp(b) => reads(&b.lhs) || reads(&b.rhs),
            Expr::RelationalOp(r) => reads(&r.lhs) || reads(&r.rhs),
            Expr::LogicalOp(l) => reads(&l.lhs) || reads(&l.rhs),
            Expr::UnaryOp(u) => reads(&u.expr),
            Expr::AsCast(c) => reads(&c.expr),
            Expr::Number(_) => false,
            _ => true,
        }
    }

    /// Whether the assignment to `place` writes through a raw pointer, as `*p = x`, `p[i] = x` and
    /// `*h.p = x` do.
    pub(crate) fn writes_through_a_raw_pointer(&self, place: &Expr) -> bool {
        let base = match place {
            Expr::IndexAccess(i) => &*i.base,
            Expr::Dereference(d) => &*d.expr,
            Expr::MemberAccess(m) => &*m.base,
            _ => return false,
        };
        matches!(self.check_expr_type_probe(base), Type::Pointer(..))
            || self.a_place_behind_a_raw_pointer(place, &Default::default())
    }

    /// Whether the assignment to `place` in a loop body can write through a raw pointer: a write
    /// through a value that can hold one. `locals` holds the variables of the body, as for
    /// `a_call_can_write_through_a_raw_pointer`.
    fn a_write_through_a_pointer(
        &self,
        place: &Expr,
        locals: &std::collections::HashMap<crate::symbol::Symbol, bool>,
    ) -> bool {
        let base = match place {
            Expr::IndexAccess(i) => &*i.base,
            Expr::Dereference(d) => &*d.expr,
            Expr::MemberAccess(m) => &*m.base,
            _ => return false,
        };
        match self.check_expr_type_probe(base) {
            Type::Pointer(..) => true,
            Type::Unknown => self.may_give_a_raw_pointer(base, locals),
            _ => self.a_place_behind_a_raw_pointer(place, locals),
        }
    }

    /// Whether the call `call` can write through a raw pointer that it gets in an argument or in
    /// its receiver, also inside a struct or behind a reference. `locals` has the variables of a
    /// loop body that the checker has not seen yet, each with whether it can hold a raw pointer.
    pub(crate) fn a_call_can_write_through_a_raw_pointer(
        &self,
        call: &Expr,
        locals: &std::collections::HashMap<crate::symbol::Symbol, bool>,
    ) -> bool {
        let (receiver, args): (Option<&Expr>, &[Expr]) = match call {
            Expr::FunctionCall(fc) => (None, &fc.args),
            Expr::IndirectCall(ic) => (None, &ic.args),
            Expr::MethodCall(m) => (Some(&m.base), &m.args),
            _ => return false,
        };
        (receiver.into_iter().chain(args)).any(|arg| self.may_give_a_raw_pointer(arg, locals))
    }

    /// Whether the value of `e` can hold a raw pointer. When the checker cannot find the type of
    /// `e`, the parts of `e` and the declared result of a call tell.
    fn may_give_a_raw_pointer(
        &self,
        e: &Expr,
        locals: &std::collections::HashMap<crate::symbol::Symbol, bool>,
    ) -> bool {
        if self.may_give_a_reference_from_a_raw_pointer(e, locals) {
            return true;
        }
        // `&x` and `&*x` give what `x` holds.
        let mut e = e;
        while let Expr::Borrow(b) = e {
            e = match &*b.expr {
                Expr::Dereference(d) => &d.expr,
                inner => inner,
            };
        }
        let holds = |ty: &Type| self.type_holds_a_raw_pointer(ty, &mut Default::default());
        let may = |e: &Expr| self.may_give_a_raw_pointer(e, locals);
        // A loop reads the body of a closure where the closure is written, and a checked call
        // gets the closure as a struct of what it captures.
        if let Expr::Closure(_) = e {
            return false;
        }
        if let Expr::Identifier(id) = e {
            if let Some(local) = locals.get(&id.name) {
                // A variable of the body can hide one outside the loop.
                return *local
                    || self
                        .lookup(id.name.as_ref())
                        .is_some_and(|(ty, _)| holds(ty));
            }
        }
        match self.type_of_a_value(e) {
            Type::Unknown => {}
            ty => return holds(&ty),
        }
        match e {
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::RelationalOp(_)
            | Expr::LogicalOp(_) => false,
            Expr::BinaryOp(b) => may(&b.lhs) || may(&b.rhs),
            Expr::UnaryOp(u) => may(&u.expr),
            Expr::AsCast(c) => holds(&c.target_ty),
            // A function that the checker cannot find, such as `i64::from`, gets its pointers
            // from its arguments.
            Expr::FunctionCall(c) => match self.declared_result(c.name.as_ref()) {
                Some(result) => holds(&result),
                None => c.args.iter().any(may),
            },
            // A loop reads its body before the checker turns `v[i]` on a `Vec` into a call of
            // `get`.
            Expr::IndexAccess(i) => match self.vec_element_type(&i.base) {
                Some(element) => holds(&element),
                None => {
                    let mut base = self.type_of_a_value(&i.base);
                    while let Type::Borrow { inner, .. } | Type::Ref(inner, _) = base {
                        base = *inner;
                    }
                    !matches!(base, Type::Tensor(..))
                }
            },
            _ => true,
        }
    }

    /// The type of `e`, also of a module `const` that no local hides.
    fn type_of_a_value(&self, e: &Expr) -> Type {
        match (self.check_expr_type_probe(e), e) {
            (Type::Unknown, Expr::Identifier(id)) if self.lookup(id.name.as_ref()).is_none() => {
                (self.env.consts.get(&id.name)).map_or(Type::Unknown, |c| c.ty.clone())
            }
            (ty, _) => ty,
        }
    }

    /// The declared result type of the function `name`, also of an instance of a generic one.
    fn declared_result(&self, name: &str) -> Option<Type> {
        let function = self.env.syntax_functions.get(name).copied().or_else(|| {
            (self.mono.functions.iter())
                .find(|(f, _)| f.name.as_ref() == name)
                .map(|(f, _)| f)
        })?;
        Some(function.return_type.clone())
    }

    /// The variables that the `let`s and the `for` loops of the loop `body` declare, each with
    /// whether it can hold a raw pointer. The checker has not seen the body yet, so the value of
    /// each `let` tells.
    fn raw_pointers_of_a_body(
        &self,
        body: &[Statement],
    ) -> std::collections::HashMap<crate::symbol::Symbol, bool> {
        let mut declared = Vec::new();
        variables_of_a_body(body, &mut declared);
        let mut locals: std::collections::HashMap<_, _> = declared
            .iter()
            .map(|(name, _)| (name.clone(), false))
            .collect();
        // A value can read a variable that a later `let` declares, as in a loop inside the body.
        loop {
            let mut changed = false;
            for (name, value) in &declared {
                let holds = match value {
                    Declared::Let(Some(ty), value) => {
                        self.type_holds_a_raw_pointer(ty, &mut Default::default())
                            || self.may_give_a_reference_from_a_raw_pointer(value, &locals)
                    }
                    Declared::Let(None, value) => self.may_give_a_raw_pointer(value, &locals),
                    Declared::Assignment(value) => {
                        self.may_give_a_reference_from_a_raw_pointer(value, &locals)
                    }
                    Declared::LoopVariable(Expr::Range(_)) => false,
                    Declared::LoopVariable(iterable) => {
                        self.may_give_a_raw_pointer(iterable, &locals)
                    }
                };
                if holds && !locals[name] {
                    locals.insert(name.clone(), true);
                    changed = true;
                }
            }
            if !changed {
                return locals;
            }
        }
    }

    /// Whether `e`, or a part of it, can give a `&mut` that points where a raw pointer points, as
    /// `unsafe { &mut *p }` does. The borrow checker does not tie such a reference to what `p`
    /// points into, so a write through it can change any element. `locals` is as for
    /// `a_call_can_write_through_a_raw_pointer`.
    pub(crate) fn may_give_a_reference_from_a_raw_pointer(
        &self,
        e: &Expr,
        locals: &std::collections::HashMap<crate::symbol::Symbol, bool>,
    ) -> bool {
        let mut found = false;
        crate::syntax::expr::visit_expr(e, &mut |part| {
            found = found
                || match part {
                    Expr::Borrow(b) => {
                        b.is_mut && self.a_place_behind_a_raw_pointer(&b.expr, locals)
                    }
                    Expr::Identifier(id) => self.is_a_reference_from_a_raw_pointer(id),
                    Expr::FunctionCall(_) | Expr::MethodCall(_) | Expr::IndirectCall(_) => {
                        self.a_call_gives_a_mut_reference(part)
                            && (self.a_call_can_write_through_a_raw_pointer(part, locals)
                                || self.calls_a_closure_with_a_raw_pointer(part, locals))
                    }
                    _ => false,
                };
        });
        found
    }

    /// Whether `call` calls a closure that can hold a raw pointer, as `f()` does after
    /// `let f = || unsafe { &mut *p }`. The check of the call adds what the closure holds as an
    /// argument, so before the check the call shows none.
    fn calls_a_closure_with_a_raw_pointer(
        &self,
        call: &Expr,
        locals: &std::collections::HashMap<crate::symbol::Symbol, bool>,
    ) -> bool {
        match call {
            Expr::FunctionCall(fc) => {
                locals.get(&fc.name).copied().unwrap_or(false)
                    || self.lookup(fc.name.as_ref()).is_some_and(|(ty, _)| {
                        self.type_holds_a_raw_pointer(ty, &mut Default::default())
                    })
            }
            Expr::IndirectCall(ic) => self.may_give_a_raw_pointer(&ic.callee, locals),
            _ => false,
        }
    }

    /// Whether `place` is behind a raw pointer: `*p`, `p[i]` or `(*p).f` with `p` a `*mut`, or a
    /// place behind a reference made from one.
    fn a_place_behind_a_raw_pointer(
        &self,
        place: &Expr,
        locals: &std::collections::HashMap<crate::symbol::Symbol, bool>,
    ) -> bool {
        let base = match place {
            Expr::Identifier(id) => {
                return locals.get(&id.name).copied().unwrap_or(false)
                    || self.is_a_reference_from_a_raw_pointer(id);
            }
            Expr::Dereference(d) => &*d.expr,
            Expr::IndexAccess(i) => &*i.base,
            Expr::MemberAccess(m) => &*m.base,
            _ => return false,
        };
        matches!(self.type_of_a_value(base), Type::Pointer(_, _, true))
            || self.a_place_behind_a_raw_pointer(base, locals)
    }

    /// Whether the call `call` can give a `&mut`, also inside a struct or an enum. A call whose
    /// type the checker cannot find before it checks the call, such as a method call, can.
    fn a_call_gives_a_mut_reference(&self, call: &Expr) -> bool {
        let ty = match (self.type_of_a_value(call), call) {
            (Type::Unknown, Expr::FunctionCall(c)) => self.declared_result(c.name.as_ref()),
            (ty, _) => Some(ty),
        };
        ty.is_none_or(|ty| {
            ty == Type::Unknown || self.can_hold_a_mut_reference(&ty, &mut Default::default())
        })
    }

    /// Whether a value of type `ty` can hold a `&mut`, also as an element of a `Vec` or behind
    /// a raw pointer.
    fn can_hold_a_mut_reference(
        &self,
        ty: &Type,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        match ty {
            Type::Borrow { is_mut: true, .. } => true,
            Type::Borrow { inner, .. }
            | Type::Ref(inner, _)
            | Type::Pointer(inner, ..)
            | Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => self.can_hold_a_mut_reference(inner, seen),
            Type::Struct(..) | Type::Enum(..) | Type::GenericInstance(..) => {
                if !seen.insert(ty.to_string()) {
                    return false;
                }
                let Some((name, args)) = ty.nominal_with_args() else {
                    return false;
                };
                (args.iter().chain(&self.declared_part_types(name, args)))
                    .any(|t| self.can_hold_a_mut_reference(t, seen))
            }
            _ => false,
        }
    }

    /// Whether the variable that `id` reads holds a `&mut` made from a raw pointer.
    fn is_a_reference_from_a_raw_pointer(&self, id: &crate::syntax::expr::IdentifierExpr) -> bool {
        if self.references_from_raw_pointers.is_empty() {
            return false;
        }
        let local = id.local.or_else(|| self.local_of(id.name.as_ref()));
        local.is_some_and(|l| self.references_from_raw_pointers.contains(&l))
    }

    /// After `let name = value`, `name = value`, `for name in value`, a `match` arm that binds
    /// `name` or a call that can store a value in `name`: marks `name` when it holds a `&mut`
    /// and the value can give one made from a raw pointer.
    /// `from_a_raw_pointer` tells about the value, read before the `let` so that `p` in
    /// `let p = unsafe { &mut *p }` is still the pointer.
    pub(crate) fn note_a_reference_from_a_raw_pointer(
        &mut self,
        name: &crate::symbol::Symbol,
        local: Option<crate::syntax::LocalId>,
        from_a_raw_pointer: bool,
    ) {
        if !from_a_raw_pointer {
            return;
        }
        let Some(var) = self.scopes.iter().rev().find_map(|s| s.get(name)) else {
            return;
        };
        if self.can_hold_a_mut_reference(&var.ty.0, &mut Default::default()) {
            self.references_from_raw_pointers
                .insert(local.unwrap_or(var.local));
        }
    }

    /// Whether a value of type `ty` can hold a raw pointer to write through, also inside a struct
    /// or behind a reference. A type that the checker cannot see into can. A write through a
    /// `*const T` is an error, so it counts only by `T`. A `Vec` of the standard library counts
    /// only by its elements. So a call that gets a `Slice` or `&v` keeps the facts about `v`.
    fn type_holds_a_raw_pointer(
        &self,
        ty: &Type,
        seen: &mut std::collections::HashSet<String>,
    ) -> bool {
        match ty {
            Type::Pointer(_, _, true) | Type::Generic(..) | Type::Closure(..) | Type::Unknown => {
                true
            }
            Type::Pointer(inner, _, false)
            | Type::Borrow { inner, .. }
            | Type::Ref(inner, _)
            | Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => self.type_holds_a_raw_pointer(inner, seen),
            Type::Struct(..) | Type::Enum(..) | Type::GenericInstance(..) => {
                if !seen.insert(ty.to_string()) {
                    return false;
                }
                let Some((name, args)) = ty.nominal_with_args() else {
                    return true;
                };
                if self.is_the_vec_type_of_std(ty) {
                    return args.iter().any(|a| self.type_holds_a_raw_pointer(a, seen));
                }
                (self.declared_part_types(name, args).iter())
                    .any(|t| self.type_holds_a_raw_pointer(t, seen))
            }
            _ => false,
        }
    }

    /// A write through the raw pointer `root`, such as `root[i] = v`: the facts about the memory
    /// end, and the pointer keeps its value.
    pub(crate) fn note_a_change_behind(&mut self, root: String) {
        match self.fact_change_frames.last_mut() {
            Some(frame) => frame.push((root, true)),
            None => self.neutralize_facts_behind(&root),
        }
    }

    pub(crate) fn note_a_change_to_variable(&mut self, root: String) {
        match self.fact_change_frames.last_mut() {
            Some(frame) => frame.push((root, false)),
            None => self.neutralize_facts_mentioning(&root),
        }
    }

    /// Checks the call `expr` with `check`, and then ends the facts that the call can make
    /// false: those about a `&mut` argument or receiver, and about an argument that the callee
    /// can write through, such as a `&mut` variable or a raw pointer.
    pub(crate) fn check_a_call_that_can_change_facts(
        &mut self,
        expr: &mut Expr,
        check: impl FnOnce(&mut Self, &mut Expr) -> Type,
    ) -> Type {
        // The check of a method call checks the call of its function only to get its type. That
        // check leaves the changes of the call to the check of the method call, which proves the
        // `requires` of the method first.
        let in_a_method_call = self.method_call_written.is_some();
        self.fact_change_frames.push(Vec::new());
        // The check can turn the call into another call, such as a method call into a call of
        // its function, so the raw-pointer facts read the call as the program wrote it.
        let written = self.written_call(expr);
        let ty = check(self, expr);
        if in_a_method_call {
            let changed = self.fact_change_frames.pop().unwrap_or_default();
            self.fact_change_frames
                .last_mut()
                .expect("the method call is checked as a call too")
                .extend(changed);
            return ty;
        }
        let args: &[Expr] = match &*expr {
            Expr::FunctionCall(fc) => &fc.args,
            Expr::MethodCall(m) => &m.args,
            Expr::IndirectCall(ic) => &ic.args,
            _ => &[],
        };
        let events = |this: &mut Self| this.pointer_facts_at_call(expr, written, &ty);
        self.pointer_facts_events_then_changes(events, |this| {
            let params = match &*expr {
                Expr::FunctionCall(fc) => this.call_param_types(fc.name.as_ref(), expr),
                Expr::IndirectCall(_) => this.call_param_types("", expr),
                _ => None,
            };
            let (pointer_fields, written): (Vec<&Expr>, Vec<&Expr>) = args
                .iter()
                .enumerate()
                .filter(|(i, arg)| {
                    this.callee_can_write_through(arg, params.as_ref().and_then(|p| p.get(*i)))
                })
                .map(|(_, arg)| arg)
                .partition(|arg| this.is_a_pointer_field(arg));
            let written = written
                .into_iter()
                .filter_map(|arg| Self::arg_reborrow_base(arg).map(|(root, _)| (root, true)))
                .collect::<Vec<_>>();
            // The callee writes behind the pointer that the field holds, not the other fields.
            for field in pointer_fields {
                if let Some((root, path)) = field_path(field) {
                    this.end_the_facts_that_read(&this.var(&root), &path);
                }
            }
            let mut changes = this.fact_change_frames.pop().unwrap_or_default();
            changes.extend(written);
            let gives_back = !this.calls_a_function_without_invariant(expr);
            // `v.set(i, x)` writes one element of a `Vec`, as `a[i] = x` writes one element of a
            // tensor, and `v.push(x)` and `v.pop()` change `v.len`. The other facts about `v`
            // stay. `v.as_mut_ptr()` changes nothing. A call can note `v` more than once.
            let mut vec_change = this.vec_change(expr);
            let mut changed_vec = None;
            for (name, behind) in changes {
                if changed_vec.as_ref() == Some(&name) {
                    continue;
                }
                if let Some(change) = vec_change.take_if(|c| c.vec().as_ref() == name.as_str()) {
                    let kept = match &change {
                        VecChange::Set(v, index, value) => {
                            let known = !this.a_call_that_changes_an_argument(value);
                            (this.keep_facts_over_a_vec_element_write(v, index, value, known))
                                .map(|fact| fact.into_iter().collect())
                        }
                        VecChange::Push(v, value) => {
                            let known = !this.a_call_that_changes_an_argument(value);
                            this.keep_facts_over_a_vec_push(v, value, known)
                        }
                        VecChange::Pop(v) => this.keep_facts_over_a_vec_pop(v),
                        VecChange::Address(_) => Some(Vec::new()),
                    };
                    if let Some(facts) = kept {
                        this.add_facts(facts);
                        if gives_back {
                            this.assume_invariants_of(&name);
                        }
                        changed_vec = Some(name);
                        continue;
                    }
                }
                if behind {
                    this.neutralize_facts_behind(&name);
                } else {
                    this.neutralize_facts_mentioning(&name);
                }
                // The callee gives the invariant back.
                if gives_back {
                    this.assume_invariants_of(&name);
                }
            }
        });
        if self.a_call_can_write_through_a_raw_pointer(expr, &Default::default()) {
            self.end_the_facts_that_a_raw_pointer_can_change();
        }
        self.note_references_that_a_call_stores(expr);
        self.keep_ensures_about_changed_arguments(expr);
        ty
    }

    /// After a call that gets a `&mut` made from a raw pointer, such as `v.push(r)`: marks the
    /// receiver and each `&mut x` argument, because the call can store the reference in them.
    fn note_references_that_a_call_stores(&mut self, call: &Expr) {
        let (receiver, args): (Option<&Expr>, &[Expr]) = match call {
            Expr::FunctionCall(fc) => (None, &fc.args),
            Expr::IndirectCall(ic) => (None, &ic.args),
            Expr::MethodCall(m) => (Some(&m.base), &m.args),
            _ => return,
        };
        let parts = || receiver.into_iter().chain(args);
        if !parts().any(|a| self.may_give_a_reference_from_a_raw_pointer(a, &Default::default())) {
            return;
        }
        let stores: Vec<_> = parts()
            .filter_map(|a| match a {
                Expr::Borrow(b) if b.is_mut => Some(&*b.expr),
                Expr::Borrow(_) => None,
                _ if receiver.is_some_and(|r| std::ptr::eq(r, a)) => Some(a),
                _ => None,
            })
            .filter_map(|mut place| {
                while let Expr::MemberAccess(m) = place {
                    place = &m.base;
                }
                match place {
                    Expr::Identifier(id) => Some((id.name.clone(), id.local)),
                    _ => None,
                }
            })
            .collect();
        for (name, local) in stores {
            self.note_a_reference_from_a_raw_pointer(&name, local, true);
        }
    }

    /// Whether `arg` is a field, such as `v.data`, that holds a raw pointer, of a variable that
    /// is not a raw pointer.
    fn is_a_pointer_field(&self, arg: &Expr) -> bool {
        field_path(arg).is_some_and(|(root, path)| {
            !path.is_empty()
                && !matches!(self.lookup(root.as_ref()), Some((Type::Pointer(..), _)))
                && matches!(self.check_expr_type_probe(arg), Type::Pointer(..))
        })
    }

    /// Can a callee write through the argument `arg` for the parameter `param`? A `&mut` borrow
    /// written in the argument is noted where it is checked, so this answers for the other
    /// arguments. A `&mut` argument for a `&` parameter becomes a `&`.
    fn callee_can_write_through(&self, arg: &Expr, param: Option<&Type>) -> bool {
        if matches!(param, Some(Type::Borrow { is_mut: false, .. })) {
            return false;
        }
        let ty = match arg {
            Expr::Borrow(_) => return false,
            Expr::AsCast(cast) => cast.target_ty.clone(),
            // A loop reads its body before the checker turns `v[i]` on a `Vec` into a call of `get`.
            Expr::IndexAccess(i) => self
                .vec_element_type(&i.base)
                .unwrap_or_else(|| self.check_expr_type_probe(arg)),
            _ => self.check_expr_type_probe(arg),
        };
        match ty {
            Type::Borrow { is_mut, .. } => is_mut,
            Type::Pointer(..) | Type::Ref(..) => true,
            other => self.type_can_hold_reference(&other),
        }
    }
}

/// The parts of the `&&` of `fact` for which `stays` is true, or `None` when no part stays.
fn parts_that_stay(fact: &Expr, stays: &dyn Fn(&Expr) -> bool) -> Option<Expr> {
    if stays(fact) {
        return Some(fact.clone());
    }
    let Expr::LogicalOp(l) = fact else {
        return None;
    };
    if l.op != LogicalOp::And {
        return None;
    }
    match (
        parts_that_stay(&l.lhs, stays),
        parts_that_stay(&l.rhs, stays),
    ) {
        (Some(lhs), Some(rhs)) => Some(Expr::LogicalOp(LogicalOpExpr {
            lhs: Box::new(lhs),
            op: LogicalOp::And,
            rhs: Box::new(rhs),
            span: l.span,
        })),
        (Some(one), None) | (None, Some(one)) => Some(one),
        (None, None) => None,
    }
}

/// `0 == 0`, which takes the place of a fact that ends, so the index of each later fact stays.
pub(crate) fn no_fact() -> Expr {
    let zero = || {
        Box::new(Expr::Number(NumberExpr {
            value: "0".to_string().into(),
            ty: None,
            span: Span::default(),
            written: None,
        }))
    };
    Expr::RelationalOp(RelationalOpExpr {
        lhs: zero(),
        op: RelationalOp::Eq,
        rhs: zero(),
        span: Span::default(),
        operand_ty: None,
    })
}

/// `c.a.n` as the variable `c` and the fields `[a, n]`, and `c` as `c` and no fields. `None` for
/// any other place.
pub(crate) fn field_path(e: &Expr) -> Option<(crate::symbol::Symbol, Vec<crate::symbol::Symbol>)> {
    match e {
        Expr::Identifier(id) => Some((id.name.clone(), Vec::new())),
        Expr::MemberAccess(m) => {
            let (root, mut path) = field_path(&m.base)?;
            path.push(m.member.clone());
            Some((root, path))
        }
        _ => None,
    }
}

/// `field_path`, with the variable that the root is.
pub(crate) fn field_var_path(
    e: &Expr,
) -> Option<(crate::hir::prover::Var, Vec<crate::symbol::Symbol>)> {
    match e {
        Expr::Identifier(id) => Some((crate::hir::prover::Var::of(id), Vec::new())),
        Expr::MemberAccess(m) => {
            let (root, mut path) = field_var_path(&m.base)?;
            path.push(m.member.clone());
            Some((root, path))
        }
        _ => None,
    }
}

/// `field_path`, with `(*r).f` read as `r.f`. A fact names a field behind a reference without
/// the `*`.
pub(crate) fn field_path_through_derefs(
    e: &Expr,
) -> Option<(crate::symbol::Symbol, Vec<crate::symbol::Symbol>)> {
    match e {
        Expr::Dereference(d) => field_path_through_derefs(&d.expr),
        Expr::MemberAccess(m) => {
            let (root, mut path) = field_path_through_derefs(&m.base)?;
            path.push(m.member.clone());
            Some((root, path))
        }
        Expr::Identifier(id) => Some((id.name.clone(), Vec::new())),
        _ => None,
    }
}

/// `e` with `with` in place of each read of the field `path` of `root`.
pub(crate) fn substitute_field(
    e: &Expr,
    root: &crate::hir::prover::Var,
    path: &[crate::symbol::Symbol],
    with: &Expr,
) -> Expr {
    // An argument of a call reads the field too, as in `c.n = inc(c.n)`.
    if let Expr::FunctionCall(call) = e {
        let mut call = call.clone();
        for arg in &mut call.args {
            *arg = substitute_field(arg, root, path, with);
        }
        return Expr::FunctionCall(call);
    }
    if let Expr::MemberAccess(_) = e {
        if field_var_path(e).is_some_and(|(r, p)| root.is(&r) && p == path) {
            return with.clone();
        }
    }
    let sub = |x: &Expr| Box::new(substitute_field(x, root, path, with));
    // Built from the new parts, as `substitute_names` does.
    match e {
        Expr::BinaryOp(b) => Expr::BinaryOp(BinaryOpExpr {
            lhs: sub(&b.lhs),
            op: b.op.clone(),
            rhs: sub(&b.rhs),
            span: b.span,
            operand_ty: b.operand_ty.clone(),
        }),
        Expr::RelationalOp(r) => Expr::RelationalOp(RelationalOpExpr {
            lhs: sub(&r.lhs),
            op: r.op.clone(),
            rhs: sub(&r.rhs),
            span: r.span,
            operand_ty: r.operand_ty.clone(),
        }),
        Expr::LogicalOp(l) => Expr::LogicalOp(LogicalOpExpr {
            lhs: sub(&l.lhs),
            op: l.op.clone(),
            rhs: sub(&l.rhs),
            span: l.span,
        }),
        Expr::UnaryOp(u) => Expr::UnaryOp(UnaryOpExpr {
            op: u.op.clone(),
            expr: sub(&u.expr),
            span: u.span,
        }),
        Expr::AsCast(c) => Expr::AsCast(AsCastExpr {
            expr: sub(&c.expr),
            target_ty: c.target_ty.clone(),
            source_ty: c.source_ty.clone(),
            span: c.span,
        }),
        _ => e.clone(),
    }
}

/// Whether `e` names `root` other than through a field that does not overlap the field `path`.
/// After a write to `c.n`, a fact about `c.cap` stays true, and a fact about `c` or `c.n.x` does
/// not.
fn names_more_than_other_fields(
    e: &Expr,
    root: &crate::hir::prover::Var,
    path: &[crate::symbol::Symbol],
) -> bool {
    let more = |x: &Expr| names_more_than_other_fields(x, root, path);
    match e {
        Expr::MemberAccess(_) => match field_var_path(e) {
            Some((r, p)) if root.is(&r) => {
                let n = p.len().min(path.len());
                p[..n] == path[..n]
            }
            Some(_) => false,
            None => expr_mentions_var(e, root),
        },
        Expr::BinaryOp(b) => more(&b.lhs) || more(&b.rhs),
        Expr::RelationalOp(r) => more(&r.lhs) || more(&r.rhs),
        Expr::LogicalOp(l) => more(&l.lhs) || more(&l.rhs),
        Expr::UnaryOp(u) => more(&u.expr),
        Expr::AsCast(c) => more(&c.expr),
        _ => expr_mentions_var(e, root),
    }
}

/// Does the expression mention identifier `name` anywhere? Conservative: an expression
/// shape the walk does not enumerate counts as mentioning it, so an unknown container
/// neutralizes rather than preserves.
pub(crate) fn expr_mentions(e: &Expr, name: &str) -> bool {
    expr_mentions_by(e, &|id| id.name.as_ref() == name)
}

/// As `expr_mentions`, for the variable `v`.
pub(crate) fn expr_mentions_var(e: &Expr, v: &crate::hir::prover::Var) -> bool {
    expr_mentions_by(e, &|id| v.names(id))
}

fn expr_mentions_by(e: &Expr, is: &dyn Fn(&IdentifierExpr) -> bool) -> bool {
    let m = |x: &Expr| expr_mentions_by(x, is);
    match e {
        Expr::Identifier(id) => is(id),
        Expr::Number(_) | Expr::StringLiteral(_) | Expr::MemorySpace(_) | Expr::Topology(_) => {
            false
        }
        Expr::EnumVariant(ev) => ev.payload.iter().flatten().any(m),
        Expr::FunctionCall(fc) => fc.args.iter().any(m),
        Expr::MethodCall(mc) => m(&mc.base) || mc.args.iter().any(m),
        Expr::BinaryOp(b) => m(&b.lhs) || m(&b.rhs),
        Expr::RelationalOp(r) => m(&r.lhs) || m(&r.rhs),
        Expr::LogicalOp(l) => m(&l.lhs) || m(&l.rhs),
        Expr::UnaryOp(u) => m(&u.expr),
        Expr::Borrow(b) => m(&b.expr),
        Expr::Dereference(d) => m(&d.expr),
        Expr::MemberAccess(ma) => m(&ma.base),
        Expr::IndexAccess(ix) => m(&ix.base) || m(&ix.index),
        Expr::Range(r) => m(&r.start) || m(&r.end),
        Expr::AsCast(c) => m(&c.expr),
        _ => true,
    }
}

/// The variables whose names `expr_mentions(e, name)` is true for, or `None` when it is true for
/// every name. Keep the two walks alike: a `Fact` answers `expr_mentions` from this list.
pub(crate) fn vars_in_a_fact(e: &Expr) -> Option<Box<[crate::hir::prover::Var]>> {
    fn walk(e: &Expr, names: &mut Vec<crate::hir::prover::Var>) -> bool {
        match e {
            Expr::Identifier(id) => {
                names.push(crate::hir::prover::Var::of(id));
                true
            }
            Expr::Number(_) | Expr::StringLiteral(_) | Expr::MemorySpace(_) | Expr::Topology(_) => {
                true
            }
            Expr::EnumVariant(ev) => ev.payload.iter().flatten().all(|a| walk(a, names)),
            Expr::FunctionCall(fc) => fc.args.iter().all(|a| walk(a, names)),
            Expr::MethodCall(m) => walk(&m.base, names) && m.args.iter().all(|a| walk(a, names)),
            Expr::BinaryOp(b) => walk(&b.lhs, names) && walk(&b.rhs, names),
            Expr::RelationalOp(r) => walk(&r.lhs, names) && walk(&r.rhs, names),
            Expr::LogicalOp(l) => walk(&l.lhs, names) && walk(&l.rhs, names),
            Expr::UnaryOp(u) => walk(&u.expr, names),
            Expr::Borrow(b) => walk(&b.expr, names),
            Expr::Dereference(d) => walk(&d.expr, names),
            Expr::MemberAccess(m) => walk(&m.base, names),
            Expr::IndexAccess(ix) => walk(&ix.base, names) && walk(&ix.index, names),
            Expr::Range(r) => walk(&r.start, names) && walk(&r.end, names),
            Expr::AsCast(c) => walk(&c.expr, names),
            _ => false,
        }
    }
    let mut names = Vec::new();
    if !walk(e, &mut names) {
        return None;
    }
    names.sort();
    names.dedup();
    Some(names.into_boxed_slice())
}

/// Can the prover's QF_LIA lowering express this fact? Range facts with a bound the
/// prover cannot lower (a function call, a method call) must not be recorded: every
/// later `prove_expr` in the function would warn about the unlowerable constraint --
/// reviewed as new warnings on previously-clean programs.
pub(crate) fn prover_expressible(e: &Expr) -> bool {
    match e {
        Expr::Number(_) | Expr::Identifier(_) | Expr::EnumVariant(_) | Expr::Topology(_) => true,
        Expr::BinaryOp(b) => prover_expressible(&b.lhs) && prover_expressible(&b.rhs),
        Expr::RelationalOp(r) => prover_expressible(&r.lhs) && prover_expressible(&r.rhs),
        Expr::LogicalOp(l) => prover_expressible(&l.lhs) && prover_expressible(&l.rhs),
        Expr::UnaryOp(u) => prover_expressible(&u.expr),
        Expr::MemberAccess(_) | Expr::IndexAccess(_) => true,
        _ => false,
    }
}

/// The body's statements with top-level `unsafe { }` wrappers flattened away.
/// Wrapping in `unsafe` is the documented escape for unprovable bounds, and it must
/// not demote the statements inside it -- a trailing barrier is still trailing, and a
/// final return is still final, whether or not an unsafe block surrounds them.
fn top_level_view(body: &[Statement]) -> Vec<&Statement> {
    let mut out = Vec::new();
    for s in body {
        if let Statement::ExprStmt(es) = s {
            if let Expr::UnsafeBlock(u) = &es.expr {
                out.extend(top_level_view(&u.stmts));
                continue;
            }
        }
        out.push(s);
    }
    out
}

/// A statement's source span, for anchoring whole-body diagnostics.
fn stmt_span(s: &Statement) -> crate::syntax::Span {
    match s {
        Statement::LetDecl(x) => x.span,
        Statement::Return(x) => x.span,
        Statement::ExprStmt(x) => x.span,
        Statement::ForLoop(x) => x.span,
        Statement::Assign(x) => x.span,
        Statement::CompoundAssign(x) => x.span,
        Statement::Assert(x) => x.span,
        Statement::Loop(x) => x.span,
        Statement::Break(x) => x.span,
        Statement::Continue(x) => x.span,
        Statement::MacroCall(x) => x.span,
        Statement::Drop(x) => x.span,
        Statement::Error(sp) => *sp,
    }
}

/// The names that a block binds while a walk is inside it, such as a `let` in a loop body. A
/// write to such a name is a write to the inner variable, not to the variable outside.
#[derive(Default)]
struct ShadowedNames<'a> {
    active: std::collections::HashSet<&'a str>,
    trail: Vec<&'a str>,
}

impl<'a> ShadowedNames<'a> {
    fn mark(&self) -> usize {
        self.trail.len()
    }

    fn bind(&mut self, name: &'a str) {
        if self.active.insert(name) {
            self.trail.push(name);
        }
    }

    /// Ends each name bound since `mark`.
    fn pop_to(&mut self, mark: usize) {
        for name in self.trail.drain(mark..) {
            self.active.remove(name);
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.active.contains(name)
    }
}

/// A statement or an expression that `walk_body_scoped` passes to its callback.
#[derive(Clone, Copy)]
enum Visit<'a> {
    Stmt(&'a Statement),
    Expr(&'a Expr),
}

/// Calls `f` on each statement and each expression in `stmts`, at any depth, with the names that
/// an inner block binds at that point. A `let` binds its name after its value, so the value of
/// `let n = n + 1` reads the outer `n`.
fn walk_body_scoped<'a>(
    stmts: &'a [Statement],
    shadowed: &mut ShadowedNames<'a>,
    f: &mut dyn FnMut(Visit<'a>, &ShadowedNames<'a>),
) {
    for s in stmts {
        f(Visit::Stmt(s), shadowed);
        match s {
            Statement::LetDecl(l) => {
                walk_expr_scoped(&l.expr, shadowed, f);
                shadowed.bind(l.name.as_ref());
            }
            Statement::ForLoop(fl) => {
                walk_expr_scoped(&fl.iterable, shadowed, f);
                if let Some(share) = fl.across.as_ref().and_then(|a| a.share.as_deref()) {
                    walk_expr_scoped(share, shadowed, f);
                }
                let mark = shadowed.mark();
                shadowed.bind(&fl.iter);
                fl.invariants
                    .iter()
                    .for_each(|e| walk_expr_scoped(e, shadowed, f));
                walk_body_scoped(&fl.body, shadowed, f);
                shadowed.pop_to(mark);
            }
            Statement::Loop(lp) => {
                let mark = shadowed.mark();
                lp.invariants
                    .iter()
                    .for_each(|e| walk_expr_scoped(e, shadowed, f));
                walk_body_scoped(&lp.body, shadowed, f);
                shadowed.pop_to(mark);
            }
            Statement::Assign(a) => {
                walk_expr_scoped(&a.lhs, shadowed, f);
                walk_expr_scoped(&a.rhs, shadowed, f);
            }
            Statement::CompoundAssign(c) => {
                walk_expr_scoped(&c.lhs, shadowed, f);
                walk_expr_scoped(&c.rhs, shadowed, f);
            }
            Statement::ExprStmt(e) => walk_expr_scoped(&e.expr, shadowed, f),
            Statement::Return(r) => {
                if let Some(e) = &r.expr {
                    walk_expr_scoped(e, shadowed, f);
                }
            }
            Statement::Assert(a) => walk_expr_scoped(&a.expr, shadowed, f),
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::Drop(_)
            | Statement::MacroCall(_)
            | Statement::Error(_) => {}
        }
    }
}

/// `walk_body_scoped` for one expression. `visit_expr_pruned` walks each kind of expression,
/// and this function takes over at each expression that opens a block.
fn walk_expr_scoped<'a>(
    e: &'a Expr,
    shadowed: &mut ShadowedNames<'a>,
    f: &mut dyn FnMut(Visit<'a>, &ShadowedNames<'a>),
) {
    crate::syntax::visit_expr_pruned(e, &mut |e| {
        f(Visit::Expr(e), shadowed);
        match e {
            Expr::If(i) => {
                walk_expr_scoped(&i.cond, shadowed, f);
                walk_block_scoped(&i.then_block, None, shadowed, f);
                if let Some(b) = &i.else_block {
                    walk_block_scoped(b, None, shadowed, f);
                }
            }
            Expr::Match(m) => {
                walk_expr_scoped(&m.expr, shadowed, f);
                for arm in &m.arms {
                    let mark = shadowed.mark();
                    crate::hir::check::control::for_each_pattern_name(&arm.pattern, &mut |n| {
                        shadowed.bind(n)
                    });
                    walk_body_scoped(&arm.body, shadowed, f);
                    shadowed.pop_to(mark);
                }
            }
            Expr::UnsafeBlock(b) => walk_block_scoped(&b.stmts, b.ret.as_deref(), shadowed, f),
            Expr::ComptimeBlock(b) => walk_block_scoped(&b.stmts, b.ret.as_deref(), shadowed, f),
            Expr::TaskBlock(b) => walk_block_scoped(&b.stmts, b.ret.as_deref(), shadowed, f),
            Expr::SpawnOn(b) => walk_block_scoped(&b.stmts, b.ret.as_deref(), shadowed, f),
            Expr::Closure(c) => {
                let mark = shadowed.mark();
                c.params.iter().for_each(|(n, _)| shadowed.bind(n));
                walk_expr_scoped(&c.body, shadowed, f);
                shadowed.pop_to(mark);
            }
            _ => return true,
        }
        false
    });
}

/// A block and the value it ends with. A `let` in the block binds its name for the value too.
fn walk_block_scoped<'a>(
    stmts: &'a [Statement],
    ret: Option<&'a Expr>,
    shadowed: &mut ShadowedNames<'a>,
    f: &mut dyn FnMut(Visit<'a>, &ShadowedNames<'a>),
) {
    let mark = shadowed.mark();
    walk_body_scoped(stmts, shadowed, f);
    if let Some(ret) = ret {
        walk_expr_scoped(ret, shadowed, f);
    }
    shadowed.pop_to(mark);
}

/// How a variable of a loop body gets its value.
enum Declared<'a> {
    /// `let x : T = value`, with its type when the `let` writes one.
    Let(Option<&'a Type>, &'a Expr),
    /// `for x in iterable`.
    LoopVariable(&'a Expr),
    /// `x = value` for a variable from outside the body, which can make `x` a `&mut` made from a
    /// raw pointer.
    Assignment(&'a Expr),
}

/// The variables that `let`s and `for` loops declare in `body`, also in its blocks.
fn variables_of_a_body<'a>(
    body: &'a [Statement],
    out: &mut Vec<(crate::symbol::Symbol, Declared<'a>)>,
) {
    fn own<'a>(stmts: &'a [Statement], out: &mut Vec<(crate::symbol::Symbol, Declared<'a>)>) {
        for s in stmts {
            match s {
                Statement::LetDecl(l) => {
                    out.push((l.name.clone(), Declared::Let(l.ty_ann.as_ref(), &l.expr)))
                }
                Statement::ForLoop(l) => {
                    out.push((l.iter.as_str().into(), Declared::LoopVariable(&l.iterable)));
                    own(&l.body, out);
                }
                Statement::Loop(l) => own(&l.body, out),
                Statement::Assign(a) => {
                    if let Expr::Identifier(id) = &a.lhs {
                        out.push((id.name.clone(), Declared::Assignment(&a.rhs)));
                    }
                }
                _ => {}
            }
        }
    }
    own(body, out);
    crate::syntax::visit_exprs(body, &mut |e| match e {
        Expr::If(i) => {
            own(&i.then_block, out);
            if let Some(b) = &i.else_block {
                own(b, out);
            }
        }
        Expr::Match(m) => m.arms.iter().for_each(|a| own(&a.body, out)),
        Expr::UnsafeBlock(u) => own(&u.stmts, out),
        Expr::ComptimeBlock(c) => own(&c.stmts, out),
        Expr::TaskBlock(t) => own(&t.stmts, out),
        Expr::SpawnOn(s) => own(&s.stmts, out),
        _ => {}
    });
}

/// How a loop body writes a variable.
#[derive(Clone, Copy)]
pub(crate) enum BodyWriteKind<'a> {
    /// `place = ..` or `place += ..`. `through` is true when the write goes through the root
    /// first with an index or a `*`, as in `p[i] = ..` and `(*p).f = ..`.
    Assign { place: &'a Expr, through: bool },
    /// `&mut place`.
    MutBorrow,
    /// An `mlir!` block clobbers the variable.
    Clobber,
}

/// One write to a variable from outside the body: `name` is the root of the place, such as `x`
/// in `x.f[i] = ..`.
#[derive(Clone, Copy)]
pub(crate) struct BodyWrite<'a> {
    pub(crate) name: &'a str,
    pub(crate) kind: BodyWriteKind<'a>,
}

/// The writes in a body, at any depth, to variables declared outside the body. A write to a
/// variable that the body declares, as in `let mut n = 0; n = 1;`, is not in `writes`, even when
/// the name is the name of an outer variable.
pub(crate) struct BodyWrites<'a> {
    pub(crate) writes: Vec<BodyWrite<'a>>,
    /// The body holds a macro call or a statement that did not parse, which can write anything.
    pub(crate) has_opaque: bool,
}

impl BodyWrites<'_> {
    /// Can the body change `name` in any way?
    pub(crate) fn writes_or_opaque(&self, name: &str) -> bool {
        self.has_opaque || self.writes.iter().any(|w| w.name == name)
    }

    /// Can the body assign `name`, or a part of it? A `&mut` borrow does not count.
    pub(crate) fn assigns_or_opaque(&self, name: &str) -> bool {
        self.has_opaque
            || self
                .writes
                .iter()
                .any(|w| w.name == name && matches!(w.kind, BodyWriteKind::Assign { .. }))
    }

    /// The names of the written variables.
    pub(crate) fn names(&self) -> std::collections::HashSet<String> {
        self.writes.iter().map(|w| w.name.to_string()).collect()
    }
}

/// The variable that a write to `place` changes, with whether the write goes through it first
/// with an index or a `*`.
pub(crate) fn write_root(place: &Expr) -> Option<(&str, bool)> {
    let through = |base: &Expr| matches!(base, Expr::Identifier(_));
    match place {
        Expr::Identifier(id) => Some((id.name.as_ref(), false)),
        Expr::IndexAccess(ix) => write_root(&ix.base).map(|(n, t)| (n, t || through(&ix.base))),
        Expr::MemberAccess(m) => write_root(&m.base),
        Expr::Dereference(d) => write_root(&d.expr).map(|(n, t)| (n, t || through(&d.expr))),
        _ => None,
    }
}

/// The writes in `body` to the variables declared outside it.
pub(crate) fn body_writes<'a>(body: &'a [Statement]) -> BodyWrites<'a> {
    let mut writes = Vec::new();
    let mut has_opaque = false;
    walk_body_scoped(
        body,
        &mut ShadowedNames::default(),
        &mut |visit, shadowed| {
            // `kind` is `None` for an assignment.
            let mut record =
                |place: &'a Expr, kind: Option<BodyWriteKind<'a>>| match write_root(place) {
                    Some((name, _)) if shadowed.contains(name) => {}
                    Some((name, through)) => writes.push(BodyWrite {
                        name,
                        kind: kind.unwrap_or(BodyWriteKind::Assign { place, through }),
                    }),
                    None => {}
                };
            match visit {
                Visit::Stmt(Statement::Assign(a)) => record(&a.lhs, None),
                Visit::Stmt(Statement::CompoundAssign(c)) => record(&c.lhs, None),
                Visit::Expr(Expr::Borrow(b)) if b.is_mut => {
                    record(&b.expr, Some(BodyWriteKind::MutBorrow))
                }
                Visit::Expr(Expr::InlineMlir(m)) => m
                    .clobbers
                    .iter()
                    .for_each(|c| record(c, Some(BodyWriteKind::Clobber))),
                Visit::Stmt(Statement::MacroCall(_) | Statement::Error(_))
                | Visit::Expr(Expr::MacroCall(_)) => has_opaque = true,
                _ => {}
            }
        },
    );
    BodyWrites { writes, has_opaque }
}

/// Bytes read and written per space, while a lowering body is being counted.
#[derive(Default, Clone, PartialEq, Eq)]
struct TrafficAcc {
    from_read: u64,
    from_written: u64,
    to_read: u64,
    to_written: u64,
}

/// An overflow is reported the way every other uncountable body is: as an absence with a
/// reason. Saturating instead published `u64::MAX` as an exact byte count -- a wrong number
/// where the entire discipline is that a published number can be trusted. The trip-count
/// multiply already refused honestly while the accumulation clamped, and the two sat one hop
/// apart in the same expression.
pub(crate) fn overflowed() -> String {
    "the byte count overflows a 64-bit counter".to_string()
}

impl TrafficAcc {
    fn add_read(&mut self, to_dst: bool, bytes: u64) -> Result<(), String> {
        let slot = if to_dst {
            &mut self.to_read
        } else {
            &mut self.from_read
        };
        *slot = slot.checked_add(bytes).ok_or_else(overflowed)?;
        Ok(())
    }

    fn add_written(&mut self, to_dst: bool, bytes: u64) -> Result<(), String> {
        let slot = if to_dst {
            &mut self.to_written
        } else {
            &mut self.from_written
        };
        *slot = slot.checked_add(bytes).ok_or_else(overflowed)?;
        Ok(())
    }

    /// The per-space maximum of two branch outcomes. A branch is counted as the worst
    /// arm, not the sum: one execution takes one arm, so the sum would overstate what
    /// the hardware does. The caller marks the result inexact.
    fn max_with(&self, other: &TrafficAcc) -> TrafficAcc {
        TrafficAcc {
            from_read: self.from_read.max(other.from_read),
            from_written: self.from_written.max(other.from_written),
            to_read: self.to_read.max(other.to_read),
            to_written: self.to_written.max(other.to_written),
        }
    }
}

impl<'a> TypeChecker<'a> {
    /// Count the bytes a user `impl transfer` body moves, per space (#353).
    ///
    /// This is where "cost is derived, not declared" cashes out: the figures come from the
    /// body's own `raw::` calls multiplied by its static loop bounds, so a lowering that
    /// reads the source twice reports twice the traffic without anyone declaring anything.
    /// The counts carry no time and no bandwidth -- what they cost is the time model's
    /// separate, calibrated claim.
    ///
    /// `Err(reason)` rather than a guess whenever the body steps outside what can be
    /// counted exactly: a loop whose trip count is not static, an unbounded `loop`, a
    /// `break`/`continue` that makes trip counts a fiction. The reason travels into the
    /// record, because "uncountable" and "zero" must not look alike to a consumer.
    pub(crate) fn derive_lowering_traffic(
        &self,
        body: &[Statement],
        elem_bytes: u64,
        params: &[(crate::symbol::Symbol, Type)],
        from: &MemorySpace,
        to: &MemorySpace,
    ) -> Result<crate::report::Traffic, String> {
        // `raw::extent(t)` is the natural loop bound in a lowering, and it must resolve
        // HERE, at the transfer site, where the lowering's parameters are not in scope --
        // the checker's own fold looks them up by name and finds nothing. The declared
        // parameter types carry the shape, so the extents come from there.
        let extent_of = |ty: &Type| -> Option<u64> {
            let (_, dims, _) = Self::as_tensor_operand(ty)?;
            let mut n: u64 = 1;
            for d in dims {
                n = n.checked_mul(d.literal()?.parse::<u64>().ok()?)?;
            }
            Some(n)
        };
        let src_name = &params[0].0;
        let dst_name = &params[1].0;
        let exts = (
            extent_of(&params[0].1).ok_or_else(|| {
                "the lowering's source tile has no statically known extent".to_string()
            })?,
            extent_of(&params[1].1).ok_or_else(|| {
                "the lowering's destination tile has no statically known extent".to_string()
            })?,
        );
        let mut acc = TrafficAcc::default();
        let mut exact = true;
        self.traffic_stmts(
            body, 1, &mut acc, &mut exact, elem_bytes, src_name, dst_name, exts,
        )?;
        Ok(crate::report::Traffic {
            per_space: vec![
                crate::report::SpaceTraffic {
                    space: from.clone(),
                    read_bytes: acc.from_read,
                    written_bytes: acc.from_written,
                },
                crate::report::SpaceTraffic {
                    space: to.clone(),
                    read_bytes: acc.to_read,
                    written_bytes: acc.to_written,
                },
            ],
            source: crate::report::TrafficSource::LoweringBody,
            exact,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn traffic_stmts(
        &self,
        stmts: &[Statement],
        mult: u64,
        acc: &mut TrafficAcc,
        exact: &mut bool,
        elem: u64,
        src: &crate::symbol::Symbol,
        dst: &crate::symbol::Symbol,
        exts: (u64, u64),
    ) -> Result<(), String> {
        for s in stmts {
            match s {
                Statement::LetDecl(l) => {
                    self.traffic_expr(&l.expr, mult, acc, exact, elem, src, dst, exts)?
                }
                Statement::Return(r) => {
                    if let Some(e) = &r.expr {
                        self.traffic_expr(e, mult, acc, exact, elem, src, dst, exts)?
                    }
                }
                Statement::ExprStmt(e) => {
                    self.traffic_expr(&e.expr, mult, acc, exact, elem, src, dst, exts)?
                }
                Statement::Assign(a) => {
                    self.traffic_expr(&a.rhs, mult, acc, exact, elem, src, dst, exts)?;
                    self.traffic_expr(&a.lhs, mult, acc, exact, elem, src, dst, exts)?;
                }
                Statement::CompoundAssign(c) => {
                    self.traffic_expr(&c.rhs, mult, acc, exact, elem, src, dst, exts)?;
                    self.traffic_expr(&c.lhs, mult, acc, exact, elem, src, dst, exts)?;
                }
                Statement::Assert(a) => {
                    self.traffic_expr(&a.expr, mult, acc, exact, elem, src, dst, exts)?
                }
                Statement::ForLoop(fl) => {
                    let trips = self
                        .static_trip_count(&fl.iterable, src, dst, exts)
                        .ok_or_else(|| {
                            "a loop bound is not statically known, so the number of times its \
                         body runs cannot be counted"
                                .to_string()
                        })?;
                    let next = mult.checked_mul(trips).ok_or_else(|| {
                        "the loop nest's trip count overflows a 64-bit counter".to_string()
                    })?;
                    self.traffic_stmts(&fl.body, next, acc, exact, elem, src, dst, exts)?;
                }
                Statement::Loop(_) => {
                    return Err("an unbounded `loop` runs an unknown number of times".to_string())
                }
                Statement::Break(_) | Statement::Continue(_) => {
                    return Err(
                        "`break`/`continue` makes the loop's trip count a fiction".to_string()
                    )
                }
                Statement::MacroCall(_) | Statement::Error(_) | Statement::Drop(_) => {}
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn traffic_expr(
        &self,
        e: &Expr,
        mult: u64,
        acc: &mut TrafficAcc,
        exact: &mut bool,
        elem: u64,
        src: &crate::symbol::Symbol,
        dst: &crate::symbol::Symbol,
        exts: (u64, u64),
    ) -> Result<(), String> {
        match e {
            Expr::FunctionCall(fc) => {
                // Arguments first: `raw::store(dst, i, raw::load(src, i))` is a write and a
                // read, and the read is nested in the write's arguments.
                for a in &fc.args {
                    self.traffic_expr(a, mult, acc, exact, elem, src, dst, exts)?;
                }
                let tile = |i: usize| -> Option<&crate::symbol::Symbol> {
                    match fc.args.get(i) {
                        Some(Expr::Identifier(id)) => Some(&id.name),
                        _ => None,
                    }
                };
                let bytes = elem.checked_mul(mult).ok_or_else(overflowed)?;
                // Which side of the edge a tile name denotes: `false` = source space,
                // `true` = destination.
                let side = |t: Option<&crate::symbol::Symbol>| -> Option<bool> {
                    match t {
                        Some(t) if t == src => Some(false),
                        Some(t) if t == dst => Some(true),
                        _ => None,
                    }
                };
                match fc.name.as_ref() {
                    "raw::load" => match side(tile(0)) {
                        Some(to_dst) => acc.add_read(to_dst, bytes)?,
                        None => {
                            return Err("a `raw::load` names a tile that is not this \
                                         lowering's source or destination"
                                .to_string())
                        }
                    },
                    "raw::store" => match side(tile(0)) {
                        Some(to_dst) => acc.add_written(to_dst, bytes)?,
                        None => {
                            return Err("a `raw::store` names a tile that is not this \
                                         lowering's source or destination"
                                .to_string())
                        }
                    },
                    // One chunk out of the source and into the destination. The chunk is
                    // one element while the copy engine is unimplemented and `async_copy`
                    // lowers to a load and a store; when the real engine lands, its chunk
                    // size joins the machine file beside `copy_engine` and multiplies here.
                    "raw::async_copy" => {
                        match side(tile(1)) {
                            Some(to_dst) => acc.add_read(to_dst, bytes)?,
                            None => {
                                return Err("a `raw::async_copy` reads a tile that is not \
                                            this lowering's source or destination"
                                    .to_string())
                            }
                        }
                        match side(tile(0)) {
                            Some(to_dst) => acc.add_written(to_dst, bytes)?,
                            None => {
                                return Err("a `raw::async_copy` writes a tile that is not \
                                            this lowering's source or destination"
                                    .to_string())
                            }
                        }
                    }
                    // extent/lane/lanes/barrier/async_wait move nothing, and an ordinary
                    // call cannot appear here -- the primitives are the whole vocabulary a
                    // lowering body has for touching memory.
                    _ => {}
                }
                Ok(())
            }
            Expr::If(ifx) => {
                self.traffic_expr(&ifx.cond, mult, acc, exact, elem, src, dst, exts)?;
                // `if comptime` decides at compile time, so only one arm exists in the
                // emitted code and the traffic is exactly known. Weighing it as a runtime
                // branch reported the maximum of two arms -- twice the truth on a body
                // whose answer is not in doubt -- and flagged inexact a figure the
                // compiler had already resolved.
                if ifx.is_comptime {
                    if let Some(crate::hir::env::Value::Bool(taken)) =
                        self.eval_expr(&ifx.cond, &std::collections::HashMap::new())
                    {
                        let block = if taken {
                            Some(&ifx.then_block)
                        } else {
                            ifx.else_block.as_ref()
                        };
                        if let Some(b) = block {
                            self.traffic_stmts(b, mult, acc, exact, elem, src, dst, exts)?;
                        }
                        return Ok(());
                    }
                }
                let mut then_acc = acc.clone();
                self.traffic_stmts(
                    &ifx.then_block,
                    mult,
                    &mut then_acc,
                    exact,
                    elem,
                    src,
                    dst,
                    exts,
                )?;
                let mut else_acc = acc.clone();
                if let Some(eb) = &ifx.else_block {
                    self.traffic_stmts(eb, mult, &mut else_acc, exact, elem, src, dst, exts)?;
                }
                if then_acc != else_acc {
                    *exact = false;
                }
                *acc = then_acc.max_with(&else_acc);
                Ok(())
            }
            Expr::Match(m) => {
                self.traffic_expr(&m.expr, mult, acc, exact, elem, src, dst, exts)?;
                let entry = acc.clone();
                let mut outcomes: Vec<TrafficAcc> = Vec::new();
                for arm in &m.arms {
                    let mut arm_acc = entry.clone();
                    self.traffic_stmts(&arm.body, mult, &mut arm_acc, exact, elem, src, dst, exts)?;
                    outcomes.push(arm_acc);
                }
                // Inexact only when the arms DISAGREE, matching `if`. Flagging on "some arm
                // moved something" made a match whose arms move identical bytes report
                // inexact while the same program written as an `if` reported exact -- a
                // difference in the record with no difference in the code.
                if outcomes.windows(2).any(|w| w[0] != w[1]) {
                    *exact = false;
                }
                let mut worst = entry;
                for o in &outcomes {
                    worst = worst.max_with(o);
                }
                *acc = worst;
                Ok(())
            }
            // `unsafe` is the documented bounds escape, not control flow: transparent here.
            Expr::UnsafeBlock(u) => {
                self.traffic_stmts(&u.stmts, mult, acc, exact, elem, src, dst, exts)?;
                if let Some(r) = &u.ret {
                    self.traffic_expr(r, mult, acc, exact, elem, src, dst, exts)?;
                }
                Ok(())
            }
            Expr::TaskBlock(u) => {
                self.traffic_stmts(&u.stmts, mult, acc, exact, elem, src, dst, exts)?;
                if let Some(r) = &u.ret {
                    self.traffic_expr(r, mult, acc, exact, elem, src, dst, exts)?;
                }
                Ok(())
            }
            Expr::ComptimeBlock(c) => {
                self.traffic_stmts(&c.stmts, mult, acc, exact, elem, src, dst, exts)?;
                if let Some(r) = &c.ret {
                    self.traffic_expr(r, mult, acc, exact, elem, src, dst, exts)?;
                }
                Ok(())
            }
            Expr::BinaryOp(b) => {
                self.traffic_expr(&b.lhs, mult, acc, exact, elem, src, dst, exts)?;
                self.traffic_expr(&b.rhs, mult, acc, exact, elem, src, dst, exts)
            }
            Expr::RelationalOp(r) => {
                self.traffic_expr(&r.lhs, mult, acc, exact, elem, src, dst, exts)?;
                self.traffic_expr(&r.rhs, mult, acc, exact, elem, src, dst, exts)
            }
            Expr::LogicalOp(l) => {
                self.traffic_expr(&l.lhs, mult, acc, exact, elem, src, dst, exts)?;
                self.traffic_expr(&l.rhs, mult, acc, exact, elem, src, dst, exts)
            }
            Expr::UnaryOp(u) => self.traffic_expr(&u.expr, mult, acc, exact, elem, src, dst, exts),
            Expr::Borrow(b) => self.traffic_expr(&b.expr, mult, acc, exact, elem, src, dst, exts),
            Expr::Dereference(d) => {
                self.traffic_expr(&d.expr, mult, acc, exact, elem, src, dst, exts)
            }
            Expr::AsCast(c) => self.traffic_expr(&c.expr, mult, acc, exact, elem, src, dst, exts),
            Expr::Range(r) => {
                self.traffic_expr(&r.start, mult, acc, exact, elem, src, dst, exts)?;
                self.traffic_expr(&r.end, mult, acc, exact, elem, src, dst, exts)
            }
            Expr::IndexAccess(ix) => {
                self.traffic_expr(&ix.base, mult, acc, exact, elem, src, dst, exts)?;
                self.traffic_expr(&ix.index, mult, acc, exact, elem, src, dst, exts)
            }
            Expr::MemberAccess(m) => {
                self.traffic_expr(&m.base, mult, acc, exact, elem, src, dst, exts)
            }
            Expr::Identifier(_) | Expr::Number(_) | Expr::StringLiteral(_) => Ok(()),
            // Anything else is refused rather than assumed empty -- but only when it could
            // hide a movement. A subtree with no `raw::` call in it moves nothing by
            // construction, because the primitives are the only way a body touches memory.
            other => {
                let mut scan = RawScan::default();
                scan_expr(other, false, &mut scan);
                if scan.calls.is_empty() {
                    Ok(())
                } else {
                    Err(
                        "a `raw::` call appears somewhere this counter does not know how \
                         to weigh"
                            .to_string(),
                    )
                }
            }
        }
    }

    /// Trip count of `for _ in a..b` when both bounds are static after the `raw::extent`
    /// fold; `None` otherwise. An empty or reversed range runs zero times.
    fn static_trip_count(
        &self,
        iterable: &Expr,
        src: &crate::symbol::Symbol,
        dst: &crate::symbol::Symbol,
        exts: (u64, u64),
    ) -> Option<u64> {
        let Expr::Range(r) = iterable else {
            return None;
        };
        let lit = |e: &Expr| -> Option<i64> {
            // `raw::extent(src)` / `raw::extent(dst)` first, from the declaration; then
            // the checker's ordinary fold for anything else in scope.
            if let Expr::FunctionCall(fc) = e {
                if fc.name.as_ref() == "raw::extent" && fc.args.len() == 1 {
                    if let Expr::Identifier(id) = &fc.args[0] {
                        if &id.name == src {
                            return Some(exts.0 as i64);
                        }
                        if &id.name == dst {
                            return Some(exts.1 as i64);
                        }
                    }
                }
            }
            match self.fold_raw_extent(e) {
                Expr::Number(n) => n.value.as_ref().parse::<i64>().ok(),
                _ => None,
            }
        };
        let (a, b) = (lit(&r.start)?, lit(&r.end)?);
        Some(if b > a { (b - a) as u64 } else { 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::Lexer;
    use crate::parser::Parser;

    /// A function with the body `body`, with its macros expanded.
    fn expanded(body: &str) -> crate::syntax::Program {
        let mut program = parse(&format!("fn f(a : i32) -> void {{ {body} }}"));
        let macros = crate::parser::MacroTable::new(std::iter::once(&program));
        let defaults = crate::resolver::collect_trait_defaults(std::iter::once(&program));
        crate::parser::MacroExpander::new(&macros, &defaults)
            .expand_module(&mut program)
            .expect("the macros expand");
        program
    }

    /// Each write that `body_writes` finds in `body`, as `x = `, `x[] = ` (a write through
    /// `x`), `&mut x` or `mlir! clobbers x`.
    fn writes_in(body: &str) -> Vec<String> {
        let program = expanded(body);
        let found = body_writes(&program.functions[0].body);
        assert!(!found.has_opaque);
        found
            .writes
            .iter()
            .map(|w| match w.kind {
                BodyWriteKind::Assign { through: true, .. } => format!("{}[] = ", w.name),
                BodyWriteKind::Assign { through: false, .. } => format!("{} = ", w.name),
                BodyWriteKind::MutBorrow => format!("&mut {}", w.name),
                BodyWriteKind::Clobber => format!("mlir! clobbers {}", w.name),
            })
            .collect()
    }

    fn parse(src: &str) -> crate::syntax::Program {
        let tokens = Lexer::new(src).tokenize();
        Parser::new(&tokens, src)
            .parse()
            .expect("the program parses")
    }

    fn strings(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn each_kind_of_write_to_an_outer_variable() {
        let writes = writes_in(
            "x[0] = 1; p.f = 2; *q = 3; r += 1; bump(&mut s); \
             let _w = unsafe { mlir!(inputs : (), clobbers : [t], returns : void, dialects : []) { } };",
        );
        assert_eq!(
            writes,
            strings(&[
                "x[] = ",
                "p = ",
                "q[] = ",
                "r = ",
                "&mut s",
                "mlir! clobbers t"
            ])
        );
    }

    #[test]
    fn a_write_through_an_index_or_a_star_before_a_field() {
        let writes = writes_in("p[0].f = 1; q.f[0] = 1; (*r).f = 1;");
        assert_eq!(writes, strings(&["p[] = ", "q = ", "r[] = "]));
    }

    #[test]
    fn a_write_inside_the_place_of_an_assignment_counts() {
        let writes = writes_in("x[bump(&mut y)] = 1;");
        assert_eq!(writes, strings(&["x[] = ", "&mut y"]));
    }

    #[test]
    fn writes_in_a_return_and_an_assert() {
        let writes = writes_in("assert(bump(&mut s) > 0); return bump(&mut t);");
        assert_eq!(writes, strings(&["&mut s", "&mut t"]));
    }

    #[test]
    fn a_let_in_the_body_hides_the_outer_variable() {
        let writes = writes_in("let mut n = 1; n = 2; bump(&mut n);");
        assert!(writes.is_empty());
    }

    #[test]
    fn a_name_that_the_body_declares_twice_stays_declared_after_the_inner_block() {
        let writes = writes_in("let mut n = 0; if a > 0 { let n = 1; } n = 2;");
        assert!(writes.is_empty());
    }

    #[test]
    fn a_write_before_the_let_is_a_write_to_the_outer_variable() {
        let writes = writes_in("n = 1; let mut n = 2; n = 3;");
        assert_eq!(writes, strings(&["n = "]));
    }

    #[test]
    fn the_value_of_a_let_writes_the_outer_variable() {
        let writes = writes_in("let n = if a > 0 { n = 1; n } else { n };");
        assert_eq!(writes, strings(&["n = "]));
    }

    #[test]
    fn a_let_in_a_branch_of_an_if_ends_with_the_branch() {
        let writes = writes_in("if a > 0 { let mut n = 1; n = 2; } else { n = 3; } n = 4;");
        assert_eq!(writes, strings(&["n = ", "n = "]));
    }

    #[test]
    fn the_condition_of_an_if_is_outside_its_branches() {
        let writes = writes_in("if bump(&mut n) > 0 { let mut n = 1; n = 2; }");
        assert_eq!(writes, strings(&["&mut n"]));
    }

    #[test]
    fn a_match_arm_binds_the_names_of_its_pattern() {
        let writes = writes_in(
            "match o { Option<i32>::Some(n) => { n = 1; } Option<i32>::None => { n = 2; } }",
        );
        assert_eq!(writes, strings(&["n = "]));
    }

    #[test]
    fn the_value_that_a_match_reads_is_outside_its_arms() {
        let writes = writes_in("match bump(&mut n) { Option<i32>::Some(n) => { n = 1; } }");
        assert_eq!(writes, strings(&["&mut n"]));
    }

    #[test]
    fn a_match_arm_binds_each_name_of_a_nested_pattern() {
        let writes = writes_in(
            "match o { Pair::Both(Option<i32>::Some(n), m) => { n = 1; m = 2; k = 3; } }",
        );
        assert_eq!(writes, strings(&["k = "]));
    }

    #[test]
    fn a_closure_parameter_hides_the_outer_variable() {
        let writes = writes_in("let g = |n : i32| -> i32 { n = 1; return n; }; n = 2;");
        assert_eq!(writes, strings(&["n = "]));
    }

    #[test]
    fn a_for_loop_variable_hides_the_outer_variable_in_the_loop_body_only() {
        let writes = writes_in("for n in 0..a { n = 1; } n = 2;");
        assert_eq!(writes, strings(&["n = "]));
    }

    #[test]
    fn the_iterable_and_the_share_of_a_for_loop_are_outside_the_loop() {
        let writes = writes_in("for n in 0..bump(&mut n) across lanes(bump(&mut n)) { }");
        assert_eq!(writes, strings(&["&mut n", "&mut n"]));
    }

    #[test]
    fn the_invariants_of_a_for_loop_see_the_loop_variable() {
        let writes =
            writes_in("for n in 0..a invariant bump(&mut n) > 0 invariant bump(&mut m) > 0 { }");
        assert_eq!(writes, strings(&["&mut m"]));
    }

    #[test]
    fn the_invariants_of_a_loop_are_read_on_each_pass() {
        let writes = writes_in("loop invariant bump(&mut m) > 0 { break; }");
        assert_eq!(writes, strings(&["&mut m"]));
    }

    #[test]
    fn a_let_in_a_loop_body_ends_with_the_body() {
        let writes = writes_in("loop { let mut n = 1; n = 2; break; } n = 3;");
        assert_eq!(writes, strings(&["n = "]));
    }

    #[test]
    fn an_inner_loop_that_writes_a_variable_of_the_outer_body() {
        let writes = writes_in("let mut n = 1; for j in 0..2 { n = n + j; }");
        assert!(writes.is_empty());
    }

    #[test]
    fn a_let_in_a_block_hides_the_name_in_the_value_the_block_ends_with() {
        let writes = writes_in("let t = unsafe { let mut n = 1; bump(&mut n) }; n = 2;");
        assert_eq!(writes, strings(&["n = "]));
    }

    #[test]
    fn writes_in_comptime_tasks_and_spawn_blocks() {
        let writes = writes_in(
            "let c = comptime { let mut n = 1; n = 2; x = 1; n }; \
             let t = tasks { let mut n = 1; n = 2; y = 1; n }; \
             spawn on(Topology::Device) { let mut n = 1; n = 2; z = 1; } n = 3;",
        );
        assert_eq!(writes, strings(&["x = ", "y = ", "z = ", "n = "]));
    }

    #[test]
    fn a_macro_call_can_write_anything() {
        // Not expanded, so the calls are still in the body.
        let src = "macro_rules! set { ($x:ident) => { $x = 1; }; } \
                   macro_rules! get { ($x:ident) => { $x }; }";
        for body in ["set!(x);", "let y = get!(x);"] {
            let program = parse(&format!("{src} fn f() -> void {{ {body} }}"));
            let found = body_writes(&program.functions[0].body);
            assert!(found.has_opaque, "{body}");
            assert!(found.writes_or_opaque("y"), "{body}");
            assert!(found.assigns_or_opaque("y"), "{body}");
        }
    }

    #[test]
    fn a_statement_that_did_not_parse_can_write_anything() {
        let body = [Statement::Error(crate::syntax::Span::default())];
        let found = body_writes(&body);
        assert!(found.has_opaque);
        assert!(found.assigns_or_opaque("y"));
    }

    #[test]
    fn a_mut_borrow_or_a_clobber_writes_but_does_not_assign() {
        let program = expanded(
            "bump(&mut s); \
             let _w = unsafe { mlir!(inputs : (), clobbers : [t], returns : void, dialects : []) { } };",
        );
        let found = body_writes(&program.functions[0].body);
        assert!(!found.has_opaque);
        for name in ["s", "t"] {
            assert!(found.writes_or_opaque(name), "{name}");
            assert!(!found.assigns_or_opaque(name), "{name}");
        }
        assert!(!found.writes_or_opaque("u"));
    }
}
