//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Whether the topologies a program declares, and the transfer lowerings written against
// them, hold together: identity, coherence obligations, and structurally malformed lowerings.
//
//===----------------------------------------------------------------------===//

use super::super::*;

/// How much standing the topology a transfer lowering names has in this compilation. The three
/// cases need different diagnostics, because only one of them is fixable by editing an edge
/// list: a built-in topology has no edge list to edit (`builtin_descriptors` gives every
/// built-in `transfers: Vec::new()`, because their edges live in the cost graph instead).
#[derive(Clone, Copy, PartialEq, Eq)]
enum TopologyStanding {
    /// Declared in source by a `Topology <Name> { ... }` block, so it has its own edge list.
    Declared,
    /// A built-in topology. It exists, but declares no edges of its own.
    BuiltIn,
    /// This compilation has never heard of it.
    Unknown,
}

impl TypeChecker<'_> {
    /// Check the coherence obligations of every user-defined topology registered for this
    /// compilation, emitting diagnostics for incoherent declarations.
    ///
    /// Graph-decidable obligations (`default_space` visible, memory reachable from the host)
    /// come from `arch::descriptor_coherence`. The consistency obligation is discharged
    /// through the seam engine: a declared `relaxed` edge is modeled as a relaxed transfer of
    /// a published payload and handed to `seam::check_seam_buffers`; a `Reject` (the buffer
    /// can be read stale) means the edge does not preserve visibility.
    pub fn check_topology_coherence(&mut self, declared: &[crate::arch::TopologyDecl]) {
        let outside = self.errors.here();
        for decl in declared {
            self.errors.point_at(&decl.place, &outside);
            let kind = TopologyKind::from_name(&decl.name);
            if matches!(kind, TopologyKind::Current) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6016,
                    "a topology cannot be named `Current`: it is a built-in alias for the topology where the code runs, and its fields cannot be patched",
                    None,
                );
                continue;
            }

            if !matches!(kind, TopologyKind::Custom(_)) {
                if let Some(builtin) = crate::arch::builtin_descriptors().remove(&kind) {
                    if !crate::arch::can_patch_builtin_dtypes(&kind) {
                        if kind == TopologyKind::CPU {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E6016,
                                "topology 'CPU' cannot take `dtypes:`, because host functions and the standard library run on it",
                                None,
                            );
                        } else if let Some(owner) =
                            crate::arch::builtin_space_owner(&builtin.default_space)
                        {
                            if owner == TopologyKind::CPU {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E6016,
                                    format!(
                                        "topology '{}' cannot take `dtypes:`, because its memory `{}` belongs to 'CPU'",
                                        decl.name,
                                        builtin.default_space.name()
                                    ),
                                    None,
                                );
                            } else {
                                self.errors.error_with_code(
                                    crate::diagnostic::DiagnosticCode::E6016,
                                    format!(
                                        "topology '{}' cannot take `dtypes:`, because its memory `{}` belongs to '{}'. Put `dtypes:` on '{}'",
                                        decl.name,
                                        builtin.default_space.name(),
                                        owner,
                                        owner
                                    ),
                                    None,
                                );
                            }
                        } else {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E6016,
                                format!("topology '{}' cannot take `dtypes:`", decl.name),
                                None,
                            );
                        }
                        continue;
                    }

                    let field = if decl.descriptor.arch.is_some() {
                        Some("`arch:`")
                    } else if decl.descriptor.chip.is_some() {
                        Some("`chip:`")
                    } else if decl.descriptor.levels.is_some() {
                        Some("`levels:`")
                    } else if decl.descriptor.offload {
                        Some("`offload:`")
                    } else if !decl.descriptor.transfers.is_empty() {
                        Some("transfer edges")
                    } else if decl.descriptor.default_space != builtin.default_space {
                        Some("`memory:`")
                    } else {
                        let decl_vis: std::collections::HashSet<_> =
                            decl.descriptor.visibility.iter().collect();
                        let builtin_vis: std::collections::HashSet<_> =
                            builtin.visibility.iter().collect();
                        if decl_vis != builtin_vis {
                            Some("`visible:`")
                        } else {
                            None
                        }
                    };

                    if let Some(field) = field {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6016,
                            format!(
                                "topology '{}' has the name of a built-in topology, so it cannot set {}. A declaration with a built-in name can only add `dtypes:`",
                                decl.name, field
                            ),
                            None,
                        );
                        continue;
                    }

                    if decl.descriptor.dtypes.is_none() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6016,
                            format!(
                                "topology '{}' has the name of a built-in topology, and declares no `dtypes:`. A declaration with a built-in name can only add `dtypes:`",
                                decl.name
                            ),
                            None,
                        );
                        continue;
                    }
                }
            }

            // A transfer into `GPU_HBM` goes to the built-in NVIDIA GPU, whatever topology holds
            // the memory. So a topology of another arch would have its kernels in one place and
            // its tensors in another.
            if let Some(arch) = decl
                .descriptor
                .arch
                .as_ref()
                .filter(|a| a.as_ref() != "nvptx64")
            {
                if decl.descriptor.default_space == crate::syntax::MemorySpace::GpuHbm {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E6016,
                        format!(
                            "topology '{name}' has `arch: {arch}`, but its memory is \
                             `Memory::GPU_HBM`, the memory of the built-in NVIDIA GPU. Its \
                             tensors would go to the NVIDIA GPU, where its kernels cannot run. \
                             Give the memory of '{name}' another name",
                            name = decl.name
                        ),
                        None,
                    );
                }
            }

            if decl.name.as_ref() == crate::syntax::ANY_TOPOLOGY {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6016,
                    "a topology cannot be called `Any`: `on Topology::Any` means that a \
                     function runs where it is called -- rename it"
                        .to_string(),
                    None,
                );
            }
        }
        self.errors.point_back(outside.clone());

        // Dispatch-id collision: the id is a hash of the name, so two names can share one id.
        // Everything keyed by the id -- spawn dispatch,
        // seam identity, and now the declared-arch table -- then depends on hash-iteration order
        // for which declaration wins; measured as the same program getting a device image on some
        // runs and not others. Refused, because a coin-flip identity is not an identity.
        // Each device of a topology with `count:` has an id of its own, so every one is checked.
        {
            let mut by_id: std::collections::HashMap<i32, (&crate::symbol::Symbol, usize)> =
                std::collections::HashMap::new();
            let mut sorted: Vec<&crate::arch::TopologyDecl> = declared.iter().collect();
            sorted.sort_by(|a, b| a.name.as_ref().cmp(b.name.as_ref()));
            let device = |name: &crate::symbol::Symbol, i: usize| match i {
                0 => format!("{name}"),
                _ => format!("{name}[{i}]"),
            };
            for decl in sorted {
                self.errors.point_at(&decl.place, &outside);
                let ids = crate::arch::declared_dispatch_ids(&decl.name, decl.descriptor.count);
                for (i, id) in ids.into_iter().enumerate() {
                    let Some(prev) = by_id.insert(id, (&decl.name, i)) else {
                        continue;
                    };
                    if prev != (&decl.name, i) {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6016,
                            format!(
                                "topologies '{}' and '{}' collide on dispatch id {} (custom ids \
                                 are derived from the name by hashing); which declaration is in \
                                 force would be hash order -- rename one",
                                device(prev.0, prev.1),
                                device(&decl.name, i),
                                id
                            ),
                            None,
                        );
                    }
                }
            }
        }
        self.errors.point_back(outside.clone());

        for decl in declared {
            self.errors.point_at(&decl.place, &outside);
            let name = &decl.name;
            for issue in
                crate::arch::descriptor_coherence(&decl.descriptor, self.transfer_cost_graph)
            {
                match issue {
                    crate::arch::CoherenceIssue::DefaultNotVisible => {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6005,
                            format!(
                                "topology '{name}' is incoherent: it cannot see its own default \
                                 memory space (not in its visibility set)"
                            ),
                            None,
                        );
                    }
                    crate::arch::CoherenceIssue::MemoryUnreachableFromHost => {
                        self.errors.warn(
                            crate::diagnostic::DiagnosticCode::W1026,
                            format!(
                                "topology '{name}': its memory is unreachable from the host; \
                                 declare a `transfer` edge so data can reach it"
                            ),
                            None,
                        );
                    }
                }
            }

            // S2: exactly one cost source per edge. An edge that declares a cost
            // while its endpoints already supply a derivable one has two, and the compiler used
            // both -- routing by the declared number and reporting the derived one. Rejected at
            // declaration time rather than resolved by a precedence rule, because a precedence
            // rule silently discards a figure someone wrote down on purpose.
            //
            // Probed with one byte: derivability is a property of the containment tree and the
            // presence of `bandwidth:`, not of the transfer size.
            {
                let hierarchy =
                    crate::hir::memory::MemoryHierarchy::build(self.env.memories.values().copied());
                for edge in &decl.descriptor.transfers {
                    if edge.cost == crate::arch::EdgeCost::Derived {
                        if edge.latency_ps.is_none() {
                            continue;
                        }
                        // A latency is a time, so it needs a cost in time to add to.
                        let derived = hierarchy.derived_transfer_cost(&edge.from, &edge.to, 1);
                        let problem = match derived.map(|d| d.per) {
                            Some(crate::syntax::RatePer::Second) => continue,
                            Some(crate::syntax::RatePer::Cycle) => {
                                "the `bandwidth:` of its memories gives a cost in cycles, not in \
                                 time. Use `B/s` for one of the memories"
                            }
                            None => {
                                "the `bandwidth:` of its memories gives no cost to add it to. \
                                 Give the edge a bandwidth, such as `: 64 GB/s`"
                            }
                        };
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6047,
                            format!(
                                "topology '{name}': transfer Memory::{} -> Memory::{} declares a \
                                 `latency:`, but {problem}, or remove `latency:`.",
                                edge.from.name(),
                                edge.to.name()
                            ),
                            None,
                        );
                        continue;
                    }
                    if hierarchy
                        .derived_transfer_cost(&edge.from, &edge.to, 1)
                        .is_some()
                    {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6013,
                            format!(
                                "topology '{name}': transfer Memory::{} -> Memory::{} declares a \
                                 cost, but one is already derivable from the `bandwidth:` of the \
                                 spaces it connects -- an edge gets exactly one cost source. Drop \
                                 the `: …` to use the bandwidth-derived cost, or remove the \
                                 `bandwidth:` from a space if the declared figure is the one you \
                                 mean.",
                                edge.from.name(),
                                edge.to.name()
                            ),
                            None,
                        );
                    }
                }
            }

            // Consistency obligation, discharged via the seam engine: a relaxed edge that
            // carries a payload does not preserve the buffer's visibility.
            for edge in &decl.descriptor.transfers {
                if edge.sync {
                    continue;
                }
                use crate::hir::seam::{AbsState, Cell, Transfer, Verdict};
                let reached = AbsState {
                    cells: vec![("payload".into(), Cell::constant(1))],
                };
                let transfer = Transfer::Relaxed {
                    published: vec!["payload".into()],
                };
                if self.seam.solver.is_none() {
                    self.seam.solver = Some(crate::hir::seam::Solver::new());
                }
                let solver = self.seam.solver.as_mut().unwrap();
                // `if let Ok(Reject)` used to be the whole of this: an Err -- including "no
                // solver available" -- fell through the pattern and the edge was silently
                // treated as if it had been proved coherent (Vx#374). An obligation that could
                // not be discharged is reported as such.
                match solver.check_seam_buffers(&reached, &transfer, &["payload".to_string()]) {
                    Ok(Verdict::Reject { .. }) => {
                        self.errors.warn(
                            crate::diagnostic::DiagnosticCode::W1027,
                            format!(
                                "topology '{name}': declared relaxed transfer {} -> {} does \
                                 not preserve visibility; a consumer may read stale data",
                                edge.from.name(),
                                edge.to.name()
                            ),
                            None,
                        );
                    }
                    Ok(Verdict::Accept) => {}
                    Err(e) => {
                        // An obligation that could not be discharged fails the build, unless the
                        // user has explicitly accepted unverified compilation -- in which case it
                        // is still said out loud, every time. The two must not look alike.
                        // Spaces by name: `{:?}` renders a declared one as
                        // `Custom("SMEM")`, which names the compiler's representation
                        // rather than anything the program wrote.
                        let msg = format!(
                            "topology '{name}': the visibility of relaxed transfer {} -> {} \
                             was NOT verified: {e}",
                            edge.from.name(),
                            edge.to.name()
                        );
                        if crate::hir::solver::unverified_allowed() {
                            self.errors
                                .warn(crate::diagnostic::DiagnosticCode::W1031, msg, None);
                        } else {
                            self.errors.error_with_code(
                                crate::diagnostic::DiagnosticCode::E6024,
                                msg,
                                None,
                            );
                        }
                    }
                }
            }
        }
        self.errors.point_back(outside);
    }

    /// Structural checks on transfer lowerings
    /// (`impl Transfer<Memory::A, Memory::B> for Topology::X { ... }`), E6015. Ways a lowering
    /// can be malformed before its body is even looked at:
    ///
    ///   * the same edge implemented twice FOR THE SAME TOPOLOGY (which one is in force would be
    ///     module load order -- the same ambiguity E6012 exists to refuse). Two topologies
    ///     implementing the same edge is now the normal case, not an error;
    ///   * an empty lowering (nothing to emit, so the `impl` would be an inert annotation);
    ///   * a `for Topology::X` naming a topology this compilation has never heard of;
    ///   * a topology that exists but does not declare the edge being implemented.
    ///
    /// The last two are new with the topology key. Before it, a lowering named no machine, so
    /// there was nothing to check it against -- `TransferImplDecl` carried a comment saying the
    /// edge should be matched against a topology's declared edges "(not yet wired)", and it
    /// could not be wired, because the declaration did not say which topology to look at.
    pub fn check_transfer_impls(&mut self) {
        // Read the topology facts first. Emitting a diagnostic needs `&mut self`, and the
        // descriptor lookup borrows `self`, so the two cannot be interleaved.
        let topo_facts: Vec<(TopologyStanding, bool)> = self
            .env
            .transfer_impls
            .iter()
            .map(|t| {
                // Source-declared topologies only. A BUILT-IN topology carries
                // `transfers: Vec::new()` -- its edges live in `TransferCostGraph::default()`
                // rather than on its descriptor -- so there is nothing on it to implement, and
                // no way for a program to add one. Consulting the cost graph instead is not the
                // fix: the graph is flat and merged across every topology, so any machine could
                // then claim any edge another machine declared, which is exactly the conflation
                // the topology key removes.
                let declared = self
                    .env
                    .topologies
                    .values()
                    .find(|d| d.name.as_ref() == t.topology.display_name());
                match declared {
                    Some(d)
                        if matches!(TopologyKind::from_name(&d.name), TopologyKind::Custom(_)) =>
                    {
                        (
                            TopologyStanding::Declared,
                            d.descriptor
                                .transfers
                                .iter()
                                .any(|e| e.from == t.from && e.to == t.to),
                        )
                    }
                    _ if self
                        .transfer_cost_graph
                        .descriptor(&t.topology.kind())
                        .is_some() =>
                    {
                        (TopologyStanding::BuiltIn, false)
                    }
                    _ => (TopologyStanding::Unknown, false),
                }
            })
            .collect();
        let outside = self.errors.here();
        for (i, t) in self.env.transfer_impls.clone().iter().enumerate() {
            self.errors.point_at(&t.place, &outside);
            let (standing, edge_declared) = topo_facts[i];
            let header = format!(
                "`impl Transfer<Memory::{}, Memory::{}> for Topology::{}`",
                t.from.name(),
                t.to.name(),
                t.topology.display_name()
            );
            let message = match standing {
                TopologyStanding::Unknown => Some(format!(
                    "{header}: no topology named '{}' is declared in this compilation, so this \
                     lowering is code for a machine that does not exist here",
                    t.topology.display_name()
                )),
                TopologyStanding::BuiltIn => Some(format!(
                    "{header}: '{}' is a built-in topology, and built-in topologies declare no \
                     edges of their own -- there is nothing here for a lowering to implement. \
                     Write the machine as a `Topology {} {{ ... transfer {} -> {} }}` \
                     declaration and implement that",
                    t.topology.display_name(),
                    t.topology.display_name(),
                    t.from.name(),
                    t.to.name()
                )),
                TopologyStanding::Declared if !edge_declared => Some(format!(
                    "{header}: topology '{}' does not declare the edge {} -> {}, so there is no \
                     movement for this lowering to implement -- declare the edge in the \
                     `Topology` block or implement an edge it has",
                    t.topology.display_name(),
                    t.from.name(),
                    t.to.name()
                )),
                TopologyStanding::Declared => None,
            };
            if let Some(message) = message {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6015,
                    message,
                    None,
                );
            }
        }
        self.errors.point_back(outside.clone());
        let mut seen: std::collections::HashMap<
            (
                crate::syntax::MemorySpace,
                crate::syntax::MemorySpace,
                String,
            ),
            (usize, crate::syntax::DeclPlace),
        > = std::collections::HashMap::new();
        for t in &self.env.transfer_impls {
            self.errors.point_at(&t.place, &outside);
            // A generic fn inside a lowering can never be checked: generic bodies are checked at
            // instantiation, and a lowering fn is not callable, so it is never instantiated -- its
            // body would escape the checker forever. That silently reopens, for generics only, the
            // exact parses-clean-while-broken gap that the checker closes for other code, so the
            // checker refuses it: a lowering is instantiated per EDGE, not per type, and a type
            // parameter has no meaning there.
            for f in &t.methods {
                if !f.generics.is_empty() {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E6015,
                        format!(
                            "`impl Transfer<Memory::{}, Memory::{}> for Topology::{}`: fn '{}' is \
                             generic; a lowering is instantiated per edge, not per type, so this \
                             body could never be instantiated -- and an uninstantiated body is \
                             never type-checked",
                            t.from.name(),
                            t.to.name(),
                            t.topology.display_name(),
                            f.name
                        ),
                        None,
                    );
                }
            }
            if t.methods.is_empty() {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6015,
                    format!(
                        "`impl Transfer<Memory::{}, Memory::{}> for Topology::{}` declares no \
                         functions; an empty lowering cannot move anything -- give it a body or \
                         remove it",
                        t.from.name(),
                        t.to.name(),
                        t.topology.display_name()
                    ),
                    None,
                );
            }
            // The error for two lowerings of one edge points at the last one.
            let entry = seen
                .entry((
                    t.from.clone(),
                    t.to.clone(),
                    t.topology.display_name().to_string(),
                ))
                .or_insert((0, t.place.clone()));
            entry.0 += 1;
            entry.1 = t.place.clone();
        }
        self.errors.point_back(outside.clone());
        for ((from, to, topo), (n, place)) in seen {
            if n > 1 {
                self.errors.point_at(&place, &outside);
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E6015,
                    format!(
                        "Topology::{} has {} lowerings for the edge {} -> {}; which one is in \
                         force would be load order, so exactly one per machine is allowed. Two \
                         DIFFERENT topologies implementing this edge is fine -- that is what the \
                         `for` clause is for",
                        topo,
                        n,
                        from.name(),
                        to.name()
                    ),
                    None,
                );
            }
        }
        self.errors.point_back(outside);
    }

    /// Check every `where Reachable<A, B>` clause at its declaration (E6045).
    ///
    /// A bare name must be a topology parameter of the function. A `Topology::X` side must be
    /// a topology parameter, or a topology that the program declares or that is built in. A
    /// call checks only the clauses with a parameter, so a clause with two fixed topologies is
    /// checked here. A call of a method checks no clause, so a method of an impl block cannot
    /// have one.
    pub fn check_where_reachable_clauses(&mut self) {
        let mut functions: Vec<&decl::Function> = self
            .env
            .syntax_functions
            .values()
            .copied()
            .chain(self.env.generic_functions.values().map(|(f, _)| *f))
            .filter(|f| !f.where_transfers.is_empty())
            .collect();
        // Source order, so that the errors come out in the same order on every run.
        let source_order = |a: &&decl::Function, b: &&decl::Function| {
            (&a.file, a.span.line, a.span.column, &a.name).cmp(&(
                &b.file,
                b.span.line,
                b.span.column,
                &b.name,
            ))
        };
        functions.sort_by(source_order);

        // A method of an impl block. A trait method cannot have a `where` clause: the parser
        // refuses it.
        let mut methods: Vec<(&decl::Function, String)> = self
            .env
            .impls
            .values()
            .flatten()
            .flat_map(|block| {
                block
                    .methods
                    .iter()
                    .filter(|m| !m.where_transfers.is_empty())
                    .map(|m| (m, format!("impl {}", block.target_type)))
            })
            .collect();
        methods.sort_by(|a, b| source_order(&a.0, &b.0));

        let outside = self.errors.here();
        for f in functions {
            self.errors.point_at(&function_place(f), &outside);
            for (a, b) in &f.where_transfers {
                let clause = format!("where Reachable<{a}, {b}>");
                let mut known = true;
                for side in [a, b] {
                    if let Some(problem) = self.where_reachable_problem(f, side) {
                        known = false;
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6045,
                            format!("`{clause}` on '{}': {problem}", f.name),
                            None,
                        );
                    }
                }
                let has_param = [a, b].iter().any(
                    |t| matches!(&t.topology, Topology::Custom(n, None) if f.is_topology_param(n)),
                );
                if known && !has_param {
                    let ma = self.transfer_cost_graph.default_memory_for(&a.topology);
                    let mb = self.transfer_cost_graph.default_memory_for(&b.topology);
                    if self.transfer_cost_graph.transfer_path(&ma, &mb).is_none() {
                        self.errors.error_with_code(
                            crate::diagnostic::DiagnosticCode::E6046,
                            format!(
                                "unsatisfied `{clause}` on '{}': no transfer path from {} to {}",
                                f.name,
                                a.topology.display_name(),
                                b.topology.display_name()
                            ),
                            None,
                        );
                    }
                }
            }
        }
        for (m, owner) in methods {
            self.errors.point_at(&function_place(m), &outside);
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E6045,
                format!(
                    "the method '{}' in `{owner}` has a `where Reachable<A, B>` clause. A call of \
                     a method does not check the clause yet. Put the clause on a function that \
                     is not a method",
                    m.name
                ),
                None,
            );
        }
        self.errors.point_back(outside);
    }

    /// Why one side of a `where Reachable<A, B>` clause on `f` names no topology, or `None`
    /// when it is a topology parameter of `f` or a known topology.
    pub(crate) fn where_reachable_problem(
        &self,
        f: &decl::Function,
        side: &decl::ReachableSide,
    ) -> Option<String> {
        match &side.topology {
            Topology::Current => Some(format!(
                "`Current` is not a fixed topology. Add a topology parameter `<D : Topology>` \
                 to '{}' and write `D`",
                f.name
            )),
            Topology::Custom(n, None) if f.is_topology_param(n) => None,
            Topology::Custom(n, _) if side.bare => Some(format!(
                "'{n}' is not a topology parameter of '{}'. A bare name must be a topology \
                 parameter. Write a parameter `<{n} : Topology>` or a topology such as \
                 `Topology::CPU`",
                f.name
            )),
            Topology::Custom(n, _)
                if self
                    .transfer_cost_graph
                    .descriptor(&TopologyKind::Custom(n.clone()))
                    .is_none() =>
            {
                Some(format!(
                    "'{n}' is not a topology parameter of '{}' and not a declared topology. \
                     Write a parameter `<{n} : Topology>` or a declared topology such as \
                     `Topology::CPU`",
                    f.name
                ))
            }
            _ => None,
        }
    }
}

/// Where a function is written, as a declaration's place.
fn function_place(f: &decl::Function) -> decl::DeclPlace {
    decl::DeclPlace {
        file: f.file.clone(),
        span: f.span,
    }
}
