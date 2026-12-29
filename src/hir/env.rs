//===- sema.rs - Vx Compiler -----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the Semantic Analyzer for the Vx compiler.
// It is responsible for type checking, resolving operator overloading (e.g., tensor
// matrix multiplication), verifying memory topology constraints, and constructing
// the global AST environment for subsequent lowering phases.
//
// The Semantic Analyzer also includes the Lexical Borrow Checker, which handles local variable
// lifetimes and Strict Aliasing (Shared XOR Mutable).
//
// DESIGN NOTE: Speculative checking is carried by the `speculating` field (see its doc on
// `TypeChecker`), not a threaded `silent` parameter. It prevents duplicate compiler errors:
// an AST node is sometimes checked twice — once to probe a type (e.g. the method-call →
// function-call return-type probe), then again for real — so the probe runs with `speculating`
// on to suppress redundant emissions and side effects. Retired the former `silent: bool`
// parameter that threaded through ~36 checker signatures (#279 R3).
//
//===----------------------------------------------------------------------===//
use crate::hir::borrow_cx::{insert_shared, retain_shared, MovedMarks};
use crate::syntax::*;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Bool(bool),
    Number(f64),
    /// An integer, kept as one. Sending it through `Number` would lose every value past
    /// 2^53 and would compute `3 / 2` as 1.5, which is not what the program does.
    Int(i64),
    Topology(Topology),
    /// A fixed-size array of scalars, known at compile time. The length is set when the
    /// array is built and never changes, so an index past the end is a compile error.
    Array(Vec<Value>),
    /// A place in a byte buffer that a `comptime` block made from a string literal. It only
    /// exists while the block runs; every copy of the pointer sees the same bytes.
    Ptr {
        block: usize,
        offset: i64,
    },
    /// The text a `comptime` block's pointer result points at, up to its NUL. Written into the
    /// program as a string literal.
    CStr(String),
}

impl Value {
    /// This value as a float, whichever kind of number it is. For a caller that wants a
    /// magnitude and does not care how it was stored, such as a tensor dimension.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }
}

/// Two impls of the same trait for the same type — see [`GlobalAstEnv::duplicate_impls`].
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateImpl {
    /// How the impl is written: `Describe for Point`.
    pub what: String,
    /// The module of the impl indexed first, and of the one that repeats it.
    pub first: crate::symbol::Symbol,
    pub second: crate::symbol::Symbol,
    /// Where the second impl is written.
    pub place: crate::syntax::DeclPlace,
}

/// One `Memory`/`Topology` name declared by two modules with *different* declarations — see
/// [`GlobalAstEnv::duplicate_decls`].
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateDecl {
    /// What was re-declared, for the message: `"memory space"` or `"topology"`.
    pub kind: &'static str,
    pub name: crate::symbol::Symbol,
    /// The module whose declaration collided with one already indexed.
    pub module: crate::symbol::Symbol,
    /// Where that declaration is written.
    pub place: crate::syntax::DeclPlace,
}

pub struct GlobalAstEnv<'a> {
    pub structs: HashMap<crate::symbol::Symbol, &'a StructDecl>,
    #[allow(clippy::type_complexity)]
    pub enums: HashMap<crate::symbol::Symbol, &'a EnumDecl>,
    pub traits: HashMap<crate::symbol::Symbol, &'a TraitDecl>,
    pub impls: HashMap<crate::symbol::Symbol, Vec<&'a ImplBlock>>,
    #[allow(clippy::type_complexity)]
    pub functions:
        HashMap<crate::symbol::Symbol, (Type, bool, Vec<Type>, Topology, Vec<Expr>, Vec<Expr>)>,
    pub syntax_functions: HashMap<crate::symbol::Symbol, &'a Function>,
    /// The package of each file, from the items written in it. A `pkg fn` is visible to
    /// the files of its package.
    pub file_packages: HashMap<crate::symbol::Symbol, crate::symbol::Symbol>,
    /// The module of each function of the standard library, as `core::iter` for `range`. The
    /// prover reads `range(a, b).all(..)` by its meaning, so it must know which `range` it is.
    pub standard_library_functions: HashMap<crate::symbol::Symbol, crate::symbol::Symbol>,
    /// Bodies the compile-time evaluator can run, owned rather than borrowed.
    ///
    /// The resolution env is built from signature-stripped modules, so a non-generic function
    /// defined in the module being compiled has an empty body in `syntax_functions` and the
    /// evaluator walks nothing. These are refilled from the full modules, which cannot be
    /// borrowed from because they are type-checked in place. Only functions a compile-time
    /// context could reach are copied, so this is not a second copy of the program.
    pub comptime_bodies: HashMap<crate::symbol::Symbol, Function>,
    pub generic_functions: HashMap<crate::symbol::Symbol, (&'a Function, u64)>, // (func, origin_module_hash)
    /// User-defined memory spaces (`Memory <Name> { ... }`), indexed by name. Populated from
    /// `Program.memories` — the per-compilation home for memory descriptors (no global registry).
    pub memories: HashMap<crate::symbol::Symbol, &'a MemoryDecl>,
    /// Transfer lowerings (`impl transfer A -> B { ... }`) across every module of this
    /// compilation, in module order. A Vec rather than an edge-keyed map on purpose: the
    /// duplicate-edge check (E6015) needs to SEE both declarations to report one, and a map
    /// would have silently kept whichever was inserted last.
    pub transfer_impls: Vec<&'a crate::syntax::TransferImplDecl>,
    /// Every `extern` declaration in this compilation, for the checks that are about the
    /// signature rather than a call. `env.functions` cannot serve: it merges externs with Vx
    /// functions and keeps no way to tell them apart.
    pub externs: Vec<&'a crate::syntax::ExternDecl>,
    /// User-defined topologies (`Topology <Name> { ... }`), indexed by name. Populated from
    /// `Program.topologies`; the per-compilation home for topology descriptors, seeded into each
    /// `TransferCostGraph` — no global registry (see docs/parallel_compiler_architecture.md).
    pub topologies: HashMap<crate::symbol::Symbol, &'a crate::arch::TopologyDecl>,
    /// `Memory`/`Topology` names declared by more than one module in this compilation unit, with
    /// the modules that declared them. The tables above are name-keyed, so a duplicate would
    /// silently resolve to whichever module was indexed last -- and module order is a `HashMap`
    /// iteration, so the machine model actually in force would vary between runs. Recorded here
    /// and reported as E6012 by `check_declaration_conflicts` (#281).
    pub duplicate_decls: Vec<DuplicateDecl>,
    /// A second impl of a trait for a type that already has one, reported as E3049 by
    /// `check_declaration_conflicts`. A call to one of its methods could not choose.
    pub duplicate_impls: Vec<DuplicateImpl>,
    /// Per-function return-provenance summary (#243): which parameter slot(s) a reference-returning
    /// function's result roots in. A read-only, precomputed artifact of the immutable env, consulted
    /// at call sites to make the reborrow-persistence decision per argument. Filled from *present*
    /// bodies here (covers full-AST callers); production entry points that strip bodies before
    /// building refill it from the full modules via [`Self::annotate_return_provenances`]. A missing
    /// entry means `AnyParam` — today's conservative behaviour. See `crate::hir::provenance`.
    pub return_provenances:
        HashMap<crate::symbol::Symbol, crate::hir::provenance::ReturnProvenance>,
    /// The same summary for each method, under [`crate::hir::provenance::method_key`].
    pub method_provenances: HashMap<String, crate::hir::provenance::ReturnProvenance>,
    /// The functions that write only plain variables in their own frame, so they may run in
    /// every pass of a `spawn` loop at once, and inside a `writes_only()` function. Read from
    /// the syntax of every body before any body is checked and frozen with the rest; see
    /// `crate::hir::purity`. Each entry also records the package the body is written in: the
    /// proof is a fact about that body, so it is trusted only for a call site in the same
    /// package. `None` is a file that declares no package.
    pub spawn_pure: HashMap<crate::symbol::Symbol, Option<crate::symbol::Symbol>>,
    /// The functions that declare `ensures writes_only()`, by the name a call site uses. The
    /// clause is in the signature, so it is a fact a call site in another package can trust.
    pub writes_only_declared: HashSet<crate::symbol::Symbol>,
    /// The parameters that each function says `!keeps` for, as bits. A function with none is
    /// absent.
    pub not_kept: HashMap<crate::symbol::Symbol, u32>,
    /// The parameters that each function says `!frees` for, or that the walk of its body
    /// proves, as bits. A function with none is absent.
    pub not_freed: HashMap<crate::symbol::Symbol, u32>,
    /// The struct and enum declarations that a summary reads.
    pub decls: crate::hir::provenance::Decls<'a>,
    /// This compilation's transfer-cost graph: the built-in memory-space edges plus every declared
    /// topology's, with the all-pairs shortest-path matrix precomputed.
    ///
    /// Built once here, at the end of `build_from_refs`, and shared by `&` with every
    /// `TypeChecker`. It used to be built inside `TypeChecker::new`, i.e. once per *function*,
    /// running the all-pairs precompute twice each time — which a profile put at the top of the
    /// whole compiler by self time. Every use in the checker is a `&self` read, so there is nothing
    /// per-function about it.
    pub transfer_cost_graph: crate::arch::TransferCostGraph,
    /// Top-level `const` items of every module, by name. A use of one is replaced by its value
    /// where the checker resolves the name.
    pub consts: HashMap<crate::symbol::Symbol, &'a crate::syntax::ConstDecl>,
    /// Where to report the code that a macro of another file wrote, by the file of the call.
    pub macro_call_sites: crate::diagnostic::MacroCallSites,
    /// For each file, by expansion id less 1: the file whose privileges the names of that
    /// expansion have, or `None` for the file itself. See `Program::macro_homes`.
    pub macro_homes: HashMap<crate::symbol::Symbol, Vec<Option<crate::symbol::Symbol>>>,
    /// For each file, by expansion id less 1: a place in the file of `macro_homes` that holds
    /// the tokens of that expansion. See `Program::macro_written_at`.
    pub macro_written_at: HashMap<crate::symbol::Symbol, Vec<Option<crate::syntax::Span>>>,
    /// The files in the folders of `core` and `std`, which declare the built-in types.
    pub library_files: std::collections::HashSet<crate::symbol::Symbol>,
    /// The files that declare a struct with an invariant clause that the prover proves. Only a
    /// function of such a file has an invariant to prove.
    pub files_with_invariants: std::collections::HashSet<crate::symbol::Symbol>,
    /// The names of `Send`, `Sync` and `Owned` in this compile, by `ThreadTrait::index`.
    thread_trait_names: [crate::symbol::Symbol; 3],
}

/// The functions that write only their own frame, by the name a call site uses, each with the
/// package its body is written in; and the functions that declare `ensures writes_only()`.
/// `functions` and every impl method, whose key is the mangled name a checked call carries.
/// Built from the syntax of the bodies, which is what lets it be frozen before any body is
/// checked.
fn purity_facts_of<'a>(
    functions: impl Iterator<Item = &'a Function>,
    impls: impl Iterator<Item = &'a ImplBlock>,
    decls: &crate::hir::provenance::Decls<'_>,
) -> (
    HashMap<crate::symbol::Symbol, Option<crate::symbol::Symbol>>,
    HashSet<crate::symbol::Symbol>,
) {
    let mut keyed: Vec<(crate::symbol::Symbol, &'a Function)> =
        functions.map(|f| (f.name.clone(), f)).collect();
    keyed.extend(impls.flat_map(|ib| {
        ib.methods.iter().map(move |m| {
            let key: crate::symbol::Symbol =
                crate::hir::provenance::method_key(ib, m.name.as_ref()).into();
            (key, m)
        })
    }));
    let declared: HashSet<crate::symbol::Symbol> = keyed
        .iter()
        .filter(|(_, f)| crate::hir::check::atomic_contracts::writes_nothing(f))
        .map(|(key, _)| key.clone())
        .collect();
    let pure = crate::hir::purity::functions_writing_only_their_frame(
        keyed.into_iter(),
        decls,
        &crate::hir::check::parallel::parallel_pure_call,
        &declared,
    );
    (pure, declared)
}

/// The names of `core::marker`'s `Send`, `Sync` and `Owned` in this compile. When another module
/// declares one of these names, `name_clashes` gives the library's trait a new name.
fn thread_trait_names(modules: &[&Program]) -> [crate::symbol::Symbol; 3] {
    use crate::hir::check::thread_safety::ThreadTrait;
    let marker: crate::symbol::Symbol = "core::marker".into();
    let marker_module = modules.iter().find(|m| m.module_path == marker);
    ThreadTrait::ALL.map(|which| {
        let plain: crate::symbol::Symbol = which.name().into();
        let renamed = crate::name_clashes::renamed(&marker, &plain);
        match marker_module {
            Some(m) if m.traits.iter().any(|t| t.name.as_ref() == renamed) => renamed.into(),
            _ => plain,
        }
    })
}

impl<'a> GlobalAstEnv<'a> {
    /// The name of `which` in this compile: `Send`, or the new name of the library's `Send`
    /// when a program declares its own.
    pub(crate) fn thread_trait_name(
        &self,
        which: crate::hir::check::thread_safety::ThreadTrait,
    ) -> &str {
        self.thread_trait_names[which.index()].as_ref()
    }

    /// Which of `Send`, `Sync` and `Owned` the trait called `name` in this compile is.
    pub(crate) fn thread_trait(
        &self,
        name: &str,
    ) -> Option<crate::hir::check::thread_safety::ThreadTrait> {
        crate::hir::check::thread_safety::ThreadTrait::ALL
            .into_iter()
            .find(|&which| self.thread_trait_name(which) == name)
    }

    /// `bound` as a diagnostic shows it: a renamed library thread trait uses its plain name
    /// (`Send`, `Sync` or `Owned`).
    pub(crate) fn display_bound(&self, bound: &crate::syntax::decl::TraitBound) -> String {
        match self.thread_trait(&bound.trait_name) {
            Some(which) => which.name().to_string(),
            None => bound.to_string(),
        }
    }

    pub fn build(modules: &'a [Program]) -> Self {
        let refs: Vec<&'a Program> = modules.iter().collect();
        Self::build_from_refs(&refs)
    }

    pub fn build_from_refs(modules: &[&'a Program]) -> Self {
        let mut env = Self {
            structs: HashMap::new(),
            enums: HashMap::new(),
            traits: HashMap::new(),
            impls: HashMap::new(),
            functions: HashMap::new(),
            syntax_functions: HashMap::new(),
            file_packages: HashMap::new(),
            standard_library_functions: HashMap::new(),
            comptime_bodies: HashMap::new(),
            generic_functions: HashMap::new(),
            memories: HashMap::new(),
            topologies: HashMap::new(),
            duplicate_decls: Vec::new(),
            duplicate_impls: Vec::new(),
            transfer_impls: Vec::new(),
            externs: Vec::new(),
            return_provenances: HashMap::new(),
            method_provenances: HashMap::new(),
            spawn_pure: HashMap::new(),
            writes_only_declared: HashSet::new(),
            not_kept: HashMap::new(),
            not_freed: HashMap::new(),
            decls: Default::default(),
            transfer_cost_graph: crate::arch::TransferCostGraph::default(),
            consts: HashMap::new(),
            macro_call_sites: Default::default(),
            macro_homes: HashMap::new(),
            macro_written_at: HashMap::new(),
            library_files: Default::default(),
            files_with_invariants: Default::default(),
            thread_trait_names: thread_trait_names(modules),
        };
        let mut macro_call_sites = HashMap::new();
        for module in modules {
            if let Some(file) = &module.file {
                if crate::hir::check::audit::is_library(module) {
                    env.library_files.insert(file.clone());
                }
                let has_invariants = (module.structs.iter())
                    .any(crate::hir::check::invariant_proofs::has_a_clause_to_prove);
                if has_invariants {
                    env.files_with_invariants.insert(file.clone());
                }
                if module.macro_call_sites.iter().any(Option::is_some) {
                    macro_call_sites.insert(file.clone(), module.macro_call_sites.clone());
                }
            }
        }
        let files: HashMap<&crate::symbol::Symbol, &crate::symbol::Symbol> = (modules.iter())
            .filter_map(|m| Some((&m.module_path, m.file.as_ref()?)))
            .collect();
        for module in modules {
            let Some(file) = &module.file else {
                continue;
            };
            if module.macro_homes.iter().any(Option::is_some) {
                let homes = module.macro_homes.iter();
                let homes =
                    homes.map(|h| h.as_ref().and_then(|m| files.get(m)).map(|f| (*f).clone()));
                env.macro_homes.insert(file.clone(), homes.collect());
            }
            if module.macro_written_at.iter().any(Option::is_some) {
                let places = module.macro_written_at.clone();
                env.macro_written_at.insert(file.clone(), places);
            }
            // A module with no functions can still define a macro that calls a `pkg` function.
            if let Some(package) = &module.package {
                env.file_packages.insert(file.clone(), package.clone());
            }
        }
        for module in modules {
            let methods = module.impls.iter().flat_map(|i| i.methods.iter());
            let functions = module.functions.iter().chain(methods);
            let places = functions.map(|f| (&f.file, &f.package));
            let places = places.chain(module.externs.iter().map(|e| (&e.file, &e.package)));
            for (file, package) in places {
                if let (Some(file), Some(package)) = (file, package) {
                    env.file_packages.insert(file.clone(), package.clone());
                }
            }
        }
        env.macro_call_sites = std::sync::Arc::new(macro_call_sites);

        // Where each trait impl was first written, to report a second one for the same type.
        let mut impl_modules: HashMap<String, (crate::symbol::Symbol, &ImplBlock)> = HashMap::new();
        for &module in modules {
            let module_hash = crate::hash::compute_module_hash(&module.module_path);
            for s in &module.structs {
                env.structs.insert(s.name.clone(), s);
            }
            for m in &module.memories {
                if let Some(prev) = env.memories.insert(m.name.clone(), m) {
                    // Re-declaring an *identical* space in two modules is harmless (the same
                    // machine file reached twice); only a genuine disagreement is ambiguous.
                    if prev != m {
                        env.duplicate_decls.push(DuplicateDecl {
                            kind: "memory space",
                            name: m.name.clone(),
                            module: module.module_path.clone(),
                            place: m.place.clone(),
                        });
                    }
                }
            }
            for t in &module.transfer_impls {
                env.transfer_impls.push(t);
            }
            for t in &module.topologies {
                if let Some(prev) = env.topologies.insert(t.name.clone(), t) {
                    if prev != t {
                        env.duplicate_decls.push(DuplicateDecl {
                            kind: "topology",
                            name: t.name.clone(),
                            module: module.module_path.clone(),
                            place: t.place.clone(),
                        });
                    }
                }
            }
            for e in &module.enums {
                env.enums.insert(e.name.clone(), e);
            }
            for c in &module.consts {
                if let Some(prev) = env.consts.insert(c.name.clone(), c) {
                    if prev != c {
                        env.duplicate_decls.push(DuplicateDecl {
                            kind: "const",
                            name: c.name.clone(),
                            module: module.module_path.clone(),
                            place: crate::syntax::DeclPlace {
                                file: module.file.clone(),
                                span: c.span,
                            },
                        });
                    }
                }
            }
            for t in &module.traits {
                env.traits.insert(t.name.clone(), t);
            }
            for i in &module.impls {
                let trait_name = match &i.trait_name {
                    Some(name) => name.clone(),
                    None => "_inherent".to_string().into(),
                };
                if i.trait_name.is_some() {
                    let args: Vec<String> = i.trait_args.iter().map(|a| a.to_string()).collect();
                    let what = if args.is_empty() {
                        format!("{} for {}", trait_name, i.target_type)
                    } else {
                        format!("{}<{}> for {}", trait_name, args.join(", "), i.target_type)
                    };
                    match impl_modules.get(&what) {
                        // The same impl under another module name is one module given twice,
                        // by its file and by its import path, not a second impl.
                        Some((first, block)) if *first == module.module_path || *block != i => {
                            env.duplicate_impls.push(DuplicateImpl {
                                what: what.clone(),
                                first: first.clone(),
                                second: module.module_path.clone(),
                                place: i.place.clone(),
                            })
                        }
                        Some(_) => {}
                        None => {
                            impl_modules.insert(what, (module.module_path.clone(), i));
                        }
                    }
                }
                env.impls.entry(trait_name).or_default().push(i);
            }
            for ext in &module.externs {
                env.externs.push(ext);
                let param_types: Vec<Type> = ext.params.iter().map(|(_, t)| t.clone()).collect();
                env.functions.insert(
                    ext.name.clone(),
                    (
                        ext.return_type.clone(),
                        !ext.is_safe,
                        param_types,
                        Topology::CPU,
                        Vec::new(),
                        Vec::new(),
                    ),
                );
            }
            for func in &module.functions {
                if module.standard_library {
                    (env.standard_library_functions)
                        .insert(func.name.clone(), module.module_path.clone());
                }
                if !func.generics.is_empty() {
                    env.generic_functions
                        .insert(func.name.clone(), (func, module_hash));
                } else {
                    let param_types: Vec<Type> =
                        func.params.iter().map(|(_, t)| t.clone()).collect();
                    env.functions.insert(
                        func.name.clone(),
                        (
                            func.return_type.clone(),
                            func.is_unsafe,
                            param_types,
                            func.topology.clone(),
                            func.requires.clone(),
                            func.ensures.clone(),
                        ),
                    );
                    env.syntax_functions.insert(func.name.clone(), func);
                }
            }
        }
        // Summarize the return provenance while the bodies are present. Signature-stripped
        // callers (production) refill the free functions via `annotate_return_provenances`.
        env.decls = crate::hir::provenance::Decls::new(
            env.structs.values().copied(),
            env.enums.values().copied(),
        )
        .with_drop_impls(env.impls.get("Drop").into_iter().flatten().copied());
        let decls = &env.decls;
        let funcs: Vec<&Function> = env
            .syntax_functions
            .values()
            .copied()
            .chain(env.generic_functions.values().map(|(f, _)| *f))
            .collect();
        let mut functions = crate::hir::provenance::provenance_map(funcs.iter().copied(), decls);
        crate::hir::provenance::refine_through_calls(&funcs, decls, &mut functions);
        let methods = crate::hir::provenance::method_provenance_map(
            env.impls.values().flatten().copied(),
            decls,
            &functions,
        );
        env.return_provenances = functions;
        env.method_provenances = methods;
        // The functions that write only their own frame, read from the syntax of every body
        // before any body is checked and frozen with the rest (see `crate::hir::purity`).
        (env.spawn_pure, env.writes_only_declared) = purity_facts_of(
            env.syntax_functions
                .values()
                .copied()
                .chain(env.generic_functions.values().map(|(f, _)| *f)),
            env.impls.values().flatten().copied(),
            &env.decls,
        );
        // A `!keeps` clause is in the signature, so a body that was stripped still has it. The
        // walk adds what it proves from each body that is present.
        let written = env
            .syntax_functions
            .values()
            .map(|f| {
                let bits = crate::hir::check::borrow_clauses::not_kept_params(f);
                (f.name.clone(), bits)
            })
            .filter(|(_, bits)| *bits != 0)
            .collect();
        let plain: Vec<&Function> = env
            .syntax_functions
            .values()
            .copied()
            .filter(|f| f.generics.is_empty())
            .collect();
        env.not_kept = crate::hir::check::borrow_clauses::infer_not_kept_all(
            &plain,
            &env.decls,
            &env.return_provenances,
            written,
        );
        // A `frees` clause is in the signature too. The compiler trusts one on an `extern`
        // function, because it cannot read the body.
        let not_freed = crate::hir::check::pointer_clauses::not_freed_params;
        let written = env
            .syntax_functions
            .values()
            .copied()
            .chain(env.generic_functions.values().map(|(f, _)| *f))
            .map(|f| (f.name.clone(), not_freed(&f.params, &f.ensures)))
            .chain(
                env.externs
                    .iter()
                    .map(|e| (e.name.clone(), not_freed(&e.params, &e.ensures))),
            )
            .filter(|(_, bits)| *bits != 0)
            .collect();
        env.not_freed = env.infer_not_freed(&plain, written);
        // Build the transfer-cost graph once, now that `topologies` is populated. It used to be
        // built inside `TypeChecker::new` -- that is, once per *function* -- where it ran the
        // all-pairs shortest-path precompute twice (once in `default()`, once in
        // `seed_from_topologies`) and cloned every topology declaration in the compilation. A
        // profile of a 6,000-module corpus put `TransferCostGraph::transfer_path` at the top of the
        // whole compiler by self time, on a corpus that declares no topologies at all.
        //
        // The graph depends only on this compilation's topology declarations, and every one of its
        // ~31 uses in the checker is a `&self` read, so one per compilation is not merely an
        // optimisation -- it is what the comment on `seed_from_topologies` already claimed it was:
        // "the per-compilation, lock-free carrier the parallel pipeline shares by `&`".
        env.transfer_cost_graph = {
            let mut g = crate::arch::TransferCostGraph::default();
            let decls: Vec<crate::arch::TopologyDecl> =
                env.topologies.values().map(|&d| d.clone()).collect();
            // Edges only. `resolve_derived_route_costs` below rewrites edge costs and then runs
            // the shortest-path sweep itself, so a sweep here would be computed and immediately
            // overwritten -- O(spaces^2) searches thrown away, on the serial spine.
            g.add_topology_edges(&decls);
            g.add_on_chip_memories(env.memories.values().copied());
            // Routing minimises predicted cost, and a containment hop's cost lives
            // in the memory declarations rather than the topology's. Without this the on-die edges
            // -- which is every hop inside a device on every fleet SKU -- stay unpriced and the
            // router treats them as the last resort they are not.
            g.resolve_derived_route_costs(env.memories.values().copied());
            g
        };
        env
    }

    /// Refill `return_provenances` from modules that still carry function bodies (#243). Production
    /// pipelines build the env from *signature-stripped* modules, so `build` cannot summarize their
    /// free functions; the entry points call this with the full pre-strip modules to restore
    /// precision. Idempotent — overwrites any existing entry. A function whose summary cannot be
    /// computed (no body) is left absent, i.e. conservative `AnyParam` at lookup.
    pub fn annotate_return_provenances(&mut self, modules: &[Program]) {
        let funcs: Vec<&Function> = modules.iter().flat_map(|m| m.functions.iter()).collect();
        self.return_provenances
            .extend(crate::hir::provenance::provenance_map(
                funcs.iter().copied(),
                &self.decls,
            ));
        crate::hir::provenance::refine_through_calls(
            &funcs,
            &self.decls,
            &mut self.return_provenances,
        );
        // A method that calls a free function reads the summaries just made.
        self.method_provenances = crate::hir::provenance::method_provenance_map(
            self.impls.values().flatten().copied(),
            &self.decls,
            &self.return_provenances,
        );
        // The full bodies are here now, so the freeze of what writes only its own frame is
        // computed again over every body the environment and the refill can see. Computing it
        // over only the refill's modules drops the imported free functions `build` proved: the
        // driver hands `build` the imported modules with bodies and refills only the entry
        // module, so a `spawn` loop calling a pure helper from a package stopped splitting. One
        // fixpoint over both lets a call in either direction count -- an entry function calling
        // an imported helper, and an imported function calling one from the entry module.
        // Signature clones keep empty bodies, and the walk skips those, so the same function
        // seen twice is judged once, from its body; the answer cannot depend on which copy a
        // caller hands in.
        let bodies = self
            .syntax_functions
            .values()
            .copied()
            .chain(self.generic_functions.values().map(|(f, _)| *f))
            .chain(funcs.iter().copied());
        (self.spawn_pure, self.writes_only_declared) =
            purity_facts_of(bodies, self.impls.values().flatten().copied(), &self.decls);
        let plain: Vec<&Function> = funcs
            .iter()
            .copied()
            .filter(|f| f.generics.is_empty())
            .collect();
        self.not_kept = crate::hir::check::borrow_clauses::infer_not_kept_all(
            &plain,
            &self.decls,
            &self.return_provenances,
            std::mem::take(&mut self.not_kept),
        );
        let written = std::mem::take(&mut self.not_freed);
        self.not_freed = self.infer_not_freed(&plain, written);
    }

    /// The `!frees` bits of each function: the written ones, `written`, and those that the walk
    /// proves for each function in `funcs`. A bit that the walk proves lets the walk of a caller
    /// prove more, so the walk runs again until nothing changes. Each pass reads only bits proved
    /// before it, so each bit stays sound.
    fn infer_not_freed(
        &self,
        funcs: &[&Function],
        mut bits: HashMap<crate::symbol::Symbol, u32>,
    ) -> HashMap<crate::symbol::Symbol, u32> {
        let returns = |name: &str| {
            self.functions.get(name).map(|f| f.0.clone()).or_else(|| {
                self.generic_functions
                    .get(name)
                    .map(|(f, _)| f.return_type.clone())
            })
        };
        for _ in 0..16 {
            let mut changed = false;
            for f in funcs {
                let inferred = {
                    let callee = |name: &str| {
                        Some(crate::hir::frees::Callee {
                            not_freed: bits.get(name).copied().unwrap_or(0),
                            returns: returns(name)?,
                            shown: name.to_string(),
                        })
                    };
                    crate::hir::frees::inferred_not_freed(f, &self.decls, &callee)
                        & !crate::hir::check::pointer_clauses::frees_clause_params(
                            &f.params, &f.ensures,
                        )
                };
                let old = bits.get(&f.name).copied().unwrap_or(0);
                if old | inferred != old {
                    bits.insert(f.name.clone(), old | inferred);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        bits
    }

    /// Fill [`GlobalAstEnv::comptime_bodies`] from modules that still carry bodies.
    ///
    /// Only what compile-time evaluation could reach is copied: the names mentioned in an
    /// `assert` or inside a `comptime` block, then whatever those functions call, and so on.
    /// A program that does no compile-time work copies nothing. Idempotent.
    pub fn annotate_comptime_bodies(&mut self, modules: &[Program]) {
        let mut with_bodies: HashMap<&str, &Function> = HashMap::new();
        for module in modules {
            for func in &module.functions {
                if !func.body.is_empty() {
                    with_bodies.insert(func.name.as_ref(), func);
                }
            }
        }

        let mut pending: Vec<String> = Vec::new();
        for module in modules {
            for func in &module.functions {
                for stmt in &func.body {
                    collect_comptime_seeds(stmt, &mut pending);
                }
                // A comptime function runs only while compiling, wherever it is called from.
                if TypeChecker::is_comptime_fn(func) {
                    pending.push(func.name.to_string());
                }
            }
        }

        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        while let Some(name) = pending.pop() {
            if !seen.insert(name.clone()) {
                continue;
            }
            let Some(func) = with_bodies.get(name.as_str()) else {
                continue;
            };
            // Whatever this one calls can be reached from a compile-time context too.
            let mut uses = std::collections::HashSet::new();
            for stmt in &func.body {
                TypeChecker::extract_use_names_stmt(stmt, &mut uses);
            }
            pending.extend(uses);
            self.comptime_bodies
                .insert(func.name.clone(), (*func).clone());
        }
    }

    /// The return-provenance summary for a callee, or the conservative default when unknown.
    pub fn return_provenance_of(&self, name: &str) -> crate::hir::provenance::ReturnProvenance {
        self.return_provenances
            .get(name)
            .copied()
            .unwrap_or(crate::hir::provenance::ReturnProvenance::AnyParam)
    }

    /// The summary for the method `method` of the impl `ib`, or the conservative default.
    pub fn method_provenance_of(
        &self,
        ib: &ImplBlock,
        method: &str,
    ) -> crate::hir::provenance::ReturnProvenance {
        self.method_provenances
            .get(&crate::hir::provenance::method_key(ib, method))
            .copied()
            .unwrap_or(crate::hir::provenance::ReturnProvenance::AnyParam)
    }
}

/// What holds a borrow: a variable, a task, or the hold of a task on what it copied
/// (`task/suffix`). A variable of the function has its ID.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Holder {
    pub name: String,
    pub local: Option<crate::syntax::LocalId>,
}

impl Holder {
    /// Whether a use of `name` with the ID `local` can be a use of this holder: the same name,
    /// and the same ID when both have one.
    pub(crate) fn may_be_used_as(&self, name: &str, local: Option<crate::syntax::LocalId>) -> bool {
        self.name == name && (local.is_none() || self.local.is_none() || local == self.local)
    }
}

/// A use of a name in the program, with the variable that it names. `local` is `None` for a
/// name with no variable, such as a function that a call names.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Use {
    pub(crate) name: crate::symbol::Symbol,
    pub(crate) local: Option<crate::syntax::LocalId>,
}

impl Use {
    pub(crate) fn of(id: &IdentifierExpr) -> Self {
        Self {
            name: id.name.clone(),
            local: id.local,
        }
    }

    pub(crate) fn by_name(name: &str) -> Self {
        Self {
            name: name.into(),
            local: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BorrowRecord {
    pub is_mut: bool,
    pub scope_depth: usize,
    pub borrower: Option<Holder>,
    pub path: Vec<String>,
    /// A borrow that the previous pass of a loop may have left: the block of that loop's body
    /// in the borrow context. `None` for a borrow the checker saw being made.
    pub carried_from: Option<usize>,
    /// The borrow is of what a reference variable points at, as in `&*m` or `&m.f` with `m` a
    /// reference. A new value for the variable does not change that place.
    pub through_reference: bool,
}

impl BorrowRecord {
    /// The name of what holds the borrow.
    pub fn holder_name(&self) -> Option<&str> {
        self.borrower.as_ref().map(|h| h.name.as_str())
    }

    /// Whether `holder` holds the borrow.
    pub fn is_held_by(&self, holder: &Holder) -> bool {
        self.borrower.as_ref() == Some(holder)
    }

    /// Whether the two records are the same borrow, made at any scope depth or pass.
    pub fn same_borrow(&self, other: &BorrowRecord) -> bool {
        self.borrower == other.borrower
            && self.path == other.path
            && self.is_mut == other.is_mut
            && self.through_reference == other.through_reference
    }
}

/// Where the expression currently being checked will store its value, so borrows attach to the
/// right holder and scope depth.
#[derive(Clone, Default)]
pub(crate) enum AssignmentTarget {
    /// Not stored into a binding or match scrutinee (for example, a standalone expression).
    #[default]
    None,
    /// A binding or place root that can hold a reference, with its ID and the scope depth of that
    /// holder.
    BorrowHolder {
        name: crate::symbol::Symbol,
        local: Option<crate::syntax::LocalId>,
        depth: usize,
    },
    /// A binding or place root whose type cannot hold a reference (such as a scalar), keeping its
    /// name for placement tracking without attaching borrows to it.
    ValueOnly(crate::symbol::Symbol),
    /// A `match` scrutinee expression, keeping unheld borrows alive at its scope depth until the
    /// match arms copy them onto pattern bindings.
    Scrutinee(usize),
}

impl AssignmentTarget {
    pub(crate) fn name(&self) -> Option<&str> {
        match self {
            Self::BorrowHolder { name, .. } | Self::ValueOnly(name) => Some(name),
            Self::None | Self::Scrutinee(_) => None,
        }
    }

    /// The variable that holds the borrows of the value.
    pub(crate) fn holder(&self) -> Option<Holder> {
        match self {
            Self::BorrowHolder { name, local, .. } => Some(Holder {
                name: name.to_string(),
                local: *local,
            }),
            _ => None,
        }
    }

    pub(crate) fn collects_borrows(&self) -> bool {
        matches!(self, Self::BorrowHolder { .. } | Self::Scrutinee(_))
    }

    pub(crate) fn borrow_depth(&self) -> Option<usize> {
        match self {
            Self::BorrowHolder { depth, .. } | Self::Scrutinee(depth) => Some(*depth),
            _ => None,
        }
    }

    pub(crate) fn depth_for(&self, holder: &Holder) -> Option<usize> {
        match self {
            Self::BorrowHolder { name, local, depth }
                if name.as_ref() == holder.name && *local == holder.local =>
            {
                Some(*depth)
            }
            _ => None,
        }
    }
}

/// Where a reference value ultimately points, for return-escape analysis (#243).
/// A reference may be returned iff its provenance is `External`; returning a `Local`
/// reference would leave it dangling once the function's stack frame is gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefProvenance {
    /// Roots in caller-owned memory: a reference *parameter* (or `'static`). Safe to return.
    External,
    /// Roots in a function-local slot: a `let` binding, a by-value parameter, or a
    /// temporary. Returning it dangles. The number is the scope depth of the innermost block
    /// it points into: the value is gone once that block ends.
    Local(usize),
}

impl RefProvenance {
    /// The depth of a value with no name that is dropped at the end of its statement: it is
    /// gone before any block ends.
    pub(crate) const STATEMENT_END: usize = usize::MAX;

    /// Of two values, the one gone soonest: local beats external, a deeper block beats a
    /// shallower one.
    pub(crate) fn join(a: Self, b: Self) -> Self {
        match (a, b) {
            (Self::Local(x), Self::Local(y)) => Self::Local(x.max(y)),
            (Self::Local(x), _) | (_, Self::Local(x)) => Self::Local(x),
            _ => Self::External,
        }
    }
}

/// A `for` loop around the expression being checked.
#[derive(Debug, Clone)]
pub(crate) struct UnrollCandidate {
    pub(crate) var: crate::symbol::Symbol,
    /// The loop's bounds, when both are constants.
    pub(crate) bounds: Option<(i64, i64)>,
    /// Whether a register tensor is indexed with the variable, which makes the code generator
    /// unroll the loop.
    pub(crate) used: bool,
    /// The loop is an `across` loop, which the code generator never unrolls.
    pub(crate) across: bool,
}

/// A variable in a scope of the checker: its type and topology, and the local it is.
#[derive(Debug, Clone)]
pub(crate) struct ScopeVar {
    pub(crate) ty: (Type, Topology),
    pub(crate) local: crate::syntax::LocalId,
    /// Each earlier variable of this name and scope, which this one hides, with its type and
    /// topology. Its facts end with the scope, as the facts of this variable do.
    pub(crate) hides: Vec<(crate::syntax::LocalId, (Type, Topology))>,
}

impl ScopeVar {
    /// Each local of this name in the scope with its type: the hidden ones, then this one.
    pub(crate) fn locals(&self) -> impl Iterator<Item = (crate::syntax::LocalId, &Type)> {
        let hidden = self.hides.iter().map(|(l, t)| (*l, &t.0));
        hidden.chain([(self.local, &self.ty.0)])
    }

    /// The type and topology of the local `l`, when `l` is this variable or one that it hides.
    pub(crate) fn of_local(&self, l: crate::syntax::LocalId) -> Option<&(Type, Topology)> {
        if self.local == l {
            return Some(&self.ty);
        }
        self.hides.iter().find(|(h, _)| *h == l).map(|(_, t)| t)
    }
}

/// What the prover reads of the type of a `$body_N`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum BodyValue {
    /// A number of this integer type.
    Number(ElementType),
    /// A vector or a tensor with one dimension, whose lanes or elements have this integer type.
    Elements(ElementType),
    /// Any other value.
    Other,
}

pub struct TypeChecker<'a> {
    pub worker: &'a mut crate::session::LocalWorkerState,
    pub env: &'a GlobalAstEnv<'a>,
    /// Each scope is shared with the copies that a loop check keeps, and a change makes it its
    /// own first.
    pub(crate) scopes: Vec<Rc<HashMap<crate::symbol::Symbol, ScopeVar>>>,
    /// The locals of the function being checked. A variable that the checker adds gets its ID
    /// here.
    pub(crate) locals: Vec<crate::syntax::LocalInfo>,
    pub allow_cross_topology: bool,
    /// `vxc --print-borrow-clauses`: print the borrow clauses that the checker can prove for each
    /// function of this file.
    pub print_borrow_clauses: Option<crate::symbol::Symbol>,
    /// `vxc --audit`: the facts that the bodies trust without a proof. `None` when the action is
    /// not the audit.
    pub trusted: Option<std::collections::BTreeSet<crate::hir::check::audit::Trusted>>,
    /// The E4016 errors given so far, by where and what, so that a body checked twice gives one.
    pub(crate) borrow_clause_errors: std::collections::HashSet<(Span, String)>,
    pub errors: crate::diagnostic::DiagnosticsVec,
    pub(crate) in_unsafe_block: bool,
    /// The variables that hold a token of `transfer_async`, each as a use at its `let`, with
    /// the depth of its scope. Each one must be waited before its scope ends (E6036).
    pub(crate) tokens: Vec<(IdentifierExpr, usize)>,
    /// The next block with a separate value is the body of a closure. Its value then gets the
    /// type that a `return` of the closure gave, after the statements, which reset
    /// `expected_type`.
    pub(crate) closure_body_next: bool,
    /// The next block keeps the type of its last statement in `last_statement_type`. The body
    /// of a task that is a statement asks for it: the last value of the body is a statement
    /// there, and E3060 needs its type.
    pub(crate) last_statement_type_next: bool,
    pub(crate) last_statement_type: Option<Type>,
    /// Whether a statement of the block that the checker finished last has the type `!`, as a
    /// call of a `-> !` method has. No path reaches the end of such a block.
    pub(crate) last_block_has_a_never_statement: bool,
    /// Inside the body of an `unsafe fn`, whose caller keeps the promises the body cannot check.
    pub(crate) in_unsafe_fn: bool,
    /// Inside an `unsafe` block someone wrote, not only one the compiler made for `vec![..]`.
    pub(crate) in_written_unsafe_block: bool,
    /// Something that needs `unsafe` was checked since the innermost written `unsafe` block
    /// began. If it stays false, that block warns (W1010).
    pub(crate) unsafe_op_seen: bool,
    /// The device the code being checked runs on. Change it with `set_active_topology`.
    pub(crate) active_topology: Topology,
    /// Whether `active_topology` declares `dtypes:`, so that the check of each expression
    /// costs one bool read outside a region.
    pub(crate) active_device_declares_dtypes: bool,
    /// Statements already reported for an element type inside a device region, as
    /// `(line, column, element type)`.
    pub(crate) region_element_reports:
        std::collections::HashSet<(usize, usize, crate::syntax::ElementType)>,
    pub transfer_cost_graph: &'a crate::arch::TransferCostGraph,
    /// Borrow-checking state (active records + NLL liveness), encapsulated so a conflict-check read
    /// cannot bypass the dead-borrow sweep. Replaces the former `active_borrows` /
    /// `block_liveness` / `current_stmt_idx` fields.
    pub(crate) borrow: crate::hir::borrow_cx::BorrowCx,
    /// Speculative-check mode. When set, expression checking is a *probe* — diagnostics are
    /// suppressed, borrow/move side effects and unreachable-code warnings are skipped, and
    /// `check_if_expr`/`check_match_expr` return a placeholder without descending into the block.
    /// Replaces the `silent: bool` parameter that used to thread through ~36 checker signatures.
    /// The only site that turns it on is the
    /// method-call → function-call return-type probe in `check_methodcall_expr`; the two
    /// "fresh check" entry points (`check_expr_type`, `check_block`) force it back off, so the
    /// field's dynamic scope reproduces the old parameter's exactly.
    pub(crate) speculating: bool,
    /// While a probe runs whose diagnostics the checker drops: the diagnostics of each function
    /// body that the probe checks for the first time. No later check repeats that body, so the
    /// checker keeps them.
    pub(crate) kept_from_probe: Option<Vec<crate::diagnostic::Diagnostic>>,
    /// The `for` loops around the expression being checked, innermost last.
    pub(crate) unroll_candidates: Vec<UnrollCandidate>,
    /// Identifiers already reported as unreadable from the active topology, so the indexing of
    /// the same read (`c[0][0]`) does not report it again.
    pub(crate) unreadable_reported: std::collections::HashSet<crate::syntax::Span>,
    /// The `spawn on` of the device body being checked, for E6038. `None` on the host.
    pub(crate) device_spawn: Option<crate::syntax::Span>,
    /// The name being indexed while the base of `name[i]` is checked: the one place a `const`
    /// table may be named.
    pub(crate) indexed_name: Option<crate::symbol::Symbol>,
    /// Set just before checking an expression whose value nothing uses: an expression statement,
    /// or the last expression of a block whose own value is unused. Blocks, `if`, `match` and
    /// `unsafe`/`comptime` blocks pass it on to the blocks inside them; `match` reads it, so a
    /// statement `match` whose arms yield nothing has no value rather than the function's
    /// return type. Every expression check takes it back to `false` on entry.
    pub(crate) value_unused: bool,
    /// The `loop`s and `while`s around the code being checked, in this function, task or
    /// closure, innermost last, for W1035. `None` for a `while` whose body changes its condition
    /// on every pass. Otherwise the variables that the condition reads: an arm that changes one
    /// can end the loop.
    pub(crate) cancel_loops: Vec<Option<Vec<String>>>,
    /// The names that `?n` gives the run-time extents of the parameters of the function being
    /// checked: for each, the parameter whose extent it is first, and the axis.
    pub(crate) extent_homes:
        HashMap<crate::symbol::Symbol, crate::hir::check::extent_names::ExtentHome>,
    /// The function being checked is the `drop` of a `Drop` impl, for W1036.
    pub(crate) in_drop: bool,
    /// The function being checked is the `wait_limit` of a `Drop` impl, for W1036.
    pub(crate) in_wait_limit: bool,
    /// The number of closure bodies of `within` calls around the code being checked, in this
    /// function. A wait in one has the time limit of the call, so W1036 does not warn about it.
    pub(crate) within_depth: usize,
    /// The closure literals written as the `body` of a call of `within`, by their spans.
    pub(crate) within_bodies: std::collections::HashSet<crate::syntax::Span>,
    /// The variables that closures in `let`s copied, for W1034.
    pub(crate) closure_copies: Vec<crate::hir::check::closure_copies::ClosureCopy>,
    /// The `let` being checked, when its value is a closure.
    pub(crate) let_closure: Option<crate::syntax::Span>,
    /// Set while checking the left-hand side of an assignment (plain or compound): a container
    /// index there is a *store* place, so the `v[i]` -> `v.get(i)` read rewrite must not fire.
    pub(crate) checking_assign_lhs: bool,
    /// Set just before the checker looks at a range that stands where a range can be: the bound
    /// of a `for` loop or an index. `check_range_expr` clears it, and refuses a range anywhere
    /// else, because a range is not a value.
    pub(crate) range_can_be_here: bool,
    /// The identifier that `&` or `&mut` takes a reference to, while it is checked.
    pub(crate) borrowed_name: Option<crate::syntax::Span>,
    /// The identifier whose whole value is moved, while it is checked: a `let` value, an
    /// argument, a stored or returned value. Such a use copies only the handle of a tensor.
    pub(crate) whole_value_name: Option<crate::syntax::Span>,
    /// The identifier being checked is the base of a field access, `p` in `p.b`: a move of
    /// another field, `p.a`, does not stop it.
    pub(crate) checking_field_base: bool,
    pub(crate) next_id: u32,
    pub current_return_type: Option<Type>,
    /// Name of the function being checked, so a record produced deep inside a body can say
    /// where it came from (a program may have several `spawn` regions in different
    /// functions). Saved and restored around `check_function` like `current_return_type`.
    pub(crate) current_function: String,
    /// The package of the function being checked. A purity proof is a fact about a body, so
    /// a call site may trust one only inside the same package. Saved and restored with
    /// `current_function`.
    pub(crate) current_package: Option<crate::symbol::Symbol>,
    pub(crate) current_assignment_target: AssignmentTarget,
    /// The name and the local of the `let` whose value the checker checks now. A tile that the
    /// value places counts as never read when the block reads only other variables of the name.
    pub(crate) current_let_local: Option<(crate::symbol::Symbol, crate::syntax::LocalId)>,
    /// The locals that the current function reads, by ID. A read of a variable does not count
    /// for another variable of its name.
    pub(crate) used_vars: crate::hir::check_state::TrackedSet<crate::syntax::LocalId>,
    /// The `let`s of the current function, each with its span and local, for the warning about
    /// a variable that nothing reads.
    pub(crate) declared_vars: Vec<(
        crate::symbol::Symbol,
        crate::syntax::Span,
        crate::syntax::LocalId,
    )>,
    pub(crate) proof_cache: Option<super::stmt::ProofCache>,
    /// The current function's `let mut` bindings, for the warning about a `mut` never needed.
    pub(crate) declared_mut_vars: Vec<(
        crate::symbol::Symbol,
        crate::syntax::Span,
        crate::syntax::LocalId,
    )>,
    /// The `let`s with no type whose value is a bare number literal, by variable ID, one set
    /// per scope in step with `scopes`. Such a variable gets the literal's default type, and a type
    /// error on it says to write the type.
    pub(crate) literal_typed_lets: Vec<Rc<std::collections::HashSet<crate::syntax::LocalId>>>,
    /// The `let`s with no `mut` whose value is a string literal, by variable ID, with the length
    /// of the text, one map per scope in step with `scopes`. `==` on such a variable compares the
    /// text.
    pub(crate) string_literal_lets:
        Vec<Rc<std::collections::HashMap<crate::syntax::LocalId, usize>>>,
    /// The locals the current function changes: assigns, borrows `&mut`, or calls a
    /// `&mut self` method on.
    pub(crate) changed_vars: std::collections::HashSet<crate::syntax::LocalId>,
    /// For each variable that a task moves, the task's own copy and the variable that it copies.
    /// The copy gets no W1004, and a change of the copy is a change of that variable.
    pub(crate) task_copies:
        std::collections::HashMap<crate::syntax::LocalId, crate::syntax::LocalId>,
    /// The type of each variable of this function that `insert_local` declared, by its ID. It
    /// stays after the scope of the variable ends, so a probe of the value of a block can read
    /// a variable of the block after the block.
    pub(crate) local_types: std::collections::HashMap<crate::syntax::LocalId, Type>,
    /// One frame for each call being checked: the variables that the call can change, by ID.
    /// Their prover facts end after the call, because its `requires` is proved before it runs.
    /// `true` marks a variable whose pointer value stays: only the memory behind it changes.
    pub(crate) fact_change_frames: Vec<Vec<(crate::hir::prover::Var, bool)>>,
    /// The locals that hold a `&mut` made from a raw pointer, as `r` after
    /// `let r = unsafe { &mut *p }`. A write through one ends the facts about elements.
    pub(crate) references_from_raw_pointers: std::collections::HashSet<crate::syntax::LocalId>,
    /// The place behind each local that holds a reference to it, as `x` for `r` after
    /// `let r = &x;`. The prover reads `*r` as `x`.
    pub(crate) places_behind_references: crate::hir::check::reference_places::ReferencePlaces,
    /// The type and place for each old value that the prover names, such as `$old_N`.
    pub(crate) old_values: crate::hir::check::old_values::OldValues,
    /// The values that the function must give back with their invariant, at each `return`.
    pub(crate) invariant_goals: Vec<crate::hir::check::invariant_proofs::InvariantGoal>,
    /// The function that the checker checks has `without invariant`.
    pub(crate) without_invariant: bool,
    /// The places in the function where `ct.vx` reads the field of a `Secret<T>` or a `Choice`.
    pub(crate) secret_reads: std::collections::HashSet<crate::syntax::Span>,
    /// Whether the solver can run, found at the first proof of an invariant.
    pub(crate) solver_found: Option<bool>,
    /// The types whose invariants the compiler did not prove, because no solver can run.
    pub invariants_not_proved: std::collections::BTreeSet<String>,
    /// The variables whose invariant the last loop that the checker started keeps.
    pub(crate) invariants_a_loop_keeps: Vec<crate::hir::prover::Var>,
    /// `--prove-library-invariants`: prove the invariants of the types of `core` and `std` too.
    pub prove_library_invariants: bool,
    /// The integer type of each value of the variable of a `for` loop where the loop ends, as
    /// `$exit_N`. Each loop gets its own name, so the facts of two loops over `i` do not meet.
    pub(crate) exit_values: Vec<ElementType>,
    /// The integer type of the end of each `for` loop over a range, as `$end_N`. A loop reads its
    /// end once, so the name holds that value also after the body changes the variables of `b`.
    pub(crate) end_values: Vec<ElementType>,
    /// The element type of each `$tensor_N`, a tensor before a write `a[i] = v` whose value `v`
    /// reads it, as in `a[i] = a[i] + 1`. The facts about `a` before the write get a copy about it.
    pub(crate) tensor_values: Vec<ElementType>,
    /// The type of each `$body_N`, the value of a variable of a loop body at the end of a pass. It
    /// has entries only while the checker proves the invariants for the next pass.
    pub(crate) body_values: Vec<BodyValue>,
    /// The raw-pointer facts of the body being checked.
    pub(crate) pointer_facts: crate::hir::check::pointer_facts::PointerFacts,
    /// The last id given to a base or a fact. Never saved or restored, so that two branches
    /// never give one id to two things.
    pub(crate) pointer_fact_ids: usize,
    /// The method name and the place of a method call that the check turns into a call of its
    /// function, for the note of E8006.
    pub(crate) method_call_written: Option<(crate::symbol::Symbol, crate::syntax::Span)>,
    /// The raw-pointer facts at the `break`s of each loop that the checker is in.
    pub(crate) pointer_loops: Vec<crate::hir::check::pointer_facts::LoopExit>,
    /// The invariants of each loop that the checker is in, for each `continue`.
    pub(crate) invariant_loops: Vec<crate::hir::stmt::InvariantLoop>,
    /// The branches of `if` and the arms of `match` that the checker is in, for the note of E8006.
    pub(crate) pointer_branches: Vec<String>,
    /// The function whose body the checker checks, as the raw-pointer facts need it.
    pub(crate) pointer_function: Rc<crate::hir::check::pointer_facts::PointerFunction>,
    /// The `tasks` blocks and tasks around the code being checked.
    pub(crate) tasks: crate::hir::check::tasks::TaskCx,
    /// Expected type of the expression currently being checked, from a `let x: T = …` or a
    /// `return` in a typed function. Lets a generic call deduce a *return-only* topology (or
    /// type) variable — e.g. `D` in `-> Pinned<T, D>` — from the call's context.
    pub(crate) expected_type: Option<Type>,
    /// Compile-time evaluation state. See [`crate::hir::check_state::ConstEvalState`].
    pub consteval: crate::hir::check_state::ConstEvalState,
    /// Monomorphization state and its output. See [`crate::hir::check_state::MonoState`].
    pub mono: crate::hir::check_state::MonoState,
    /// The memory algebra's seam obligations. See [`crate::hir::check_state::SeamState`].
    pub seam: crate::hir::check_state::SeamState,
    /// Traffic and capacity accounting. See [`crate::hir::check_state::TrafficState`].
    pub traffic: crate::hir::check_state::TrafficState,
    /// The size of the tensor of each lane reduction, by the position of its call.
    pub(crate) lane_reductions: HashMap<crate::syntax::Span, u64>,
    /// The shape of the tile of each `lanes::copy` out of shared memory, by the position of its
    /// call.
    pub(crate) lane_copies_out: HashMap<crate::syntax::Span, Vec<u64>>,
    /// The tensors in a `scope: thread` space that the code of a block makes outside its lane
    /// loops, with the position of each `let` and the type of the tensor. Each one must be a tile
    /// of sums that stays in the registers of the subgroups (check/subgroup_registers.rs).
    pub(crate) block_register_tiles: Vec<(String, crate::syntax::Span, crate::syntax::Type)>,
    /// Each index into a register tensor with the variable of an `across` loop: the tensor, the
    /// variable and the position of the index.
    pub(crate) across_register_indices: Vec<(String, String, crate::syntax::Span)>,
}

/// The keys of `mapping` in the order that `generics` declares them, as the program writes the
/// arguments: `fn pair<B, A>` gives `B`, then `A`. A key that `generics` does not declare comes
/// after them, in sorted order, so that the name is the same in each run. `T::Item` follows from
/// `T`, so it adds nothing to the name.
fn in_declared_order<'m, V>(
    generics: &[crate::syntax::decl::GenericParam],
    mapping: &'m std::collections::HashMap<crate::symbol::Symbol, V>,
) -> Vec<&'m crate::symbol::Symbol> {
    use crate::syntax::decl::GenericParam;
    let mut keys: Vec<&crate::symbol::Symbol> = generics
        .iter()
        .filter_map(|g| match g {
            GenericParam::Type { name, .. } | GenericParam::Const { name, .. } => {
                mapping.get_key_value(name).map(|(k, _)| k)
            }
        })
        .filter(|k| !k.as_ref().contains("::"))
        .collect();
    let mut rest: Vec<&crate::symbol::Symbol> = mapping
        .keys()
        .filter(|k| !k.as_ref().contains("::") && !keys.contains(k))
        .collect();
    rest.sort();
    keys.extend(rest);
    keys
}
impl<'a> TypeChecker<'a> {
    pub fn new(
        env: &'a GlobalAstEnv<'a>,
        worker: &'a mut crate::session::LocalWorkerState,
    ) -> Self {
        // Build the per-compilation cost graph first: fold in the topologies this compilation
        // declared (carried on the AST, indexed by `env.topologies`) so it holds both their
        // descriptors and transfer edges. No global registry -- the graph is the per-compilation,
        // lock-free carrier the parallel pipeline shares by `&`.
        let transfer_cost_graph = &env.transfer_cost_graph;
        let active_device_declares_dtypes = transfer_cost_graph
            .descriptor(&Topology::CPU.kind())
            .is_some_and(|desc| desc.dtypes.is_some());
        Self {
            env,
            worker,
            scopes: vec![Rc::default()],
            locals: Vec::new(),
            errors: crate::diagnostic::DiagnosticsVec {
                macro_call_sites: env.macro_call_sites.clone(),
                ..crate::diagnostic::DiagnosticsVec::new()
            },
            in_unsafe_block: false,
            tokens: Vec::new(),
            closure_body_next: false,
            last_statement_type_next: false,
            last_statement_type: None,
            last_block_has_a_never_statement: false,
            in_unsafe_fn: false,
            in_written_unsafe_block: false,
            unsafe_op_seen: false,
            allow_cross_topology: false,
            print_borrow_clauses: None,
            trusted: None,
            borrow_clause_errors: std::collections::HashSet::new(),
            active_topology: Topology::CPU,
            active_device_declares_dtypes,
            region_element_reports: std::collections::HashSet::new(),
            transfer_cost_graph,
            borrow: crate::hir::borrow_cx::BorrowCx::default(),
            speculating: false,
            kept_from_probe: None,
            unroll_candidates: Vec::new(),
            unreadable_reported: Default::default(),
            device_spawn: None,
            indexed_name: None,
            value_unused: false,
            cancel_loops: Vec::new(),
            extent_homes: HashMap::new(),
            in_drop: false,
            in_wait_limit: false,
            within_depth: 0,
            within_bodies: std::collections::HashSet::new(),
            closure_copies: Vec::new(),
            let_closure: None,
            checking_assign_lhs: false,
            range_can_be_here: false,
            borrowed_name: None,
            whole_value_name: None,
            checking_field_base: false,
            next_id: 1,
            current_return_type: None,
            current_function: String::new(),
            current_package: None,
            current_assignment_target: AssignmentTarget::None,
            current_let_local: None,
            used_vars: Default::default(),
            declared_vars: Vec::new(),
            proof_cache: None,
            declared_mut_vars: Vec::new(),
            literal_typed_lets: vec![Rc::default()],
            string_literal_lets: vec![Rc::default()],
            changed_vars: std::collections::HashSet::new(),
            task_copies: std::collections::HashMap::new(),
            local_types: std::collections::HashMap::new(),
            fact_change_frames: Vec::new(),
            references_from_raw_pointers: std::collections::HashSet::new(),
            places_behind_references: Default::default(),
            old_values: crate::hir::check::old_values::OldValues::default(),
            invariant_goals: Vec::new(),
            secret_reads: std::collections::HashSet::new(),
            without_invariant: false,
            solver_found: None,
            invariants_not_proved: std::collections::BTreeSet::new(),
            invariants_a_loop_keeps: Vec::new(),
            prove_library_invariants: false,
            exit_values: Vec::new(),
            end_values: Vec::new(),
            tensor_values: Vec::new(),
            body_values: Vec::new(),
            pointer_facts: Default::default(),
            pointer_fact_ids: 0,
            method_call_written: None,
            pointer_loops: Vec::new(),
            invariant_loops: Vec::new(),
            pointer_branches: Vec::new(),
            pointer_function: Default::default(),
            tasks: Default::default(),
            expected_type: None,
            consteval: Default::default(),
            mono: Default::default(),
            seam: Default::default(),
            traffic: Default::default(),
            lane_reductions: HashMap::new(),
            lane_copies_out: HashMap::new(),
            block_register_tiles: Vec::new(),
            across_register_indices: Vec::new(),
        }
    }

    /// Change the device the code being checked runs on, and keep the `dtypes:` flag in step.
    pub(crate) fn set_active_topology(&mut self, device: Topology) {
        self.active_device_declares_dtypes = self.declared_dtypes(&device).is_some();
        self.active_topology = device;
    }

    pub fn push_scope(&mut self) {
        // Conservative by default: the tiles placed in here are treated as still resident
        // outside it. Only `push_releasing_scope` claims otherwise, and only for the scopes
        // whose end the lowering actually frees at.
        self.traffic.scope_releases.push(false);
        self.push_scope_tables();
    }

    /// One more scope in each table that has one set per scope.
    fn push_scope_tables(&mut self) {
        self.scopes.push(Rc::default());
        self.literal_typed_lets.push(Rc::default());
        self.string_literal_lets.push(Rc::default());
        self.consteval.env.push(Default::default());
    }

    /// A scope the lowering frees at the end of: an `if` arm, a loop body. A tile placed inside
    /// one is gone once it closes, so it does not count against what is placed afterwards.
    ///
    /// Verified against the emitted IR rather than assumed, because the rule the lowering follows
    /// is dominance rather than nesting -- a scope whose block dominates the function's exits has
    /// its frees hoisted there instead. `if` arms and loop bodies do not dominate; a `spawn`
    /// region does, which is why it uses the plain `push_scope`.
    pub fn push_releasing_scope(&mut self) {
        self.traffic.next_scope_id += 1;
        let scope_id = self.traffic.next_scope_id;
        self.traffic.scope_chain.push(scope_id);
        self.traffic.scope_releases.push(true);
        self.push_scope_tables();
    }

    pub fn pop_scope(&mut self) {
        self.check_tokens_waited();
        if self.traffic.scope_releases.pop().unwrap_or(false) {
            self.traffic.scope_chain.pop();
        }
        let depth = self.scopes.len();
        // Pop every per-scope table together before `pointer_facts_end_scope`: its `drops_glue`
        // call can instantiate and check a generic `Drop::drop` through `check_function`.
        let popped = self.scopes.pop();
        self.consteval.env.pop();
        self.literal_typed_lets.pop();
        self.string_literal_lets.pop();
        self.assert_scope_tables_in_step();
        let mut declared_here = std::collections::HashSet::new();
        let mut declared_locals = std::collections::HashSet::new();
        if let Some(vars) = popped {
            self.pointer_facts_end_scope(&vars);
            // After the scope, the name is an outer variable, or no variable. The value of an
            // integer variable keeps its facts under a new name. Then one pass over the facts
            // ends the other facts about every variable of the scope.
            if !vars.is_empty() {
                let locals = || {
                    vars.iter().flat_map(|(name, v)| {
                        v.locals().map(|(local, ty)| {
                            let local = Some(local);
                            (
                                crate::hir::prover::Var {
                                    name: name.clone(),
                                    local,
                                },
                                ty,
                            )
                        })
                    })
                };
                self.rename_the_integers_of_a_scope(locals());
                let ending: Vec<_> = locals().map(|(var, _)| var).collect();
                self.forget_value_facts_about_vars(&ending);
            }
            declared_locals = (vars.values())
                .flat_map(|v| v.locals().map(|(local, _)| local))
                .collect();
            declared_here = Rc::try_unwrap(vars).map_or_else(
                |vars| vars.keys().cloned().collect(),
                |vars| vars.into_keys().collect(),
            );
        }
        self.borrow.unshadow(depth);

        // Lexical Lifetime cleanup: Remove borrows originating in this scope. A borrow
        // recorded at depth `d` was made when `scopes.len()` was `d`, so a variable of scope
        // `i` is held at depth `i + 1`. A borrow that a variable of this scope holds ends with it.
        // A borrow that an outer variable of the same name holds stays.
        let pending = self.borrow.pending_lets.clone();
        let scopes = &self.scopes;
        self.borrow.retain_scope(depth, |holder| {
            let of_this_scope = match holder.local {
                Some(local) => declared_locals.contains(&local),
                None => declared_here.contains(holder.name.as_str()),
            };
            if of_this_scope {
                return None;
            }
            Self::holder_depth(scopes, &pending, holder)
        });
    }

    /// The tables with one entry per scope have as many entries as `scopes`.
    fn assert_scope_tables_in_step(&self) {
        let depth = self.scopes.len();
        assert_eq!(
            self.literal_typed_lets.len(),
            depth,
            "the number-literal `let`s lost step with the scopes"
        );
        assert_eq!(
            self.string_literal_lets.len(),
            depth,
            "the string-literal `let`s lost step with the scopes"
        );
        assert_eq!(
            self.consteval.env.len(),
            depth,
            "the compile-time values lost step with the scopes"
        );
    }

    /// The variable that `name` is here, by the innermost scope that declares it: the index of
    /// that scope, its local, and the local's compile-time value if the checker knows it.
    pub(crate) fn consteval_lookup<'v>(
        values: &'v [crate::hir::scope_values::ScopeValues],
        scopes: &[Rc<HashMap<crate::symbol::Symbol, ScopeVar>>],
        name: &str,
    ) -> Option<(usize, crate::syntax::LocalId, Option<&'v Value>)> {
        assert_eq!(values.len(), scopes.len());
        let (index, var) = (scopes.iter().enumerate().rev())
            .find_map(|(index, names)| Some((index, names.get(name)?)))?;
        Some((index, var.local, values[index].get(var.local)))
    }

    /// The compile-time value of `name`, if the checker knows it.
    pub(crate) fn known_value(&self, name: &str) -> Option<&Value> {
        Self::consteval_lookup(&self.consteval.env, &self.scopes, name)?.2
    }

    /// The compile-time value of the variable that `id` names: its local, also when a nearer
    /// variable of its name hides it. A use with no ID names no variable.
    pub(crate) fn known_value_of(&self, id: &IdentifierExpr) -> Option<&Value> {
        let Some(local) = id.local else {
            assert_names_no_variable(&self.scopes, id);
            return None;
        };
        (self.consteval.env.iter().zip(&self.scopes)).find_map(|(values, names)| {
            let declares = names.get(&id.name)?.locals().any(|(l, _)| l == local);
            declares.then(|| values.get(local)).flatten()
        })
    }

    /// One map over every scope, outermost first. Before `on_scope` sees a scope, the map loses
    /// the names that the scope declares: a variable without a known value hides outer ones.
    /// `on_scope` gets the name and the value of each variable of the scope that has one.
    pub(crate) fn fold_consteval_scopes<T>(
        &self,
        mut on_scope: impl FnMut(
            &mut HashMap<crate::symbol::Symbol, T>,
            usize,
            &mut dyn Iterator<Item = (&crate::symbol::Symbol, &Value)>,
        ),
    ) -> HashMap<crate::symbol::Symbol, T> {
        assert_eq!(self.consteval.env.len(), self.scopes.len());
        let mut out = HashMap::new();
        for (index, (values, names)) in self.consteval.env.iter().zip(&self.scopes).enumerate() {
            // Walk the smaller of the two maps.
            if names.len() <= out.len() {
                for name in names.keys() {
                    out.remove(name);
                }
            } else {
                out.retain(|name, _| !names.contains_key(name));
            }
            let mut known =
                (names.iter()).filter_map(|(name, var)| Some((name, values.get(var.local)?)));
            on_scope(&mut out, index, &mut known);
        }
        out
    }

    /// The depth to which a borrow that `holder` holds lasts: one past the innermost scope that
    /// declares its variable, also when a later variable of its name hides it, or the depth of
    /// its `let` once the value of that `let` is checked.
    pub(crate) fn holder_depth(
        scopes: &[Rc<HashMap<crate::symbol::Symbol, ScopeVar>>],
        pending_lets: &[(Holder, usize)],
        holder: &Holder,
    ) -> Option<usize> {
        let pending = (pending_lets.iter().rev())
            .find(|(p, _)| p.may_be_used_as(&holder.name, holder.local))
            .map(|(_, d)| *d);
        Self::declared_depth(scopes, holder).max(pending)
    }

    /// [`Self::holder_depth`] in the scopes of now.
    pub(crate) fn holder_depth_of(&self, holder: &Holder) -> Option<usize> {
        Self::holder_depth(&self.scopes, &self.borrow.pending_lets, holder)
    }

    /// One past the innermost scope that declares the variable of `holder`, also when a later
    /// variable of its name hides it.
    pub(crate) fn declared_holder_depth(&self, holder: &Holder) -> Option<usize> {
        Self::declared_depth(&self.scopes, holder)
    }

    fn declared_depth(
        scopes: &[Rc<HashMap<crate::symbol::Symbol, ScopeVar>>],
        holder: &Holder,
    ) -> Option<usize> {
        let declares = |s: &HashMap<crate::symbol::Symbol, ScopeVar>| {
            let var = s.get(holder.name.as_str());
            match holder.local {
                Some(l) => var.is_some_and(|v| v.of_local(l).is_some()),
                None => var.is_some(),
            }
        };
        scopes.iter().rposition(|s| declares(s)).map(|i| i + 1)
    }

    pub(crate) fn borrow_holder_depth(&self, holder: &Holder) -> usize {
        if let Some(depth) = self.current_assignment_target.depth_for(holder) {
            return depth;
        }
        self.declared_holder_depth(holder)
            .unwrap_or(self.scopes.len())
    }

    pub(crate) fn target_borrow_depth(&self, holder: Option<&Holder>) -> usize {
        if let Some(holder) = holder {
            return self.borrow_holder_depth(holder);
        }
        self.current_assignment_target
            .borrow_depth()
            .unwrap_or(self.scopes.len())
    }

    /// Before an expression statement: keeps the borrow table to put back after it, for
    /// `restore_borrows_keeping_held`. Gives the depth of the statement, which the restore
    /// checks.
    pub(crate) fn borrows_before_statement(&mut self) -> usize {
        let table = self.borrow.snapshot();
        self.borrow.before_statements.push(table);
        self.borrow.before_statements.len()
    }

    /// After an expression statement: put back the borrow table from before it, which ends
    /// the borrows its calls made, but keep each new borrow that a variable still in scope
    /// holds, such as `outer` after `if c { outer = W { r : &x }; }`. A borrow that a wait in
    /// the statement ended stays ended.
    pub(crate) fn restore_borrows_keeping_held(&mut self, depth: usize) {
        assert_eq!(
            self.borrow.before_statements.len(),
            depth,
            "the statements around this point put their borrows back innermost first"
        );
        let saved = self
            .borrow
            .before_statements
            .pop()
            .expect("a table per statement");
        let added = self.borrow.added_copies_since(&saved);
        let saved = self.borrow.without_ended_by_assignment(saved);
        self.borrow.restore(saved);
        for (base, mut record) in added {
            // A task's borrows last until its join, past the statement that starts it.
            if record
                .holder_name()
                .is_some_and(|n| self.borrow.is_running_task(n))
            {
                self.borrow.record_again(&base, record);
                continue;
            }
            if record.borrower.is_none()
                && matches!(
                    self.current_assignment_target,
                    AssignmentTarget::Scrutinee(scrutinee_depth)
                        if record.scope_depth <= scrutinee_depth
                )
            {
                self.borrow.record_again(&base, record);
                continue;
            }
            let Some(held_at) = (record.borrower.as_ref()).and_then(|h| self.holder_depth_of(h))
            else {
                continue;
            };
            record.scope_depth = record.scope_depth.min(held_at);
            self.borrow.record_again(&base, record);
        }
    }

    /// Ends each borrow made since `before` that no variable in scope holds. Unlike
    /// `restore_borrows_keeping_held`, a borrow that ended since `before` stays ended.
    pub(crate) fn end_unheld_borrows_since(&mut self, before: &crate::hir::borrow_cx::BorrowTable) {
        self.end_borrows_since(before, None);
    }

    /// `end_unheld_borrows_since`, and the borrows that the variable `holder` holds end too.
    pub(crate) fn end_borrows_since(
        &mut self,
        before: &crate::hir::borrow_cx::BorrowTable,
        holder: Option<&Holder>,
    ) {
        let held = |h: &Holder| {
            holder != Some(h)
                && (self.borrow.is_running_task(&h.name) || self.holder_depth_of(h).is_some())
        };
        let unheld: Vec<_> = self
            .borrow
            .added_copies_since(before)
            .into_iter()
            .filter(|(_, r)| !r.borrower.as_ref().is_some_and(held))
            .collect();
        self.borrow.forget_one_copy_each(unheld);
    }

    /// A `let` declares a new variable `name`. The borrows of an older variable of that name are
    /// not borrows of the new one, so they wait until the scope of the new variable ends.
    pub(crate) fn shadow_borrows(&mut self, name: &crate::symbol::Symbol) {
        let previous = self.lookup(name).map(|_| self.store_holder(name));
        let var = self.borrowed_var(name);
        self.borrow.shadow(name, var, self.scopes.len(), previous);
    }

    /// A new local of the function being checked, for a variable that the checker adds.
    pub(crate) fn new_local(
        &mut self,
        name: &str,
        kind: crate::syntax::LocalKind,
    ) -> crate::syntax::LocalId {
        crate::syntax::locals::add_local(&mut self.locals, name, kind)
    }

    /// The local that the binder `slot` declares. A binder that the checker added has none yet,
    /// and gets a new one here.
    pub(crate) fn local_of_binder(
        &mut self,
        slot: &mut Option<crate::syntax::LocalId>,
        name: &str,
        kind: crate::syntax::LocalKind,
    ) -> crate::syntax::LocalId {
        *slot.get_or_insert_with(|| crate::syntax::locals::add_local(&mut self.locals, name, kind))
    }

    /// The local that `name` is in the innermost scope that declares it.
    pub(crate) fn local_of(&self, name: &str) -> Option<crate::syntax::LocalId> {
        Some(self.scopes.iter().rev().find_map(|s| s.get(name))?.local)
    }

    /// The holder of a borrow that `name` names here. The variable of a `let` whose value the
    /// checker checks now is not in scope yet, so it gets the ID of that `let`. A task has no ID.
    pub(crate) fn holder_of(&self, name: &str) -> Holder {
        let local = match &self.current_let_local {
            Some((n, local)) if n.as_ref() == name => Some(*local),
            _ => self.local_of(name),
        };
        Holder {
            name: name.to_string(),
            local,
        }
    }

    /// The variable of the use `id`. When the name finds a task's copy of that variable here, the
    /// copy. After `let r = r.f` declares the new `r`, the use `r` in the value is still the
    /// outer `r`.
    fn local_of_this_use(&self, id: &IdentifierExpr) -> Option<crate::syntax::LocalId> {
        let found = self.local_of(&id.name);
        match id.local {
            Some(used)
                if found.is_some_and(|f| self.copied_local(f) == self.copied_local(used)) =>
            {
                found
            }
            Some(used) => Some(used),
            None => {
                assert_names_no_variable(&self.scopes, id);
                None
            }
        }
    }

    /// The use `id` as a holder of borrows, as [`Self::local_of_this_use`] finds its variable.
    pub(crate) fn holder_of_use(&self, id: &IdentifierExpr) -> Holder {
        Holder {
            name: id.name.to_string(),
            local: self.local_of_this_use(id),
        }
    }

    /// The variable of the use `id` as the target of a store, which holds the borrows of the
    /// value until the scope of that variable ends.
    pub(crate) fn borrow_holder_target(&self, id: &IdentifierExpr) -> AssignmentTarget {
        let holder = self.holder_of_use(id);
        AssignmentTarget::BorrowHolder {
            depth: self
                .declared_holder_depth(&holder)
                .unwrap_or(self.scopes.len()),
            name: id.name.clone(),
            local: holder.local,
        }
    }

    /// The use `id` as a key of the borrow table, as [`Self::local_of_this_use`] finds its
    /// variable.
    pub(crate) fn borrowed_var_of_use(
        &self,
        id: &IdentifierExpr,
    ) -> crate::hir::borrow_cx::BorrowedVar {
        crate::hir::borrow_cx::BorrowedVar {
            name: id.name.clone(),
            local: self.local_of_this_use(id),
        }
    }

    /// The variable that `name` finds here, as a holder: the source of a copy, or a holder whose
    /// borrows the checker looks up. In the value of `let r = r.f`, `r` is the outer `r`.
    pub(crate) fn visible_holder(&self, name: &str) -> Holder {
        Holder {
            name: name.to_string(),
            local: self.local_of(name),
        }
    }

    /// What `name` finds here, as a key of the borrow table.
    pub(crate) fn borrowed_var(&self, name: &str) -> crate::hir::borrow_cx::BorrowedVar {
        match self.local_of(name) {
            Some(local) => self.borrowed_local(local),
            None => crate::hir::borrow_cx::BorrowedVar {
                name: name.into(),
                local: None,
            },
        }
    }

    /// `local` as a key of the borrow table.
    pub(crate) fn borrowed_local(
        &self,
        local: crate::syntax::LocalId,
    ) -> crate::hir::borrow_cx::BorrowedVar {
        let name = self.locals[local.0 as usize].name.clone();
        crate::hir::borrow_cx::BorrowedVar {
            name,
            local: Some(local),
        }
    }

    /// The name of `local`, when that name finds `local` here. `None` when a nearer variable of
    /// the name hides `local`, or when its scope ended.
    pub(crate) fn name_if_visible(
        &self,
        local: crate::syntax::LocalId,
    ) -> Option<&crate::symbol::Symbol> {
        let name = &self.locals[local.0 as usize].name;
        (self.local_of(name) == Some(local)).then_some(name)
    }

    /// The variable that `local` copies when `local` is a task's copy of a moved variable, or
    /// `local` itself. It follows each copy back to the variable that the program declares.
    pub(crate) fn copied_local(&self, mut local: crate::syntax::LocalId) -> crate::syntax::LocalId {
        while let Some(&outer) = self.task_copies.get(&local) {
            local = outer;
        }
        local
    }

    /// Record that the code changes the variable `name`. A name that is not a local is not
    /// recorded.
    pub(crate) fn note_changed(&mut self, id: &IdentifierExpr) {
        if let Some(local) = self.local_of_use(id) {
            self.changed_vars.insert(local);
        }
    }

    /// The type of the local that `id` is, also when a nearer variable of its name hides it.
    /// `None` when no scope here has that local. A name with no ID is the nearest of its name.
    pub(crate) fn type_of_local(&self, id: &IdentifierExpr) -> Option<&Type> {
        type_of_local_in(&self.scopes, id)
    }

    /// The type and topology of the variable that the use `id` names. A use with a local finds
    /// the variable with that local, also when a nearer variable of its name hides it. A use with
    /// no local finds the nearest variable of its name. `None` when no scope has the name.
    ///
    /// A use with a local that no open scope declares is a bug in the pass that made the use, so
    /// this stops the compiler.
    pub(crate) fn lookup_local(&self, id: &IdentifierExpr) -> Option<&(Type, Topology)> {
        let Some(l) = id.local else {
            assert_names_no_variable(&self.scopes, id);
            return None;
        };
        let found = (self.scopes.iter().rev()).find_map(|s| s.get(&id.name)?.of_local(l));
        assert!(
            found.is_some(),
            "the use of `{}` names local {l:?}, which no open scope declares",
            id.name
        );
        found
    }

    /// The local that the use `id` names: its own local, or the nearest variable of its name
    /// for a use with no local. It asserts as `lookup_local` does.
    pub(crate) fn local_of_use(&self, id: &IdentifierExpr) -> Option<crate::syntax::LocalId> {
        match id.local {
            Some(l) => self.lookup_local(id).map(|_| l),
            None => {
                assert_names_no_variable(&self.scopes, id);
                None
            }
        }
    }

    /// Whether the local `l` is a variable of an open scope, also a hidden one.
    pub(crate) fn is_a_local_in_scope(&self, l: crate::syntax::LocalId) -> bool {
        self.is_a_local_of_the_first_scopes(l, self.scopes.len())
    }

    /// Whether the local `l` is a variable of one of the first `depth` scopes, also a hidden
    /// one.
    pub(crate) fn is_a_local_of_the_first_scopes(
        &self,
        l: crate::syntax::LocalId,
        depth: usize,
    ) -> bool {
        (self.scopes[..depth].iter()).any(|s| s.values().any(|v| v.locals().any(|(x, _)| x == l)))
    }

    /// The variable `name` here, for the prover.
    pub(crate) fn var(&self, name: &crate::symbol::Symbol) -> crate::hir::prover::Var {
        crate::hir::prover::Var {
            name: name.clone(),
            local: self.local_of(name),
        }
    }

    /// The variable of the use `id`, for the prover. This finds the variable by its ID.
    pub(crate) fn var_of_use(&self, id: &IdentifierExpr) -> crate::hir::prover::Var {
        crate::hir::prover::Var {
            name: id.name.clone(),
            local: self.local_of_use(id),
        }
    }

    /// As `var_of_use`, but a use whose local no open scope declares keeps that local, with no
    /// assert. A probe can check an expression before the scope of its variables opens, as
    /// `check_spawn` does for the last value of a task. Such a variable has no facts here.
    pub(crate) fn var_of_use_without_assert(&self, id: &IdentifierExpr) -> crate::hir::prover::Var {
        crate::hir::prover::Var {
            name: id.name.clone(),
            local: id.local,
        }
    }

    /// `e` for the prover: each name in it with no ID gets the local that the name is here. A
    /// name that a closure in `e` declares gets none.
    pub(crate) fn with_local_ids(&self, mut e: Expr) -> Expr {
        self.give_local_ids(&mut e, &[]);
        self.read_through_references(&mut e);
        e
    }

    /// `e` as `with_local_ids` gives it, or `None` when the prover cannot model it. The check
    /// comes after the read, so a condition such as `*r > 0` counts when `*r` reads as `x`.
    pub(crate) fn with_local_ids_if_modelled(&self, e: &Expr) -> Option<Expr> {
        let read = self.with_local_ids(e.clone());
        crate::hir::prover::is_modelled(&read).then_some(read)
    }

    fn give_local_ids(&self, e: &mut Expr, declared: &[crate::symbol::Symbol]) {
        crate::syntax::visit_expr_mut_pruned(e, &mut |e| match e {
            Expr::Identifier(id) if id.local.is_none() && !declared.contains(&id.name) => {
                id.local = self.local_of(&id.name);
                true
            }
            Expr::Closure(f) => {
                let mut inner = declared.to_vec();
                inner.extend(f.params.iter().map(|(p, _)| p.clone()));
                self.give_local_ids(&mut f.body, &inner);
                false
            }
            _ => true,
        });
    }

    /// Adds one fact for the prover.
    pub(crate) fn add_fact(&mut self, fact: Expr) {
        let fact = self.with_local_ids(fact);
        self.consteval
            .constraints
            .push(crate::hir::check_state::Fact::new(fact));
    }

    /// Adds each fact for the prover.
    pub(crate) fn add_facts(&mut self, facts: impl IntoIterator<Item = Expr>) {
        for fact in facts {
            self.add_fact(fact);
        }
    }

    /// Declares `name` as the local `local`, which a binder in the body holds.
    pub fn insert_local(&mut self, name: String, ty: Type, local: crate::syntax::LocalId) {
        self.refuse_a_variable_with_an_extent_name(&name);
        self.local_types.insert(local, ty.clone());
        // A second check of a binder, as in a loop body, starts its variable with no facts. A
        // variable that this one hides keeps its entries.
        self.borrow.ref_provenance.remove(&local);
        self.borrow.current_params.remove(&local);
        self.borrow.store_targets.remove(&local);
        self.borrow.foreign_views.remove(&local);
        retain_shared(&mut self.borrow.moved_vars, |(l, _)| *l != local);
        if self.borrow.bound_behind_ref.contains(&local) {
            Rc::make_mut(&mut self.borrow.bound_behind_ref).remove(&local);
        }
        self.borrow.views.remove(&local);
        // A variable that this one hides keeps its facts until its scope ends: they name another
        // local. The facts of this local end when the checker checks its binder again.
        let var = crate::hir::prover::Var {
            name: name.as_str().into(),
            local: Some(local),
        };
        self.rename_the_integers_of_a_scope([(var.clone(), &ty)]);
        self.forget_value_facts_about_vars(&[var]);
        let mut hides = Vec::new();
        if let Some(old) = self.scopes.last().and_then(|s| s.get(name.as_str())) {
            hides = old.hides.clone();
            if old.local != local {
                hides.push((old.local, old.ty.clone()));
            }
        }
        self.note_placed_local(&ty, local);
        let current_top = self.active_topology.clone();
        if let Some(scope) = self.scopes.last_mut() {
            let ty = (ty, current_top);
            Rc::make_mut(scope).insert(name.into(), ScopeVar { ty, local, hides });
        }
    }

    /// The names of [`Self::extract_uses_block`].
    pub fn extract_use_names_block(
        stmts: &[Statement],
        tail: Option<&Expr>,
        names: &mut HashSet<String>,
    ) {
        let mut uses = HashSet::new();
        Self::extract_uses_block(stmts, tail, &mut uses);
        names.extend(uses.into_iter().map(|u| u.name.to_string()));
    }

    /// The names of [`Self::extract_uses_stmt`].
    pub fn extract_use_names_stmt(stmt: &Statement, names: &mut HashSet<String>) {
        let mut uses = HashSet::new();
        Self::extract_uses_stmt(stmt, &mut uses);
        names.extend(uses.into_iter().map(|u| u.name.to_string()));
    }

    /// The names of [`Self::extract_uses_expr`].
    pub fn extract_use_names_expr(expr: &Expr, names: &mut HashSet<String>) {
        let mut uses = HashSet::new();
        Self::extract_uses_expr(expr, &mut uses);
        names.extend(uses.into_iter().map(|u| u.name.to_string()));
    }

    /// The uses in a block's statements and the value it ends with. After a `let` in the
    /// block, its name is the new variable, so a later use of the name is not a use of a
    /// variable from outside the block.
    pub(crate) fn extract_uses_block(
        stmts: &[Statement],
        tail: Option<&Expr>,
        uses: &mut HashSet<Use>,
    ) {
        let mut declared = HashSet::new();
        let mut add = |found: HashSet<Use>, declared: &HashSet<crate::symbol::Symbol>| {
            uses.extend(found.into_iter().filter(|u| !declared.contains(&u.name)));
        };
        for stmt in stmts {
            let mut found = HashSet::new();
            Self::extract_uses_stmt(stmt, &mut found);
            add(found, &declared);
            if let Statement::LetDecl(l) = stmt {
                declared.insert(l.name.clone());
            }
        }
        if let Some(tail) = tail {
            let mut found = HashSet::new();
            Self::extract_uses_expr(tail, &mut found);
            add(found, &declared);
        }
    }

    /// The uses in `stmt`, each with the variable that it names.
    pub(crate) fn extract_uses_stmt(stmt: &Statement, uses: &mut HashSet<Use>) {
        match stmt {
            Statement::ExprStmt(e) => Self::extract_uses_expr(&e.expr, uses),
            Statement::Return(r) => {
                if let Some(e) = &r.expr {
                    Self::extract_uses_expr(e, uses);
                }
            }
            Statement::Assign(a) => {
                Self::extract_uses_expr(&a.lhs, uses);
                Self::extract_uses_expr(&a.rhs, uses);
            }
            Statement::CompoundAssign(ca) => {
                Self::extract_uses_expr(&ca.lhs, uses);
                Self::extract_uses_expr(&ca.rhs, uses);
            }
            Statement::LetDecl(l) => Self::extract_uses_expr(&l.expr, uses),
            Statement::ForLoop(f) => {
                Self::extract_uses_expr(&f.iterable, uses);
                for inv in &f.invariants {
                    Self::extract_uses_expr(inv, uses);
                }
                Self::extract_uses_block(&f.body, None, uses);
            }
            Statement::Loop(l) => {
                for inv in &l.invariants {
                    Self::extract_uses_expr(inv, uses);
                }
                Self::extract_uses_block(&l.body, None, uses);
            }
            Statement::Assert(a) => Self::extract_uses_expr(&a.expr, uses),
            // A drop uses what it frees, and leaves a mark a body already rewritten is known by.
            Statement::Drop(d) => {
                uses.insert(Use {
                    name: d.name.clone(),
                    local: d.local,
                });
                uses.insert(Use::by_name(crate::hir::check::drops::DROP_MARK));
            }
            _ => {}
        }
    }

    /// The uses in `expr`, each with the variable that it names.
    pub(crate) fn extract_uses_expr(expr: &Expr, uses: &mut HashSet<Use>) {
        fn topology(value: &Topology, uses: &mut HashSet<Use>) {
            match value {
                Topology::NPU(index)
                | Topology::AccCore(index)
                | Topology::GPU(index)
                | Topology::Custom(_, Some(index)) => {
                    TypeChecker::extract_uses_expr(index, uses);
                }
                Topology::Slice(base, start, end) => {
                    topology(base, uses);
                    TypeChecker::extract_uses_expr(start, uses);
                    TypeChecker::extract_uses_expr(end, uses);
                }
                Topology::CPU
                | Topology::AMX
                | Topology::ANE
                | Topology::CpuAvx512
                | Topology::CpuNeon
                | Topology::Current
                | Topology::Custom(_, None) => {}
            }
        }

        match expr {
            Expr::Identifier(id) => {
                uses.insert(Use::of(id));
            }
            Expr::MemberAccess(m) => Self::extract_uses_expr(&m.base, uses),
            Expr::MethodCall(m) => {
                Self::extract_uses_expr(&m.base, uses);
                for a in &m.args {
                    Self::extract_uses_expr(a, uses);
                }
            }
            Expr::FunctionCall(f) => {
                uses.insert(Use {
                    name: f.name.clone(),
                    local: f.local,
                });
                for a in &f.args {
                    Self::extract_uses_expr(a, uses);
                }
            }
            Expr::BinaryOp(b) => {
                Self::extract_uses_expr(&b.lhs, uses);
                Self::extract_uses_expr(&b.rhs, uses);
            }
            Expr::RelationalOp(r) => {
                Self::extract_uses_expr(&r.lhs, uses);
                Self::extract_uses_expr(&r.rhs, uses);
            }
            Expr::LogicalOp(l) => {
                Self::extract_uses_expr(&l.lhs, uses);
                Self::extract_uses_expr(&l.rhs, uses);
            }
            Expr::UnaryOp(u) => Self::extract_uses_expr(&u.expr, uses),
            Expr::IndexAccess(i) => {
                Self::extract_uses_expr(&i.base, uses);
                Self::extract_uses_expr(&i.index, uses);
            }
            Expr::Borrow(b) => Self::extract_uses_expr(&b.expr, uses),
            // `transfer(x, Memory::W)` reads `x`. Without this the block's liveness map has no
            // entry for a value whose only reader is a transfer, which makes a live tile look
            // dead -- and the same map is what the dead-borrow sweep consults.
            Expr::Transfer(t) => Self::extract_uses_expr(&t.expr, uses),
            Expr::TransferPredicate(predicate) => {
                topology(&predicate.from, uses);
                topology(&predicate.to, uses);
            }
            // A `spawn` region is where a placed tensor can legally be read, so the reads
            // that matter most for residency are inside one. Missing them made two tiles
            // held across a region look like one, which the space then had room for.
            Expr::SpawnOn(s) => {
                topology(&s.top, uses);
                Self::extract_uses_block(&s.stmts, s.ret.as_deref(), uses);
            }
            Expr::Print(pr) => {
                for a in &pr.args {
                    Self::extract_uses_expr(a, uses);
                }
            }
            Expr::Println(pr) => {
                for a in &pr.args {
                    Self::extract_uses_expr(a, uses);
                }
            }
            Expr::Match(m) => {
                Self::extract_uses_expr(&m.expr, uses);
                for arm in &m.arms {
                    Self::extract_uses_block(&arm.body, None, uses);
                }
            }
            Expr::Range(r) => {
                Self::extract_uses_expr(&r.start, uses);
                Self::extract_uses_expr(&r.end, uses);
            }
            Expr::Topology(topology_expr) => topology(&topology_expr.top, uses),
            Expr::Dereference(d) => Self::extract_uses_expr(&d.expr, uses),
            Expr::StructInit(s) => {
                for f in &s.fields {
                    Self::extract_uses_expr(&f.1, uses);
                }
            }
            Expr::Array(a) => {
                for e in &a.elements {
                    Self::extract_uses_expr(e, uses);
                }
            }
            Expr::If(i) => {
                let walk = |uses: &mut HashSet<Use>| {
                    crate::hir::check::else_if_uses::count_a_walk();
                    Self::extract_uses_expr(&i.cond, uses);
                    Self::extract_uses_block(&i.then_block, None, uses);
                    if let Some(eb) = &i.else_block {
                        Self::extract_uses_block(eb, None, uses);
                    }
                };
                // A later link of an `else if` chain that is checked now has its names kept.
                if !crate::hir::check::else_if_uses::add_kept_names(i, uses, walk) {
                    walk(uses);
                }
            }
            Expr::UnsafeBlock(u) => {
                Self::extract_uses_block(&u.stmts, u.ret.as_deref(), uses);
            }
            Expr::TaskBlock(u) => {
                Self::extract_uses_block(&u.stmts, u.ret.as_deref(), uses);
            }
            Expr::ComptimeBlock(c) => {
                Self::extract_uses_block(&c.stmts, c.ret.as_deref(), uses);
            }
            Expr::Grad(g) => {
                for arg in &g.args {
                    Self::extract_uses_expr(arg, uses);
                }
            }
            Expr::AsCast(c) => Self::extract_uses_expr(&c.expr, uses),
            Expr::Closure(c) => {
                Self::extract_uses_expr(&c.body, uses);
            }
            Expr::EnumVariant(v) => {
                for e in v.payload.iter().flatten() {
                    Self::extract_uses_expr(e, uses);
                }
            }
            Expr::IndirectCall(c) => {
                Self::extract_uses_expr(&c.callee, uses);
                for a in &c.args {
                    Self::extract_uses_expr(a, uses);
                }
            }
            Expr::VecMacro(v) => {
                for e in &v.elements {
                    Self::extract_uses_expr(e, uses);
                }
            }
            Expr::InlineMlir(m) => {
                for (_, e, _) in &m.inputs {
                    Self::extract_uses_expr(e, uses);
                }
                for e in &m.clobbers {
                    Self::extract_uses_expr(e, uses);
                }
            }
            Expr::Jvp(j) => {
                for a in &j.args {
                    Self::extract_uses_expr(a, uses);
                }
                Self::extract_uses_expr(&j.tangent, uses);
            }
            Expr::Vjp(v) => {
                for a in &v.args {
                    Self::extract_uses_expr(a, uses);
                }
                Self::extract_uses_expr(&v.cotangent, uses);
            }
            // No names inside. A macro call is expanded before the checker runs.
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::MemorySpace(_)
            | Expr::SizeOf(_)
            | Expr::MacroCall(_) => {}
        }
    }

    /// Record that a linear variable has been moved out of.
    ///
    /// The binding stays. Marking rather than deleting is what lets the variable be given a
    /// new value afterwards -- an assignment is a write, so whatever the name held before is
    /// beside the point, and there has to be something left to write to.
    ///
    /// The mark goes in the same scope as the binding, so the two live and die together.
    /// Putting it in the innermost scope instead made them come apart: the deletion reached
    /// an outer scope and stayed, while the mark was thrown away the moment the block
    /// closed. What was left was a name that was neither defined nor moved, reported as an
    /// undefined variable two lines after its own declaration.
    pub fn consume(&mut self, name: &str) {
        self.consume_use(&IdentifierExpr::new(name.into(), Span::default()));
    }

    /// The move of the variable that the use `id` names, found by its ID. The set of moved
    /// variables of its scope still holds names.
    pub(crate) fn consume_use(&mut self, id: &IdentifierExpr) {
        let name = id.name.as_ref();
        let Some(local) = self.local_of_use(id) else {
            return;
        };
        self.drops_note_move_of(name, local, false);
        self.pointer_facts_move_out(crate::hir::prover::Var {
            name: id.name.clone(),
            local: Some(local),
        });
        // A closure runs where it is called, so its moves end no tile here.
        if !self.speculating && self.traffic.closure_depth == 0 {
            let at = (self.traffic.scope_chain.clone(), self.tasks.task_chain());
            self.traffic.moved_out.push((local, at.0, at.1));
        }
        insert_shared(&mut self.borrow.moved_vars, (local, name.to_string()));
    }

    /// Mark `name` as moved for the checks of later uses, but keep its drop at the end of its
    /// scope, because the variable still owns its value.
    pub(crate) fn mark_used_keep_drop(&mut self, name: &str) {
        if let Some(local) = self.local_of(name) {
            insert_shared(&mut self.borrow.moved_vars, (local, name.to_string()));
        }
    }

    /// Undo a move of the variable that the use `id` names, because the variable has been given
    /// a value again.
    pub(crate) fn unconsume(&mut self, id: &IdentifierExpr) {
        let name = id.name.as_ref();
        let Some(local) = self.local_of_use(id) else {
            return;
        };
        self.drops_note_move_of(name, local, true);
        // A whole new value: none of its fields is moved out any more.
        let prefix = format!("{name}.");
        retain_shared(&mut self.borrow.moved_vars, |(l, place)| {
            *l != local || (place != name && !place.starts_with(&prefix))
        });
    }

    /// The moved marks as they stand, for putting back after a branch whose moves do not
    /// reach the code that follows it.
    pub fn moved_snapshot(&self) -> MovedMarks {
        self.borrow.moved_vars.clone()
    }

    /// Put the marks back as they were.
    pub fn restore_moved(&mut self, snapshot: MovedMarks) {
        self.borrow.moved_vars = snapshot;
    }

    /// The moves of two paths joined: moved if either path moved it.
    pub fn union_moved(mut a: MovedMarks, b: MovedMarks) -> MovedMarks {
        if Rc::ptr_eq(&a, &b) || b.is_empty() {
            return a;
        }
        if a.is_empty() {
            return b;
        }
        Rc::make_mut(&mut a).extend(b.iter().cloned());
        a
    }

    /// Record whether the program declares the variable `local` with `mut`.
    pub(crate) fn set_mutable(&mut self, local: crate::syntax::LocalId, is_mut: bool) {
        if is_mut != self.borrow.mutable_vars.contains(&local) {
            let set = Rc::make_mut(&mut self.borrow.mutable_vars);
            if is_mut {
                set.insert(local);
            } else {
                set.remove(&local);
            }
        }
    }

    /// Whether the variable of `name` in scope was declared `mut`. A name with no variable here
    /// is not this check's business, so it answers yes.
    pub(crate) fn is_mutable(&self, name: &str) -> bool {
        match self.local_of(name) {
            Some(local) => self.borrow.mutable_vars.contains(&local),
            None => true,
        }
    }

    /// Whether the program declares the variable of the use `id` with `mut`. This finds the
    /// variable by its ID.
    pub(crate) fn is_mutable_use(&self, id: &IdentifierExpr) -> bool {
        match self.local_of_use(id) {
            Some(local) => self.borrow.mutable_vars.contains(&local),
            None => true,
        }
    }

    /// Whether the program declares the variable `local` with `mut`.
    pub(crate) fn is_mutable_local(&self, local: crate::syntax::LocalId) -> bool {
        self.borrow.mutable_vars.contains(&local)
    }

    /// Whether a `match` on a reference bound the variable of the use `id`. This finds the
    /// variable by its ID.
    pub(crate) fn is_bound_behind_ref(&self, id: &IdentifierExpr) -> bool {
        self.local_of_use(id)
            .is_some_and(|local| self.borrow.bound_behind_ref.contains(&local))
    }

    /// The innermost scope binding `name`. The tables that keep one entry per scope use the same
    /// index.
    pub(crate) fn scope_of(&self, name: &str) -> Option<usize> {
        self.scopes
            .iter()
            .rposition(|scope| scope.contains_key(name))
    }

    /// Records the parameter `local` of the function or closure whose scope is open now.
    pub(crate) fn record_param(&mut self, local: crate::syntax::LocalId, ty: Type) {
        self.borrow.current_params.insert(local, ty);
    }

    /// The type of the parameter that `name` names here. `None` when `name` names a local
    /// variable, also one that hides a parameter.
    pub(crate) fn current_param(&self, name: &str) -> Option<&Type> {
        self.borrow.current_params.get(&self.local_of(name)?)
    }

    /// The type of the parameter that the use `id` names. `None` when `id` names a local
    /// variable. This finds the variable by its ID.
    pub(crate) fn current_param_use(&self, id: &IdentifierExpr) -> Option<&Type> {
        self.borrow.current_params.get(&self.local_of_use(id)?)
    }

    /// Where the reference in the variable that `name` names here points. A reference
    /// parameter points at memory of the caller until an assignment gives it a new value.
    pub(crate) fn binding_ref_provenance(&self, name: &str) -> Option<RefProvenance> {
        self.ref_provenance_of_local(self.local_of(name)?)
    }

    /// [`Self::binding_ref_provenance`] for the variable of the use `id`, also when a nearer
    /// variable of its name hides it. `None` when no open scope has that variable.
    pub(crate) fn binding_ref_provenance_of_use(
        &self,
        id: &IdentifierExpr,
    ) -> Option<RefProvenance> {
        self.ref_provenance_of_local(self.local_with_depth(id)?.0)
    }

    fn ref_provenance_of_local(&self, local: crate::syntax::LocalId) -> Option<RefProvenance> {
        if let Some(provenance) = self.borrow.ref_provenance.get(&local) {
            return Some(*provenance);
        }
        (self.borrow.current_params.get(&local))
            .filter(|ty| Self::is_ref_type(ty))
            .map(|_| RefProvenance::External)
    }

    /// Where the reference parameter of the use `id` points. `None` when `id` names a local
    /// variable or a parameter that is not a reference.
    pub(crate) fn ref_param_provenance(&self, id: &IdentifierExpr) -> Option<RefProvenance> {
        let (local, _, _) = self.local_with_depth(id)?;
        let ty = self.borrow.current_params.get(&local)?;
        Self::is_ref_type(ty).then(|| {
            let assigned = self.borrow.ref_provenance.get(&local);
            assigned.copied().unwrap_or(RefProvenance::External)
        })
    }

    /// Sets where the variable of the use `id` points. `None` forgets it.
    pub(crate) fn set_binding_ref_provenance(
        &mut self,
        id: &IdentifierExpr,
        provenance: Option<RefProvenance>,
    ) {
        // An assignment to an undeclared name reaches this with a name in no scope.
        if let Some((local, _, _)) = self.local_with_depth(id) {
            self.set_ref_provenance_of(local, provenance);
        }
    }

    /// Sets where the reference in the variable `local` points. `None` forgets it.
    pub(crate) fn set_ref_provenance_of(
        &mut self,
        local: crate::syntax::LocalId,
        provenance: Option<RefProvenance>,
    ) {
        match provenance {
            Some(p) => self.borrow.ref_provenance.insert(local, p),
            None => self.borrow.ref_provenance.remove(&local),
        };
    }

    /// Where a write through the `&mut` that the variable of the use `id` holds lands, also when
    /// a nearer variable of its name hides it. `None` when no open scope has that variable. See
    /// `BorrowCx::store_targets`.
    pub(crate) fn binding_store_target_of_use(&self, id: &IdentifierExpr) -> Option<RefProvenance> {
        let (local, _, _) = self.local_with_depth(id)?;
        self.borrow.store_targets.get(&local).copied()
    }

    /// Sets where a write through the variable of the use `id` lands. `None` forgets it.
    pub(crate) fn set_binding_store_target(
        &mut self,
        id: &IdentifierExpr,
        target: Option<RefProvenance>,
    ) {
        // An assignment or `&mut` call argument naming an undeclared variable reaches this with
        // a name in no scope.
        if let Some((local, _, _)) = self.local_with_depth(id) {
            self.set_store_target_of(local, target);
        }
    }

    /// Sets where a write through the variable `local` lands. `None` forgets it.
    pub(crate) fn set_store_target_of(
        &mut self,
        local: crate::syntax::LocalId,
        target: Option<RefProvenance>,
    ) {
        match target {
            Some(t) => self.borrow.store_targets.insert(local, t),
            None => self.borrow.store_targets.remove(&local),
        };
    }

    /// Where the pointer points that the view `name` names here was made from, when `name` is a
    /// view of memory from a raw pointer. See `BorrowCx::foreign_views`.
    pub(crate) fn foreign_view_provenance(&self, name: &str) -> Option<Option<RefProvenance>> {
        let local = self.local_of(name)?;
        self.borrow.foreign_views.get(&local).copied()
    }

    /// [`Self::foreign_view_provenance`] for the variable of the use `id`.
    pub(crate) fn foreign_view_provenance_of_use(
        &self,
        id: &IdentifierExpr,
    ) -> Option<Option<RefProvenance>> {
        let (local, _, _) = self.local_with_depth(id)?;
        self.borrow.foreign_views.get(&local).copied()
    }

    /// Whether the variable that `name` names here is a view of memory from a raw pointer.
    pub(crate) fn is_foreign_view_var(&self, name: &str) -> bool {
        self.foreign_view_provenance(name).is_some()
    }

    /// Whether the variable of the use `id` is a view of memory from a raw pointer. This finds
    /// the variable by its ID.
    pub(crate) fn is_foreign_view_use(&self, id: &IdentifierExpr) -> bool {
        (self.local_of_use(id)).is_some_and(|l| self.borrow.foreign_views.contains_key(&l))
    }

    /// Records whether the variable `local` is a view of memory from a raw pointer, and where
    /// that pointer points.
    pub(crate) fn set_foreign_view(
        &mut self,
        local: crate::syntax::LocalId,
        view: Option<Option<RefProvenance>>,
    ) {
        match view {
            Some(provenance) => self.borrow.foreign_views.insert(local, provenance),
            None => self.borrow.foreign_views.remove(&local),
        };
    }

    /// `root.path` as a moved place is written: `p.a.c`.
    pub(crate) fn field_place(root: &str, path: &[String]) -> String {
        std::iter::once(root.to_string())
            .chain(path.iter().cloned())
            .collect::<Vec<_>>()
            .join(".")
    }

    /// The moved field of `root` that `root.path` is, or is inside: `p.a` for `p.a.c` after
    /// `let x = p.a`. With an empty `path`, any moved field of `root`.
    pub(crate) fn moved_field(&self, root: &str, path: &[String]) -> Option<String> {
        let local = self.local_of(root)?;
        let place = Self::field_place(root, path);
        self.borrow
            .moved_vars
            .iter()
            .filter(|(l, m)| *l == local && m.contains('.'))
            .map(|(_, m)| m)
            .find(|m| {
                if path.is_empty() {
                    m.starts_with(&format!("{root}."))
                } else {
                    place == **m || place.starts_with(&format!("{m}."))
                }
            })
            .cloned()
    }

    /// `root.path` was moved out: `let x = p.a`. `root_use` is the use of the variable at the
    /// root of the place. A field with nothing to drop needs no note to the drop bookkeeping:
    /// `notes_drops` is false for it.
    pub(crate) fn consume_field(
        &mut self,
        root_use: &IdentifierExpr,
        path: &[String],
        notes_drops: bool,
    ) {
        let root = root_use.name.as_ref();
        let Some(local) = self.local_of_use(root_use) else {
            return;
        };
        let place = Self::field_place(root, path);
        if notes_drops {
            self.drops_note_field_move(root, local, path, false);
            self.borrow
                .moved_without_a_drop_note
                .remove(&(local, place.clone()));
        } else {
            self.borrow
                .moved_without_a_drop_note
                .insert((local, place.clone()));
        }
        self.pointer_facts_move_out(crate::hir::prover::Var {
            name: root.into(),
            local: Some(local),
        });
        insert_shared(&mut self.borrow.moved_vars, (local, place));
    }

    /// `root.path` was given a value again: `p.a = v` after `let x = p.a`. `root_use` is the
    /// use of the variable at the root of the place.
    pub(crate) fn unconsume_field(&mut self, root_use: &IdentifierExpr, path: &[String]) {
        let root = root_use.name.as_ref();
        let Some(local) = self.local_of_use(root_use) else {
            return;
        };
        let place = Self::field_place(root, path);
        let inside = format!("{place}.");
        let is_inside = |m: &String| *m == place || m.starts_with(&inside);
        let moved: Vec<String> = (self.borrow.moved_vars.iter())
            .filter(|(l, m)| *l == local && is_inside(m))
            .map(|(_, m)| m.clone())
            .collect();
        if moved.is_empty() {
            return;
        }
        // Only a move that the drop bookkeeping saw needs its new value. The set keeps the
        // place: an assignment puts the moved marks back after its right side, and calls this
        // again. A later move with a drop note takes the place out (`consume_field`).
        let noted = moved.iter().any(|m| {
            !self
                .borrow
                .moved_without_a_drop_note
                .contains(&(local, m.clone()))
        });
        if noted {
            self.drops_note_field_move(root, local, path, true);
        }
        retain_shared(&mut self.borrow.moved_vars, |(l, m)| {
            *l != local || !is_inside(m)
        });
    }

    /// Whether the variable that `name` finds here is moved.
    pub fn is_moved(&self, name: &str) -> bool {
        self.local_of(name)
            .is_some_and(|local| (self.borrow.moved_vars).contains(&(local, name.to_string())))
    }

    /// Whether the variable that the use `id` names is moved. This finds the variable by its ID.
    pub(crate) fn is_moved_use(&self, id: &IdentifierExpr) -> bool {
        self.local_of_use(id)
            .is_some_and(|local| (self.borrow.moved_vars).contains(&(local, id.name.to_string())))
    }

    pub fn lookup(&self, name: &str) -> Option<&(Type, Topology)> {
        for scope in self.scopes.iter().rev() {
            if let Some(var) = scope.get(name) {
                return Some(&var.ty);
            }
        }
        None
    }

    pub fn lookup_with_depth(&self, name: &str) -> Option<(&Type, &Topology, usize)> {
        for (i, scope) in self.scopes.iter().enumerate().rev() {
            if let Some(ScopeVar { ty: (ty, top), .. }) = scope.get(name) {
                return Some((ty, top, i));
            }
        }
        None
    }

    /// The ID, the type and the index of the scope of the variable that the use `id` names,
    /// also when a nearer variable of its name hides it. A use with no ID finds the nearest
    /// variable of its name. `None` when no open scope has the variable.
    pub(crate) fn local_with_depth(
        &self,
        id: &IdentifierExpr,
    ) -> Option<(crate::syntax::LocalId, &Type, usize)> {
        let Some(l) = id.local else {
            assert_names_no_variable(&self.scopes, id);
            return None;
        };
        (self.scopes.iter().enumerate().rev()).find_map(|(i, scope)| {
            let var = scope.get(&id.name)?;
            var.of_local(l).map(|(ty, _)| (l, ty, i))
        })
    }

    pub fn unify_types(
        &mut self,
        generic_ty: &Type,
        concrete_ty: &Type,
        mapping: &mut std::collections::HashMap<crate::symbol::Symbol, Type>,
    ) -> bool {
        // `Memory::HBM` and the topology that owns it are one place, so they also bind one type.
        let generic_ty = self
            .transfer_cost_graph
            .with_complete_placements(generic_ty);
        let concrete_ty = self
            .transfer_cost_graph
            .with_complete_placements(concrete_ty);
        let mut temp_mapping = mapping.clone();
        if self.unify_types_internal(&generic_ty, &concrete_ty, &mut temp_mapping) {
            *mapping = temp_mapping;
            true
        } else {
            false
        }
    }

    /// Unify a tensor pattern's element against a concrete one, binding a generic element
    /// (`Tensor<T>` against `Tensor<f32, [?, ?]>`) into `mapping`.
    fn unify_tensor_elem(
        e1: &ElementType,
        e2: &ElementType,
        mapping: &mut std::collections::HashMap<crate::symbol::Symbol, Type>,
    ) -> bool {
        if let ElementType::Generic(name) = e1 {
            if let Some(existing) = mapping.get(name) {
                return existing == &Type::Scalar(e2.clone());
            }
            mapping.insert(name.clone(), Type::Scalar(e2.clone()));
            return true;
        }
        e1 == e2
    }

    /// What a dimension of an argument that names `id` gives a `const` dimension of a generic
    /// function. A name that is not a variable, such as a const generic of the caller, stays a
    /// name. A variable gives its value, because the body has no copy of it to read. A variable
    /// that can change or whose value is not known gives nothing. So does a use with no ID, or
    /// one whose variable a later `let` hid: then the value here is not the extent.
    pub(crate) fn extent_of_a_named_dimension(
        &self,
        dim: &Expr,
        id: &crate::syntax::IdentifierExpr,
    ) -> Option<Type> {
        if self.local_of(&id.name).is_none() {
            return Some(Type::Generic(id.name.clone(), None));
        }
        match self.fixed_extent_value(dim) {
            Some(Value::Int(v)) => Some(Type::Generic(v.to_string().into(), None)),
            _ => None,
        }
    }

    /// The value of an extent that names variables, when each of them keeps its value: it is not
    /// `mut`, no later `let` hid it, and the checker knows its value. Then `[k]` after
    /// `let k = 4` is `[4]`. A use with no ID gives nothing. A name that is not a variable, such
    /// as a module `const`, is left to the evaluation.
    pub(crate) fn fixed_extent_value(&self, dim: &Expr) -> Option<Value> {
        let mut fixed = true;
        crate::syntax::visit_expr(dim, &mut |e| {
            if let Expr::Identifier(id) = e {
                if let Some(local) = self.local_of(&id.name) {
                    fixed &= id.local == Some(local) && !self.is_mutable_use(id);
                }
            }
        });
        if !fixed {
            return None;
        }
        self.eval_with_known_values(dim)
    }

    /// Bind a dimension name in a pattern (the `N` of `Tensor<f32, [N]>`) to the extent the
    /// argument supplies. A name that is already bound has to agree: `N` shared by two
    /// parameters says the two arguments have the same extent, so the second argument cannot
    /// silently rebind it. This matches what `unify_tensor_elem` and the `Type::Generic` arm
    /// already do for a shared element type and a shared type variable.
    fn bind_dim(
        name: &crate::symbol::Symbol,
        extent: Type,
        mapping: &mut std::collections::HashMap<crate::symbol::Symbol, Type>,
    ) -> bool {
        if let Some(existing) = mapping.get(name) {
            return match (Self::extent_of(existing), Self::extent_of(&extent)) {
                (Some(a), Some(b)) => a == b,
                _ => *existing == extent,
            };
        }
        mapping.insert(name.clone(), extent);
        true
    }

    /// The extent a binding stands for, however it was spelled. Unification binds a dimension
    /// as a `Type::Generic` holding the extent, while a call that spells the argument out
    /// (`same_len<4>(x, y)`) binds a `Type::Const` holding the literal. Both mean the same
    /// extent, so they have to compare equal.
    pub(crate) fn extent_of(ty: &Type) -> Option<&str> {
        match ty {
            Type::Generic(name, _) => Some(name.as_ref()),
            Type::Const(expr) => match &**expr {
                Expr::Number(n) => Some(n.value.as_ref()),
                Expr::Identifier(id) => Some(id.name.as_ref()),
                _ => None,
            },
            _ => None,
        }
    }

    fn unify_types_internal(
        &mut self,
        generic_ty: &Type,
        concrete_ty: &Type,
        mapping: &mut std::collections::HashMap<crate::symbol::Symbol, Type>,
    ) -> bool {
        match (generic_ty, concrete_ty) {
            (Type::Generic(name, _), _) => {
                if let Some(existing) = mapping.get(name) {
                    existing == concrete_ty
                } else {
                    mapping.insert(name.clone(), concrete_ty.clone());
                    true
                }
            }
            (Type::Tensor(e1, d1, t1), Type::Tensor(e2, d2, t2)) => {
                // A pattern that names no place applies wherever the receiver lives; one that
                // names a place applies only there.
                let e1_match = Self::unify_tensor_elem(e1, e2, mapping);
                let place_match = match self.bind_memory(t1, t2, mapping) {
                    Some(bound) => bound,
                    None => t1.is_none() || t1 == t2,
                };
                if !e1_match || !place_match {
                    return false;
                }
                // Rank is static, so the two lists have to be the same length. Per dimension:
                // `?` in the pattern matches any extent; a name binds to a compile-time extent
                // and refuses a run-time one, since a `const` parameter cannot stand for a
                // value that does not exist until then; anything else matches itself.
                if d1.len() != d2.len() {
                    return false;
                }
                for (dim1, dim2) in d1.iter().zip(d2.iter()) {
                    match (dim1, dim2) {
                        (Dim::Dyn(_), _) => {}
                        (Dim::Static(Expr::Identifier(id)), Dim::Static(Expr::Number(n))) => {
                            let extent = Type::Generic(n.value.clone(), None);
                            if !Self::bind_dim(&id.name, extent, mapping) {
                                return false;
                            }
                        }
                        (
                            Dim::Static(Expr::Identifier(id)),
                            Dim::Static(e2 @ Expr::Identifier(id2)),
                        ) => {
                            let Some(extent) = self.extent_of_a_named_dimension(e2, id2) else {
                                return false;
                            };
                            if !Self::bind_dim(&id.name, extent, mapping) {
                                return false;
                            }
                        }
                        (Dim::Static(Expr::Identifier(_)), Dim::Dyn(_)) => return false,
                        _ if dim1 != dim2 => return false,
                        _ => {}
                    }
                }
                true
            }
            (Type::Pointer(t1, m1, mut1), Type::Pointer(t2, m2, mut2)) => {
                // `*mut T in Memory::M` binds `M` to the memory of the pointer, or to none.
                let place_match = self.bind_memory(m1, m2, mapping).unwrap_or(m1 == m2);
                place_match && mut1 == mut2 && self.unify_types_internal(t1, t2, mapping)
            }
            (
                Type::Borrow {
                    inner: t1,
                    mem_space: m1,
                    is_mut: mut1,
                    ..
                },
                Type::Borrow {
                    inner: t2,
                    mem_space: m2,
                    is_mut: mut2,
                    ..
                },
            ) => m1 == m2 && mut1 == mut2 && self.unify_types_internal(t1, t2, mapping),
            (Type::Ref(t1, m1), Type::Ref(t2, m2)) => {
                m1 == m2 && self.unify_types_internal(t1, t2, mapping)
            }
            (Type::GenericInstance(b1, args1), Type::GenericInstance(b2, args2)) => {
                if args1.len() != args2.len() {
                    return false;
                }
                if !self.unify_types_internal(b1, b2, mapping) {
                    return false;
                }
                for (a1, a2) in args1.iter().zip(args2.iter()) {
                    if !self.unify_types_internal(a1, a2, mapping) {
                        return false;
                    }
                }
                true
            }
            (Type::Function(p1, r1, u1), Type::Function(p2, r2, u2)) => {
                if p1.len() != p2.len() || u1 != u2 {
                    return false;
                }
                if !self.unify_types_internal(r1, r2, mapping) {
                    return false;
                }
                for (a1, a2) in p1.iter().zip(p2.iter()) {
                    if !self.unify_types_internal(a1, a2, mapping) {
                        return false;
                    }
                }
                true
            }
            (Type::Closure(p1, r1), Type::Closure(p2, r2)) => {
                p1.len() == p2.len()
                    && self.unify_types_internal(r1, r2, mapping)
                    && p1
                        .iter()
                        .zip(p2.iter())
                        .all(|(a1, a2)| self.unify_types_internal(a1, a2, mapping))
            }
            // A closure literal checks to `Struct("Closure_N")`, erasing its call signature.
            // Matching it against a `ClosureK<Args.., Ret>` parameter (e.g. `.map`'s
            // `Closure1<T, NewItem>`) recovers the args/ret from `closure_signatures` and unifies
            // them into the mapping so return-type generics like `NewItem` get bound. The generic
            // instance carries `[Args.., Ret]`; the recorded signature carries `(Args.., Ret)`.
            (Type::GenericInstance(inner, gi_args), Type::Struct(cn, _))
                if cn.starts_with("Closure_")
                    && matches!(&**inner, Type::Struct(n, _) if n.starts_with("Closure")) =>
            {
                if let Some((params, ret)) = self.mono.closure_signatures.get(cn).cloned() {
                    if gi_args.len() != params.len() + 1 {
                        return false;
                    }
                    for (a, p) in gi_args.iter().zip(params.iter()) {
                        if !self.unify_types_internal(a, p, mapping) {
                            return false;
                        }
                    }
                    self.unify_types_internal(&gi_args[gi_args.len() - 1], &ret, mapping)
                } else {
                    false
                }
            }
            // A name written in a type parses as a struct, since the parser cannot tell an enum
            // from one, so `impl Op` targets `Struct("Op")` while `Op::A` is an `Enum("Op")`.
            (Type::Struct(n1, _) | Type::Enum(n1, _), Type::Struct(n2, _) | Type::Enum(n2, _)) => {
                n1 == n2
            }
            (Type::Pinned(t1, top1), Type::Pinned(t2, top2)) => {
                // A topology variable (`Pinned<_, D>` with D a `<D: Topology>` param) binds
                // to the argument's concrete topology; a concrete topology must match. Then
                // unify the payload (which may itself carry type variables).
                let tops_ok = match top1 {
                    Topology::Custom(name, None) if self.mono.pending_topo_vars.contains(name) => {
                        self.mono
                            .pending_topo_bindings
                            .insert(name.clone(), top2.clone());
                        true
                    }
                    _ => top1 == top2,
                };
                tops_ok && self.unify_types_internal(t1, t2, mapping)
            }
            (t1, t2) => t1 == t2,
        }
    }

    /// When `pattern` names a `<M : Memory>` parameter of the call being deduced, binds it to the
    /// memory of `arg` and answers whether that agrees with an earlier binding. `None` when
    /// `pattern` names no memory parameter.
    fn bind_memory(
        &self,
        pattern: &Option<crate::syntax::Placement>,
        arg: &Option<crate::syntax::Placement>,
        mapping: &mut std::collections::HashMap<crate::symbol::Symbol, Type>,
    ) -> Option<bool> {
        let name = pattern
            .as_ref()
            .and_then(crate::syntax::types::memory_variable)
            .filter(|name| self.mono.pending_memory_vars.contains(*name))?;
        let memory = Type::memory_argument(arg.clone());
        Some(match mapping.get(name) {
            Some(existing) => *existing == memory,
            None => {
                mapping.insert(name.clone(), memory);
                true
            }
        })
    }

    /// Replace a topology variable (`Custom(name)` with `name` in `topo_mapping`) by its
    /// bound concrete topology; leave everything else unchanged.
    pub(crate) fn substitute_topology(
        top: Topology,
        topo_mapping: &std::collections::HashMap<crate::symbol::Symbol, Topology>,
    ) -> Topology {
        if let Topology::Custom(name, None) = &top {
            if let Some(bound) = topo_mapping.get(name) {
                return bound.clone();
            }
        }
        top
    }

    /// Apply `substitute_topology` to the topology component of every located type
    /// (`Pinned`/`Ref`) inside `ty`.
    fn substitute_topology_in_type(
        ty: Type,
        topo_mapping: &std::collections::HashMap<crate::symbol::Symbol, Topology>,
    ) -> Type {
        match ty {
            Type::Pinned(inner, top) => Type::Pinned(
                Box::new(Self::substitute_topology_in_type(*inner, topo_mapping)),
                Self::substitute_topology(top, topo_mapping),
            ),
            Type::Ref(inner, mem) => Type::Ref(
                Box::new(Self::substitute_topology_in_type(*inner, topo_mapping)),
                mem,
            ),
            other => other,
        }
    }

    /// In-place topology-variable substitution over a body statement (and its sub-
    /// expressions): specializes an explicit `spawn on(D)` and `Pinned<_, D>` annotation
    /// *inside* a generic body. The signature is handled separately in `instantiate_function`.
    fn subst_topo_in_stmt(
        stmt: &mut crate::syntax::Statement,
        tm: &std::collections::HashMap<crate::symbol::Symbol, Topology>,
    ) {
        use crate::syntax::Statement as S;
        match stmt {
            S::LetDecl(l) => {
                if let Some(ty) = l.ty_ann.take() {
                    l.ty_ann = Some(Self::substitute_topology_in_type(ty, tm));
                }
                Self::subst_topo_in_expr(&mut l.expr, tm);
            }
            S::ExprStmt(e) => Self::subst_topo_in_expr(&mut e.expr, tm),
            S::Return(r) => {
                if let Some(e) = &mut r.expr {
                    Self::subst_topo_in_expr(e, tm);
                }
            }
            S::Assign(a) => {
                Self::subst_topo_in_expr(&mut a.lhs, tm);
                Self::subst_topo_in_expr(&mut a.rhs, tm);
            }
            S::CompoundAssign(a) => {
                Self::subst_topo_in_expr(&mut a.lhs, tm);
                Self::subst_topo_in_expr(&mut a.rhs, tm);
            }
            S::ForLoop(f) => {
                Self::subst_topo_in_expr(&mut f.iterable, tm);
                for s in &mut f.body {
                    Self::subst_topo_in_stmt(s, tm);
                }
            }
            S::Loop(l) => {
                for s in &mut l.body {
                    Self::subst_topo_in_stmt(s, tm);
                }
            }
            _ => {}
        }
    }

    fn subst_topo_in_expr(
        expr: &mut Expr,
        tm: &std::collections::HashMap<crate::symbol::Symbol, Topology>,
    ) {
        use crate::syntax::Expr as E;
        let recur_block = |stmts: &mut Vec<crate::syntax::Statement>| {
            for s in stmts {
                Self::subst_topo_in_stmt(s, tm);
            }
        };
        match expr {
            E::SpawnOn(e) => {
                e.top = Self::substitute_topology(e.top.clone(), tm);
                recur_block(&mut e.stmts);
                if let Some(r) = e.ret.as_deref_mut() {
                    Self::subst_topo_in_expr(r, tm);
                }
            }
            E::If(e) => {
                Self::subst_topo_in_expr(&mut e.cond, tm);
                recur_block(&mut e.then_block);
                if let Some(eb) = &mut e.else_block {
                    recur_block(eb);
                }
            }
            E::UnsafeBlock(e) => {
                recur_block(&mut e.stmts);
                if let Some(r) = e.ret.as_deref_mut() {
                    Self::subst_topo_in_expr(r, tm);
                }
            }
            E::TaskBlock(e) => {
                recur_block(&mut e.stmts);
                if let Some(r) = e.ret.as_deref_mut() {
                    Self::subst_topo_in_expr(r, tm);
                }
            }
            E::ComptimeBlock(e) => {
                recur_block(&mut e.stmts);
                if let Some(r) = e.ret.as_deref_mut() {
                    Self::subst_topo_in_expr(r, tm);
                }
            }
            E::BinaryOp(e) => {
                Self::subst_topo_in_expr(&mut e.lhs, tm);
                Self::subst_topo_in_expr(&mut e.rhs, tm);
            }
            E::RelationalOp(e) => {
                Self::subst_topo_in_expr(&mut e.lhs, tm);
                Self::subst_topo_in_expr(&mut e.rhs, tm);
            }
            E::LogicalOp(e) => {
                Self::subst_topo_in_expr(&mut e.lhs, tm);
                Self::subst_topo_in_expr(&mut e.rhs, tm);
            }
            E::UnaryOp(e) => Self::subst_topo_in_expr(&mut e.expr, tm),
            E::Dereference(e) => Self::subst_topo_in_expr(&mut e.expr, tm),
            E::Borrow(e) => Self::subst_topo_in_expr(&mut e.expr, tm),
            E::AsCast(e) => {
                e.target_ty = Self::substitute_topology_in_type(e.target_ty.clone(), tm);
                Self::subst_topo_in_expr(&mut e.expr, tm);
            }
            E::Transfer(e) => Self::subst_topo_in_expr(&mut e.expr, tm),
            E::TransferPredicate(e) => {
                e.from = Self::substitute_topology(e.from.clone(), tm);
                e.to = Self::substitute_topology(e.to.clone(), tm);
            }
            E::IndexAccess(e) => {
                Self::subst_topo_in_expr(&mut e.base, tm);
                Self::subst_topo_in_expr(&mut e.index, tm);
            }
            E::MemberAccess(e) => Self::subst_topo_in_expr(&mut e.base, tm),
            E::FunctionCall(e) => {
                for a in &mut e.args {
                    Self::subst_topo_in_expr(a, tm);
                }
            }
            E::MethodCall(e) => {
                Self::subst_topo_in_expr(&mut e.base, tm);
                for a in &mut e.args {
                    Self::subst_topo_in_expr(a, tm);
                }
            }
            _ => {}
        }
    }

    pub fn instantiate_function(
        &mut self,
        generic_func: &Function,
        mapping: &std::collections::HashMap<crate::symbol::Symbol, Type>,
        topo_mapping: &std::collections::HashMap<crate::symbol::Symbol, Topology>,
    ) -> Option<Function> {
        let mut mangled_name = generic_func.name.to_string();
        for g_name in in_declared_order(&generic_func.generics, mapping) {
            if let Some(ty) = mapping.get(g_name) {
                let Some(type_name) = crate::syntax::identity::specialization_type_name(ty) else {
                    if !self.speculating {
                        self.errors.push(format!(
                            "Cannot specialize '{}': the placement index expression is unsupported.",
                            generic_func.name
                        ));
                    }
                    return None;
                };
                mangled_name.push_str(&format!("${type_name}"));
            }
        }
        // Device indices and slice bounds also distinguish topology instantiations.
        for g_name in in_declared_order(&generic_func.generics, topo_mapping) {
            if let Some(top) = topo_mapping.get(g_name) {
                let Some(key) = crate::syntax::identity::topology_key(top) else {
                    if !self.speculating {
                        self.errors.push(format!(
                            "Cannot specialize '{}': the topology index expression is unsupported.",
                            generic_func.name
                        ));
                    }
                    return None;
                };
                mangled_name.push_str(&format!(
                    "$topology${}",
                    crate::syntax::identity::symbol_key(&key)
                ));
            }
        }

        let new_params = generic_func
            .params
            .iter()
            .map(|(n, t)| {
                let substituted =
                    Self::substitute_topology_in_type(t.substitute(mapping), topo_mapping);
                (n.clone(), substituted)
            })
            .collect();
        let new_ret = Self::substitute_topology_in_type(
            generic_func.return_type.substitute(mapping),
            topo_mapping,
        );

        let new_body = generic_func
            .body
            .iter()
            .map(|s| {
                let mut s = s.substitute(mapping);
                if !topo_mapping.is_empty() {
                    Self::subst_topo_in_stmt(&mut s, topo_mapping);
                }
                s
            })
            .collect();

        Some(Function {
            locals: generic_func.locals.clone(),
            is_unsafe: generic_func.is_unsafe,
            visibility: generic_func.visibility,
            exported: generic_func.exported,
            without_invariant: generic_func.without_invariant,
            name: mangled_name.into(),
            generics: Vec::new(),
            params: new_params,
            mut_params: generic_func.mut_params.clone(),
            topology: Self::substitute_topology(generic_func.topology.clone(), topo_mapping),
            return_type: new_ret,
            requires: generic_func
                .requires
                .iter()
                .map(|e| e.substitute(mapping))
                .collect(),
            ensures: generic_func
                .ensures
                .iter()
                .map(|e| e.substitute(mapping))
                .collect(),
            // Constraints were discharged at the call site before instantiation.
            where_transfers: Vec::new(),
            body: new_body,
            doc_comment: generic_func.doc_comment.clone(),
            span: generic_func.span,
            file: generic_func.file.clone(),
            package: generic_func.package.clone(),
        })
    }

    pub fn mangle_path(path: &str) -> String {
        path.replace("/", "_").replace(".", "_")
    }

    /// The names that the tensor dimensions in `t` use.
    fn dimension_names(t: &Type, out: &mut Vec<crate::symbol::Symbol>) {
        match t {
            Type::Tensor(_, dims, _) => {
                for d in dims.iter().filter_map(|d| d.as_static()) {
                    crate::syntax::expr::visit_expr(d, &mut |e| {
                        if let Expr::Identifier(id) = e {
                            out.push(id.name.clone());
                        }
                    });
                }
            }
            Type::Pointer(i, ..)
            | Type::Ref(i, _)
            | Type::Pinned(i, _)
            | Type::Verified(i)
            | Type::Distinct(i)
            | Type::DisjointRanges(i)
            | Type::Borrow { inner: i, .. } => Self::dimension_names(i, out),
            Type::GenericInstance(b, args) => {
                Self::dimension_names(b, out);
                args.iter().for_each(|a| Self::dimension_names(a, out));
            }
            Type::Function(ps, r, _) | Type::Closure(ps, r) => {
                ps.iter().for_each(|a| Self::dimension_names(a, out));
                Self::dimension_names(r, out);
            }
            _ => {}
        }
    }

    pub fn check_function(&mut self, func: &mut Function) {
        // Before the return for a generic function: its instances have no const parameters.
        let file = std::mem::replace(&mut self.errors.file, func.file.clone());
        self.warn_extent_names_that_hide(&func.params, &func.generics, func.span);
        self.errors.file = file;
        if !func.generics.is_empty() {
            return;
        }
        // A function that the compiler made after macro expansion has no list of locals yet. Its
        // body can hold the IDs of the function that it came from, as a closure's does.
        if func.locals.is_empty() {
            crate::syntax::locals::number_locals(func);
        }
        // Diagnostics name the file the function is written in, even when it is a generic
        // instance or a copied default checked from inside another file's function.
        let prev_file = std::mem::replace(&mut self.errors.file, func.file.clone());
        let prev_at = std::mem::replace(&mut self.errors.at, func.span);

        // `main` is the C entry point: its return value is the process exit code,
        // so it must return i32 (#210). A non-i32 `main` is a hard error rather
        // than a silently-discarded value.
        if func.name.as_ref() == "main" && func.return_type != Type::Scalar(ElementType::I32) {
            self.errors.push(format!(
                "`main` must return i32 (the process exit code), found {}",
                func.return_type
            ));
        }
        // A nominal type in the signature that names no declaration. An unknown name in type
        // position parses as a user nominal and nothing downstream asks whether it was ever
        // declared, so `Wibble<Frobnicate>` compiled and did nothing -- and an obsolete
        // constructor kept "working" in the documentation long after it was removed.
        //
        // `Struct(name, None)` is a legitimate state on its own: a cross-module generic carries an
        // unresolved base that later code resolves by name. What is checked here is stronger --
        // that no declaration of that name exists anywhere the checker can see.
        {
            fn walk(t: &Type, out: &mut Vec<String>) {
                match t {
                    Type::Struct(n, None) | Type::Enum(n, None) => out.push(n.to_string()),
                    Type::Struct(_, _) | Type::Enum(_, _) => {}
                    Type::Pointer(i, ..)
                    | Type::Ref(i, _)
                    | Type::Pinned(i, _)
                    | Type::Verified(i)
                    | Type::Distinct(i)
                    | Type::DisjointRanges(i)
                    | Type::Borrow { inner: i, .. } => walk(i, out),
                    Type::GenericInstance(b, args) => {
                        walk(b, out);
                        args.iter().for_each(|a| walk(a, out));
                    }
                    Type::Function(ps, r, _) | Type::Closure(ps, r) => {
                        ps.iter().for_each(|a| walk(a, out));
                        walk(r, out);
                    }
                    _ => {}
                }
            }
            let mut names = Vec::new();
            for (_, t) in &func.params {
                walk(t, &mut names);
            }
            walk(&func.return_type, &mut names);
            for n in names {
                // `void`/`none`/`!` are spelled as nominals but are builtins, and a `Closure_N` is
                // synthesized by the compiler rather than written by anyone. `Token` is the type
                // of `transfer_async`.
                if n == "void"
                    || n == "none"
                    || n == "!"
                    || n == "Token"
                    || n.starts_with("Closure_")
                {
                    continue;
                }
                let sym = crate::symbol::Symbol::from(n.as_str());
                if !self.env.structs.contains_key(&sym) && !self.env.enums.contains_key(&sym) {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3029,
                        format!("no type named '{n}' is declared or imported"),
                        func.body
                            .first()
                            .map(|st| crate::diagnostic::SourceSpan::from_ast_span(&st.span())),
                    );
                }
            }
        }

        // A non-void function whose body can complete without returning. Left to codegen this
        // surfaced as `block with no terminator` naming an arith op, with no source location and
        // no statement of what was wrong -- unreadable for the most ordinary mistake there is.
        let functions = &self.env.functions;
        let never = |name: &str| {
            functions
                .get(name)
                .is_some_and(|f| crate::syntax::is_never_ty(&f.0))
        };
        let exits = crate::syntax::expr::block_always_exits(&func.body, &never);
        if crate::syntax::is_never_ty(&func.return_type) && !exits {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3028,
                format!(
                    "'{}' is declared `-> !`, so it must never return, but its body can finish",
                    func.name
                ),
                func.body
                    .last()
                    .map(|st| crate::diagnostic::SourceSpan::from_ast_span(&st.span())),
            );
        } else if !crate::syntax::is_void_ty(&func.return_type) && !exits {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3028,
                format!(
                    "'{}' returns {} but its body can finish without returning a value",
                    func.name, func.return_type
                ),
                // The last statement, which is where the missing `return` belongs. A `Function`
                // carries no span of its own; an empty body has nothing to point at.
                func.body
                    .last()
                    .map(|st| crate::diagnostic::SourceSpan::from_ast_span(&st.span())),
            );
        }

        // A function's proofs start from its own `requires`. A generic instance is checked from
        // inside its caller, and the caller's facts are about the caller's variables. So are the
        // changes that the caller's calls wait to apply.
        let prev_constraints = std::mem::take(&mut self.consteval.constraints);
        let prev_proof_cache = self.proof_cache.take();
        let prev_fact_change_frames = std::mem::take(&mut self.fact_change_frames);
        let prev_references_from_raw_pointers =
            std::mem::take(&mut self.references_from_raw_pointers);
        let prev_places_behind_references = std::mem::replace(
            &mut self.places_behind_references,
            crate::hir::check::reference_places::ReferencePlaces::of_a_body(&func.body),
        );
        let prev_pointer_state = self.pointer_facts_enter_body();
        self.check_atomic_contract(func);
        self.check_atomic_clause_needed(func);
        // An atomic clause is for the race proof, not for the prover.
        let proved: Vec<Expr> = func
            .ensures
            .iter()
            .filter(|e| crate::hir::check::atomic_contracts::is_prover_clause(e))
            .cloned()
            .collect();
        let prev_ensures = std::mem::replace(&mut self.consteval.current_ensures, proved);
        let prev_ret_ty = self.current_return_type.clone();
        let prev_fn = std::mem::replace(&mut self.current_function, func.name.as_ref().to_string());
        let prev_package = std::mem::replace(&mut self.current_package, func.package.clone());
        self.current_return_type = Some(func.return_type.clone());
        // A generic instantiation is checked from inside its caller's body, and the placement
        // walk is per-function: without a fresh slate the caller's tiles placed so far land in
        // the callee's cumulative check (mis-attributed and then lost to the caller, since that
        // check takes the map). Swap the per-function traffic out, restore it on exit.
        let prev_placements = std::mem::take(&mut self.traffic.memory_placements);
        // The program graph of the body reads which of its variables hold placed tensors.
        let prev_placed_locals = std::mem::take(&mut self.traffic.placed_locals);
        // A callee checked from inside a caller's `tasks` block is not in that block.
        let prev_tasks = self.tasks.enter_function();
        let prev_call_sites = std::mem::take(&mut self.traffic.call_sites);
        let prev_channel_rooms = std::mem::take(&mut self.traffic.channel_rooms);
        let prev_moved_out = std::mem::take(&mut self.traffic.moved_out);
        let prev_tile_holder = self.traffic.tile_holder.take();
        let prev_scope_chain = std::mem::take(&mut self.traffic.scope_chain);
        let prev_scope_releases = std::mem::take(&mut self.traffic.scope_releases);
        // The unused-name sets are per-function for the same reason, and used to be cleared
        // on the way out instead of restored. A callee checked from inside a caller's body
        // wiped the names the caller had used so far, so the caller then warned that its own
        // parameters were unused -- which is every parameter read before the body's first
        // method call.
        let prev_used_vars = std::mem::take(&mut self.used_vars);
        let prev_declared_vars = std::mem::take(&mut self.declared_vars);
        let prev_declared_mut_vars = std::mem::take(&mut self.declared_mut_vars);
        self.assert_scope_tables_in_step();
        let prev_changed_vars = std::mem::take(&mut self.changed_vars);
        let prev_task_copies = std::mem::take(&mut self.task_copies);
        let prev_local_types = std::mem::take(&mut self.local_types);
        // The same for `unsafe`: a generic body is checked at the call that needs it, which may
        // be inside the caller's `unsafe` block, but the body is not inside that block.
        let prev_in_unsafe = std::mem::take(&mut self.in_unsafe_block);
        let prev_in_unsafe_fn = std::mem::replace(&mut self.in_unsafe_fn, func.is_unsafe);
        let prev_written_unsafe = std::mem::take(&mut self.in_written_unsafe_block);
        let prev_unsafe_op_seen = std::mem::take(&mut self.unsafe_op_seen);
        // A generic body is checked at its first call, inside the caller's scopes. The body must
        // not see the caller's variables, so only the base scope stays.
        let outer_scopes = self.scopes.split_off(1);
        let outer_moved = std::mem::take(&mut self.borrow.moved_vars);
        // The body's scopes reuse the numbers of the caller's scopes.
        let outer_no_drop_note = std::mem::take(&mut self.borrow.moved_without_a_drop_note);
        let outer_mutable = std::mem::take(&mut self.borrow.mutable_vars);
        let outer_bound = std::mem::take(&mut self.borrow.bound_behind_ref);
        let outer_provenance = std::mem::take(&mut self.borrow.ref_provenance);
        let outer_params = std::mem::take(&mut self.borrow.current_params);
        let outer_store_targets = std::mem::take(&mut self.borrow.store_targets);
        let outer_foreign_views = std::mem::take(&mut self.borrow.foreign_views);
        let outer_views = std::mem::take(&mut self.borrow.views);
        let outer_consteval = self.consteval.env.split_off(1);
        // A `let` is only in a function body, so the base scope holds none to show the body.
        assert!(
            self.literal_typed_lets[0].is_empty() && self.string_literal_lets[0].is_empty(),
            "a `let` is in the base scope"
        );
        let outer_literal_typed = self.literal_typed_lets.split_off(1);
        let outer_string_literal = self.string_literal_lets.split_off(1);
        // Nor is the body inside a closure of the caller, so its variables are not captures.
        let outer_closure_depths = std::mem::take(&mut self.mono.closure_depths);
        let outer_captures = std::mem::take(&mut self.mono.closure_captures_stack);
        let outer_capture_uses = std::mem::take(&mut self.mono.closure_capture_uses);
        // The transfer tokens of the caller are waited in the caller. The body starts again at
        // the depth of the base scope, so the end of one of its scopes could look like theirs.
        let outer_tokens = std::mem::take(&mut self.tokens);
        self.push_scope();
        // A dimension in the signature can name a variable of the caller, as `n` in
        // `Tensor<f32, [n, m]>`. The body sees that variable, and what is known about its value.
        let mut dims = Vec::new();
        for (_, t) in &func.params {
            Self::dimension_names(t, &mut dims);
        }
        Self::dimension_names(&func.return_type, &mut dims);
        for name in dims {
            if let Some(v) = outer_scopes.iter().rev().find_map(|s| s.get(&name)) {
                let var = ScopeVar {
                    ty: v.ty.clone(),
                    local: func.caller_dimension_local(&name),
                    hides: Vec::new(),
                };
                Rc::make_mut(self.scopes.last_mut().unwrap()).insert(name.clone(), var);
            }
            // A variable of the caller without a known value hides an outer constant.
            if let Some((_, _, Some(v))) =
                Self::consteval_lookup(&outer_consteval, &outer_scopes, &name)
            {
                let innermost = self.consteval.env.len() - 1;
                let local = func.caller_dimension_local(&name);
                self.consteval
                    .scope_values_mut(innermost)
                    .insert(local, v.clone());
            }
        }

        let prev_top = self.active_topology.clone();
        self.set_active_topology(func.topology.clone());

        // Clear the per-function provenance state for the return-escape analysis.
        // Saved/restored so nested checks (closures) don't clobber the enclosing function's view.
        let prev_block_values = std::mem::take(&mut self.borrow.block_value_provenances);
        let prev_held_until_return = std::mem::take(&mut self.borrow.held_until_return);
        let prev_ended_by_assignment = std::mem::take(&mut self.borrow.ended_by_assignment);
        let prev_store_target_vars = std::mem::take(&mut self.borrow.store_target_vars);
        let prev_field_values = std::mem::take(&mut self.borrow.field_values);
        let prev_expr_tails = std::mem::take(&mut self.borrow.expr_tails);
        let prev_const_views = std::mem::take(&mut self.borrow.const_views);
        let prev_refs_to_broadcasts = std::mem::take(&mut self.borrow.refs_to_broadcasts);
        let prev_view_owners = std::mem::take(&mut self.borrow.view_owners_by_let);
        let prev_declared_views = std::mem::take(&mut self.borrow.declared_views);
        // The borrow table too. A function's body can be checked from inside another's: a
        // generic method is checked when a call first instantiates it. The caller's borrows are
        // not the callee's, and a parameter of the same name (`self` in both) would otherwise
        // make the callee's uses conflict with the caller's live borrows, reported in the
        // callee's source.
        let prev_borrows = self.borrow.take();
        let prev_held_by_calls = std::mem::take(&mut self.borrow.held_by_calls);
        let prev_used_later_by_calls = std::mem::take(&mut self.borrow.used_later_by_calls);
        let prev_pending_lets = std::mem::take(&mut self.borrow.pending_lets);
        let prev_receiver_holds = std::mem::take(&mut self.borrow.receiver_holds);
        let prev_pointer_arguments = std::mem::take(&mut self.borrow.pointer_arguments);
        let prev_operand_borrows = std::mem::take(&mut self.borrow.operand_borrows);
        let prev_direct_operand_of = self.borrow.direct_operand_of.take();
        let prev_shadowed = self.borrow.take_shadowed();
        let prev_closure_copies = std::mem::take(&mut self.closure_copies);
        let prev_cancel_loops = std::mem::take(&mut self.cancel_loops);
        // A `break` in the body leaves a loop of the body, never a loop around the call.
        let prev_loop_exits = std::mem::take(&mut self.borrow.loop_exits);
        let prev_loop_logs = std::mem::take(&mut self.borrow.loop_logs);
        let prev_loops_outside = std::mem::take(&mut self.borrow.loops_outside_the_closure);
        // A `return` in the body leaves this function, not a closure around the call.
        let prev_closure_bodies = std::mem::take(&mut self.borrow.closure_bodies);
        let in_drop = self.is_drop_impl(func);
        let prev_in_drop = std::mem::replace(&mut self.in_drop, in_drop);
        let in_wait_limit = self.is_wait_limit_impl(func);
        let prev_in_wait_limit = std::mem::replace(&mut self.in_wait_limit, in_wait_limit);
        let prev_within_depth = std::mem::replace(&mut self.within_depth, 0);
        let prev_borrowers = self.borrow.take_borrowers();
        // The drop frames too, so that a raw pointer in a generic callee does not make the
        // caller count as a function that uses raw pointers.
        let prev_drops = std::mem::take(&mut self.borrow.drops);
        // The extent names of a caller do not reach the body of a function that it calls.
        let prev_extent_homes = std::mem::take(&mut self.extent_homes);
        let mut param_locals = Vec::new();
        for (i, (name, ty)) in func.params.iter().enumerate() {
            let local = func
                .param_local(i)
                .expect("the locals of the function are numbered");
            param_locals.push(local);
            self.insert_local(name.to_string(), ty.clone(), local);
            // A token that the caller passes must be waited by the function.
            self.note_token_let(name, Some(local), func.span);
            self.record_param(local, ty.clone());
            self.set_mutable(local, func.mut_params.contains(name));
            self.note_the_number_behind_a_parameter(
                name,
                local,
                func.mut_params.contains(name),
                ty,
            );
        }
        self.declare_extent_names(func);
        // A variable that the checker adds to the body gets its ID from this list.
        let outer_locals = std::mem::replace(&mut self.locals, std::mem::take(&mut func.locals));
        // Inside a transfer lowering, the raw:: primitives may only touch tiles the
        // transfer was given -- record the parameter names they are allowed to name.
        if self.seam.lowering_edge.is_some() {
            self.seam.lowering_params = func.params.iter().map(|(n, _)| n.clone()).collect();
        }

        // Add preconditions (requires) to our constraints
        for req in func
            .requires
            .iter()
            .filter(|e| crate::hir::check::atomic_contracts::is_prover_clause(e))
        {
            self.add_fact(req.clone());
        }
        let outer_invariant_goals = self.start_invariant_proofs(func);
        let outer_secret_reads = std::mem::take(&mut self.secret_reads);
        self.start_pointer_facts(func, &param_locals);
        self.give_consts_their_values_in_the_contracts(&func.params);

        // Pre-scan: gather the value contracts the consumer's asserts impose, so a
        // transfer seam (checked before the consumer's spawn body) can consult them.
        // Only when seam verification is enabled (otherwise we pay nothing for it).
        let prev_contracts = std::mem::take(&mut self.seam.contracts);
        if self.seam.verify {
            Self::collect_assert_contracts(&func.body, &mut self.seam.contracts);
        }

        let owned_params = (func.params.iter().zip(param_locals))
            .map(|((n, t), local)| (n.to_string(), t.clone(), local))
            .collect();
        self.drops_enter_function(owned_params, &func.body);
        // A comptime function with parameters folds at each call, where they have values, so
        // its block is not folded here, the same as a comptime lambda's body. Without
        // parameters it folds here as well, so an error in it is reported even with no call.
        let comptime_fn = Self::is_comptime_fn(func) && !func.params.is_empty();
        if comptime_fn {
            self.consteval.closure_body_depth += 1;
        }
        // A generic body is checked at its first call, which can be inside a `comptime` block.
        // The body is not inside that block.
        let outer_comptime = std::mem::take(&mut self.consteval.comptime_depth);
        self.check_block(&mut func.body, &func.return_type.clone());
        if comptime_fn {
            self.consteval.closure_body_depth -= 1;
        }
        self.consteval.comptime_depth = outer_comptime;
        self.drops_exit_function();
        Self::drop_spent_comptime_lambdas(&mut func.body);
        // For real also inside a probe, as `check_block` checks the body: a generic instance
        // made during a probe is not checked again.
        let speculating = std::mem::replace(&mut self.speculating, false);
        self.check_integer_literals_fit(&func.body);
        self.check_constant_time(func);
        self.check_no_write_contract(func);
        self.check_borrow_clauses(func);
        self.check_pointer_clauses(func);
        self.print_proved_borrow_clauses(func);
        self.speculating = speculating;

        self.seam.contracts = prev_contracts;

        // Each `return` checked the `ensures` where it stood. A body that can also reach its end
        // without one is checked here, from what is known at the end.
        if !exits && !self.speculating {
            self.prove_pointer_ensures(None, func.span, "at the end of the body");
            self.prove_invariants_at_return(None, &func.span);
            // The `ensures` as each `return` reads them.
            self.prove_ensures(&func.name, None);
        }
        self.consteval.current_ensures = prev_ensures;
        self.end_invariant_proofs(outer_invariant_goals);
        self.secret_reads = outer_secret_reads;

        // W1009: Unused function parameters. A parameter that only a contract names is used:
        // the contract is about it.
        let mut in_contracts = Vec::new();
        for e in func.requires.iter().chain(&func.ensures) {
            visit_expr(e, &mut |e| {
                if let Expr::Identifier(id) = e {
                    in_contracts.push(id.name.clone());
                }
            });
        }
        // A contract about an extent, `n` of `?n`, is about the parameter of the extent.
        for (extent, p, _) in crate::syntax::types::extent_names(&func.params) {
            if in_contracts.contains(&extent) {
                in_contracts.push(func.params[p].0.clone());
            }
        }
        for (i, (param_name, _)) in func.params.iter().enumerate() {
            let name_str: &str = param_name.as_ref();
            // The checker holds the locals of the function now, the parameters first. A function
            // with no IDs counts each parameter as read.
            let local = (self.locals.get(i))
                .filter(|l| l.kind == crate::syntax::LocalKind::Param && l.name == *param_name)
                .map(|_| crate::syntax::LocalId(i as u32));
            let read = local.is_none_or(|local| self.used_vars.contains(&local));
            if !name_str.starts_with('_')
                && name_str != "self"
                && !read
                && !in_contracts.contains(param_name)
            {
                // A function built in memory, such as a copied trait default, has no position
                // of its own; `0:0` would point nowhere.
                let at = (func.span.line > 0)
                    .then(|| crate::diagnostic::SourceSpan::from_ast_span(&func.span));
                self.errors.warn(
                    crate::diagnostic::DiagnosticCode::W1009,
                    format!("Unused function parameter '{}'", param_name),
                    at,
                );
            }
        }

        // W1001: Unused variable bindings. A type can read a variable as the extent of a
        // dimension, as `n` in `Tensor<f32, [n, n]>`.
        for local in crate::syntax::locals::locals_that_types_name(func) {
            self.used_vars.insert(local);
        }
        for (var_name, var_span, local) in std::mem::take(&mut self.declared_vars) {
            let name_str: &str = var_name.as_ref();
            if !name_str.starts_with('_') && !self.used_vars.contains(&local) {
                let diag = self.errors.warn(
                    crate::diagnostic::DiagnosticCode::W1001,
                    format!("Unused variable '{}'", var_name),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&var_span)),
                );
                diag.fix_its.push(crate::diagnostic::FixIt {
                    message: "prefix with underscore to suppress".into(),
                    span: crate::diagnostic::SourceSpan::from_ast_span(&var_span),
                    replacement: format!("_{}", var_name).into(),
                });
            }
        }

        // W1004: a `let mut` binding that never changes. An unused one already has W1001. An
        // instance of a generic function is skipped: `it.next()` changes `it` for some types
        // and not for a reference, so the `mut` may be needed by another instance.
        let is_instance = self.mono.being_checked.contains(&func.name);
        let changed: std::collections::HashSet<crate::syntax::LocalId> = self
            .changed_vars
            .iter()
            .map(|&l| self.copied_local(l))
            .collect();
        for (var_name, var_span, local) in std::mem::take(&mut self.declared_mut_vars) {
            let name_str: &str = var_name.as_ref();
            if !self.speculating
                && !is_instance
                && !name_str.starts_with(['_', '$'])
                && self.used_vars.contains(&local)
                && !changed.contains(&local)
            {
                self.errors.warn(
                    crate::diagnostic::DiagnosticCode::W1004,
                    format!(
                        "`{var_name}` is declared `mut` but never changes, so the `mut` can go"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&var_span)),
                );
            }
        }

        // The code generators read the extent where the body names it.
        self.rewrite_extent_names(&mut func.body);
        self.extent_homes = prev_extent_homes;
        // E6032: an `across` loop in a place or with a size that it may not have.
        if !self.speculating {
            self.check_across_loops(&func.params, &mut func.body);
        }
        // Record how each `spawn` region's loop runs, which both code generators read, and
        // warn (W1033) for a loop that runs on one thread although its passes could run at
        // once. Last, because that check rewrites the body it judges: the record must name the
        // body the lowering will see, down to the statement index of the loop.
        //
        // This runs on every checked copy, a second annotation pass included: what it records
        // is fixed before any body is checked, so the copies cannot disagree.
        self.record_spawn_splits(&mut func.body);

        // A tile that the GPU keeps in registers takes no shared memory.
        self.leave_out_tiles_in_registers(&func.body);
        // The whole function has been checked; verify the working set of each memory space
        // it places tiles into fits (or is `overcommit`). Clears the per-function placement map.
        self.check_cumulative_capacity();
        self.refuse_a_returned_channel_end(&func.return_type);

        self.pop_scope();
        assert_eq!(self.scopes.len(), 1, "a function body left a scope open");
        self.assert_scope_tables_in_step();
        func.locals = std::mem::replace(&mut self.locals, outer_locals);
        crate::syntax::locals::give_new_ids(func);
        crate::syntax::locals::check_locals(func);
        // A lowering's body is part of a `transfer`, not a step of the program. The graph is
        // built also inside a probe, because a generic instance made there is not checked again.
        if self.traffic.build_program_graphs && self.seam.lowering_edge.is_none() {
            let graph = self.build_program_graph(func);
            self.traffic.program_graphs.push(graph);
        }
        self.traffic.placed_locals = prev_placed_locals;
        self.scopes.extend(outer_scopes);
        self.borrow.moved_vars = outer_moved;
        self.borrow.moved_without_a_drop_note = outer_no_drop_note;
        self.borrow.mutable_vars = outer_mutable;
        self.borrow.bound_behind_ref = outer_bound;
        self.borrow.ref_provenance = outer_provenance;
        self.borrow.current_params = outer_params;
        self.borrow.store_targets = outer_store_targets;
        self.borrow.foreign_views = outer_foreign_views;
        self.borrow.views = outer_views;
        self.consteval.env.extend(outer_consteval);
        self.literal_typed_lets.extend(outer_literal_typed);
        self.string_literal_lets.extend(outer_string_literal);
        self.assert_scope_tables_in_step();
        self.mono.closure_depths = outer_closure_depths;
        self.mono.closure_captures_stack = outer_captures;
        self.mono.closure_capture_uses = outer_capture_uses;
        assert!(
            self.tokens.is_empty(),
            "a function body left a transfer token in the list"
        );
        self.tokens = outer_tokens;
        self.traffic.memory_placements = prev_placements;
        self.traffic.call_sites = prev_call_sites;
        self.traffic.channel_rooms = prev_channel_rooms;
        self.traffic.moved_out = prev_moved_out;
        self.traffic.tile_holder = prev_tile_holder;
        self.traffic.scope_chain = prev_scope_chain;
        self.traffic.scope_releases = prev_scope_releases;
        self.current_return_type = prev_ret_ty;
        self.current_function = prev_fn;
        self.current_package = prev_package;
        self.consteval.constraints = prev_constraints;
        self.proof_cache = prev_proof_cache;
        self.fact_change_frames = prev_fact_change_frames;
        self.references_from_raw_pointers = prev_references_from_raw_pointers;
        self.places_behind_references = prev_places_behind_references;
        self.pointer_facts_leave_body(prev_pointer_state);
        self.set_active_topology(prev_top);
        self.borrow.block_value_provenances = prev_block_values;
        self.borrow.held_until_return = prev_held_until_return;
        self.borrow.ended_by_assignment = prev_ended_by_assignment;
        self.borrow.store_target_vars = prev_store_target_vars;
        self.borrow.field_values = prev_field_values;
        self.borrow.expr_tails = prev_expr_tails;
        self.borrow.const_views = prev_const_views;
        self.borrow.refs_to_broadcasts = prev_refs_to_broadcasts;
        self.borrow.view_owners_by_let = prev_view_owners;
        self.borrow.declared_views = prev_declared_views;
        self.borrow.restore(prev_borrows);
        self.borrow.held_by_calls = prev_held_by_calls;
        self.borrow.used_later_by_calls = prev_used_later_by_calls;
        self.borrow.pending_lets = prev_pending_lets;
        assert!(
            self.borrow.receiver_holds.is_empty()
                && self.borrow.pointer_arguments.is_empty()
                && self.borrow.operand_borrows.is_empty()
                && self.borrow.direct_operand_of.is_none(),
            "the check of a call in the body did not end its operands"
        );
        self.borrow.receiver_holds = prev_receiver_holds;
        self.borrow.pointer_arguments = prev_pointer_arguments;
        self.borrow.operand_borrows = prev_operand_borrows;
        self.borrow.direct_operand_of = prev_direct_operand_of;
        self.borrow.restore_shadowed(prev_shadowed);
        self.closure_copies = prev_closure_copies;
        self.cancel_loops = prev_cancel_loops;
        self.borrow.loop_exits = prev_loop_exits;
        self.borrow.loop_logs = prev_loop_logs;
        self.borrow.loops_outside_the_closure = prev_loops_outside;
        self.borrow.closure_bodies = prev_closure_bodies;
        self.in_drop = prev_in_drop;
        self.in_wait_limit = prev_in_wait_limit;
        self.within_depth = prev_within_depth;
        self.borrow.restore_borrowers(prev_borrowers);
        self.borrow.drops = prev_drops;
        self.used_vars = prev_used_vars;
        self.declared_vars = prev_declared_vars;
        self.declared_mut_vars = prev_declared_mut_vars;
        self.changed_vars = prev_changed_vars;
        self.task_copies = prev_task_copies;
        self.local_types = prev_local_types;
        self.tasks.exit_function(prev_tasks);
        self.in_unsafe_block = prev_in_unsafe;
        self.in_unsafe_fn = prev_in_unsafe_fn;
        self.in_written_unsafe_block = prev_written_unsafe;
        self.unsafe_op_seen = prev_unsafe_op_seen;
        self.errors.file = prev_file;
        self.errors.at = prev_at;
    }

    pub fn parse_ty_str(&self, s: &str) -> Type {
        let mut lexer = crate::lexer::Lexer::new(s);
        let tokens = lexer.tokenize();

        let mut parser = crate::parser::Parser::new(&tokens, s);
        if let Ok(ty) = parser.parse_type() {
            if parser.check(&crate::lexer::TokenType::Eof) {
                return self.resolve_parsed_type(ty);
            }
        }

        let mut expr_parser = crate::parser::Parser::new(&tokens, s);
        if let Ok(expr) = expr_parser.parse_as_expr() {
            if expr_parser.check(&crate::lexer::TokenType::Eof) {
                return Type::Const(crate::syntax::ConstArg::new(expr));
            }
        }

        Type::Unknown
    }

    pub(crate) fn resolve_parsed_type(&self, ty: Type) -> Type {
        match ty {
            Type::Struct(name, id) => {
                // A nominal type name is a struct *or* an enum (both are represented
                // as `Type::Struct` nominally). Only demote to a generic type
                // parameter when the name matches neither — otherwise an enum type
                // argument like `Option<i32>` keeps a `Generic("Option")` head and
                // fails to unify against `impl<T> Option<T>` during method resolution.
                if self.env.structs.contains_key(&name)
                    || self.env.enums.contains_key(&name)
                    || self.mono.generated_structs.iter().any(|s| s.name == name)
                {
                    Type::Struct(name, id)
                } else {
                    Type::Generic(name, id)
                }
            }
            Type::GenericInstance(base, args) => {
                let resolved_base = Box::new(self.resolve_parsed_type(*base));
                let resolved_args = args
                    .into_iter()
                    .map(|a| self.resolve_parsed_type(a))
                    .collect();
                Type::GenericInstance(resolved_base, resolved_args)
            }
            Type::Pointer(inner, mem, mut_flag) => {
                Type::Pointer(Box::new(self.resolve_parsed_type(*inner)), mem, mut_flag)
            }
            Type::Ref(inner, mem) => Type::Ref(Box::new(self.resolve_parsed_type(*inner)), mem),
            Type::Borrow {
                inner,
                mem_space: mem,
                is_mut: mut_flag,
                region_id: r,
            } => Type::Borrow {
                inner: Box::new(self.resolve_parsed_type(*inner)),
                mem_space: mem.clone(),
                is_mut: mut_flag,
                region_id: r,
            },
            Type::Pinned(inner, top) => {
                Type::Pinned(Box::new(self.resolve_parsed_type(*inner)), top)
            }
            Type::Function(args, ret, unsafe_fn) => {
                let resolved_args = args
                    .into_iter()
                    .map(|a| self.resolve_parsed_type(a))
                    .collect();
                Type::Function(
                    resolved_args,
                    Box::new(self.resolve_parsed_type(*ret)),
                    unsafe_fn,
                )
            }
            Type::Closure(args, ret) => {
                let resolved_args = args
                    .into_iter()
                    .map(|a| self.resolve_parsed_type(a))
                    .collect();
                Type::Closure(resolved_args, Box::new(self.resolve_parsed_type(*ret)))
            }
            _ => ty,
        }
    }
}

/// Names mentioned where compile-time evaluation can start: an `assert` condition, and
/// anything inside a `comptime` block or an `if comptime` condition. Ordinary control flow in
/// between is walked through to reach them.
fn collect_comptime_seeds(stmt: &Statement, out: &mut Vec<String>) {
    match stmt {
        Statement::Assert(a) => push_uses_expr(&a.expr, out),
        Statement::LetDecl(l) => seeds_in_expr(&l.expr, out),
        Statement::Assign(a) => {
            seeds_in_expr(&a.lhs, out);
            seeds_in_expr(&a.rhs, out);
        }
        Statement::CompoundAssign(a) => {
            seeds_in_expr(&a.lhs, out);
            seeds_in_expr(&a.rhs, out);
        }
        Statement::Return(r) => {
            if let Some(e) = &r.expr {
                seeds_in_expr(e, out);
            }
        }
        Statement::ExprStmt(e) => seeds_in_expr(&e.expr, out),
        Statement::ForLoop(f) => {
            for s in &f.body {
                collect_comptime_seeds(s, out);
            }
        }
        Statement::Loop(l) => {
            for s in &l.body {
                collect_comptime_seeds(s, out);
            }
        }
        _ => {}
    }
}

/// The same walk over an expression. A `comptime` block seeds every name it mentions; an
/// ordinary block is only descended into, since nothing in it is evaluated on its own.
fn seeds_in_expr(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::ComptimeBlock(c) => {
            for s in &c.stmts {
                push_uses_stmt(s, out);
            }
            if let Some(r) = &c.ret {
                push_uses_expr(r, out);
            }
        }
        Expr::If(i) => {
            if i.is_comptime {
                push_uses_expr(&i.cond, out);
            } else {
                seeds_in_expr(&i.cond, out);
            }
            for s in &i.then_block {
                collect_comptime_seeds(s, out);
            }
            if let Some(else_block) = &i.else_block {
                for s in else_block {
                    collect_comptime_seeds(s, out);
                }
            }
        }
        Expr::UnsafeBlock(u) => {
            for s in &u.stmts {
                collect_comptime_seeds(s, out);
            }
        }
        Expr::SpawnOn(s) => {
            for stmt in &s.stmts {
                collect_comptime_seeds(stmt, out);
            }
        }
        Expr::TaskBlock(u) => {
            for s in &u.stmts {
                collect_comptime_seeds(s, out);
            }
        }
        Expr::Match(m) => {
            for arm in &m.arms {
                for s in &arm.body {
                    collect_comptime_seeds(s, out);
                }
            }
        }
        _ => {}
    }
}

fn push_uses_expr(expr: &Expr, out: &mut Vec<String>) {
    let mut uses = std::collections::HashSet::new();
    TypeChecker::extract_use_names_expr(expr, &mut uses);
    out.extend(uses);
}

fn push_uses_stmt(stmt: &Statement, out: &mut Vec<String>) {
    let mut uses = std::collections::HashSet::new();
    TypeChecker::extract_use_names_stmt(stmt, &mut uses);
    out.extend(uses);
}

#[cfg(test)]
mod build_cost_tests {
    use crate::hir::GlobalAstEnv;

    fn machine(i: usize) -> String {
        format!(
            "Memory CPU_DRAM {{}}\n\
             Memory H{i} {{ within: Memory::CPU_DRAM, capacity: 8 GiB, bandwidth: 1 TB/s }}\n\
             Topology T{i} {{\n\
             \x20 memory: Memory::H{i},\n\
             \x20 visible: [Memory::CPU_DRAM, Memory::H{i}],\n\
             \x20 transfer Memory::CPU_DRAM -> Memory::H{i} : 63 GB/s\n\
             }}\n"
        )
    }

    fn parse(src: &str) -> crate::syntax::Program {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        parser.parse().expect("the machine corpus must parse")
    }

    /// Building the environment sweeps the transfer graph for shortest paths EXACTLY ONCE.
    ///
    /// The sweep is `O(spaces^2)` Dijkstra searches and it is essentially all of `env_build`,
    /// which runs once per compilation on the serial spine. A redundant sweep changes no answer --
    /// the later one overwrites the earlier -- so it is invisible except as every compile of a
    /// program that declares machines getting slower.
    ///
    /// It has gone wrong twice. The graph was first built inside `TypeChecker::new`, so the sweep
    /// ran twice per FUNCTION; hoisting it to one per compilation fixed that and left a second
    /// sweep behind, once in `seed_from_topologies` and again in `resolve_derived_route_costs`.
    /// At 800 declared machines that second sweep was 396 ms of a 778 ms phase, and the phase was
    /// half the compile (Vx#380).
    ///
    /// So this counts sweeps rather than timing them: a count is exact, is the same on every
    /// machine, and names the defect instead of reporting that something got slower.
    #[test]
    fn building_the_env_sweeps_the_transfer_graph_once() {
        const MACHINES: usize = 12;
        let src: String = (0..MACHINES).map(machine).collect::<Vec<_>>().join("\n")
            + "\nfn main() -> i32 { return 0; }\n";
        let program = parse(&src);
        let programs = vec![program];

        crate::arch::reset_sweep_sizes();
        let env = GlobalAstEnv::build(&programs);
        let sizes = crate::arch::sweep_sizes();

        assert_eq!(
            env.topologies.len(),
            MACHINES,
            "the corpus must actually declare the machines this measures"
        );

        // `TransferCostGraph::default()` sweeps the six built-in spaces before any declaration is
        // folded in, and that one is cheap and expected. What must not repeat is a sweep over the
        // DECLARED set, which is the one that grows with the machine file.
        let over_declared: Vec<usize> = sizes.iter().copied().filter(|&n| n > 8).collect();
        assert_eq!(
            over_declared.len(),
            1,
            "the enlarged transfer graph must be swept exactly once per compilation; \
             saw sweeps over {sizes:?} spaces. A second sweep is invisible in the output and \
             costs O(spaces^2) searches on the serial spine (Vx#380)."
        );
        assert!(
            over_declared[0] >= MACHINES,
            "the one real sweep must cover every declared space, saw {} for {MACHINES} machines",
            over_declared[0]
        );
    }

    /// The interning strategy is a per-compilation fact carried on the frozen session, not a
    /// process-global a worker reaches into (Vx#381).
    #[test]
    fn the_intern_strategy_is_carried_on_the_session() {
        use crate::intern_mode::InternMode;
        use crate::session::GlobalSession;

        let deferred = GlobalSession::new(1);
        assert_eq!(
            deferred.intern_mode,
            InternMode::Deferred,
            "a session must default to the shipped strategy rather than to whatever ran last"
        );

        let content = GlobalSession::new(1).in_intern_mode(InternMode::Content);
        assert_eq!(content.intern_mode, InternMode::Content);
        assert_eq!(
            deferred.intern_mode,
            InternMode::Deferred,
            "one session's choice must not be visible from another -- that is the whole point of \
             moving it off a global"
        );
    }
}

#[cfg(test)]
mod specialization_identity_tests {
    use super::*;
    use crate::syntax::{ElementType, MemorySpace, NumberExpr, Placement, Span};

    fn tensor(placement: Option<Placement>) -> Type {
        Type::Tensor(ElementType::F32, vec![], placement)
    }
    fn pointer(inner: Type) -> Type {
        Type::Pointer(Box::new(inner), None, false)
    }
    fn gpu(index: usize) -> Type {
        tensor(Some(Placement::on(Topology::gpu(index as i64))))
    }
    fn borrow(inner: Type, memory: Option<MemorySpace>, region: usize) -> Type {
        Type::Borrow {
            inner: Box::new(inner),
            mem_space: memory,
            is_mut: false,
            region_id: region,
        }
    }
    fn function(inner: Type, result: bool) -> Type {
        let scalar = Type::Scalar(ElementType::I32);
        if result {
            Type::Function(vec![scalar], Box::new(inner), false)
        } else {
            Type::Function(vec![inner], Box::new(scalar), false)
        }
    }
    fn instance(args: Vec<Type>) -> Type {
        Type::GenericInstance(Box::new(Type::Struct("Pair".into(), None)), args)
    }
    fn template() -> (Vec<crate::syntax::Program>, Function) {
        let source = "fn identity<T>(x: T) -> T { return x; }";
        let mut lexer = crate::lexer::Lexer::new(source);
        let tokens = lexer.tokenize();
        let program = crate::parser::Parser::new(&tokens, source).parse().unwrap();
        let function = program.functions[0].clone();
        (vec![program], function)
    }
    fn names(a: Type, b: Type) -> (crate::symbol::Symbol, crate::symbol::Symbol) {
        let (programs, template) = template();
        let env = GlobalAstEnv::build(&programs);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let mut instantiate = |ty| {
            checker
                .instantiate_function(
                    &template,
                    &HashMap::from([("T".into(), ty)]),
                    &HashMap::new(),
                )
                .unwrap()
                .name
        };
        (instantiate(a), instantiate(b))
    }

    fn slice(end: &str) -> Type {
        let number = |value: &str| {
            Box::new(Expr::Number(NumberExpr::new(
                value.into(),
                None,
                Span::default(),
            )))
        };
        tensor(Some(Placement::on(Topology::Slice(
            Box::new(Topology::gpu(0)),
            number("0"),
            number(end),
        ))))
    }

    #[rstest::rstest]
    #[case::tensor_host_gpu(tensor(None), gpu(0))]
    #[case::tensor_gpu_devices(gpu(0), gpu(1))]
    #[case::slice_bounds(slice("2"), slice("3"))]
    #[case::custom_devices(tensor(Some(Placement::on(Topology::Custom("A".into(), None)))), tensor(Some(Placement::on(Topology::Custom("B".into(), None)))))]
    #[case::tensor_memory(
        gpu(0),
        tensor(Some(Placement::in_space(MemorySpace::CPUDRAM, Topology::gpu(0))))
    )]
    #[case::explicit_cpu(tensor(None), tensor(Some(Placement::on(Topology::CPU))))]
    #[case::tensor_pointer(pointer(tensor(None)), pointer(gpu(0)))]
    #[case::pointer_devices(
        Type::Pointer(Box::new(tensor(None)), Some(Placement::on(Topology::gpu(0))), false),
        Type::Pointer(Box::new(tensor(None)), Some(Placement::on(Topology::gpu(1))), false)
    )]
    #[case::borrow_memory(
        borrow(tensor(None), None, 0),
        borrow(tensor(None), Some(MemorySpace::GpuHbm), 0)
    )]
    #[case::reference_memory(
        Type::Ref(Box::new(tensor(None)), MemorySpace::CPUDRAM),
        Type::Ref(Box::new(tensor(None)), MemorySpace::GpuHbm)
    )]
    #[case::pinned_devices(
        Type::Pinned(Box::new(tensor(None)), Topology::gpu(0)),
        Type::Pinned(Box::new(tensor(None)), Topology::gpu(1))
    )]
    #[case::nested_arguments(instance(vec![gpu(0), tensor(None)]), instance(vec![tensor(None), gpu(0)]))]
    #[case::function_argument(function(gpu(0), false), function(gpu(1), false))]
    #[case::function_result(function(gpu(0), true), function(gpu(1), true))]
    #[case::function_position(function(gpu(0), false), function(gpu(0), true))]
    #[case::closure(Type::Closure(vec![gpu(0)], Box::new(tensor(None))), Type::Closure(vec![gpu(1)], Box::new(tensor(None))))]
    #[case::verified(Type::Verified(Box::new(gpu(0))), Type::Verified(Box::new(gpu(1))))]
    fn different_locations_get_different_specializations(#[case] a: Type, #[case] b: Type) {
        let (a, b) = names(a, b);
        assert_ne!(
            a, b,
            "different locations must select different function bodies"
        );
    }

    #[rstest::rstest]
    #[case::placement_spelling(gpu(0), tensor(Some(Placement::at(MemorySpace::GpuHbm))))]
    #[case::borrow_regions(borrow(gpu(0), None, 1), borrow(gpu(0), None, 9))]
    #[case::source_annotations(gpu(0), tensor(Some(Placement::on(Topology::GPU(Box::new(Expr::Number(NumberExpr::new("0".into(), Some(ElementType::I32), Span { line: 42, column: 7, length: 1, expansion: 0 }))))))))]
    fn equivalent_locations_reuse_a_specialization(#[case] a: Type, #[case] b: Type) {
        let (a, b) = names(a, b);
        assert_eq!(
            a, b,
            "source spelling and local regions must not select another body"
        );
    }

    #[test]
    fn unplaced_scalar_specialization_keeps_its_name() {
        let (name, _) = names(
            Type::Scalar(ElementType::I32),
            Type::Scalar(ElementType::I32),
        );
        assert_eq!(name.as_ref(), "identity$i32");
    }

    #[test]
    fn topology_arguments_keep_device_indices() {
        let (programs, template) = template();
        let env = GlobalAstEnv::build(&programs);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let mut instantiate = |index| {
            checker
                .instantiate_function(
                    &template,
                    &HashMap::new(),
                    &HashMap::from([("P".into(), Topology::gpu(index))]),
                )
                .unwrap()
                .name
        };
        assert_ne!(
            instantiate(0),
            instantiate(1),
            "topology arguments must distinguish devices"
        );
    }

    #[rstest::rstest]
    #[case::type_argument(false)]
    #[case::topology_argument(true)]
    fn unsupported_placement_indices_report_an_error(#[case] topology_argument: bool) {
        let (programs, template) = template();
        let env = GlobalAstEnv::build(&programs);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        let topology = Topology::GPU(Box::new(Expr::FunctionCall(
            crate::syntax::FunctionCallExpr::new("pick".into(), None, vec![], Span::default()),
        )));
        let (mapping, topologies, message) = if topology_argument {
            (
                HashMap::new(),
                HashMap::from([("P".into(), topology)]),
                "the topology index expression is unsupported",
            )
        } else {
            (
                HashMap::from([("T".into(), tensor(Some(Placement::on(topology))))]),
                HashMap::new(),
                "the placement index expression is unsupported",
            )
        };
        let result = checker.instantiate_function(&template, &mapping, &topologies);
        assert_eq!(
            (
                result.is_none(),
                checker
                    .errors
                    .iter()
                    .any(|d| d.to_string().contains(message))
            ),
            (true, true),
            "unsupported indices must decline with a diagnostic"
        );
    }

    #[test]
    fn parse_ty_str_preserves_cast_in_generic_argument() {
        let env = GlobalAstEnv::build(&[]);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let checker = TypeChecker::new(&env, &mut worker);
        let ty = checker.parse_ty_str("N as usize");
        match ty {
            Type::Const(c) => assert!(matches!(*c, Expr::AsCast(_))),
            other => panic!("expected Type::Const(AsCast), got {:?}", other),
        }
    }
}

#[cfg(test)]
mod spawn_pure_freeze_tests {
    use super::*;

    fn parse(src: &str) -> crate::syntax::Program {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        parser.parse().expect("the source must parse")
    }

    /// The driver builds the environment from the imported modules with their bodies and the
    /// entry module with only its signatures, then refills from the entry module alone. The
    /// freeze of what writes only its own frame must keep the imported functions `build`
    /// already proved. Replacing the freeze with the refill dropped them, so a `spawn` loop
    /// that called a pure helper imported from a package was left on one thread.
    #[test]
    fn a_refill_keeps_the_imported_functions_that_build_froze() {
        let package = parse("fn device_exp(x : f32) -> f32 { return x.exp(); }");
        let entry = parse("fn call_it(x : f32) -> f32 { return device_exp(x); }");
        // What the driver hands `build`: imported modules with bodies, then the entry module
        // stripped to its signatures.
        let modules = vec![package, entry.clone_signature()];
        let mut env = GlobalAstEnv::build(&modules);
        assert!(
            env.spawn_pure.contains_key("device_exp"),
            "build must prove the imported helper from the body it was given"
        );

        env.annotate_return_provenances(std::slice::from_ref(&entry));

        assert!(
            env.spawn_pure.contains_key("device_exp"),
            "the refill must not drop a helper imported from a package"
        );
        assert!(
            env.spawn_pure.contains_key("call_it"),
            "the refill must add the entry module's bodies"
        );
    }
}

/// `TypeChecker::type_of_local` in `scopes`.
pub(crate) fn type_of_local_in<'s>(
    scopes: &'s [Rc<HashMap<crate::symbol::Symbol, ScopeVar>>],
    id: &IdentifierExpr,
) -> Option<&'s Type> {
    let Some(l) = id.local else {
        assert_names_no_variable(scopes, id);
        return None;
    };
    scopes.iter().rev().find_map(|s| {
        let v = s.get(&id.name)?;
        v.locals().find(|(local, _)| *local == l).map(|(_, ty)| ty)
    })
}

/// A use with no ID names no variable. The numbering pass gives an ID to each use of a variable,
/// and the checker gives one to each variable that it adds. So a use with no ID is a function or
/// another name that no open scope declares, and a variable of its name here is a bug in the pass
/// that made the use.
pub(crate) fn assert_names_no_variable(
    scopes: &[Rc<HashMap<crate::symbol::Symbol, ScopeVar>>],
    id: &IdentifierExpr,
) {
    assert!(
        !scopes.iter().any(|s| s.contains_key(&id.name)),
        "the use of `{}` has no variable ID, but a variable of that name is in scope",
        id.name
    );
}
