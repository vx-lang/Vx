//===- atomic_contracts.rs - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Atomic contracts: `ensures atomic(t)` on a function and `ensures : [atomic(t)]` on an `mlir!`
// block. Each one says that every access to the elements of the tensor `t` is an atomic
// operation. The race proof of an `across` loop reads the contract in place of the body: two
// atomic accesses never race. `reads_only(t)` says that the code reads `t` and writes none of
// it. The proof reads it as a read of all of `t`.
// docs/discussions/mlir_declared_writes_in_across.md has the design.
//
//===----------------------------------------------------------------------===//

use crate::diagnostic::{DiagnosticCode, SourceSpan};
use crate::syntax::decl::Function;
use crate::syntax::expr::InlineMlirExpr;
use crate::syntax::stmt::Statement;
use crate::syntax::{ElementType, Expr, Span, Type};
use std::collections::{HashMap, HashSet};

/// Whether `e` is a clause about memory access, `atomic(t)`, `reads_only(t)` or
/// `writes_only()`, well formed or not. The prover does not read these.
pub(crate) fn is_access_clause(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall(fc)
        if matches!(fc.name.as_ref(), "atomic" | "reads_only" | "writes_only"))
}

/// Whether the prover reads the clause `e`: one that is not an access clause and uses no borrow
/// function, no pointer function and no `frees`.
pub(crate) fn is_prover_clause(e: &Expr) -> bool {
    !is_access_clause(e)
        && !super::borrow_clauses::mentions_borrow_function(e)
        && super::pointer_clauses::first_pointer_call(e).is_none()
        && super::pointer_clauses::first_frees_call(e).is_none()
}

/// The name of the function `name` in a message. An instance of a generic function is named by
/// its template, which `is_template` knows.
pub(crate) fn shown_function(name: &str, is_template: impl Fn(&str) -> bool) -> &str {
    match name.split_once('$') {
        Some((template, _)) if is_template(template) => template,
        _ => name,
    }
}

/// Whether `e` is a `reads_only` clause, well formed or not.
fn is_reads_only(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall(fc) if fc.name.as_ref() == "reads_only")
}

/// The name in `reads_only(t)`.
fn reads_only_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::FunctionCall(fc) if fc.name.as_ref() == "reads_only" && fc.args.len() == 1 => {
            match &fc.args[0] {
                Expr::Identifier(id) => Some(id.name.as_ref()),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Every function that a checker knows by name: the plain ones, the generic templates, and
/// `instances`, the ones that the checker made so far.
pub(crate) fn known_functions<'f>(
    env: &'f crate::hir::GlobalAstEnv<'f>,
    instances: &'f [(Function, u64)],
) -> impl Iterator<Item = (&'f crate::symbol::Symbol, &'f Function)> {
    let syntax = env.syntax_functions.iter().map(|(n, f)| (n, *f));
    let templates = env.generic_functions.iter().map(|(n, (f, _))| (n, *f));
    let instances = instances.iter().map(|(f, _)| (&f.name, f));
    syntax.chain(templates).chain(instances)
}

/// The parameters with an atomic clause, for each of `functions` that has one. A call to a
/// generic function names the template before its body is checked and the instance after, so
/// both are here.
/// A function that says `writes_only()` or `reads_only(t)` is here too. The proof reads each
/// argument that is not atomic as a read.
pub(crate) fn atomic_contracts_of<'f>(
    functions: impl Iterator<Item = (&'f crate::symbol::Symbol, &'f Function)>,
) -> HashMap<String, Vec<usize>> {
    functions
        .filter_map(|(name, f)| {
            let params = atomic_params(f);
            (!params.is_empty() || writes_nothing(f) || f.ensures.iter().any(is_reads_only))
                .then(|| (name.as_ref().to_string(), params))
        })
        .collect()
}

/// The parameters of `f` that a `reads_only` clause names, by position.
fn reads_only_params(f: &Function) -> Vec<usize> {
    let names: HashSet<&str> = f.ensures.iter().filter_map(reads_only_name).collect();
    f.params
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| names.contains(p.as_ref()))
        .map(|(i, _)| i)
        .collect()
}

/// Whether `ty` is a `&` tensor.
fn shared_tensor(ty: &Type) -> bool {
    matches!(ty, Type::Borrow { inner, is_mut: false, .. } if matches!(inner.as_ref(), Type::Tensor(..)))
}

/// Whether `e` is a `writes_only` clause, with or without arguments.
fn is_writes_only(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall(fc) if fc.name.as_ref() == "writes_only")
}

/// Whether `e` is `writes_only()`: the code writes no memory, as a fence does.
pub(crate) fn is_writes_nothing(e: &Expr) -> bool {
    matches!(e, Expr::FunctionCall(fc) if fc.name.as_ref() == "writes_only" && fc.args.is_empty())
}

/// Whether `f` says `ensures writes_only()`.
pub(crate) fn writes_nothing(f: &Function) -> bool {
    f.ensures.iter().any(is_writes_nothing)
}

/// Whether a parameter of type `ty` can reach memory of the caller: a tensor, a reference, a
/// pointer, or a function or closure that may hold one.
fn reaches_memory(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Tensor(..)
            | Type::Borrow { .. }
            | Type::Pointer(..)
            | Type::Ref(..)
            | Type::Pinned(..)
            | Type::Function(..)
            | Type::Closure(..)
            | Type::GenericInstance(..)
    )
}

/// The tensor that the clause `atomic(t)` names.
fn atomic_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::FunctionCall(fc) if fc.name.as_ref() == "atomic" && fc.args.len() == 1 => {
            match &fc.args[0] {
                Expr::Identifier(id) => Some(id.name.as_ref()),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The parameters of `f` that its clauses name, by position.
pub(crate) fn atomic_params(f: &Function) -> Vec<usize> {
    let names: HashSet<&str> = f.ensures.iter().filter_map(atomic_name).collect();
    f.params
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| names.contains(p.as_ref()))
        .map(|(i, _)| i)
        .collect()
}

/// The names that the clauses of an `mlir!` block name.
pub(crate) fn atomic_inputs(m: &InlineMlirExpr) -> HashSet<&str> {
    m.ensures.iter().filter_map(atomic_name).collect()
}

/// The tensor that an argument passes: `t` or `&t`.
pub(crate) fn passed_tensor(e: &Expr) -> Option<&str> {
    match e {
        Expr::Identifier(id) => Some(id.name.as_ref()),
        Expr::Borrow(b) if !b.is_mut => match &*b.expr {
            Expr::Identifier(id) => Some(id.name.as_ref()),
            _ => None,
        },
        _ => None,
    }
}

/// The tensor that an input of an `mlir!` block passes for a `writes_only` clause: `t`, `&t` or
/// `&mut t`. A tensor that the pass makes is passed `&mut t`, so the block does not move it.
pub(crate) fn written_tensor(e: &Expr) -> Option<&str> {
    match e {
        Expr::Borrow(b) if b.is_mut => match &*b.expr {
            Expr::Identifier(id) => Some(id.name.as_ref()),
            _ => None,
        },
        _ => passed_tensor(e),
    }
}

/// Whether `ty` is a type that an atomic clause can name: a `&` tensor of a type that has
/// atomic operations.
fn atomic_tensor(ty: &Type) -> bool {
    match ty {
        Type::Borrow {
            inner,
            is_mut: false,
            ..
        } => matches!(
            inner.as_ref(),
            Type::Tensor(
                ElementType::I32
                    | ElementType::U32
                    | ElementType::I64
                    | ElementType::U64
                    | ElementType::F32
                    | ElementType::F64,
                ..
            )
        ),
        _ => false,
    }
}

/// The MLIR operations that read or write a memref without an atomic operation.
const PLAIN_ACCESSES: &[&str] = &[
    "memref.load",
    "memref.store",
    "memref.copy",
    "vector.load",
    "vector.store",
    "vector.transfer_read",
    "vector.transfer_write",
];

/// The MLIR operations that write a memref.
const WRITES: &[&str] = &[
    "memref.store",
    "memref.copy",
    "memref.atomic_rmw",
    "memref.generic_atomic_rmw",
    "vector.store",
    "vector.maskedstore",
    "vector.scatter",
    "vector.compressstore",
    "vector.transfer_write",
    "gpu.subgroup_mma_store_matrix",
];

/// The MLIR operations whose result is a view of the memref that they take.
const VIEWS: &[&str] = &[
    "memref.subview",
    "memref.cast",
    "memref.reinterpret_cast",
    "memref.view",
    "memref.collapse_shape",
    "memref.expand_shape",
    "memref.memory_space_cast",
    "memref.transpose",
];

/// `%name` and each view of it that the block makes, such as `%v = memref.subview %name[..]`.
fn views_of(block: &str, name: &str) -> Vec<String> {
    let mut names = vec![name.to_string()];
    for line in block.lines() {
        let Some((result, _)) = line.split_once('=') else {
            continue;
        };
        let result = result.trim();
        if result.starts_with('%')
            && !names.iter().any(|n| n == result)
            && names.iter().any(|n| line_uses(line, VIEWS, n))
        {
            names.push(result.to_string());
        }
    }
    names
}

/// The first line of `block` that uses `%name`, or a view of it, as an operand of one of `ops`.
fn line_using<'b>(block: &'b str, ops: &[&str], name: &str) -> Option<&'b str> {
    let names = views_of(block, name);
    block
        .lines()
        .find(|l| names.iter().any(|n| line_uses(l, ops, n)))
}

/// The tensor and the indices that a `writes_only(t)` or `writes_only(t[i][j])` clause names.
/// No indices for the whole tensor. `None` for another clause.
pub(crate) fn writes_only_target(e: &Expr) -> Option<(&str, Vec<&Expr>)> {
    let Expr::FunctionCall(fc) = e else {
        return None;
    };
    if fc.name.as_ref() != "writes_only" || fc.args.len() != 1 {
        return None;
    }
    let mut indices = Vec::new();
    let mut at = &fc.args[0];
    while let Expr::IndexAccess(ix) = at {
        indices.push(&*ix.index);
        at = &ix.base;
    }
    indices.reverse();
    match at {
        Expr::Identifier(id) => Some((id.name.as_ref(), indices)),
        _ => None,
    }
}

/// Whether a line of MLIR uses `%name` as an operand of one of `ops`.
fn line_uses(line: &str, ops: &[&str], name: &str) -> bool {
    if !ops.iter().any(|op| line.contains(op)) {
        return false;
    }
    let mut rest = line;
    while let Some(at) = rest.find(name) {
        let after = rest[at + name.len()..].chars().next();
        if !after.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            return true;
        }
        rest = &rest[at + name.len()..];
    }
    false
}

impl crate::hir::TypeChecker<'_> {
    fn atomic_error(&mut self, message: String, at: Span) {
        let span = (at != Span::default()).then(|| SourceSpan::from_ast_span(&at));
        self.errors
            .error_with_code(DiagnosticCode::E8007, message, span);
    }

    /// E8007 for the atomic clauses of `f`: each one names a `&` tensor parameter, and the body
    /// uses that tensor only in atomic operations and size queries (`t.len()`, `t.extent(i)`). An
    /// atomic operation is an `mlir!` block whose clauses name the tensor, or a call whose callee
    /// has a clause for that argument.
    pub(crate) fn check_atomic_contract(&mut self, f: &Function) {
        if self.speculating || !f.ensures.iter().any(is_access_clause) {
            return;
        }
        let shown = shown_function(&f.name, |t| self.env.generic_functions.contains_key(t));
        for clause in f.ensures.iter().filter(|e| is_writes_only(e)) {
            if !is_writes_nothing(clause) {
                self.atomic_error(
                    format!(
                        "`writes_only` takes no arguments here: `writes_only()` says that \
                         `{shown}` writes no memory"
                    ),
                    clause.span(),
                );
            }
        }
        self.check_reads_only_contract(f, shown);
        self.check_unnamed_tensors(f, shown);
        let clauses: Vec<&Expr> = f
            .ensures
            .iter()
            .filter(|e| is_access_clause(e) && !is_writes_only(e) && !is_reads_only(e))
            .collect();
        if clauses.is_empty() {
            return;
        }
        let mut names = HashSet::new();
        for clause in clauses {
            let Some(name) = atomic_name(clause) else {
                self.atomic_error(
                    format!(
                        "`atomic` takes one parameter of `{}`: the tensor whose elements it \
                         changes only with atomic operations",
                        shown
                    ),
                    clause.span(),
                );
                continue;
            };
            match f.params.iter().find(|(p, _)| p.as_ref() == name) {
                None => self.atomic_error(
                    format!("`atomic({name})` names no parameter of `{shown}`"),
                    clause.span(),
                ),
                Some((_, ty)) if !atomic_tensor(ty) => self.atomic_error(
                    format!(
                        "`atomic({name})` must name a `&` tensor of `i32`, `u32`, `i64`, `u64`, \
                         `f32` or `f64`, but `{name}` is `{ty}`"
                    ),
                    clause.span(),
                ),
                Some(_) => {
                    names.insert(name.to_string());
                }
            }
        }
        if names.is_empty() {
            return;
        }
        let contracts = self.atomic_contracts();
        for (name, at) in non_atomic_uses(&f.body, &names, &contracts) {
            self.atomic_error(
                format!(
                    "`{}` says `atomic({name})`, so it may use `{name}` only in an atomic \
                     operation: an `mlir!` block with `ensures : [atomic({name})]`, or a call to a \
                     function that says `atomic` for that argument. It may also ask for the size \
                     of `{name}`",
                    shown
                ),
                at,
            );
        }
    }

    /// E8007 for the clauses of an `mlir!` block. Each one names an input that is a tensor. The
    /// block reads and writes that tensor only with atomic operations, and it writes no other
    /// tensor input.
    pub(crate) fn check_atomic_block(&mut self, m: &InlineMlirExpr) {
        if m.ensures.is_empty() || self.speculating {
            return;
        }
        let mut named = HashSet::new();
        let mut read_only = HashSet::new();
        for clause in &m.ensures {
            if is_reads_only(clause) {
                let input = reads_only_name(clause).and_then(|name| {
                    m.inputs
                        .iter()
                        .find(|(_, e, ty)| {
                            passed_tensor(e) == Some(name) && ty.starts_with("memref")
                        })
                        .map(|(sym, _, _)| (name, sym.as_ref().to_string()))
                });
                let Some((name, sym)) = input else {
                    self.atomic_error(
                        "a `reads_only` clause of an `mlir!` block names one of its inputs, a \
                         tensor passed by name, such as `reads_only(t)` for \
                         `%t = t : memref<?xi32>`"
                            .to_string(),
                        clause.span(),
                    );
                    continue;
                };
                if let Some(line) = line_using(&m.block_str, WRITES, &sym) {
                    self.atomic_error(
                        format!(
                            "the block says `reads_only({name})`, but `{}` writes `{sym}`",
                            line.trim()
                        ),
                        m.span,
                    );
                }
                read_only.insert(sym);
                continue;
            }
            if let Some((name, _)) = writes_only_target(clause) {
                let input = m
                    .inputs
                    .iter()
                    .find(|(_, e, ty)| written_tensor(e) == Some(name) && ty.starts_with("memref"));
                match input {
                    Some((sym, _, _)) => {
                        named.insert(sym.as_ref().to_string());
                    }
                    None => self.atomic_error(
                        "a `writes_only` clause of an `mlir!` block names one of its inputs, a \
                         tensor passed by name, such as `writes_only(t)` or `writes_only(t[i])` \
                         for `%t = t : memref<?xi32>`"
                            .to_string(),
                        clause.span(),
                    ),
                }
                continue;
            }
            if is_writes_only(clause) {
                let memory = m
                    .inputs
                    .iter()
                    .find(|(_, _, ty)| ty.starts_with("memref") || ty.contains("!llvm.ptr"));
                if !is_writes_nothing(clause) {
                    self.atomic_error(
                        "`writes_only` takes `()`, a tensor input `t`, or its elements \
                         `t[i][j]`"
                            .to_string(),
                        clause.span(),
                    );
                } else if let Some((sym, _, ty)) = memory {
                    self.atomic_error(
                        format!(
                            "a block that says `writes_only()` may take no memref or pointer \
                             input, but `{sym}` is `{ty}`"
                        ),
                        m.span,
                    );
                }
                continue;
            }
            let input = atomic_name(clause).and_then(|name| {
                m.inputs
                    .iter()
                    .find(|(_, e, ty)| passed_tensor(e) == Some(name) && ty.starts_with("memref"))
                    .map(|(sym, _, _)| (name, sym.as_ref().to_string()))
            });
            match input {
                Some((name, sym)) => {
                    named.insert(sym.clone());
                    if let Some(line) = line_using(&m.block_str, PLAIN_ACCESSES, &sym) {
                        self.atomic_error(
                            format!(
                                "the block says `atomic({name})`, but `{}` reads or writes `{sym}` \
                                 without an atomic operation",
                                line.trim()
                            ),
                            m.span,
                        );
                    }
                }
                None => self.atomic_error(
                    "an `atomic` clause of an `mlir!` block names one of its inputs, a tensor \
                     passed by name, such as `atomic(t)` for `%t = t : memref<?xi32>`"
                        .to_string(),
                    clause.span(),
                ),
            }
        }
        for (sym, _, ty) in &m.inputs {
            let sym = sym.as_ref();
            if !ty.starts_with("memref") || named.contains(sym) || read_only.contains(sym) {
                continue;
            }
            if let Some(line) = line_using(&m.block_str, WRITES, sym) {
                self.atomic_error(
                    format!(
                        "`{}` writes `{sym}`, which the clauses of the block do not name",
                        line.trim()
                    ),
                    m.span,
                );
            }
        }
    }

    /// The parameters with an atomic clause, for each function that has one. See
    /// `atomic_contracts_of`.
    pub(crate) fn atomic_contracts(&self) -> HashMap<String, Vec<usize>> {
        atomic_contracts_of(self.known_functions())
    }

    /// The declared effects of the visible functions.
    pub(crate) fn call_effects(&self) -> super::call_effects::CallEffects {
        super::call_effects::CallEffects::from_functions(self.known_functions())
    }

    /// Methods are resolved to ordinary calls before this local body check.
    pub(crate) fn check_no_write_contract(&mut self, f: &Function) {
        let shown = self
            .mono
            .method_display_names
            .get(&f.name)
            .cloned()
            .unwrap_or_else(|| {
                shown_function(&f.name, |t| self.env.generic_functions.contains_key(t)).to_string()
            });
        for clause in f.ensures.iter().filter(|e| is_writes_nothing(e)) {
            self.check_writes_nothing(f, &shown, clause.span());
        }
    }

    /// The parameters that the function `name` names in an `atomic` clause. A function that the
    /// checker does not know names none.
    pub(crate) fn atomic_params_of(&self, name: &str) -> Vec<usize> {
        if let Some(f) = self.env.syntax_functions.get(name) {
            return atomic_params(f);
        }
        if let Some((f, _)) = self.env.generic_functions.get(name) {
            return atomic_params(f);
        }
        // Only the name of an instance of a generic function has a `$`.
        if !name.contains('$') {
            return Vec::new();
        }
        self.mono
            .functions
            .iter()
            .find(|(f, _)| f.name.as_ref() == name)
            .map_or_else(Vec::new, |(f, _)| atomic_params(f))
    }

    /// E8021 for each `&` tensor parameter that the body of `f` changes with an atomic
    /// operation, when `f` has no `atomic` clause for it. A task sees what a call does to a
    /// tensor only in the signature of the function, so the signature must say it.
    pub(crate) fn check_atomic_clause_needed(&mut self, f: &Function) {
        if self.speculating {
            return;
        }
        let named: HashSet<&str> = f.ensures.iter().filter_map(atomic_name).collect();
        let names: HashSet<String> = f
            .params
            .iter()
            .filter(|(p, ty)| shared_tensor(ty) && !named.contains(p.as_ref()))
            .map(|(p, _)| p.to_string())
            .collect();
        if names.is_empty() {
            return;
        }
        let uses = atomic_uses(&f.body, &names, &|name| self.atomic_params_of(name));
        let shown = shown_function(&f.name, |t| self.env.generic_functions.contains_key(t));
        let mut reported = HashSet::new();
        for (name, at) in uses {
            if !reported.insert(name.clone()) {
                continue;
            }
            let message = format!(
                "`{shown}` changes `{name}` with an atomic operation, but its signature does not \
                 say so. Add `ensures atomic({name})` to `{shown}`. A task reads that clause to \
                 see that a call changes `{name}`, and then `{shown}` may use `{name}` only in \
                 atomic operations"
            );
            let span = (at != Span::default()).then(|| SourceSpan::from_ast_span(&at));
            self.errors
                .error_with_code(DiagnosticCode::E8021, message, span);
        }
    }

    /// Every function the checker knows by name. See the free function `known_functions`.
    fn known_functions(&self) -> impl Iterator<Item = (&crate::symbol::Symbol, &Function)> {
        known_functions(self.env, &self.mono.functions)
    }

    /// E8007 for the `reads_only` clauses of `f`. Each one names a `&` tensor parameter. The
    /// body only reads an element or a field of it, asks for its size, or passes it to an
    /// `mlir!` block or a function that says `reads_only` for it.
    fn check_reads_only_contract(&mut self, f: &Function, shown: &str) {
        let mut names = HashSet::new();
        for clause in f.ensures.iter().filter(|e| is_reads_only(e)) {
            let Some(name) = reads_only_name(clause) else {
                self.atomic_error(
                    format!(
                        "`reads_only` takes one parameter of `{shown}`: a tensor that it reads \
                         and does not write"
                    ),
                    clause.span(),
                );
                continue;
            };
            match f.params.iter().find(|(p, _)| p.as_ref() == name) {
                None => self.atomic_error(
                    format!("`reads_only({name})` names no parameter of `{shown}`"),
                    clause.span(),
                ),
                Some((_, ty)) if !shared_tensor(ty) => self.atomic_error(
                    format!("`reads_only({name})` must name a `&` tensor, but `{name}` is `{ty}`"),
                    clause.span(),
                ),
                Some(_) => {
                    names.insert(name.to_string());
                }
            }
        }
        if names.is_empty() {
            return;
        }
        for (name, at) in self.uses_that_may_write(f, &names) {
            self.atomic_error(
                format!(
                    "`{shown}` says `reads_only({name})`, so it may only read an element or a \
                     field of `{name}`, or pass it to an `mlir!` block with \
                     `ensures : [reads_only({name})]`, or to a function that says `reads_only` \
                     for that argument"
                ),
                at,
            );
        }
    }

    /// E8007 for a function with access clauses that may write a `&` tensor parameter that no
    /// clause names. The race proof reads such an argument as a read, so the body may only
    /// read it, as for `reads_only`.
    fn check_unnamed_tensors(&mut self, f: &Function, shown: &str) {
        let named: HashSet<&str> = f
            .ensures
            .iter()
            .filter_map(|e| atomic_name(e).or_else(|| reads_only_name(e)))
            .collect();
        let names: HashSet<String> = f
            .params
            .iter()
            .filter(|(p, ty)| shared_tensor(ty) && !named.contains(p.as_ref()))
            .map(|(p, _)| p.as_ref().to_string())
            .collect();
        if names.is_empty() {
            return;
        }
        for (name, at) in self.uses_that_may_write(f, &names) {
            self.atomic_error(
                format!(
                    "no clause of `{shown}` names `{name}`, so it may only read an element or a \
                     field of `{name}`, or pass it to an `mlir!` block with \
                     `ensures : [reads_only({name})]`, or to a function that says `reads_only` \
                     for that argument"
                ),
                at,
            );
        }
    }

    /// Each use of a name in `names` in the body of `f` that may write it. A use that only
    /// reads is an element or a field of it, its length, or an argument of an `mlir!` block or
    /// a function that says `reads_only` for it.
    fn uses_that_may_write(&self, f: &Function, names: &HashSet<String>) -> Vec<(String, Span)> {
        let readers: HashMap<String, Vec<usize>> = self
            .known_functions()
            .map(|(n, g)| (n.as_ref().to_string(), reads_only_params(g)))
            .filter(|(_, params)| !params.is_empty())
            .collect();
        // The identifiers in a place that only reads, by address in the tree.
        let mut reads: HashSet<*const Expr> = HashSet::new();
        let mark = |e: &Expr, reads: &mut HashSet<*const Expr>| match e {
            Expr::Identifier(_) => {
                reads.insert(e as *const Expr);
            }
            Expr::Borrow(b) if !b.is_mut => {
                reads.insert(&*b.expr as *const Expr);
            }
            _ => {}
        };
        crate::syntax::visit_exprs(&f.body, &mut |e| match e {
            Expr::IndexAccess(a) => mark(&a.base, &mut reads),
            Expr::MemberAccess(a) => mark(&a.base, &mut reads),
            Expr::MethodCall(c) if matches!(c.method_name.as_ref(), "len" | "extent") => {
                mark(&c.base, &mut reads)
            }
            Expr::InlineMlir(m) => {
                let clauses: HashSet<&str> = m.ensures.iter().filter_map(reads_only_name).collect();
                for (_, input, _) in &m.inputs {
                    if passed_tensor(input).is_some_and(|n| clauses.contains(n)) {
                        mark(input, &mut reads);
                    }
                }
            }
            Expr::FunctionCall(fc) => {
                if let Some(params) = readers.get(fc.name.as_ref()) {
                    for &i in params {
                        if let Some(arg) = fc.args.get(i) {
                            mark(arg, &mut reads);
                        }
                    }
                }
            }
            _ => {}
        });
        let mut bad = Vec::new();
        crate::syntax::visit_exprs(&f.body, &mut |e| {
            if let Expr::Identifier(id) = e {
                if names.contains(id.name.as_ref()) && !reads.contains(&(e as *const Expr)) {
                    bad.push((id.name.as_ref().to_string(), id.span));
                }
            }
        });
        bad
    }

    /// E8007 for a function `f` that says `writes_only()`. It takes nothing that reaches the
    /// caller's memory, each `mlir!` block in it that can reach memory, or that sits inside
    /// `unsafe { }`, says `writes_only()`, and each call in it is to a function that says it too.
    /// With no globals in the language, it then writes no memory that another pass can see.
    fn check_writes_nothing(&mut self, f: &Function, shown: &str, at: Span) {
        for (p, ty) in f.params.iter().filter(|(_, ty)| reaches_memory(ty)) {
            self.atomic_error(
                format!(
                    "`{shown}` says `writes_only()`, so it may take no tensor, reference or \
                     pointer, but `{p}` is `{ty}`"
                ),
                at,
            );
        }
        let effects = self.call_effects();
        let decls = &self.env.decls;
        let mut bad: Vec<(String, Span)> = Vec::new();
        let inside_unsafe = crate::hir::purity::mlir_blocks_inside_unsafe(&f.body);
        if crate::hir::purity::has_a_drop_impl(&f.return_type, decls) {
            bad.push((
                format!(
                    "`{shown}` says `writes_only()`, but it returns `{}`, whose type has a \
                     `Drop` impl: dropping the value runs code the contract cannot see",
                    f.return_type
                ),
                at,
            ));
        }
        crate::syntax::visit_exprs(&f.body, &mut |e| match e {
            // A block that returns a value with a `Drop` impl, or a literal of one, is a
            // temporary whose drop runs code this contract cannot see. Its type is checked by
            // the same rule the body-purity walk uses.
            Expr::InlineMlir(m) if crate::hir::purity::mlir_returns_a_dropped_value(m, decls) => {
                bad.push((
                    format!(
                        "`{shown}` says `writes_only()`, but this `mlir!` block returns a value \
                         whose type has a `Drop` impl: dropping it runs code the contract cannot \
                         see"
                    ),
                    m.span,
                ))
            }
            // A block that takes a tensor, pointer or reference, names a clobber, or yields a
            // value that reaches memory can write what the caller sees. One inside `unsafe { }`
            // can too: the compiler does not check the operations it names. Any of them must say
            // it writes nothing, and the message names which of these this block is. A checked
            // block that takes none can only compute values (the program has no globals) and
            // needs no clause: the same rule the body-purity walk applies.
            Expr::InlineMlir(m) if !m.ensures.iter().any(is_writes_nothing) => {
                if let Some(reason) = crate::hir::purity::mlir_reason_for_the_clause(
                    m,
                    decls,
                    inside_unsafe.contains(&(m as *const _)),
                ) {
                    bad.push((
                        format!(
                            "`{shown}` says `writes_only()`, but this `mlir!` block {reason}, so \
                             it must say `ensures : [writes_only()]`"
                        ),
                        m.span,
                    ))
                }
            }
            Expr::StructInit(_) | Expr::EnumVariant(_)
                if crate::hir::purity::builds_a_dropped_value(e, decls) =>
            {
                bad.push((
                    format!(
                        "`{shown}` says `writes_only()`, but it builds a value whose type has a \
                         `Drop` impl: dropping it runs code the contract cannot see"
                    ),
                    e.span(),
                ))
            }
            // A callee that says `writes_only()`, or one the checker proved writes only its own
            // frame, writes no memory that another pass can see.
            Expr::FunctionCall(fc)
                if effects.for_callee(&fc.name).may_write_memory
                    && !self.spawn_pure_before_checking(&fc.name) =>
            {
                bad.push((
                    format!(
                        "`{shown}` says `writes_only()`, so it may call only a function that says \
                         it too or that the compiler has shown writes only its own variables, \
                         but `{}` is neither",
                        self.mono
                            .method_display_names
                            .get(&fc.name)
                            .map(String::as_str)
                            .unwrap_or(&fc.name)
                    ),
                    fc.span,
                ))
            }
            Expr::MethodCall(mc) => bad.push((
                format!(
                    "`{shown}` says `writes_only()`, but the checker cannot establish that \
                     this method writes no memory"
                ),
                mc.span,
            )),
            _ => {}
        });
        for (message, span) in bad {
            self.atomic_error(message, span);
        }
    }
}

/// The identifiers that an atomic operation in `body` passes, by address in the tree: an
/// `mlir!` input that a clause of its block names, or an argument that the called function's
/// `atomic` clause names. `atomic_params` gives the parameters that a called function names.
fn atomic_operands(
    body: &[Statement],
    atomic_params: &dyn Fn(&str) -> Vec<usize>,
) -> HashSet<*const Expr> {
    let mut atomic: HashSet<*const Expr> = HashSet::new();
    let mark = |e: &Expr, atomic: &mut HashSet<*const Expr>| match e {
        Expr::Identifier(_) => {
            atomic.insert(e as *const Expr);
        }
        Expr::Borrow(b) => {
            atomic.insert(&*b.expr as *const Expr);
        }
        _ => {}
    };
    crate::syntax::visit_exprs(body, &mut |e| match e {
        Expr::InlineMlir(m) => {
            let clauses = atomic_inputs(m);
            for (_, input, _) in &m.inputs {
                if passed_tensor(input).is_some_and(|n| clauses.contains(n)) {
                    mark(input, &mut atomic);
                }
            }
        }
        Expr::FunctionCall(fc) => {
            for i in atomic_params(fc.name.as_ref()) {
                if let Some(arg) = fc.args.get(i).filter(|a| passed_tensor(a).is_some()) {
                    mark(arg, &mut atomic);
                }
            }
        }
        _ => {}
    });
    atomic
}

/// The tensors whose size `body` asks for, `t.len()` or `t.extent(i)`, by address in the tree.
/// A size query reads no element.
fn size_queries(body: &[Statement]) -> HashSet<*const Expr> {
    let mut queries = HashSet::new();
    crate::syntax::visit_exprs(body, &mut |e| {
        if let Expr::MethodCall(mc) = e {
            if matches!(mc.method_name.as_ref(), "len" | "extent")
                && matches!(*mc.base, Expr::Identifier(_))
            {
                queries.insert(&*mc.base as *const Expr);
            }
        }
    });
    queries
}

/// Each use of a name in `names` that is not an atomic operation or a size query, with where it
/// is.
fn non_atomic_uses(
    body: &[Statement],
    names: &HashSet<String>,
    contracts: &HashMap<String, Vec<usize>>,
) -> Vec<(String, Span)> {
    let mut atomic = atomic_operands(body, &|name| {
        contracts.get(name).cloned().unwrap_or_default()
    });
    atomic.extend(size_queries(body));
    let mut uses = Vec::new();
    crate::syntax::visit_exprs(body, &mut |e| {
        if let Expr::Identifier(id) = e {
            if names.contains(id.name.as_ref()) && !atomic.contains(&(e as *const Expr)) {
                uses.push((id.name.as_ref().to_string(), id.span));
            }
        }
    });
    uses
}

/// Each use of a name in `names` that is an atomic operation, with where it is.
fn atomic_uses(
    body: &[Statement],
    names: &HashSet<String>,
    atomic_params: &dyn Fn(&str) -> Vec<usize>,
) -> Vec<(String, Span)> {
    let atomic = atomic_operands(body, atomic_params);
    let mut uses = Vec::new();
    crate::syntax::visit_exprs(body, &mut |e| {
        if let Expr::Identifier(id) = e {
            if names.contains(id.name.as_ref()) && atomic.contains(&(e as *const Expr)) {
                uses.push((id.name.as_ref().to_string(), id.span));
            }
        }
    });
    uses
}
