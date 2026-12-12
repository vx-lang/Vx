//===- invariant_proofs.rs - Vx Compiler ---------------------------------------===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! The proofs of a type invariant in the file that declares the type, as section 4 of
//! `docs/discussions/type_invariants.md` describes. A function of the file assumes the invariant
//! when its body starts and after a call, and gives it back at each `return`. Only the clauses
//! that the prover models take part. A pointer clause, such as `valid(data, capacity)`, stays
//! trusted.

use super::super::*;
use crate::syntax::{MemberAccessExpr, StructDecl};

/// A value that a function must give back with its invariant: the name of its type, the place
/// that holds it, such as `self` or `self.vec`, and the clauses about that place.
#[derive(Clone)]
pub(crate) struct InvariantGoal {
    type_name: String,
    place: Expr,
    clauses: Vec<Clause>,
}

/// A clause of an invariant about one place, and the clause as the type declares it, for a
/// message.
type Clause = (Expr, String);

/// What `start_invariant_proofs` replaced, for `end_invariant_proofs`: the goals of the function
/// that called this one, and whether it has `without invariant`.
pub(crate) struct OuterInvariantProofs(Vec<InvariantGoal>, bool);

/// The deepest field that the search for values of a type with an invariant reads.
const MAX_FIELD_DEPTH: usize = 4;

impl<'a> TypeChecker<'a> {
    /// The struct with an invariant that `ty` names, also through a reference, when this file
    /// declares it.
    fn invariant_type_of_this_module(&self, ty: &Type) -> Option<&'a StructDecl> {
        if !self.invariants_matter_here() {
            return None;
        }
        let ty = match ty {
            Type::Borrow { inner, .. } | Type::Ref(inner, _) => inner,
            ty => ty,
        };
        let name = match ty {
            Type::Struct(name, _) => name,
            Type::GenericInstance(base, _) => match &**base {
                Type::Struct(name, _) => name,
                _ => return None,
            },
            _ => return None,
        };
        let decl = self.env.structs.get(name).copied()?;
        // A check that does not know the file of the code proves nothing.
        let here = decl.place.file.is_some() && decl.place.file == self.errors.file;
        (!decl.invariants.is_empty() && here).then_some(decl)
    }

    /// The clauses of the invariant of `decl` that the prover models, about the value at
    /// `place`. The parser writes each field `len` of an invariant as `self.len`.
    fn modelled_invariant_clauses(decl: &StructDecl, place: &Expr) -> Vec<Clause> {
        let names = std::collections::HashMap::from([("self".into(), place.clone())]);
        decl.invariants
            .iter()
            .filter(|clause| Self::is_a_clause_to_prove(clause))
            .map(|clause| {
                let declared = crate::hir::prover::to_source(clause).unwrap_or_default();
                let declared = declared.replace("self.", "");
                (
                    crate::hir::prover::substitute_names(clause, &names),
                    declared,
                )
            })
            .collect()
    }

    /// Whether the prover proves `clause`. A capability type has only `invariant true`, which
    /// needs no proof.
    fn is_a_clause_to_prove(clause: &Expr) -> bool {
        !is_true(clause) && is_a_proved_clause(clause)
    }

    /// Whether the function that the checker checks can have an invariant to prove: its file
    /// declares a type with an invariant, and the file is not one of `core` and `std`, or the
    /// compile proves their invariants too. Each program that uses `Vec` would prove the
    /// invariants of `core` and `std` again. Most files declare no such type, so the search for
    /// values of such a type ends here.
    fn invariants_matter_here(&self) -> bool {
        let Some(file) = self.errors.file.as_ref() else {
            return false;
        };
        self.env.files_with_invariants.contains(file)
            && (self.prove_library_invariants || !self.env.library_files.contains(file))
    }

    /// Each place at or under `place`, of type `ty`, that holds a value of a type with an
    /// invariant of this file. `changes` says whether the function can change the value there,
    /// which it cannot through a `&`. A raw pointer ends the search, because a read through it
    /// needs `unsafe`.
    fn invariant_places(
        &self,
        place: Expr,
        ty: &Type,
        changes: bool,
        depth: usize,
        out: &mut Vec<(Expr, &'a StructDecl, bool)>,
    ) {
        if depth == 0 && !self.invariants_matter_here() {
            return;
        }
        // Through each reference, as `&&VecMap` for a method called through a reference.
        let (mut ty, mut changes) = (ty, changes);
        loop {
            match ty {
                Type::Borrow { inner, is_mut, .. } => {
                    (ty, changes) = (&**inner, changes && *is_mut)
                }
                Type::Ref(inner, _) => (ty, changes) = (&**inner, false),
                _ => break,
            }
        }
        let (name, args) = match ty {
            Type::Struct(name, _) => (name.clone(), Vec::new()),
            Type::GenericInstance(base, args) => match &**base {
                Type::Struct(name, _) => (name.clone(), args.clone()),
                _ => return,
            },
            _ => return,
        };
        let Some(decl) = self.env.structs.get(&name).copied() else {
            return;
        };
        if let Some(decl) = self.invariant_type_of_this_module(ty) {
            out.push((place.clone(), decl, changes));
        }
        if depth == MAX_FIELD_DEPTH {
            return;
        }
        for (field, _) in &decl.fields {
            let Some(field_ty) = self.struct_field_type(&name, &args, field) else {
                continue;
            };
            let member = Expr::MemberAccess(MemberAccessExpr::new(
                Box::new(place.clone()),
                field.clone(),
                Span::default(),
            ));
            self.invariant_places(member, &field_ty, changes, depth + 1, out);
        }
    }

    /// Whether the proofs of invariants can run. When no solver can start, they cannot, and the
    /// compiler records the type, for one warning at the end of the compile. The facts of an
    /// invariant count also while the checker only speculates, because the body of a generic
    /// instance can start in a probe and go on for real. Only an error waits for a real check.
    fn invariant_proofs_run(&mut self, decl: &StructDecl) -> bool {
        if !has_a_clause_to_prove(decl) {
            return false;
        }
        let found = *self
            .solver_found
            .get_or_insert_with(crate::hir::solver::solver_found);
        if !found {
            self.invariants_not_proved.insert(decl.name.to_string());
        }
        found
    }

    /// At the start of the body of `func`: the facts of the invariant for each value that a
    /// parameter holds, and the values that the function must give back. A function with
    /// `without invariant` gets neither. Returns the state of the function that called this one,
    /// for `end_invariant_proofs`.
    pub(crate) fn start_invariant_proofs(&mut self, func: &Function) -> OuterInvariantProofs {
        let outer_without = std::mem::replace(&mut self.without_invariant, func.without_invariant);
        if func.without_invariant {
            let goals = std::mem::take(&mut self.invariant_goals);
            return OuterInvariantProofs(goals, outer_without);
        }
        let mut places = Vec::new();
        for (name, ty) in &func.params {
            let root = Expr::Identifier(IdentifierExpr {
                name: name.clone(),
                span: Span::default(),
            });
            // Only a value behind a `&mut` parameter comes back to the caller.
            let comes_back = matches!(ty, Type::Borrow { is_mut: true, .. });
            self.invariant_places(root, ty, comes_back, 0, &mut places);
        }
        let mut goals = Vec::new();
        for (place, decl, comes_back) in places {
            if !self.invariant_proofs_run(decl) {
                continue;
            }
            let clauses = Self::modelled_invariant_clauses(decl, &place);
            self.consteval
                .add_facts(clauses.iter().map(|(c, _)| c.clone()));
            if comes_back {
                goals.push(InvariantGoal {
                    type_name: decl.name.to_string(),
                    place,
                    clauses,
                });
            }
        }
        let goals = std::mem::replace(&mut self.invariant_goals, goals);
        OuterInvariantProofs(goals, outer_without)
    }

    /// At the end of the body: the state of the function that called this one comes back.
    pub(crate) fn end_invariant_proofs(&mut self, outer: OuterInvariantProofs) {
        self.invariant_goals = outer.0;
        self.without_invariant = outer.1;
    }

    /// The declaration of the function `name` that a call reaches, as `check_call_requires`
    /// finds it.
    fn callee_declaration(&self, name: &str) -> Option<&Function> {
        self.env.syntax_functions.get(name).copied().or_else(|| {
            self.mono
                .functions
                .iter()
                .find(|(f, _)| f.name.as_ref() == name)
                .map(|(f, _)| f)
        })
    }

    /// Whether the checked call `call` reaches a function with `without invariant`, which does
    /// not give the invariant back.
    pub(crate) fn calls_a_function_without_invariant(&self, call: &Expr) -> bool {
        let Expr::FunctionCall(fc) = crate::syntax::bare_unsafe_value(call) else {
            return false;
        };
        self.callee_declaration(fc.name.as_ref())
            .is_some_and(|f| f.without_invariant)
    }

    /// Whether this file has a function with `without invariant`. A loop in such a file keeps
    /// no invariant, because the loop rule runs before the checker knows what each call of the
    /// body reaches.
    pub(crate) fn file_has_a_function_without_invariant(&self) -> bool {
        let here = &self.errors.file;
        here.is_some()
            && self
                .env
                .syntax_functions
                .values()
                .any(|f| f.without_invariant && f.file == *here)
    }

    /// Before a call of `callee`, which an error calls `shown`: the invariant of each value of
    /// a type of this file that an argument holds. The callee assumes it when its body starts.
    /// E8019 for a call of a function with `without invariant` from another file.
    pub(crate) fn prove_invariants_before_a_call(
        &mut self,
        callee: &str,
        shown: &str,
        args: &[Expr],
        span: &Span,
    ) {
        if self.speculating {
            return;
        }
        let Some((without, file)) = self
            .callee_declaration(callee)
            .map(|f| (f.without_invariant, f.file.clone()))
        else {
            return;
        };
        if without {
            if file.is_some() && file != self.errors.file {
                let file = file.map(|f| f.to_string()).unwrap_or_default();
                let file = std::path::Path::new(&file)
                    .file_name()
                    .map_or(file.clone(), |n| n.to_string_lossy().into_owned());
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E8019,
                    format!(
                        "`{shown}` has `without invariant`, so only code in `{file}` can call \
                         `{shown}`"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            return;
        }
        for arg in args {
            let place = crate::hir::prover::without_borrow(arg);
            if !matches!(place, Expr::Identifier(_) | Expr::MemberAccess(_)) {
                continue;
            }
            let ty = self.check_expr_type_probe(place);
            let mut places = Vec::new();
            self.invariant_places(place.clone(), &ty, true, 0, &mut places);
            for (place, decl, _) in places {
                if !self.invariant_proofs_run(decl) {
                    continue;
                }
                let clauses = Self::modelled_invariant_clauses(decl, &place);
                let name = decl.name.to_string();
                let place = crate::hir::prover::to_source(&place).unwrap_or_default();
                let subject = format!("for `{place}` before this call to `{shown}`");
                self.prove_invariant_clauses(&name, &subject, &clauses, span);
            }
        }
    }

    /// The facts of the invariant for each value that the variable `name` holds. The checker
    /// adds them after a call that can change the variable, and for the result of a call, because
    /// each function of the file gives the invariant back.
    pub(crate) fn assume_invariants_of(&mut self, name: &str) {
        let Some(ty) = self.lookup(name).map(|(t, _)| t.clone()) else {
            return;
        };
        let root = Expr::Identifier(IdentifierExpr {
            name: name.into(),
            span: Span::default(),
        });
        let mut places = Vec::new();
        self.invariant_places(root, &ty, true, 0, &mut places);
        for (place, decl, _) in places {
            if self.invariant_proofs_run(decl) {
                let clauses = Self::modelled_invariant_clauses(decl, &place);
                self.consteval
                    .add_facts(clauses.into_iter().map(|(c, _)| c));
            }
        }
    }

    /// The facts of the invariant for each field of the struct literal `value` at `place`, of
    /// type `ty`, whose value is a call: the callee gives the invariant back.
    pub(crate) fn assume_invariants_of_calls_in_a_literal(
        &mut self,
        place: &Expr,
        ty: &Type,
        value: &Expr,
    ) {
        let Expr::StructInit(si) = value else {
            return;
        };
        let (name, args) = match ty {
            Type::Struct(n, _) => (n.clone(), Vec::new()),
            Type::GenericInstance(b, a) => match &**b {
                Type::Struct(n, _) => (n.clone(), a.clone()),
                _ => return,
            },
            _ => return,
        };
        for (field, e) in &si.fields {
            let Some(field_ty) = self.struct_field_type(&name, &args, field) else {
                continue;
            };
            let member = Expr::MemberAccess(MemberAccessExpr::new(
                Box::new(place.clone()),
                field.clone(),
                Span::default(),
            ));
            let e = crate::syntax::bare_unsafe_value(e);
            if matches!(e, Expr::StructInit(_)) {
                self.assume_invariants_of_calls_in_a_literal(&member, &field_ty, e);
            } else if matches!(e, Expr::FunctionCall(_) | Expr::MethodCall(_))
                && !self.calls_a_function_without_invariant(e)
            {
                let mut places = Vec::new();
                self.invariant_places(member, &field_ty, true, 0, &mut places);
                for (place, decl, _) in places {
                    if self.invariant_proofs_run(decl) {
                        let clauses = Self::modelled_invariant_clauses(decl, &place);
                        self.consteval
                            .add_facts(clauses.into_iter().map(|(c, _)| c));
                    }
                }
            }
        }
    }

    /// Whether the invariant of each value that `name` holds can be proved now.
    pub(crate) fn invariants_of_hold(&mut self, name: &str) -> bool {
        let Some(ty) = self.lookup(name).map(|(t, _)| t.clone()) else {
            return false;
        };
        let root = Expr::Identifier(IdentifierExpr {
            name: name.into(),
            span: Span::default(),
        });
        let mut places = Vec::new();
        self.invariant_places(root, &ty, true, 0, &mut places);
        if places.is_empty()
            || !places
                .iter()
                .all(|(_, decl, _)| self.invariant_proofs_run(decl))
        {
            return false;
        }
        let clauses: Vec<Clause> = places
            .iter()
            .flat_map(|(place, decl, _)| Self::modelled_invariant_clauses(decl, place))
            .collect();
        clauses.iter().all(|(c, _)| self.prove_expr(c))
    }

    /// E8018 for each clause of the invariant of `type_name` that the facts do not prove.
    /// `subject` says for what and where, as in "for `self` at this `return`".
    fn prove_invariant_clauses(
        &mut self,
        type_name: &str,
        subject: &str,
        clauses: &[Clause],
        span: &Span,
    ) {
        if self.speculating {
            return;
        }
        for (clause, text) in clauses {
            if self.prove_expr(clause) {
                continue;
            }
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E8018,
                format!(
                    "the compiler cannot prove the invariant `{text}` of `{type_name}` {subject}"
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
            );
        }
    }

    /// At a `return`: the invariant of each value behind a `&mut` parameter, and of the value
    /// that the function returns. The facts about `return` are in place. A returned struct
    /// literal was proved where it is written, and a returned call gives its value back with the
    /// invariant. A returned reference, and a value read through a reference or a raw pointer,
    /// is a value that was there before: its holder keeps the invariant, and unsafe code keeps it
    /// for a value behind a raw pointer. The value of an `mlir!` block is trusted code too.
    pub(crate) fn prove_invariants_at_return(&mut self, returned: Option<&Expr>, span: &Span) {
        // A `return` in a closure ends only the call of the closure.
        if self.speculating || !self.mono.closure_depths.is_empty() || self.without_invariant {
            return;
        }
        for goal in self.invariant_goals.clone() {
            let subject = at_a_return(&goal.place);
            self.prove_invariant_clauses(&goal.type_name, &subject, &goal.clauses, span);
        }
        let Some(value) = returned.map(crate::syntax::bare_unsafe_value) else {
            return;
        };
        if matches!(
            value,
            Expr::StructInit(_)
                | Expr::FunctionCall(_)
                | Expr::MethodCall(_)
                | Expr::IndexAccess(_)
                | Expr::Dereference(_)
                | Expr::InlineMlir(_)
        ) {
            return;
        }
        let Some(ty) = self.current_return_type.clone() else {
            return;
        };
        if matches!(ty, Type::Borrow { .. } | Type::Ref(..)) {
            return;
        }
        // A returned variable or field is its own place, with its own facts.
        let root = match value {
            Expr::Identifier(_) | Expr::MemberAccess(_) => value.clone(),
            _ => Expr::Identifier(IdentifierExpr {
                name: "return".into(),
                span: Span::default(),
            }),
        };
        let mut places = Vec::new();
        self.invariant_places(root, &ty, true, 0, &mut places);
        for (place, decl, _) in places {
            if self.invariant_proofs_run(decl) {
                let clauses = Self::modelled_invariant_clauses(decl, &place);
                let name = decl.name.to_string();
                self.prove_invariant_clauses(&name, &at_a_return(&place), &clauses, span);
            }
        }
    }

    /// Whether a `return` of this function has an invariant to prove: a goal of a `&mut`
    /// parameter, or a return type that holds a type with an invariant of this file.
    pub(crate) fn invariants_to_prove_at_return(&self) -> bool {
        if !self.mono.closure_depths.is_empty() {
            return false;
        }
        !self.invariant_goals.is_empty() || self.return_type_has_invariants()
    }

    /// Whether the return type holds a type with an invariant of this file. Only then does the
    /// proof of an invariant read the value of a `return`.
    pub(crate) fn return_type_has_invariants(&self) -> bool {
        let Some(ty) = &self.current_return_type else {
            return false;
        };
        let mut places = Vec::new();
        let root = Expr::Identifier(IdentifierExpr {
            name: "return".into(),
            span: Span::default(),
        });
        self.invariant_places(root, ty, true, 0, &mut places);
        !places.is_empty()
    }

    /// At a struct literal of a type with an invariant of this file: the invariant of the new
    /// value, with the value of each field in place of the field. A function with
    /// `without invariant` can make a value whose invariant does not hold.
    pub(crate) fn prove_invariant_of_a_struct_literal(&mut self, expr: &Expr, ty: &Type) {
        let Expr::StructInit(si) = expr else {
            return;
        };
        if self.without_invariant {
            return;
        }
        let Some(decl) = self.invariant_type_of_this_module(ty) else {
            return;
        };
        if !self.invariant_proofs_run(decl) {
            return;
        }
        let this = Expr::Identifier(IdentifierExpr {
            name: "self".into(),
            span: Span::default(),
        });
        let clauses: Vec<Clause> = Self::modelled_invariant_clauses(decl, &this)
            .into_iter()
            .map(|(clause, text)| (replace_fields(&clause, &si.fields), text))
            .collect();
        let name = decl.name.to_string();
        self.prove_invariant_clauses(&name, "for this struct literal", &clauses, &si.span);
    }
}

/// Whether `decl` has an invariant clause that the prover proves.
pub(crate) fn has_a_clause_to_prove(decl: &StructDecl) -> bool {
    decl.invariants
        .iter()
        .any(TypeChecker::is_a_clause_to_prove)
}

/// Whether the compiler proves the invariant clause `clause`. A clause that calls a function,
/// such as the pointer clause `valid(data, capacity)`, stays trusted, and `vxc --audit` lists it.
pub(crate) fn is_a_proved_clause(clause: &Expr) -> bool {
    let mut has_a_call = false;
    crate::syntax::visit_expr(clause, &mut |e| {
        has_a_call |= matches!(e, Expr::FunctionCall(_) | Expr::MethodCall(_));
    });
    !has_a_call && crate::hir::prover::is_modelled(clause)
}

/// Whether `clause` is `true`.
fn is_true(clause: &Expr) -> bool {
    matches!(clause, Expr::Identifier(id) if id.name.as_ref() == "true")
}

/// The one warning of a compile where no solver could start, which names the types whose
/// invariants the compiler did not prove. `None` when it proved each one.
pub fn invariants_not_proved_warning(types: &std::collections::BTreeSet<String>) -> Option<String> {
    let names: Vec<String> = types.iter().map(|t| format!("`{t}`")).collect();
    let (last, rest) = names.split_last()?;
    let list = match rest.is_empty() {
        true => last.clone(),
        false => format!("{} and {last}", rest.join(", ")),
    };
    let count = match names.len() {
        1 => "1 type".to_string(),
        n => format!("{n} types"),
    };
    Some(format!(
        "no solver could start, so the compiler did not prove the invariants of {count}: {list}"
    ))
}

/// The subject of an error at a `return`, as in "for `self` at this `return`".
fn at_a_return(place: &Expr) -> String {
    match crate::hir::prover::to_source(place) {
        Some(place) if place != "return" => format!("for `{place}` at this `return`"),
        _ => "for the value of this `return`".to_string(),
    }
}

/// `clause` with each field `self.f` replaced by the value of `f` in a struct literal.
fn replace_fields(clause: &Expr, fields: &[(crate::symbol::Symbol, Expr)]) -> Expr {
    let this: crate::symbol::Symbol = "self".into();
    fields.iter().fold(clause.clone(), |clause, (f, e)| {
        crate::hir::check::raw::substitute_field(&clause, &this, std::slice::from_ref(f), e)
    })
}
