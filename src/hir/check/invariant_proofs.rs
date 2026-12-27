//===- invariant_proofs.rs - Vx Compiler ---------------------------------------===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//! The proofs of a type invariant in the file that declares the type, as section 4 of
//! `docs/discussions/type_invariants.md` describes. A function of the file assumes the invariant
//! when its body starts and after a call, and gives it back at each `return`. Code in another
//! file cannot break the invariant, so it gets the same facts and proves nothing (section 5).
//! Only the clauses that the prover models take part. A pointer clause, such as
//! `valid(data, capacity)`, stays trusted.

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

/// A place that holds a value of a type with an invariant, as `invariant_places` finds it.
struct InvariantPlace<'a> {
    place: Expr,
    decl: &'a StructDecl,
    /// The type arguments of the value. They give each const parameter of `decl` its value.
    args: Vec<Type>,
    /// Whether a change of the value comes back to its owner.
    comes_back: bool,
}

/// The deepest field that the search for values of a type with an invariant reads.
const MAX_FIELD_DEPTH: usize = 4;

/// What a function can do with a value that it reaches.
#[derive(Clone, Copy, PartialEq)]
enum Reach {
    /// It reads the value through a `&`.
    Read,
    /// It owns the value, so a change stays in the function.
    Own,
    /// It reaches the value through a `&mut`, so a change comes back to the owner.
    Back,
}

/// Why the checker looks for values of a type with an invariant.
#[derive(Clone, Copy, PartialEq)]
enum Purpose {
    /// To prove the invariant: only a type of this file.
    Proof,
    /// To add the invariant as facts: also a type of another file.
    Facts,
}

impl<'a> TypeChecker<'a> {
    /// The struct with an invariant that `ty` names, also through a reference, when this file
    /// declares it.
    fn invariant_type_of_this_module(&self, ty: &Type) -> Option<&'a StructDecl> {
        self.invariant_type_for(ty, Purpose::Proof)
    }

    /// The struct with an invariant that `ty` names, also through a reference, when its
    /// invariant takes part here for `purpose`.
    fn invariant_type_for(&self, ty: &Type, purpose: Purpose) -> Option<&'a StructDecl> {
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
        if decl.invariants.is_empty() {
            return None;
        }
        let takes_part = if self.is_of_this_file(decl) {
            self.invariants_matter_here()
        } else {
            // A type with only `invariant true` gives no fact.
            purpose == Purpose::Facts
                && decl.place.file.is_some()
                && has_a_clause_to_prove(decl)
                && self.facts_of_other_files_here()
        };
        takes_part.then_some(decl)
    }

    /// Whether this file declares `decl`. A check that does not know the file of the code proves
    /// nothing.
    fn is_of_this_file(&self, decl: &StructDecl) -> bool {
        decl.place.file.is_some() && decl.place.file == self.errors.file
    }

    /// Whether code here gets the facts of the invariant of a type of another file. A file of
    /// `core` and `std` gets them only when the compile proves their invariants too.
    fn facts_of_other_files_here(&self) -> bool {
        let Some(file) = self.errors.file.as_ref() else {
            return false;
        };
        !self.env.files_with_invariants.is_empty()
            && (self.prove_library_invariants || !self.env.library_files.contains(file))
    }

    /// The clauses of the invariant of `decl` that the prover models, about the value at
    /// `place`, of a type with the type arguments `args`. The parser writes each field `len` of
    /// an invariant as `self.len`. A const parameter `B` gets its value in `args`.
    fn modelled_invariant_clauses(decl: &StructDecl, args: &[Type], place: &Expr) -> Vec<Clause> {
        let mut names = std::collections::HashMap::from([("self".into(), place.clone())]);
        for (i, param) in decl.generics.iter().enumerate() {
            if let crate::syntax::GenericParam::Const { name, .. } = param {
                names.insert(name.clone(), const_parameter_value(decl, i, args));
            }
        }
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

    /// Whether the prover proves `clause`. `invariant true` needs no proof.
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

    /// Each place at or under `place`, of type `ty`, that holds a value of a type whose
    /// invariant takes part here for `purpose`. `reach` says what the function can do with the
    /// value at `place`. The flag of each place says whether a change of the value there comes
    /// back to its owner: a value behind a `&mut`, with no `&` on the way. A raw pointer ends the
    /// search, because a read through it needs `unsafe`.
    fn invariant_places(
        &self,
        place: Expr,
        ty: &Type,
        reach: Reach,
        purpose: Purpose,
        depth: usize,
        out: &mut Vec<InvariantPlace<'a>>,
    ) {
        if depth == 0
            && !self.invariants_matter_here()
            && !(purpose == Purpose::Facts && self.facts_of_other_files_here())
        {
            return;
        }
        // Through each reference, as `&&VecMap` for a method called through a reference.
        let (mut ty, mut reach) = (ty, reach);
        loop {
            match ty {
                Type::Borrow { inner, is_mut, .. } => {
                    ty = &**inner;
                    reach = match reach {
                        Reach::Own | Reach::Back if *is_mut => Reach::Back,
                        _ => Reach::Read,
                    };
                }
                Type::Ref(inner, _) => (ty, reach) = (&**inner, Reach::Read),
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
        if let Some(decl) = self.invariant_type_for(ty, purpose) {
            out.push(InvariantPlace {
                place: place.clone(),
                decl,
                args: args.clone(),
                comes_back: reach == Reach::Back,
            });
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
            self.invariant_places(member, &field_ty, reach, purpose, depth + 1, out);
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

    /// Whether the facts of the invariant of `decl` count. In the file of the type, they count
    /// when the proofs run. Another file proves nothing, and its facts need only a solver.
    fn invariant_facts_count(&mut self, decl: &StructDecl) -> bool {
        if self.is_of_this_file(decl) {
            return self.invariant_proofs_run(decl);
        }
        *self
            .solver_found
            .get_or_insert_with(crate::hir::solver::solver_found)
    }

    /// At the start of the body of `func`: the facts of the invariant for each value that a
    /// parameter holds, and the values that the function must give back. A function with
    /// `without invariant` gets neither. Returns the state of the function that called this one,
    /// for `end_invariant_proofs`.
    pub(crate) fn start_invariant_proofs(&mut self, func: &Function) -> OuterInvariantProofs {
        self.start_invariant_proofs_of(&func.params, func.without_invariant)
    }

    /// At the start of the body of a closure, as for a function. A call of a closure gives the
    /// invariant back, so its body proves the invariant as the body of a function does.
    pub(crate) fn start_closure_invariant_proofs(
        &mut self,
        params: &[(crate::symbol::Symbol, Type)],
    ) -> OuterInvariantProofs {
        self.start_invariant_proofs_of(params, false)
    }

    fn start_invariant_proofs_of(
        &mut self,
        params: &[(crate::symbol::Symbol, Type)],
        without_invariant: bool,
    ) -> OuterInvariantProofs {
        let outer_without = std::mem::replace(&mut self.without_invariant, without_invariant);
        if without_invariant {
            let goals = std::mem::take(&mut self.invariant_goals);
            return OuterInvariantProofs(goals, outer_without);
        }
        let mut places = Vec::new();
        for (name, ty) in params {
            let root = Expr::Identifier(IdentifierExpr {
                local: None,
                name: name.clone(),
                span: Span::default(),
            });
            // Only a value behind a `&mut` comes back to the caller.
            self.invariant_places(root, ty, Reach::Own, Purpose::Facts, 0, &mut places);
        }
        let mut goals = Vec::new();
        for InvariantPlace {
            place,
            decl,
            args,
            comes_back,
        } in places
        {
            if !self.invariant_facts_count(decl) {
                continue;
            }
            let clauses = Self::modelled_invariant_clauses(decl, &args, &place);
            self.add_facts(clauses.iter().map(|(c, _)| c.clone()));
            if comes_back && self.is_of_this_file(decl) {
                goals.push(InvariantGoal {
                    type_name: shown_type(decl, &args),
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
    /// E8020 for a call of a function with `without invariant` from another file.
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
                    crate::diagnostic::DiagnosticCode::E8020,
                    format!(
                        "`{shown}` has `without invariant`, so only code in `{file}` can call \
                         `{shown}`"
                    ),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(span)),
                );
            }
            return;
        }
        let args: Vec<&Expr> = args.iter().collect();
        let subject = |place: &str| format!("for `{place}` before this call to `{shown}`");
        self.prove_invariants_of_values(&args, &subject, span);
    }

    /// Before a call of a closure or of a function value, `shown` when it has a name: the
    /// invariant of each value of a type of this file that an argument holds. The body of a
    /// closure assumes it.
    pub(crate) fn prove_invariants_before_a_closure_call(
        &mut self,
        shown: Option<&str>,
        args: &[Expr],
        span: &Span,
    ) {
        if self.speculating {
            return;
        }
        let args: Vec<&Expr> = args.iter().collect();
        let subject = |place: &str| match shown {
            Some(shown) => format!("for `{place}` before this call to `{shown}`"),
            None => format!("for `{place}` before this call"),
        };
        self.prove_invariants_of_values(&args, &subject, span);
    }

    /// At a struct literal, a tuple or an enum value: the invariant of each value of a type of
    /// this file that a part holds. A `return` of the literal does not read the values in it,
    /// and the prover does not follow a value into an enum value.
    pub(crate) fn prove_invariants_of_parts(&mut self, literal: &Expr) {
        if self.speculating || self.without_invariant {
            return;
        }
        let (parts, what, span): (Vec<&Expr>, &str, Span) = match literal {
            Expr::StructInit(si) if si.name.as_ref().starts_with("Tuple") => {
                (si.fields.iter().map(|(_, e)| e).collect(), "tuple", si.span)
            }
            Expr::StructInit(si) => (
                si.fields.iter().map(|(_, e)| e).collect(),
                "struct literal",
                si.span,
            ),
            Expr::EnumVariant(v) => (v.payload.iter().flatten().collect(), "enum value", v.span),
            _ => return,
        };
        let subject = |place: &str| format!("for `{place}` in this {what}");
        self.prove_invariants_of_values(&parts, &subject, &span);
    }

    /// The invariant of each value of a type of this file that one of `values` holds: a
    /// variable or a field, also behind `&` or `&mut`. `subject` gives the words of an error
    /// about a place, as in "for `c` before this call to `bump`".
    fn prove_invariants_of_values(
        &mut self,
        values: &[&Expr],
        subject: &dyn Fn(&str) -> String,
        span: &Span,
    ) {
        for value in values {
            let place = crate::hir::prover::without_borrow(crate::syntax::bare_unsafe_value(value));
            if !matches!(place, Expr::Identifier(_) | Expr::MemberAccess(_)) {
                continue;
            }
            let ty = self.check_expr_type_probe(place);
            let mut places = Vec::new();
            self.invariant_places(
                place.clone(),
                &ty,
                Reach::Back,
                Purpose::Proof,
                0,
                &mut places,
            );
            for InvariantPlace {
                place, decl, args, ..
            } in places
            {
                if !self.invariant_proofs_run(decl) {
                    continue;
                }
                let clauses = Self::modelled_invariant_clauses(decl, &args, &place);
                let name = shown_type(decl, &args);
                let place = crate::hir::prover::to_source(&place).unwrap_or_default();
                self.prove_invariant_clauses(&name, &subject(&place), &clauses, span);
            }
        }
    }

    /// The facts of the invariant for each value that the variable `name` holds. The checker
    /// adds them after a call that can change the variable, and for the result of a call, because
    /// each function of the file gives the invariant back.
    pub(crate) fn assume_invariants_of(&mut self, name: &str) {
        let var = self.var(&name.into());
        self.assume_invariants_of_var(&var);
    }

    /// As `assume_invariants_of`, for `var`. A variable whose scope ended gets no facts.
    pub(crate) fn assume_invariants_of_var(&mut self, var: &crate::hir::prover::Var) {
        let root = IdentifierExpr {
            local: var.local,
            name: var.name.clone(),
            span: Span::default(),
        };
        let Some(ty) = self.type_of_local(&root).cloned() else {
            return;
        };
        let root = Expr::Identifier(root);
        let mut places = Vec::new();
        self.invariant_places(root, &ty, Reach::Back, Purpose::Facts, 0, &mut places);
        self.add_invariant_facts(places);
    }

    /// The facts of the invariant of each value in `places`, when its facts count.
    fn add_invariant_facts(&mut self, places: Vec<InvariantPlace<'a>>) {
        for InvariantPlace {
            place, decl, args, ..
        } in places
        {
            if self.invariant_facts_count(decl) {
                let clauses = Self::modelled_invariant_clauses(decl, &args, &place);
                self.add_facts(clauses.into_iter().map(|(c, _)| c));
            }
        }
    }

    /// The facts of the invariant for each field of the struct literal `value` at `place`, of
    /// type `ty`, whose value is a call, which gives the invariant back, or a variable or a
    /// field, whose invariant the literal proved.
    pub(crate) fn assume_invariants_in_a_literal(&mut self, place: &Expr, ty: &Type, value: &Expr) {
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
            let a_place = matches!(
                crate::hir::prover::without_borrow(e),
                Expr::Identifier(_) | Expr::MemberAccess(_)
            );
            if matches!(e, Expr::StructInit(_)) {
                self.assume_invariants_in_a_literal(&member, &field_ty, e);
            } else if (a_place && !self.without_invariant)
                || (matches!(e, Expr::FunctionCall(_) | Expr::MethodCall(_))
                    && !self.calls_a_function_without_invariant(e))
            {
                let mut places = Vec::new();
                self.invariant_places(
                    member,
                    &field_ty,
                    Reach::Back,
                    Purpose::Facts,
                    0,
                    &mut places,
                );
                self.add_invariant_facts(places);
            }
        }
    }

    /// Whether the invariant of each value that `name` holds can be proved now. The invariant of
    /// a type of another file always holds here.
    pub(crate) fn invariants_of_hold(&mut self, name: &str) -> bool {
        let Some(ty) = self.lookup(name).map(|(t, _)| t.clone()) else {
            return false;
        };
        let root = Expr::Identifier(IdentifierExpr {
            local: None,
            name: name.into(),
            span: Span::default(),
        });
        let mut places = Vec::new();
        self.invariant_places(root, &ty, Reach::Back, Purpose::Facts, 0, &mut places);
        if places.is_empty() || !places.iter().all(|p| self.invariant_facts_count(p.decl)) {
            return false;
        }
        let clauses: Vec<Clause> = places
            .iter()
            .filter(|p| self.is_of_this_file(p.decl))
            .flat_map(|p| Self::modelled_invariant_clauses(p.decl, &p.args, &p.place))
            .collect();
        clauses.iter().all(|(c, _)| self.prove_expr(c))
    }

    /// E8019 for each clause of the invariant of `type_name` that the facts do not prove.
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
                crate::diagnostic::DiagnosticCode::E8019,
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
    /// for a value behind a raw pointer. The value of an `mlir!` block is trusted code too. In a
    /// closure, the goals are the ones of the closure, and each value of a captured variable
    /// that a call of the closure can change is a goal too.
    pub(crate) fn prove_invariants_at_return(&mut self, returned: Option<&Expr>, span: &Span) {
        if self.speculating || self.without_invariant {
            return;
        }
        for goal in self.invariant_goals.clone() {
            let subject = at_a_return(&goal.place);
            self.prove_invariant_clauses(&goal.type_name, &subject, &goal.clauses, span);
        }
        for InvariantPlace {
            place, decl, args, ..
        } in self.captured_places()
        {
            if self.invariant_proofs_run(decl) {
                let clauses = Self::modelled_invariant_clauses(decl, &args, &place);
                let name = shown_type(decl, &args);
                self.prove_invariant_clauses(&name, &at_a_return(&place), &clauses, span);
            }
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
                local: None,
                name: "return".into(),
                span: Span::default(),
            }),
        };
        let mut places = Vec::new();
        self.invariant_places(root, &ty, Reach::Back, Purpose::Proof, 0, &mut places);
        for InvariantPlace {
            place, decl, args, ..
        } in places
        {
            if self.invariant_proofs_run(decl) {
                let clauses = Self::modelled_invariant_clauses(decl, &args, &place);
                let name = shown_type(decl, &args);
                self.prove_invariant_clauses(&name, &at_a_return(&place), &clauses, span);
            }
        }
    }

    /// Whether a `return` of this function has an invariant to prove: a goal of a `&mut`
    /// parameter, or a return type that holds a type with an invariant of this file.
    pub(crate) fn invariants_to_prove_at_return(&self) -> bool {
        !self.invariant_goals.is_empty()
            || self.return_type_has_invariants()
            || !self.captured_places().is_empty()
    }

    /// In a closure: each place of a captured variable that a call of the closure can change,
    /// with a type with an invariant of this file. The closure can change a value behind a
    /// captured `&mut`, and a captured variable that the body changes, which it borrows `&mut`.
    fn captured_places(&self) -> Vec<InvariantPlace<'a>> {
        let Some(captures) = self.mono.closure_captures_stack.last() else {
            return Vec::new();
        };
        // A variable of the body can hide a capture, so each capture is found by its ID.
        let mut captures: Vec<_> = captures.iter().collect();
        captures.sort_by(|a, b| a.1 .0.cmp(&b.1 .0));
        let mut out = Vec::new();
        for (&local, (name, ty)) in captures {
            // The closure borrows a variable that its body changes `&mut`.
            let changed = self.changed_vars.contains(&local);
            let reach = if changed { Reach::Back } else { Reach::Own };
            let root = Expr::Identifier(IdentifierExpr {
                local: Some(local),
                name: name.clone(),
                span: Span::default(),
            });
            let mut places = Vec::new();
            self.invariant_places(root, ty, reach, Purpose::Proof, 0, &mut places);
            out.extend(places.into_iter().filter(|p| p.comes_back));
        }
        out
    }

    /// At the end of the body of a closure that can reach its end: the invariant of each value
    /// that the closure gives back, and of `value`, the value of the body, of type `ty`.
    pub(crate) fn prove_invariants_at_the_end_of_a_closure(
        &mut self,
        body: &Expr,
        ty: &Type,
        span: &Span,
    ) {
        let value = match body {
            Expr::UnsafeBlock(u) if u.closure_body => {
                let functions = &self.env.functions;
                let never = |name: &str| {
                    functions
                        .get(name)
                        .is_some_and(|f| crate::syntax::is_never_ty(&f.0))
                };
                if crate::syntax::block_always_exits(&u.stmts, &never) {
                    return;
                }
                u.ret.as_deref()
            }
            body => Some(body),
        };
        // A closure with no `-> T` and no `return` gets its type from its value.
        let unknown = self.current_return_type == Some(Type::Unknown);
        if unknown {
            self.current_return_type = Some(ty.clone());
        }
        self.prove_invariants_at_return(value, span);
        if unknown {
            self.current_return_type = Some(Type::Unknown);
        }
    }

    /// Whether the return type holds a type with an invariant of this file. Only then does the
    /// proof of an invariant read the value of a `return`.
    pub(crate) fn return_type_has_invariants(&self) -> bool {
        let Some(ty) = &self.current_return_type else {
            return false;
        };
        let mut places = Vec::new();
        let root = Expr::Identifier(IdentifierExpr {
            local: None,
            name: "return".into(),
            span: Span::default(),
        });
        self.invariant_places(root, ty, Reach::Back, Purpose::Proof, 0, &mut places);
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
            local: None,
            name: "self".into(),
            span: Span::default(),
        });
        let args = match ty {
            Type::GenericInstance(_, args) => args.as_slice(),
            _ => &[],
        };
        let clauses: Vec<Clause> = Self::modelled_invariant_clauses(decl, args, &this)
            .into_iter()
            .map(|(clause, text)| (replace_fields(&clause, &si.fields), text))
            .collect();
        let name = shown_type(decl, args);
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

/// The type of a value of `decl`, for a message. A type with a const parameter shows its type
/// arguments, as `Coeff<3329>`, because they give the values in the invariant.
fn shown_type(decl: &StructDecl, args: &[Type]) -> String {
    let has_a_const = decl
        .generics
        .iter()
        .any(|g| matches!(g, crate::syntax::GenericParam::Const { .. }));
    if !has_a_const || args.is_empty() {
        return decl.name.to_string();
    }
    let base = Type::Struct(decl.name.clone(), None);
    Type::GenericInstance(Box::new(base), args.to_vec()).to_string()
}

/// The value of the const parameter `param` of `decl` in a type with the type arguments `args`:
/// `3329` in `Coeff<3329>`, and `3329 + 3328` in `Coeff<3329 + 3328>`. Any other type, such as
/// `Coeff<N + 1>` or `Coeff`, gives it a name that no program can write, as `B of Coeff<N + 1>`.
/// A name in an argument can mean another value in each function, so the prover must not read it.
fn const_parameter_value(decl: &StructDecl, param: usize, args: &[Type]) -> Expr {
    match args.get(param) {
        Some(Type::Const(value)) if crate::syntax::types::const_value_text(value).is_some() => {
            (**value).clone()
        }
        _ => Expr::Identifier(IdentifierExpr {
            local: None,
            name: format!(
                "{} of {}",
                decl.generics[param].name(),
                shown_type(decl, args)
            )
            .into(),
            span: Span::default(),
        }),
    }
}

/// `clause` with each field `self.f` replaced by the value of `f` in a struct literal.
fn replace_fields(clause: &Expr, fields: &[(crate::symbol::Symbol, Expr)]) -> Expr {
    let this = crate::hir::prover::Var {
        name: "self".into(),
        local: None,
    };
    fields.iter().fold(clause.clone(), |clause, (f, e)| {
        crate::hir::check::raw::substitute_field(&clause, &this, std::slice::from_ref(f), e)
    })
}
