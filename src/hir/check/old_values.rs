//===- old_values.rs - Vx Compiler -----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

use super::raw::{field_var_path, substitute_field};
use crate::hir::check_state::Fact;
use crate::hir::prover::{substitute_names, substitute_vars, Var};
use crate::symbol::Symbol;
use crate::syntax::{ElementType, Expr, IdentifierExpr, Span};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Place {
    pub root: Var,
    pub fields: Vec<Symbol>,
}

impl Place {
    pub(crate) fn of(e: &Expr) -> Option<Place> {
        let (root, fields) = field_var_path(e)?;
        Some(Place { root, fields })
    }

    pub(crate) fn replace_in(&self, e: &Expr, with: &Expr) -> Expr {
        if self.fields.is_empty() {
            substitute_vars(e, &[(self.root.clone(), with.clone())])
        } else {
            substitute_field(e, &self.root, &self.fields, with)
        }
    }
}

#[derive(Clone)]
struct OldValue {
    ty: ElementType,
    place: Expr,
}

#[derive(Default, Clone)]
pub(crate) struct OldValues(Vec<OldValue>);

/// The saved state of [`OldValues`]: a length `base`, and for a snapshot after the first check
/// of a loop body, the entries that check added past `base`.
#[derive(Clone)]
pub(crate) struct OldValuesSnapshot {
    base: usize,
    added: Vec<OldValue>,
}

impl OldValues {
    pub(crate) fn snapshot(&self, before: Option<&OldValuesSnapshot>) -> OldValuesSnapshot {
        match before {
            None => OldValuesSnapshot {
                base: self.0.len(),
                added: Vec::new(),
            },
            Some(before) => {
                assert!(
                    before.added.is_empty(),
                    "a before-loop old-values snapshot must not hold added entries"
                );
                assert!(
                    self.0.len() >= before.base,
                    "old_values shrank from {} to {} during a loop check",
                    before.base,
                    self.0.len()
                );
                OldValuesSnapshot {
                    base: before.base,
                    added: self.0[before.base..].to_vec(),
                }
            }
        }
    }

    pub(crate) fn restore(&mut self, snapshot: OldValuesSnapshot) {
        assert!(
            self.0.len() >= snapshot.base,
            "old_values shrank from {} to {} before restore",
            snapshot.base,
            self.0.len()
        );
        self.0.truncate(snapshot.base);
        self.0.extend(snapshot.added);
    }

    /// A new name `$old_N` for the value of `place` before an assignment.
    pub(crate) fn new_name(&mut self, ty: &ElementType, place: &Expr) -> Expr {
        self.push("$old_", ty, place)
    }

    /// A new name `$join_N` for the value of `place` after the branches that changed it. Unlike an
    /// old value, the join of the branches around it does not give it another name.
    pub(crate) fn new_join_name(&mut self, ty: &ElementType, place: &Expr) -> Expr {
        self.push("$join_", ty, place)
    }

    /// A new name `$gone_N` for the value of the variable `place` where its scope ends. No place
    /// holds the value after that, so a join of branches does not give it another name.
    pub(crate) fn new_gone_name(&mut self, ty: &ElementType, place: &Expr) -> Expr {
        self.push("$gone_", ty, place)
    }

    fn push(&mut self, prefix: &str, ty: &ElementType, place: &Expr) -> Expr {
        let name = Expr::Identifier(IdentifierExpr {
            local: None,
            name: format!("{prefix}{}", self.0.len()).into(),
            span: Span::default(),
        });
        self.0.push(OldValue {
            ty: ty.clone(),
            place: place.clone(),
        });
        name
    }

    /// `N` of the name `$old_N`. A larger `N` is a newer name.
    pub(crate) fn index_of(name: &str) -> Option<usize> {
        name.strip_prefix("$old_")?.parse().ok()
    }

    /// The type of an old value, of a value after a join, or of a value after its scope.
    pub(crate) fn type_of(&self, name: &str) -> Option<&ElementType> {
        let i = Self::index_of(name)
            .or_else(|| name.strip_prefix("$join_")?.parse().ok())
            .or_else(|| name.strip_prefix("$gone_")?.parse().ok())?;
        Some(
            &self
                .0
                .get(i)
                .expect("old value name has a recorded type")
                .ty,
        )
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn place_if_new(&self, name: &str, since: usize) -> Option<&Expr> {
        let i = Self::index_of(name)?;
        (i >= since).then(|| {
            &self
                .0
                .get(i)
                .expect("old value name has a recorded place")
                .place
        })
    }

    /// Whether `name` is a `$join_N` that was made after the first `since` names.
    pub(crate) fn is_new_join_name(&self, name: &str, since: usize) -> bool {
        let i: Option<usize> = name.strip_prefix("$join_").and_then(|i| i.parse().ok());
        i.is_some_and(|i| i >= since)
    }

    pub(crate) fn place_of(&self, name: &str) -> &Expr {
        &self.0[Self::index_of(name).expect("old value name")].place
    }
}

/// A parameter that a new variable hides, and what the end of the scope of that variable puts
/// back.
#[derive(Clone)]
pub(crate) struct HiddenParameter {
    /// The scope depth of the new variable.
    pub depth: usize,
    /// The `ensures` before the new variable hid the parameter.
    pub ensures: Vec<Expr>,
    /// The new names that the facts give to places of the parameter, such as `x` or `c.n`.
    pub new_names: Vec<(Place, Expr)>,
}

impl HiddenParameter {
    /// `e` with the new name in place of each renamed place of the parameter. In `let x = x + 1`,
    /// the `x` on the right is the parameter. The same holds in each field of a struct literal.
    pub(crate) fn with_new_names(&self, e: &Expr) -> Expr {
        if let Expr::StructInit(s) = e {
            let mut s = s.clone();
            for (_, value) in &mut s.fields {
                *value = self.with_new_names(value);
            }
            return Expr::StructInit(s);
        }
        self.new_names
            .iter()
            .fold(e.clone(), |e, (place, new)| place.replace_in(&e, new))
    }
}

impl crate::hir::TypeChecker<'_> {
    /// Runs before a new variable hides the parameter `name`. An `ensures` that names the
    /// parameter is still about the parameter, not about the new variable. So each integer place of the
    /// parameter in it, such as `x` or `c.n`, gets a new name `$old_N`. A clause that names the
    /// parameter in another way becomes `false`, which the prover cannot prove.
    ///
    /// A parameter without `mut` keeps its value while it is hidden. So its facts keep their
    /// meaning under the new names, and the end of the scope of the new variable gives them the
    /// old names again. The facts of a `mut` parameter end, as the facts of other variables do.
    pub(crate) fn rename_a_hidden_parameter(&mut self, name: &str) {
        let names_it = |e: &Expr| {
            let mut found = false;
            crate::syntax::visit_expr(e, &mut |e| {
                found |= matches!(e, Expr::Identifier(id) if id.name.as_ref() == name);
            });
            found
        };
        if !self.borrow.current_params.contains_key(name)
            || !self.consteval.current_ensures.iter().any(names_it)
        {
            return;
        }
        let before = self.consteval.current_ensures.clone();
        let mut ensures = std::mem::take(&mut self.consteval.current_ensures);
        let mut new_names: Vec<(Place, Expr)> = Vec::new();
        for clause in &mut ensures {
            let mut places = Vec::new();
            crate::syntax::visit_expr(clause, &mut |e| {
                if let Some(place) = Place::of(e).filter(|p| p.root.name.as_ref() == name) {
                    places.push((place, e.clone()));
                }
            });
            for (place, e) in places {
                // The parameter is still visible here, so the probe gives its type.
                let crate::syntax::Type::Scalar(int) = self.check_expr_type_probe(&e) else {
                    continue;
                };
                if int.int_bits().is_none() || int == ElementType::Bool {
                    continue;
                }
                let new = match new_names.iter().find(|(p, _)| *p == place) {
                    Some((_, new)) => new.clone(),
                    None => {
                        let new = self.old_values.new_name(&int, &e);
                        new_names.push((place.clone(), new.clone()));
                        new
                    }
                };
                *clause = place.replace_in(clause, &new);
            }
            if names_it(clause) {
                *clause = Expr::Identifier(IdentifierExpr::new("false".into(), Span::default()));
            }
        }
        self.consteval.current_ensures = ensures;
        if self.is_mutable(name) {
            new_names.clear();
        }
        let hidden = HiddenParameter {
            depth: self.scopes.len(),
            ensures: before,
            new_names,
        };
        self.consteval.constraints.rewrite_naming(name, |fact| {
            super::raw::expr_mentions(fact, name).then(|| Fact::new(hidden.with_new_names(fact)))
        });
        self.consteval.hidden_parameters.push(hidden);
    }

    /// At the end of a scope of depth `depth`: each parameter that a variable of the scope hid is
    /// visible again, with its `ensures` and the old names in its facts.
    pub(crate) fn show_hidden_parameters_again(&mut self, depth: usize) {
        while let Some(hidden) = self
            .consteval
            .hidden_parameters
            .pop_if(|h| h.depth >= depth)
        {
            self.consteval.current_ensures = hidden.ensures;
            let mut old_names = HashMap::new();
            for (_, new) in &hidden.new_names {
                let Expr::Identifier(id) = new else {
                    unreachable!("the new name of a place is a name");
                };
                let place = self.old_values.place_of(&id.name).clone();
                old_names.insert(id.name.clone(), place);
            }
            let is_old = |n: &str| old_names.contains_key(n);
            self.consteval
                .constraints
                .rewrite_naming_any(is_old, |fact| {
                    let mentions = old_names.keys().any(|n| super::raw::expr_mentions(fact, n));
                    mentions.then(|| Fact::new(substitute_names(fact, &old_names)))
                });
        }
    }
}
