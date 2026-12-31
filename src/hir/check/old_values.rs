//===- old_values.rs - Vx Compiler -----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

use super::raw::{field_var_path, substitute_field};
use crate::hir::prover::{substitute_vars, Var};
use crate::symbol::Symbol;
use crate::syntax::{ElementType, Expr, IdentifierExpr, Span};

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

    /// A new name `$entry_N` for the value of `place` where the function starts, for `old(place)`
    /// in an `ensures`. No write and no join gives it another name.
    pub(crate) fn new_entry_name(&mut self, ty: &ElementType, place: &Expr) -> Expr {
        self.push("$entry_", ty, place)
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

    /// The type of an old value, of a value after a join, of a value after its scope, or of a
    /// value where the function starts.
    pub(crate) fn type_of(&self, name: &str) -> Option<&ElementType> {
        let i = Self::index_of(name)
            .or_else(|| name.strip_prefix("$join_")?.parse().ok())
            .or_else(|| name.strip_prefix("$gone_")?.parse().ok())
            .or_else(|| name.strip_prefix("$entry_")?.parse().ok())?;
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
