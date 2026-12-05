//===- old_values.rs - Vx Compiler -----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

use super::raw::{field_path, substitute_field};
use crate::hir::prover::substitute_names;
use crate::symbol::Symbol;
use crate::syntax::{ElementType, Expr, IdentifierExpr, Span};
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Place {
    pub root: Symbol,
    pub fields: Vec<Symbol>,
}

impl Place {
    pub(crate) fn of(e: &Expr) -> Option<Place> {
        let (root, fields) = field_path(e)?;
        Some(Place { root, fields })
    }

    pub(crate) fn replace_in(&self, e: &Expr, with: &Expr) -> Expr {
        if self.fields.is_empty() {
            substitute_names(e, &HashMap::from([(self.root.clone(), with.clone())]))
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

    pub(crate) fn new_name(&mut self, ty: &ElementType, place: &Expr) -> Expr {
        let old = Expr::Identifier(IdentifierExpr {
            name: format!("$old_{}", self.0.len()).into(),
            span: Span::default(),
        });
        self.0.push(OldValue {
            ty: ty.clone(),
            place: place.clone(),
        });
        old
    }

    fn index_of(name: &str) -> Option<usize> {
        name.strip_prefix("$old_")?.parse().ok()
    }

    pub(crate) fn type_of(&self, name: &str) -> Option<&ElementType> {
        let i = Self::index_of(name)?;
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

    pub(crate) fn place_of(&self, name: &str) -> &Expr {
        &self.0[Self::index_of(name).expect("old value name")].place
    }
}
