//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// An impl of `Send` or `Sync` is `unsafe`, and only those two traits take `unsafe impl`.
//
//===----------------------------------------------------------------------===//

use super::super::*;

impl TypeChecker<'_> {
    /// Report `impl Send for X` with no `unsafe` (E3053), and `unsafe impl` of any other trait
    /// (E3054).
    ///
    /// The compiler derives `Send` and `Sync` from the fields. An impl of one adds a claim that
    /// the compiler cannot check, for a type that holds a raw pointer, so it must say `unsafe`.
    pub fn check_thread_safety_impls(&mut self) {
        let mut found: Vec<(
            crate::symbol::Symbol,
            String,
            bool,
            crate::syntax::DeclPlace,
        )> = Vec::new();
        for (trait_name, blocks) in &self.env.impls {
            for ib in blocks {
                found.push((
                    trait_name.clone(),
                    ib.target_type.to_string(),
                    ib.is_unsafe,
                    ib.place.clone(),
                ));
            }
        }
        // The impl table is a hash map. Sorted, the errors come in the same order each time.
        found.sort_by(|a, b| (&a.0, &a.1, a.2).cmp(&(&b.0, &b.1, b.2)));
        let outside = self.errors.here();
        for (trait_name, target, is_unsafe, place) in found {
            self.errors.point_at(&place, &outside);
            use crate::hir::check::thread_safety::ThreadTrait;
            match (self.env.thread_trait(&trait_name), is_unsafe) {
                (Some(which), false) => {
                    let name = which.name();
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3053,
                        format!(
                            "`impl {name} for {target}` must be `unsafe impl`: the compiler \
                             derives `{name}` from the fields, and cannot check this claim"
                        ),
                        None,
                    );
                }
                (Some(_), true) | (None, false) => {}
                (None, true) if trait_name.as_ref() == "_inherent" => {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3054,
                        format!(
                            "`unsafe impl {target}`: an impl with no trait cannot be `unsafe`. Remove \
                             `unsafe`, and mark each method that needs it `unsafe fn`"
                        ),
                        None,
                    );
                }
                (None, true)
                    if ThreadTrait::ALL
                        .iter()
                        .any(|t| t.name() == trait_name.as_ref()) =>
                {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3054,
                        format!(
                            "`unsafe impl {trait_name} for {target}`: `{trait_name}` here is not \
                             `core::marker::{trait_name}`, because another declaration has that \
                             name. Only `core::marker`'s `Send`, `Sync` and `Owned` take `unsafe impl`"
                        ),
                        None,
                    );
                }
                (None, true) => {
                    self.errors.error_with_code(
                        crate::diagnostic::DiagnosticCode::E3054,
                        format!(
                            "`unsafe impl {trait_name} for {target}`: only `Send`, `Sync` and `Owned` take \
                             `unsafe impl`. Remove `unsafe`"
                        ),
                        None,
                    );
                }
            }
        }
        self.errors.point_back(outside);
    }
}
