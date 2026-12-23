//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A `safe` extern function cannot return or change a value of a type with an invariant, because
// C code does not keep the invariant. It also cannot return or change a value with a field that
// its file cannot change, because C code would set the field.
//
//===----------------------------------------------------------------------===//

use super::super::*;

impl TypeChecker<'_> {
    /// E8015 for a `safe` extern function that returns a value that holds a value of a type with
    /// an invariant, or takes a `&mut` or a `*mut` to such a value. Also for one that returns or
    /// takes such a value with a field that the file of the function cannot change.
    pub fn check_safe_externs_keep_invariants(&mut self) {
        let outside = self.errors.here();
        for ext in self.env.externs.clone() {
            if !ext.is_safe {
                continue;
            }
            let place = crate::syntax::DeclPlace {
                file: ext.file.clone(),
                span: ext.span,
            };
            // A field reaches the code of the file of the function, or not.
            self.errors.point_at(&place, &outside);
            let returned = self.invariant_types_made_outside(&ext.return_type, true);
            let set = ext.params.iter().find_map(|(name, ty)| {
                let decl = self
                    .invariant_types_made_outside(ty, false)
                    .into_iter()
                    .next()?;
                Some((name, ty, decl))
            });
            let what = if let Some(decl) = returned.first() {
                format!(
                    "returns a value of `{}`, and `{}` has an invariant. C code does not keep \
                     the invariant",
                    ext.return_type, decl.name
                )
            } else if let Some((name, ty, decl)) = set {
                format!(
                    "takes `{name} : {ty}`, so C code can set a value of `{0}`, and `{0}` has \
                     an invariant. C code does not keep the invariant",
                    decl.name
                )
            } else if let Some(field) = self.field_out_of_reach(&ext.return_type, true, &ext.span) {
                format!(
                    "returns a value of `{}`, so C code sets {}",
                    ext.return_type,
                    field.describe()
                )
            } else if let Some((name, ty, field)) = ext.params.iter().find_map(|(name, ty)| {
                Some((name, ty, self.field_out_of_reach(ty, false, &ext.span)?))
            }) {
                format!(
                    "takes `{name} : {ty}`, so C code can set {}",
                    field.describe()
                )
            } else {
                continue;
            };
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E8015,
                format!(
                    "the `safe` extern function `{}` {what}. Remove `safe`, so that each call is \
                     in an `unsafe` block",
                    ext.name
                ),
                None,
            );
        }
        self.errors.point_back(outside);
    }
}
