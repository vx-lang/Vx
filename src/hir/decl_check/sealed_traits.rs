//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each file can use a `pub sealed trait`, and only the package of the trait can implement it
// (E5008). docs/lang/visibility.md, section 7, has the rule.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use super::file_name;

impl TypeChecker<'_> {
    /// E5008 for an impl of a sealed trait outside the package of the trait. An impl that a
    /// macro writes belongs to the file that calls the macro, as for E3066.
    pub fn check_sealed_trait_impls(&mut self) {
        let mut found: Vec<(&ImplBlock, String)> = Vec::new();
        for ib in self.env.impls.values().flatten() {
            if let Some(message) = self.sealed_impl_error(ib) {
                found.push((ib, message));
            }
        }
        // The impl table is a hash map. Sorted, the errors come in the same order each time.
        found.sort_by_key(|(ib, _)| {
            (
                ib.place.file.clone(),
                ib.place.span.line,
                ib.place.span.column,
            )
        });
        let outside = self.errors.here();
        for (ib, message) in found {
            self.errors.point_at(&ib.place, &outside);
            self.errors
                .error_with_code(crate::diagnostic::DiagnosticCode::E5008, message, None);
        }
        self.errors.point_back(outside);
    }

    fn sealed_impl_error(&self, ib: &ImplBlock) -> Option<String> {
        let name = ib.trait_name.as_ref()?;
        let decl = self.env.traits.get(name).filter(|t| t.sealed)?;
        let (theirs, ours) = (decl.place.file.as_ref()?, ib.place.file.as_ref()?);
        if theirs == ours {
            return None;
        }
        // The module loader gives a package to each file that it reads.
        let package = (self.env.file_packages.get(theirs))
            .unwrap_or_else(|| panic!("the file `{theirs}` of a sealed trait has no package"));
        if Some(package) == self.env.file_packages.get(ours) {
            return None;
        }
        let file = file_name(theirs);
        let (who, into) = if package.is_empty() {
            (
                "the files of the program".to_string(),
                "a file of the program",
            )
        } else {
            (format!("the package `{package}`"), "that package")
        };
        Some(format!(
            "`{name}` is a sealed trait in `{file}`, so only {who} can implement it. Move the \
             impl into {into}, or write `pub trait {name}` in `{file}`"
        ))
    }
}
