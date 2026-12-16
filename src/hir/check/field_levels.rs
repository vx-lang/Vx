//===- field_levels.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A field has a level to read it and a level to change it, as in `pub get pkg set len : u64`.
// Code can read or change a field only where the level reaches (E5007). docs/lang/visibility.md,
// section 7, has the rules.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use super::calls::FunctionPlace;
use crate::gid::Visibility;

impl<'a> TypeChecker<'a> {
    /// Whether the code at `at` may use a field of `decl` whose level is `level`.
    pub(crate) fn field_level_reaches(
        &self,
        decl: &StructDecl,
        level: Visibility,
        at: &Span,
    ) -> bool {
        let file = decl.place.file.clone();
        let package = file.as_ref().and_then(|f| self.env.file_packages.get(f));
        let place = FunctionPlace {
            package: package.cloned(),
            file,
            visibility: level,
        };
        self.may_call(&place, at)
    }

    /// Who can use a field of `decl` with the level `level`, for a message.
    fn who_reaches(&self, decl: &StructDecl, level: Visibility) -> String {
        let file = Self::module_file_name(decl);
        let package = decl.place.file.as_ref();
        match (level, package.and_then(|f| self.env.file_packages.get(f))) {
            (Visibility::Package, Some(p)) if p.is_empty() => "the package of the program".into(),
            (Visibility::Package, Some(p)) => format!("the package `{p}`"),
            _ => format!("code in `{file}`"),
        }
    }

    /// E5007 when the code at `at` uses the field `member` of `decl`, and the level of the field
    /// to read does not reach that code. A field that the code cannot read, it cannot change.
    pub(crate) fn check_field_read(&mut self, decl: &StructDecl, member: &str, at: &Span) {
        if self.speculating || *at == Span::default() {
            return;
        }
        let Some(level) = decl.field_level(member) else {
            return;
        };
        if self.field_level_reaches(decl, level.read, at) {
            return;
        }
        let name = &decl.name;
        let fix = match level.write {
            Visibility::Package => format!("pub get pkg set {member}"),
            _ => format!("pub get {member}"),
        };
        let message = format!(
            "the field `{member}` of `{name}` is {} in `{}`, so only {} can use it. Write \
             `{fix}` there, so that other code can read it",
            level.written(),
            Self::module_file_name(decl),
            self.who_reaches(decl, level.read),
        );
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5007,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// E5007 when the code at `at` changes the field `member` of `decl`, and the level of the
    /// field to change does not reach that code. `change` says what changes the field, as in
    /// "this assignment changes". Returns whether it reported.
    pub(crate) fn check_field_write(
        &mut self,
        decl: &StructDecl,
        member: &str,
        at: &Span,
        change: &str,
    ) -> bool {
        if self.speculating || *at == Span::default() {
            return false;
        }
        let Some(level) = decl.field_level(member) else {
            return false;
        };
        if self.field_level_reaches(decl, level.write, at) {
            return false;
        }
        let name = &decl.name;
        let message = format!(
            "{change} the field `{member}` of `{name}`. The field is {} in `{}`, so only {} can \
             change it",
            level.written(),
            Self::module_file_name(decl),
            self.who_reaches(decl, level.write),
        );
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5007,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
        true
    }

    /// E5007 for a struct literal that sets a field that the code may not change. A struct
    /// literal sets each field, so only code that can change each field can build the value.
    /// It reports the first such field.
    pub(crate) fn check_struct_literal_levels(
        &mut self,
        name: &str,
        fields: &[crate::symbol::Symbol],
        at: &Span,
    ) {
        let Some(decl) = self.env.structs.get(name).copied() else {
            return;
        };
        // E8014 already refuses the literal of a type with an invariant of another file.
        if !decl.invariants.is_empty() && decl.place.file != self.errors.file {
            return;
        }
        for field in fields {
            if self.check_field_write(decl, field, at, "this struct literal sets") {
                return;
            }
        }
    }
}
