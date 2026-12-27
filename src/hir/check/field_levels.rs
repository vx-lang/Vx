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
use crate::syntax::FieldLevel;

/// A field of a struct of a library that the program links through its `.vxlib`. The library is
/// another compile, so only a `pub` level of the field reaches the code of this one.
pub(crate) struct LinkedField {
    struct_name: crate::symbol::Symbol,
    member: crate::symbol::Symbol,
    file: Option<crate::symbol::Symbol>,
    pub(crate) level: FieldLevel,
}

impl LinkedField {
    /// Where the field is, for a message: "in `lib.vx` of a library that this program links".
    fn place(&self) -> String {
        let file = match &self.file {
            Some(file) => format!("`{file}`"),
            None => "its file".to_string(),
        };
        format!("in {file} of a library that this program links")
    }
}

impl<'a> TypeChecker<'a> {
    /// The field `member` of `ty`, also through a reference or a raw pointer, when `ty` is a
    /// struct that no file of this compile declares. Such a struct comes from a `.vxlib`. A
    /// struct that is not `pub` gets E5005 for its name, so its fields get no error of their own.
    pub(crate) fn linked_field(&self, ty: &Type, member: &str) -> Option<LinkedField> {
        let ty = match ty {
            Type::Borrow { inner, .. } | Type::Pointer(inner, ..) | Type::Ref(inner, _) => inner,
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
        let generated = self.mono.generated_structs.iter().any(|s| s.name == *name);
        if self.env.structs.contains_key(name) || generated {
            return None;
        }
        let fields = self.worker.global.registry.struct_fields_of(ty)?;
        if fields.level.visibility != Visibility::Public {
            return None;
        }
        Some(LinkedField {
            struct_name: name.clone(),
            member: member.into(),
            file: fields.level.file.clone(),
            level: fields.field_level(member)?,
        })
    }

    /// E5007 when the code at `at` uses `field` of a linked library, and its level to read is
    /// not `pub`.
    pub(crate) fn check_linked_field_read(&mut self, field: &LinkedField, at: &Span) {
        if self.speculating || *at == Span::default() || field.level.read == Visibility::Public {
            return;
        }
        let (member, name) = (&field.member, &field.struct_name);
        let fix = match field.level.write {
            Visibility::Package => format!("pub get pkg set {member}"),
            _ => format!("pub get {member}"),
        };
        let message = format!(
            "the field `{member}` of `{name}` is {} {}, so only that library can use it. Write \
             `{fix}` there, so that other packages can read it",
            field.level.written(),
            field.place(),
        );
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5007,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
    }

    /// E5007 when the code at `at` changes `field` of a linked library, and its level to change
    /// is not `pub`. Returns whether it reported.
    pub(crate) fn check_linked_field_write(
        &mut self,
        field: &LinkedField,
        at: &Span,
        change: &str,
    ) -> bool {
        if self.speculating || *at == Span::default() || field.level.write == Visibility::Public {
            return false;
        }
        let message = format!(
            "{change} the field `{}` of `{}`. The field is {} {}, so only that library can \
             change it",
            field.member,
            field.struct_name,
            field.level.written(),
            field.place(),
        );
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E5007,
            message,
            Some(crate::diagnostic::SourceSpan::from_ast_span(at)),
        );
        true
    }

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

    /// Whether the file of the current code can name `decl`. A file that cannot gets E5005 for the
    /// name, so the fields of `decl` get no E5007 or E8014 of their own. This uses the file that
    /// holds the code, also for code that a macro of another file wrote. So such code still gets
    /// E5007 for a field that the macro cannot use.
    pub(crate) fn file_can_name(&self, decl: &StructDecl) -> bool {
        let (Some(theirs), Some(ours)) = (&decl.place.file, &self.errors.file) else {
            return true;
        };
        let package = self.env.file_packages.get(theirs);
        decl.visibility == Visibility::Public
            || theirs == ours
            || (decl.visibility == Visibility::Package
                && package.is_some()
                && package == self.env.file_packages.get(ours))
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
        if self.speculating || *at == Span::default() || !self.file_can_name(decl) {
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
        if self.speculating || *at == Span::default() || !self.file_can_name(decl) {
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

    /// E5007 for a struct literal of a struct with a field that the code may not change. A
    /// struct literal sets each field, so only code that can change each field can build the
    /// value. It reports the first such field, also one that the literal leaves out.
    pub(crate) fn check_struct_literal_levels(&mut self, name: &str, at: &Span) {
        let Some(decl) = self.env.structs.get(name).copied() else {
            let ty = Type::Struct(name.into(), None);
            let fields = self.worker.global.registry.struct_fields_of(&ty);
            let members: Vec<_> = fields.map_or(Vec::new(), |f| {
                f.fields.iter().map(|(member, _)| member.clone()).collect()
            });
            for member in members {
                let linked = self.linked_field(&ty, &member);
                if linked.is_some_and(|f| {
                    self.check_linked_field_write(&f, at, "this struct literal sets")
                }) {
                    return;
                }
            }
            return;
        };
        // E8014 already refuses the literal of a type with an invariant of another file.
        if !decl.invariants.is_empty() && decl.place.file != self.errors.file {
            return;
        }
        for (member, _) in &decl.fields {
            if self.check_field_write(decl, member, at, "this struct literal sets") {
                return;
            }
        }
    }

    /// The first field that the code at `at` cannot change, in a struct of which code outside
    /// Vx makes a value. `gives` says which way a value of `ty` goes, as for
    /// [`Self::find_made_outside`]. Code that cannot set the field cannot make the value.
    pub(crate) fn field_out_of_reach(
        &self,
        ty: &Type,
        gives: bool,
        at: &Span,
    ) -> Option<FieldOutOfReach> {
        self.find_made_outside(ty, gives, &mut |t| self.own_field_out_of_reach(t, at))
    }

    /// The first field of the struct `ty` itself that the code at `at` cannot change.
    fn own_field_out_of_reach(&self, ty: &Type, at: &Span) -> Option<FieldOutOfReach> {
        let (Type::Struct(name, _) | Type::Enum(name, _)) = ty else {
            return None;
        };
        if let Some(decl) = self.env.structs.get(name).copied() {
            return decl.fields.iter().find_map(|(member, _)| {
                let level = decl.field_level(member)?;
                (!self.field_level_reaches(decl, level.write, at)).then(|| FieldOutOfReach {
                    struct_name: name.clone(),
                    member: member.clone(),
                    why: format!(
                        "The field is {} in `{}`, so only {} can change it",
                        level.written(),
                        Self::module_file_name(decl),
                        self.who_reaches(decl, level.write),
                    ),
                })
            });
        }
        let fields = self.worker.global.registry.struct_fields_of(ty)?;
        for (member, _) in &fields.fields {
            let linked = self.linked_field(ty, member)?;
            if linked.level.write != Visibility::Public {
                return Some(FieldOutOfReach {
                    struct_name: name.clone(),
                    member: member.clone(),
                    why: format!(
                        "The field is {} {}, so only that library can change it",
                        linked.level.written(),
                        linked.place(),
                    ),
                });
            }
        }
        None
    }

    /// Calls `visit` with each struct or enum type of which code outside Vx (C code or an `mlir!`
    /// block) can make a value. Returns the first answer of `visit`. `gives` is true when that code
    /// gives Vx a value of `ty`, and false when Vx gives it one. The code makes the arguments when
    /// it calls a function from Vx, and it can change what a `&mut` from Vx points to. A value
    /// behind a raw pointer from that code does not count, because a read through one is `unsafe`.
    pub(crate) fn find_made_outside<R>(
        &self,
        ty: &Type,
        gives: bool,
        visit: &mut dyn FnMut(&Type) -> Option<R>,
    ) -> Option<R> {
        self.walk_made_outside(ty, gives, visit, &mut std::collections::HashSet::new())
    }

    fn walk_made_outside<R>(
        &self,
        ty: &Type,
        gives: bool,
        visit: &mut dyn FnMut(&Type) -> Option<R>,
        seen: &mut std::collections::HashSet<(crate::symbol::Symbol, bool)>,
    ) -> Option<R> {
        let fields: Vec<&Type> = match ty {
            Type::Borrow {
                inner,
                is_mut: true,
                ..
            }
            | Type::Pointer(inner, _, true)
                if !gives =>
            {
                return (self.walk_made_outside(inner, true, visit, seen))
                    .or_else(|| self.walk_made_outside(inner, false, visit, seen));
            }
            Type::Pointer(..) if gives => return None,
            Type::Borrow { inner, .. } | Type::Ref(inner, _) | Type::Pointer(inner, ..) => {
                return self.walk_made_outside(inner, gives, visit, seen);
            }
            Type::GenericInstance(base, args) => std::iter::once(&**base).chain(args).collect(),
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                return (self.walk_made_outside(ret, gives, visit, seen)).or_else(|| {
                    (params.iter()).find_map(|p| self.walk_made_outside(p, !gives, visit, seen))
                });
            }
            Type::Struct(name, _) | Type::Enum(name, _) if seen.insert((name.clone(), gives)) => {
                if gives {
                    if let found @ Some(_) = visit(ty) {
                        return found;
                    }
                }
                if let Some(decl) = self.env.structs.get(name).copied() {
                    decl.fields.iter().map(|(_, t)| t).collect()
                } else if let Some(decl) = self.env.enums.get(name).copied() {
                    let payloads = decl.variants.iter().flat_map(|(_, p)| p.iter().flatten());
                    payloads.collect()
                } else if let Some(linked) = self.worker.global.registry.struct_fields_of(ty) {
                    linked.fields.iter().map(|(_, t)| t).collect()
                } else {
                    Vec::new()
                }
            }
            _ => return None,
        };
        fields
            .into_iter()
            .find_map(|t| self.walk_made_outside(t, gives, visit, seen))
    }
}

/// A field that some code cannot change. So that code cannot make a value of its struct.
pub(crate) struct FieldOutOfReach {
    pub(crate) struct_name: crate::symbol::Symbol,
    member: crate::symbol::Symbol,
    /// As in "The field is private in `fs.vx`, so only code in `fs.vx` can change it".
    why: String,
}

impl FieldOutOfReach {
    /// "the field `ptr` of `File`. The field is private in `fs.vx`, ..." for a message.
    pub(crate) fn describe(&self) -> String {
        format!(
            "the field `{}` of `{}`. {}",
            self.member, self.struct_name, self.why
        )
    }
}
