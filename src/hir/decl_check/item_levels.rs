//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A file can name a struct, an enum, a trait or a constant only when the level of the item
// reaches the file (E5005). A program that links a library through its `.vxlib` can name only
// the `pub` types of the library. A signature names only types that are at least as visible as the
// signature (E5006). docs/lang/visibility.md, section 4, has the rules.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::gid::Visibility;
use crate::symbol::Symbol;
use crate::syntax::{Dim, GenericParam, Pattern, Span, TraitBound};
use std::collections::HashSet;

/// A name that the program writes, and where.
struct Written {
    name: Symbol,
    at: Span,
    /// `at` is the place of the name. A type has no place, so a name in a type has the place of
    /// the item or expression that holds it.
    exact: bool,
}

/// The names that one function, or another item, writes, as the program wrote them.
#[derive(Default)]
struct Names {
    /// Names of types and traits, and the type of each `Type::f` call.
    types: Vec<Written>,
    /// Names in expressions. Each one that is not a local variable can be a constant.
    values: Vec<Written>,
    /// The parameters and the local variables.
    locals: HashSet<Symbol>,
}

impl Names {
    fn ty(&mut self, ty: &Type, at: Span) {
        match ty {
            Type::Struct(name, _) | Type::Enum(name, _) => self.types.push(Written {
                name: name.clone(),
                at,
                exact: false,
            }),
            Type::GenericInstance(base, args) => {
                self.ty(base, at);
                args.iter().for_each(|a| self.ty(a, at));
            }
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Pointer(inner, _, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => self.ty(inner, at),
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                params.iter().for_each(|p| self.ty(p, at));
                self.ty(ret, at);
            }
            Type::Tensor(_, dims, _) => {
                for dim in dims {
                    if let Dim::Static(e) = dim {
                        self.expr(e);
                    }
                }
            }
            Type::Const(arg) => self.expr(arg),
            Type::Scalar(_)
            | Type::Generic(..)
            | Type::Module(..)
            | Type::Simd(..)
            | Type::Unknown => {}
        }
    }

    fn bound(&mut self, bound: &TraitBound, at: Span) {
        self.types.push(Written {
            name: bound.trait_name.clone(),
            at,
            exact: false,
        });
        bound.args.iter().for_each(|a| self.ty(a, at));
        bound.bindings.iter().for_each(|(_, t)| self.ty(t, at));
    }

    fn generics(&mut self, generics: &[GenericParam], at: Span) {
        for g in generics {
            match g {
                GenericParam::Type { bounds, .. } => bounds.iter().for_each(|b| self.bound(b, at)),
                GenericParam::Const { ty, .. } => self.ty(ty, at),
            }
        }
    }

    /// The signature of `f`: its type parameters, parameters and return type.
    fn signature(&mut self, f: &Function) {
        self.generics(&f.generics, f.span);
        for (name, ty) in &f.params {
            self.locals.insert(name.clone());
            self.ty(ty, f.span);
        }
        self.ty(&f.return_type, f.span);
    }

    fn function(&mut self, f: &Function) {
        self.signature(f);
        f.requires
            .iter()
            .chain(&f.ensures)
            .for_each(|e| self.expr(e));
        self.stmts(&f.body);
    }

    fn pattern(&mut self, pattern: &Pattern, at: Span) {
        match pattern {
            Pattern::Wildcard => {}
            Pattern::Literal(e) => self.expr(e),
            Pattern::Identifier(name) => {
                self.locals.insert(name.clone());
            }
            Pattern::EnumVariant {
                enum_name,
                type_args,
                payload,
                ..
            } => {
                self.types.push(Written {
                    name: enum_name.clone(),
                    at,
                    exact: false,
                });
                type_args.iter().flatten().for_each(|t| self.ty(t, at));
                payload.iter().flatten().for_each(|p| self.pattern(p, at));
            }
        }
    }

    fn stmts(&mut self, stmts: &[Statement]) {
        for stmt in stmts {
            match stmt {
                Statement::LetDecl(l) => {
                    self.locals.insert(l.name.clone());
                    if let Some(ty) = &l.ty_ann {
                        self.ty(ty, l.span);
                    }
                    self.expr(&l.expr);
                }
                Statement::Return(r) => r.expr.iter().for_each(|e| self.expr(e)),
                Statement::ExprStmt(e) => self.expr(&e.expr),
                Statement::ForLoop(l) => {
                    self.locals.insert(l.iter.as_str().into());
                    self.expr(&l.iterable);
                    l.invariants.iter().for_each(|e| self.expr(e));
                    self.stmts(&l.body);
                }
                Statement::Assign(a) => {
                    self.expr(&a.lhs);
                    self.expr(&a.rhs);
                }
                Statement::CompoundAssign(a) => {
                    self.expr(&a.lhs);
                    self.expr(&a.rhs);
                }
                Statement::Assert(a) => self.expr(&a.expr),
                Statement::Loop(l) => {
                    l.invariants.iter().for_each(|e| self.expr(e));
                    self.stmts(&l.body);
                }
                Statement::Break(_)
                | Statement::Continue(_)
                | Statement::MacroCall(_)
                | Statement::Drop(_)
                | Statement::Error(_) => {}
            }
        }
    }

    fn exprs(&mut self, es: &[Expr]) {
        es.iter().for_each(|e| self.expr(e));
    }

    fn expr(&mut self, e: &Expr) {
        match e {
            Expr::Identifier(i) => self.values.push(Written {
                name: i.name.clone(),
                at: i.span,
                exact: true,
            }),
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::TransferPredicate(_)
            | Expr::MemorySpace(_)
            | Expr::Topology(_)
            | Expr::MacroCall(_) => {}
            Expr::SizeOf(s) => self.ty(&s.target_ty, s.span),
            Expr::EnumVariant(v) => {
                self.types.push(Written {
                    name: v.enum_name.clone(),
                    at: v.span,
                    exact: true,
                });
                v.type_args
                    .iter()
                    .flatten()
                    .for_each(|t| self.ty(t, v.span));
                v.payload.iter().for_each(|p| self.exprs(p));
            }
            Expr::Transfer(t) => self.expr(&t.expr),
            Expr::FunctionCall(c) => {
                if !c.by_the_compiler {
                    if let Some(idx) = crate::hir::check::calls::top_level_path_sep(&c.name) {
                        let owner = c.name[..idx].split('<').next().unwrap_or_default();
                        self.types.push(Written {
                            name: owner.into(),
                            at: c.span,
                            exact: true,
                        });
                    }
                    let args = c.owner_type_args.iter().chain(&c.type_args).flatten();
                    args.for_each(|t| self.ty(t, c.span));
                }
                self.exprs(&c.args);
            }
            Expr::IndirectCall(c) => {
                self.expr(&c.callee);
                self.exprs(&c.args);
            }
            Expr::Array(a) => self.exprs(&a.elements),
            Expr::MemberAccess(m) => self.expr(&m.base),
            Expr::IndexAccess(i) => {
                self.expr(&i.base);
                self.expr(&i.index);
            }
            Expr::MethodCall(m) => {
                self.expr(&m.base);
                m.type_args
                    .iter()
                    .flatten()
                    .for_each(|t| self.ty(t, m.span));
                self.exprs(&m.args);
            }
            Expr::BinaryOp(b) => {
                self.expr(&b.lhs);
                self.expr(&b.rhs);
            }
            Expr::RelationalOp(r) => {
                self.expr(&r.lhs);
                self.expr(&r.rhs);
            }
            Expr::LogicalOp(l) => {
                self.expr(&l.lhs);
                self.expr(&l.rhs);
            }
            Expr::UnaryOp(u) => self.expr(&u.expr),
            Expr::Borrow(b) => self.expr(&b.expr),
            Expr::Dereference(d) => self.expr(&d.expr),
            Expr::UnsafeBlock(b) => {
                self.stmts(&b.stmts);
                b.ret.iter().for_each(|r| self.expr(r));
            }
            Expr::ComptimeBlock(b) => {
                self.stmts(&b.stmts);
                b.ret.iter().for_each(|r| self.expr(r));
            }
            Expr::SpawnOn(b) => {
                self.stmts(&b.stmts);
                b.ret.iter().for_each(|r| self.expr(r));
            }
            Expr::TaskBlock(b) => {
                self.stmts(&b.stmts);
                b.ret.iter().for_each(|r| self.expr(r));
            }
            Expr::StructInit(s) => {
                if !s.made_by_the_compiler {
                    self.types.push(Written {
                        name: s.name.clone(),
                        at: s.span,
                        exact: true,
                    });
                    s.type_args.iter().for_each(|t| self.ty(t, s.span));
                }
                s.fields.iter().for_each(|(_, e)| self.expr(e));
            }
            Expr::If(i) => {
                self.expr(&i.cond);
                self.stmts(&i.then_block);
                i.else_block.iter().for_each(|b| self.stmts(b));
            }
            Expr::Range(r) => {
                self.expr(&r.start);
                self.expr(&r.end);
            }
            Expr::Match(m) => {
                self.expr(&m.expr);
                for arm in &m.arms {
                    // An arm that the compiler wrote has no place.
                    if arm.span != Span::default() {
                        self.pattern(&arm.pattern, arm.span);
                    }
                    self.stmts(&arm.body);
                }
            }
            Expr::Grad(g) => self.exprs(&g.args),
            Expr::Vjp(v) => {
                self.exprs(&v.args);
                self.expr(&v.cotangent);
            }
            Expr::Jvp(j) => {
                self.exprs(&j.args);
                self.expr(&j.tangent);
            }
            Expr::VecMacro(v) => self.exprs(&v.elements),
            Expr::Closure(c) => {
                for (name, ty) in &c.params {
                    self.locals.insert(name.clone());
                    self.ty(ty, c.span);
                }
                c.ret_ty.iter().for_each(|t| self.ty(t, c.span));
                self.expr(&c.body);
            }
            Expr::AsCast(c) => {
                self.ty(&c.target_ty, c.span);
                self.expr(&c.expr);
            }
            Expr::Print(p) => self.exprs(&p.args),
            Expr::Println(p) => self.exprs(&p.args),
            Expr::InlineMlir(m) => {
                m.inputs.iter().for_each(|(_, e, _)| self.expr(e));
                self.exprs(&m.clobbers);
                m.returns.iter().for_each(|t| self.ty(t, m.span));
            }
        }
    }
}

/// The type parameters of `generics`, which name no item.
fn parameters(generics: &[GenericParam]) -> impl Iterator<Item = Symbol> + '_ {
    generics.iter().map(|g| g.name().into())
}

/// An item that a program can name: its kind as the program writes it, its level and its file.
struct Item<'e> {
    kind: &'static str,
    level: Visibility,
    file: Option<&'e Symbol>,
    /// The item comes from a library that the program links through its `.vxlib`.
    linked: bool,
}

/// The struct, enum or trait `name`. A struct or an enum that no file of this compile declares
/// can come from a `.vxlib`, whose types `registry` holds.
fn type_item<'e>(
    env: &'e GlobalAstEnv,
    registry: &'e crate::registry::ImmutableGlobalRegistry,
    name: &Symbol,
) -> Option<Item<'e>> {
    let linked = |kind, level: &'e crate::registry::TypeLevel| Item {
        kind,
        level: level.visibility,
        file: level.file.as_ref(),
        linked: true,
    };
    if let Some(s) = env.structs.get(name) {
        return Some(Item {
            kind: "struct",
            level: s.visibility,
            file: s.place.file.as_ref(),
            linked: false,
        });
    }
    if let Some(e) = env.enums.get(name) {
        // The driver declares each enum of a `.vxlib`, with no file.
        if let Some(level) = registry
            .enum_levels
            .get(name)
            .filter(|_| e.place.file.is_none())
        {
            return Some(linked("enum", level));
        }
        return Some(Item {
            kind: "enum",
            level: e.visibility,
            file: e.place.file.as_ref(),
            linked: false,
        });
    }
    if let Some(t) = env.traits.get(name) {
        return Some(Item {
            kind: "trait",
            level: t.visibility,
            file: t.place.file.as_ref(),
            linked: false,
        });
    }
    if let Some(t) = registry.traits.get(name) {
        return Some(linked("trait", &t.level));
    }
    let mi: &dyn crate::registry::ModuleInterface = registry;
    let gid = mi.resolve_unique_nominal(name)?;
    registry
        .structs
        .get(&gid)
        .map(|s| linked("struct", &s.level))
}

/// The name of `file`, for a message.
fn file_name(file: &str) -> String {
    let name = std::path::Path::new(file).file_name();
    name.map_or(file.to_string(), |n| n.to_string_lossy().into_owned())
}

/// The level as the program writes it.
fn level_word(level: Visibility) -> &'static str {
    match level {
        Visibility::Private => "private",
        Visibility::Package => "pkg",
        Visibility::Public => "pub",
    }
}

/// Finds the names in one module that their items do not let it name.
struct Reach<'e, 'p> {
    env: &'e GlobalAstEnv<'e>,
    registry: &'e crate::registry::ImmutableGlobalRegistry,
    file: &'p Symbol,
    found: Vec<(Span, String)>,
}

impl Reach<'_, '_> {
    /// Each name in `names` that is not one of `skip` and whose item the file may not name.
    fn check(&mut self, names: Names, skip: &HashSet<Symbol>) {
        let Names {
            types,
            values,
            locals,
        } = names;
        for w in types {
            if skip.contains(&w.name) || w.name.starts_with("Self") {
                continue;
            }
            if let Some(item) = type_item(self.env, self.registry, &w.name) {
                self.refuse(&w, &item);
            }
        }
        for w in values {
            if skip.contains(&w.name) || locals.contains(&w.name) {
                continue;
            }
            if let Some(c) = self.env.consts.get(&w.name) {
                let item = Item {
                    kind: "const",
                    level: c.visibility,
                    file: c.file.as_ref(),
                    linked: false,
                };
                self.refuse(&w, &item);
            } else if let Some(c) = self.registry.consts.get(&w.name) {
                let item = Item {
                    kind: "const",
                    level: c.level.visibility,
                    file: c.level.file.as_ref(),
                    linked: true,
                };
                self.refuse(&w, &item);
            }
        }
    }

    /// Whether code in the file `ours` may name `item`, declared in `theirs`.
    fn reaches(&self, item: &Item, theirs: &Symbol, ours: &Symbol) -> bool {
        let package = self.env.file_packages.get(theirs);
        theirs == ours
            || (item.level == Visibility::Package
                && package.is_some()
                && package == self.env.file_packages.get(ours))
    }

    /// Records an error when the name `w` may not name `item`. A name that a macro of another
    /// file wrote has the privileges of that file. A name in a type has no place of its own, so
    /// in code that a macro wrote it may name what either file can name.
    fn refuse(&mut self, w: &Written, item: &Item) {
        if item.level == Visibility::Public || w.at == Span::default() {
            return;
        }
        if item.linked {
            self.refuse_linked(w, item);
            return;
        }
        let Some(theirs) = item.file else {
            return;
        };
        let home = (w.at.expansion.checked_sub(1)).and_then(|i| {
            self.env
                .macro_homes
                .get(self.file)?
                .get(i as usize)?
                .as_ref()
        });
        if self.reaches(item, theirs, home.unwrap_or(self.file))
            || (!w.exact && home.is_some() && self.reaches(item, theirs, self.file))
        {
            return;
        }
        let package = self.env.file_packages.get(theirs);
        let (name, kind, file) = (&w.name, item.kind, file_name(theirs));
        let message = match (item.level, package) {
            (Visibility::Package, Some(package)) => format!(
                "`{name}` is `pkg` in `{file}`, so only the package `{}` can name it. Write \
                 `pub {kind} {name}` there, so that other packages can name it",
                if package.is_empty() {
                    "of the program"
                } else {
                    package.as_ref()
                }
            ),
            _ => format!(
                "`{name}` is private to `{file}`. Write `pub {kind} {name}` there, so that other \
                 files can name it"
            ),
        };
        self.found.push((w.at, message));
    }

    /// Records the error for the name `w` of `item`, a type that is not `pub` in a library that
    /// the program links. The library is another compile, so no file of this one can name it.
    fn refuse_linked(&mut self, w: &Written, item: &Item) {
        let (name, kind) = (&w.name, item.kind);
        let file = match item.file {
            Some(file) => format!("`{file}`"),
            None => "its file".to_string(),
        };
        let message = match item.level {
            Visibility::Package => format!(
                "`{name}` is `pkg` in {file} of a library that this program links, so only that \
                 library can name it. Write `pub {kind} {name}` there, so that other packages can \
                 name it"
            ),
            _ => format!(
                "`{name}` is private to {file}. Write `pub {kind} {name}` there, so that other \
                 files can name it"
            ),
        };
        self.found.push((w.at, message));
    }

    /// Each item of `p`, with the names that it writes.
    fn module(&mut self, p: &Program) {
        let none = HashSet::new();
        for f in &p.functions {
            let mut names = Names::default();
            names.function(f);
            self.check(names, &parameters(&f.generics).collect());
        }
        for ib in &p.impls {
            let mut own: HashSet<Symbol> = parameters(&ib.generics).collect();
            let at = ib.place.span;
            let mut head = Names::default();
            head.generics(&ib.generics, at);
            if let Some(t) = ib.trait_name.as_ref().filter(|t| t.as_ref() != "_inherent") {
                head.types.push(Written {
                    name: t.clone(),
                    at,
                    exact: false,
                });
                // The trait's associated types, as in `Self::Item`, name no item.
                if let Some(decl) = self.env.traits.get(t) {
                    own.extend(decl.assoc_types.iter().cloned());
                }
            }
            ib.trait_args.iter().for_each(|t| head.ty(t, at));
            head.ty(&ib.target_type, at);
            ib.assoc_bindings.iter().for_each(|(_, t)| head.ty(t, at));
            self.check(head, &own);
            // A default body that the impl copied from its trait is checked in the trait.
            let written = ib.methods.iter();
            for f in written.filter(|f| !ib.copied_defaults.contains(&f.name)) {
                let mut names = Names::default();
                names.function(f);
                let mut skip = own.clone();
                skip.extend(parameters(&f.generics));
                self.check(names, &skip);
            }
        }
        for s in &p.structs {
            let at = s.place.span;
            let mut names = Names::default();
            names.generics(&s.generics, at);
            s.fields.iter().for_each(|(_, t)| names.ty(t, at));
            s.invariants.iter().for_each(|e| names.expr(e));
            names.locals.insert("self".into());
            self.check(names, &parameters(&s.generics).collect());
        }
        for e in &p.enums {
            let at = e.place.span;
            let mut names = Names::default();
            names.generics(&e.generics, at);
            let payloads = e.variants.iter().filter_map(|(_, p)| p.as_ref()).flatten();
            payloads.for_each(|t| names.ty(t, at));
            self.check(names, &parameters(&e.generics).collect());
        }
        for t in &p.traits {
            let at = t.place.span;
            let mut own: HashSet<Symbol> = parameters(&t.generics).collect();
            own.extend(t.assoc_types.iter().cloned());
            let mut head = Names::default();
            head.generics(&t.generics, at);
            self.check(head, &own);
            for m in &t.methods {
                let mut names = Names::default();
                names.generics(&m.generics, at);
                for (name, ty) in &m.params {
                    names.locals.insert(name.clone());
                    names.ty(ty, at);
                }
                names.ty(&m.return_type, at);
                m.ensures.iter().for_each(|e| names.expr(e));
                m.default_body.iter().for_each(|b| names.stmts(b));
                let mut skip = own.clone();
                skip.extend(parameters(&m.generics));
                self.check(names, &skip);
            }
        }
        for c in &p.consts {
            let mut names = Names::default();
            names.ty(&c.ty, c.span);
            names.expr(&c.expr);
            self.check(names, &none);
        }
        for x in &p.externs {
            let mut names = Names::default();
            for (name, ty) in &x.params {
                names.locals.insert(name.clone());
                names.ty(ty, x.span);
            }
            names.ty(&x.return_type, x.span);
            x.ensures.iter().for_each(|e| names.expr(e));
            self.check(names, &none);
        }
        for t in &p.transfer_impls {
            for f in &t.methods {
                let mut names = Names::default();
                names.function(f);
                self.check(names, &parameters(&f.generics).collect());
            }
        }
    }
}

/// One signature that rule 6 checks: what it is, as a message names it, and its level.
struct Signature {
    what: String,
    /// The part of `what` that names types, as in "its variants".
    part: &'static str,
    level: Visibility,
    file: Option<Symbol>,
    at: Span,
    names: Names,
    skip: HashSet<Symbol>,
}

impl TypeChecker<'_> {
    /// E5005 for each name of a struct, an enum, a trait or a constant in `programs` that the
    /// level of the item does not let its file name. It reads the functions as the program
    /// wrote them, so a generic function is checked once, and not in each copy for a type.
    pub fn check_names_reach_their_items<'p>(
        &mut self,
        programs: impl IntoIterator<Item = &'p Program>,
    ) {
        let mut found: Vec<(Symbol, Span, String)> = Vec::new();
        for p in programs {
            let Some(file) = &p.file else {
                continue;
            };
            let mut reach = Reach {
                env: self.env,
                registry: &self.worker.global.registry,
                file,
                found: Vec::new(),
            };
            reach.module(p);
            found.extend(reach.found.into_iter().map(|(at, m)| (file.clone(), at, m)));
        }
        found.sort_by(|a, b| (&a.0, a.1.line, a.1.column).cmp(&(&b.0, b.1.line, b.1.column)));
        found.dedup();
        let outside = self.errors.here();
        for (file, span, message) in found {
            let place = crate::syntax::DeclPlace {
                file: Some(file),
                span,
            };
            self.errors.point_at(&place, &outside);
            self.errors
                .error_with_code(crate::diagnostic::DiagnosticCode::E5005, message, None);
        }
        self.errors.point_back(outside);
    }

    /// E5006 for a signature that names a type, a trait or a constant less visible than the
    /// signature. An inherent method is no more visible than its type, so a `pub fn` of a
    /// private struct can name the private types of its file.
    pub fn check_signatures_name_visible_items(&mut self) {
        let mut signatures: Vec<Signature> = Vec::new();
        let generic = self.env.generic_functions.values().map(|(f, _)| *f);
        for f in self.env.syntax_functions.values().copied().chain(generic) {
            if f.visibility == Visibility::Private {
                continue;
            }
            let mut names = Names::default();
            names.signature(f);
            signatures.push(Signature {
                what: format!("`{}`", f.name),
                part: "its signature",
                level: f.visibility,
                file: f.file.clone(),
                at: f.span,
                names,
                skip: parameters(&f.generics).collect(),
            });
        }
        for ib in self.env.impls.values().flatten() {
            if ib
                .trait_name
                .as_ref()
                .is_some_and(|t| t.as_ref() != "_inherent")
            {
                continue;
            }
            let ty = crate::hir::check::calls::impl_type_name(&ib.target_type);
            let registry = &self.worker.global.registry;
            let type_level = type_item(self.env, registry, &ty.as_str().into())
                .map_or(Visibility::Public, |i| i.level);
            for f in &ib.methods {
                let level = f.visibility.min(type_level);
                if level == Visibility::Private {
                    continue;
                }
                let mut names = Names::default();
                names.signature(f);
                let mut skip: HashSet<Symbol> = parameters(&ib.generics).collect();
                skip.extend(parameters(&f.generics));
                signatures.push(Signature {
                    what: format!("`{ty}::{}`", f.name),
                    part: "its signature",
                    level,
                    file: f.file.clone(),
                    at: f.span,
                    names,
                    skip,
                });
            }
        }
        for t in self.env.traits.values() {
            if t.visibility == Visibility::Private {
                continue;
            }
            let mut names = Names::default();
            names.generics(&t.generics, t.place.span);
            for m in &t.methods {
                names.generics(&m.generics, t.place.span);
                m.params
                    .iter()
                    .for_each(|(_, ty)| names.ty(ty, t.place.span));
                names.ty(&m.return_type, t.place.span);
            }
            let mut skip: HashSet<Symbol> = parameters(&t.generics).collect();
            skip.extend(t.assoc_types.iter().cloned());
            skip.extend(t.methods.iter().flat_map(|m| parameters(&m.generics)));
            signatures.push(Signature {
                what: format!("the trait `{}`", t.name),
                part: "the signatures of its methods",
                level: t.visibility,
                file: t.place.file.clone(),
                at: t.place.span,
                names,
                skip,
            });
        }
        for e in self.env.enums.values() {
            if e.visibility == Visibility::Private {
                continue;
            }
            let mut names = Names::default();
            names.generics(&e.generics, e.place.span);
            let payloads = e.variants.iter().filter_map(|(_, p)| p.as_ref()).flatten();
            payloads.for_each(|ty| names.ty(ty, e.place.span));
            signatures.push(Signature {
                what: format!("the enum `{}`", e.name),
                part: "its variants",
                level: e.visibility,
                file: e.place.file.clone(),
                at: e.place.span,
                names,
                skip: parameters(&e.generics).collect(),
            });
        }
        // A field is no more visible than its struct.
        for s in self.env.structs.values() {
            for (field, ty) in &s.fields {
                let read = s.field_level(field).expect("a field of the struct").read;
                let level = read.min(s.visibility);
                if level == Visibility::Private {
                    continue;
                }
                let mut names = Names::default();
                names.ty(ty, s.place.span);
                signatures.push(Signature {
                    what: format!("the field `{field}` of `{}`", s.name),
                    part: "its type",
                    level,
                    file: s.place.file.clone(),
                    at: s.place.span,
                    names,
                    skip: parameters(&s.generics).collect(),
                });
            }
        }
        for c in self.env.consts.values() {
            if c.visibility == Visibility::Private {
                continue;
            }
            let mut names = Names::default();
            names.ty(&c.ty, c.span);
            signatures.push(Signature {
                what: format!("the constant `{}`", c.name),
                part: "its type",
                level: c.visibility,
                file: c.file.clone(),
                at: c.span,
                names,
                skip: HashSet::new(),
            });
        }
        let mut found: Vec<(Option<Symbol>, Span, String)> = Vec::new();
        for sig in signatures {
            for w in &sig.names.types {
                if sig.skip.contains(&w.name) || w.name.starts_with("Self") {
                    continue;
                }
                // A type of a linked library that is not `pub` is E5005 already.
                let registry = &self.worker.global.registry;
                let Some(item) = type_item(self.env, registry, &w.name) else {
                    continue;
                };
                if item.linked || item.level >= sig.level {
                    continue;
                }
                let (what, part, level, name, kind) = (
                    &sig.what,
                    sig.part,
                    level_word(sig.level),
                    &w.name,
                    item.kind,
                );
                let theirs = match item.level {
                    Visibility::Private => "private".to_string(),
                    other => format!("`{}`", level_word(other)),
                };
                found.push((
                    sig.file.clone(),
                    sig.at,
                    format!(
                        "{what} is `{level}`, so {part} cannot name `{name}`, which is {theirs}. \
                         Write `{level} {kind} {name}`, or give {what} a lower level"
                    ),
                ));
            }
        }
        found.sort_by(|a, b| {
            (&a.0, a.1.line, a.1.column, &a.2).cmp(&(&b.0, b.1.line, b.1.column, &b.2))
        });
        found.dedup();
        let outside = self.errors.here();
        for (file, span, message) in found {
            self.errors
                .point_at(&crate::syntax::DeclPlace { file, span }, &outside);
            self.errors
                .error_with_code(crate::diagnostic::DiagnosticCode::E5006, message, None);
        }
        self.errors.point_back(outside);
    }
}
