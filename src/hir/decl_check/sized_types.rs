//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A struct or an enum that holds itself by value has no finite size. A pointer, such as the
// one in a `Box`, ends the chain.
//
// The check walks each declaration once, with its own parameters. An instance such as
// `Option<Node>` has a size when `Option` has one, and when each argument that `Option` holds
// by value has one. So `Pair<Pair<i32>>` has a size. A `G<T>` that holds `G<Option<T>>` comes
// back to `G` while the walk is still in `G`, so it has none.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use std::collections::HashMap;

type GenericParams = [crate::syntax::decl::GenericParam];

/// One step of a chain of values held by value: the struct or enum, what it calls the part
/// (a field or a variant), and the type of that part.
#[derive(Clone)]
struct Step {
    owner: String,
    part: String,
    ty: Type,
}

/// How far the walk got with one declaration.
#[derive(Clone, Copy)]
enum Visit {
    /// The walk is in the parts of the declaration. The chain had this many steps when the
    /// walk came to it.
    Open(usize),
    /// The walk is done. `false` when the declaration holds itself, or holds a type that does.
    Done(bool),
}

/// What the walk knows. It is shared by all declarations, so the walk checks each one once.
#[derive(Default)]
struct Walk {
    visits: HashMap<String, Visit>,
    /// For each declaration, the part that holds each parameter by value, if a part does.
    held: HashMap<String, Vec<Option<String>>>,
    chain: Vec<Step>,
    /// Each declaration that holds itself, with the steps from it back to itself.
    cycles: Vec<(String, Vec<Step>)>,
}

impl TypeChecker<'_> {
    /// E3076 for each struct or enum that holds itself by value, through its own fields, other
    /// structs, enum variants or generic instances such as `Option<Node>`.
    pub fn check_types_have_a_size(&mut self) {
        let mut decls: Vec<(&str, &crate::syntax::DeclPlace)> = self
            .env
            .structs
            .values()
            .map(|s| (&*s.name, &s.place))
            .chain(self.env.enums.values().map(|e| (&*e.name, &e.place)))
            .collect();
        // The tables are hash maps. In source order, a cycle is reported at its first type.
        decls.sort_by(|a, b| {
            (&a.1.file, a.1.span.line, a.1.span.column, a.0).cmp(&(
                &b.1.file,
                b.1.span.line,
                b.1.span.column,
                b.0,
            ))
        });
        let mut walk = Walk::default();
        for (name, _) in &decls {
            self.has_a_size(name, &mut walk);
        }
        let outside = self.errors.here();
        for (name, steps) in walk.cycles {
            let (generics, place) = match self.env.structs.get(name.as_str()) {
                Some(s) => (s.generics.as_slice(), &s.place),
                None => {
                    let e = self
                        .env
                        .enums
                        .get(name.as_str())
                        .expect("a chain comes back to a struct or an enum");
                    (e.generics.as_slice(), &e.place)
                }
            };
            let shown = own_type(&name, generics).to_string();
            let steps: Vec<String> = steps
                .iter()
                .map(|s| format!("{} of `{}` holds `{}`", s.part, s.owner, s.ty))
                .collect();
            self.errors.point_at(place, &outside);
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3076,
                format!(
                    "`{shown}` holds itself by value, so its size is infinite: {}. Hold the value \
                     through a pointer, for example `Box<{shown}>`",
                    steps.join(", ")
                ),
                None,
            );
        }
        self.errors.point_back(outside);
    }

    /// Whether the struct or enum `name` has a finite size. When the walk comes back to a
    /// declaration that it is still in, it adds the chain to `walk.cycles`.
    fn has_a_size(&self, name: &str, walk: &mut Walk) -> bool {
        match walk.visits.get(name).copied() {
            Some(Visit::Done(finite)) => return finite,
            Some(Visit::Open(start)) => {
                walk.cycles
                    .push((name.to_string(), walk.chain[start..].to_vec()));
                return false;
            }
            None => {}
        }
        let Some((generics, parts)) = self.parts_of(name) else {
            return true;
        };
        walk.visits
            .insert(name.to_string(), Visit::Open(walk.chain.len()));
        let owner = own_type(name, generics).to_string();
        let mut finite = true;
        for (part, ty) in parts {
            walk.chain.push(Step {
                owner: owner.clone(),
                part,
                ty: ty.clone(),
            });
            finite = self.type_has_a_size(ty, walk);
            walk.chain.pop();
            if !finite {
                break;
            }
        }
        walk.visits.insert(name.to_string(), Visit::Done(finite));
        finite
    }

    /// Whether a value of type `ty` has a finite size. A pointer, a borrow, a tensor, a
    /// closure, a scalar and a generic parameter hold no struct by value.
    fn type_has_a_size(&self, ty: &Type, walk: &mut Walk) -> bool {
        let (name, args): (&crate::symbol::Symbol, &[Type]) = match ty {
            Type::Struct(name, _) | Type::Enum(name, _) => (name, &[]),
            Type::GenericInstance(base, args) => match base.as_ref() {
                Type::Struct(name, _) | Type::Enum(name, _) => (name, args.as_slice()),
                _ => return true,
            },
            Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => return self.type_has_a_size(inner, walk),
            _ => return true,
        };
        let base = base_name(name);
        if !self.has_a_size(base, walk) {
            return false;
        }
        // An argument that the declaration holds by value must have a size too.
        let held = self.held_parameters(base, walk);
        for (part, arg) in held.iter().zip(args) {
            let Some(part) = part else {
                continue;
            };
            walk.chain.push(Step {
                owner: ty.to_string(),
                part: part.clone(),
                ty: arg.clone(),
            });
            let finite = self.type_has_a_size(arg, walk);
            walk.chain.pop();
            if !finite {
                return false;
            }
        }
        true
    }

    /// For each parameter of the struct or enum `name`, the part that holds it by value, such
    /// as variant `Some` for the `T` of `Option<T>`. A `Vec<T>` holds its `T` through a
    /// pointer, so it gives `None` for it.
    fn held_parameters(&self, name: &str, walk: &mut Walk) -> Vec<Option<String>> {
        if let Some(held) = walk.held.get(name) {
            return held.clone();
        }
        let Some((generics, parts)) = self.parts_of(name) else {
            return Vec::new();
        };
        // A declaration with a size holds no instance of itself, so this does not come back
        // to `name`.
        assert!(
            matches!(walk.visits.get(name), Some(Visit::Done(true))),
            "the parameters of `{name}` are needed before it has a size"
        );
        let mut held = vec![None; generics.len()];
        for (part, ty) in parts {
            let mut found = Vec::new();
            self.parameters_held_by(ty, generics, walk, &mut found);
            for i in found {
                held[i].get_or_insert_with(|| part.clone());
            }
        }
        walk.held.insert(name.to_string(), held.clone());
        held
    }

    /// Adds to `found` the index in `generics` of each parameter that `ty` holds by value.
    fn parameters_held_by(
        &self,
        ty: &Type,
        generics: &GenericParams,
        walk: &mut Walk,
        found: &mut Vec<usize>,
    ) {
        match ty {
            // A parameter can be written as a plain name too.
            Type::Generic(name, _) | Type::Struct(name, _) | Type::Enum(name, _) => {
                found.extend(generics.iter().position(|g| g.name() == &**name));
            }
            Type::GenericInstance(base, args) => {
                if let Type::Struct(name, _) | Type::Enum(name, _) = base.as_ref() {
                    let inner = self.held_parameters(base_name(name), walk);
                    for (part, arg) in inner.iter().zip(args) {
                        if part.is_some() {
                            self.parameters_held_by(arg, generics, walk, found);
                        }
                    }
                }
            }
            Type::Pinned(inner, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner) => self.parameters_held_by(inner, generics, walk, found),
            _ => {}
        }
    }

    /// The parameters and the parts of the struct or enum `name`: its fields, or the payloads
    /// of its variants. `None` when no struct or enum has the name.
    fn parts_of(&self, name: &str) -> Option<(&GenericParams, Vec<(String, &Type)>)> {
        if let Some(s) = self.env.structs.get(name) {
            let parts = s
                .fields
                .iter()
                .map(|(f, t)| (format!("field `{f}`"), t))
                .collect();
            Some((s.generics.as_slice(), parts))
        } else if let Some(e) = self.env.enums.get(name) {
            let parts = e
                .variants
                .iter()
                .flat_map(|(v, payload)| {
                    payload
                        .iter()
                        .flatten()
                        .map(move |t| (format!("variant `{v}`"), t))
                })
                .collect();
            Some((e.generics.as_slice(), parts))
        } else {
            None
        }
    }
}

/// `List<T>` for the declaration of `List<T>`: its own parameters are its arguments.
fn own_type(name: &str, generics: &GenericParams) -> Type {
    let plain = Type::Struct(name.into(), None);
    if generics.is_empty() {
        return plain;
    }
    let params = generics
        .iter()
        .map(|g| Type::Generic(g.name().into(), None))
        .collect();
    Type::GenericInstance(Box::new(plain), params)
}

/// `Option` for `Option<Node>`.
fn base_name(name: &str) -> &str {
    name.split('<').next().unwrap_or(name)
}
