//===- api_diff.rs - Vx Compiler -------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Compare the interfaces of two versions of a library, read from their `.vxlib` files, and find
// the smallest safe version bump. An added item needs a minor release. A removed item, or a
// change that breaks a caller, needs a major one. Anything else is a patch.
//
// Items are matched by name. An item's GID includes a hash of the path the library was compiled
// from, so one library built in two directories has two sets of GIDs.
//
// Only a `pub` function, method, struct, enum, trait or constant is API, because a program can
// call or name no other item through a `.vxlib`. A change to any other item is no change to the
// interface.
//
//===----------------------------------------------------------------------===//

use crate::gid::{TypeId, Visibility};
use crate::registry::{ConstSig, FnSig, ImmutableGlobalRegistry, StructFields, TraitSig};
use crate::symbol::Symbol;
use crate::syntax::ElementType;
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

/// The part of a version number that a release must raise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Bump {
    Patch,
    Minor,
    Major,
}

impl fmt::Display for Bump {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Bump::Patch => "patch",
            Bump::Minor => "minor",
            Bump::Major => "major",
        })
    }
}

/// One difference between two interfaces, and the bump it needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    pub bump: Bump,
    pub description: String,
}

/// Every difference between two interfaces.
#[derive(Debug, Default)]
pub struct ApiDiff {
    pub changes: Vec<Change>,
}

impl ApiDiff {
    /// The bump of the release: the largest bump of its changes, and at least a patch.
    pub fn bump(&self) -> Bump {
        self.changes
            .iter()
            .map(|c| c.bump)
            .max()
            .unwrap_or(Bump::Patch)
    }

    fn push(&mut self, bump: Bump, description: String) {
        self.changes.push(Change { bump, description });
    }
}

/// What a `.vxlib` does not hold, so a comparison cannot see a change to it.
pub const NOT_COMPARED: &str = "enums whose variants carry data, a float constant that is not a \
                                 literal, the bounds of generic parameters, the type parameters of \
                                 a trait method, and `requires` and `ensures`";

/// Read the interface that `vxc --emit-interface` wrote to `path`.
pub fn read_interface(path: &Path) -> Result<ImmutableGlobalRegistry, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let metadata = crate::metadata::VxMetadata::load_from_buffer(&bytes)
        .map_err(|e| format!("{} is not a .vxlib file: {e}", path.display()))?;
    crate::metadata::deserialize_registry_interface(metadata.interface_data)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// Compare the interface of an old version of a library with the interface of a new one.
pub fn diff(old: &ImmutableGlobalRegistry, new: &ImmutableGlobalRegistry) -> ApiDiff {
    let mut diff = ApiDiff::default();
    compare_functions(&mut diff, "function", &functions(old), &functions(new));
    compare_functions(&mut diff, "method", &methods(old), &methods(new));
    compare_structs(&mut diff, &structs(old), &structs(new));
    compare_enums(&mut diff, &enums(old), &enums(new));
    compare_traits(&mut diff, &by_name(&old.traits), &by_name(&new.traits));
    compare_consts(&mut diff, &by_name(&old.consts), &by_name(&new.consts));
    diff
}

fn by_name<T>(table: &rustc_hash::FxHashMap<Symbol, T>) -> BTreeMap<String, &T> {
    table
        .iter()
        .map(|(name, t)| (name.to_string(), t))
        .collect()
}

fn functions(r: &ImmutableGlobalRegistry) -> BTreeMap<String, &FnSig> {
    r.fn_sigs
        .iter()
        .map(|(name, sig)| (name.to_string(), sig))
        .collect()
}

fn methods(r: &ImmutableGlobalRegistry) -> BTreeMap<String, &FnSig> {
    r.methods
        .iter()
        .map(|((receiver, name), sig)| (format!("{}::{name}", type_name(r, *receiver)), sig))
        .collect()
}

fn structs(r: &ImmutableGlobalRegistry) -> BTreeMap<String, &StructFields> {
    r.structs
        .iter()
        .map(|(id, fields)| (type_name(r, *id), fields))
        .collect()
}

/// Each enum, with its variants and whether it is `pub`.
fn enums(r: &ImmutableGlobalRegistry) -> BTreeMap<String, (&Vec<Symbol>, bool)> {
    r.enum_variants
        .iter()
        .map(|(name, variants)| {
            let level = r
                .enum_levels
                .get(name)
                .unwrap_or_else(|| panic!("the enum {name} has no level"));
            let public = level.visibility == Visibility::Public;
            (name.to_string(), (variants, public))
        })
        .collect()
}

/// The name of type `id` in the interface `r`. A struct or an enum has a layout or an index
/// entry that carries its name. A scalar such as `f32` has a fixed GID.
fn type_name(r: &ImmutableGlobalRegistry, id: TypeId) -> String {
    if let Some(def) = r.layouts.get(&id) {
        return def.name.clone();
    }
    let indexed = r
        .module_indices
        .values()
        .flat_map(|names| names.iter())
        .find(|(_, gid)| **gid == id);
    if let Some((name, _)) = indexed {
        return name.to_string();
    }
    scalars()
        .into_iter()
        .find(|e| crate::hir::flatten::scalar_gid(e) == id)
        .map(|e| e.to_string())
        .unwrap_or_else(|| format!("{id:?}"))
}

/// The scalar types a method can be declared on. A scalar missing here prints as its GID.
fn scalars() -> [ElementType; 24] {
    use ElementType::*;
    [
        F16, F32, F64, BF16, F8E4M3, F8E5M2, F4E2M1, F8E8M0, I4, U4, I8, U8, I16, U16, I32, U32,
        I64, U64, I128, U128, I256, U256, USize, Bool,
    ]
}

/// The parameter types and the return type, which a caller depends on.
fn shape(sig: &FnSig) -> (Vec<String>, String) {
    let params = sig.params.iter().map(|t| t.to_string()).collect();
    (params, sig.ret_ty.to_string())
}

fn signature(sig: &FnSig) -> String {
    let (params, ret) = shape(sig);
    let unsafe_ = if sig.is_unsafe { "unsafe " } else { "" };
    format!("{unsafe_}fn({}) -> {ret}", params.join(", "))
}

fn compare_functions(
    diff: &mut ApiDiff,
    kind: &str,
    old: &BTreeMap<String, &FnSig>,
    new: &BTreeMap<String, &FnSig>,
) {
    let public = |sig: &FnSig| sig.visibility == Visibility::Public;
    for (name, old_sig) in old.iter().filter(|(_, sig)| public(sig)) {
        let Some(new_sig) = new.get(name) else {
            diff.push(Bump::Major, format!("{kind} `{name}` was removed"));
            continue;
        };
        if !public(new_sig) {
            diff.push(Bump::Major, format!("{kind} `{name}` is no longer `pub`"));
            continue;
        }
        if shape(old_sig) != shape(new_sig) {
            diff.push(
                Bump::Major,
                format!(
                    "{kind} `{name}` changed from `{}` to `{}`",
                    signature(old_sig),
                    signature(new_sig)
                ),
            );
        } else if old_sig.ret_prov != new_sig.ret_prov {
            // A caller's borrow check depends on which parameter a returned reference comes
            // from. A new signature already counts as major, so this is checked only without one.
            diff.push(
                Bump::Major,
                format!(
                    "the reference that {kind} `{name}` returns comes from a different parameter"
                ),
            );
        }
        match (old_sig.is_unsafe, new_sig.is_unsafe) {
            (false, true) => diff.push(Bump::Major, format!("{kind} `{name}` became unsafe")),
            (true, false) => diff.push(Bump::Minor, format!("{kind} `{name}` is no longer unsafe")),
            _ => {}
        }
    }
    for (name, _) in new.iter().filter(|(_, sig)| public(sig)) {
        match old.get(name) {
            None => diff.push(Bump::Minor, format!("{kind} `{name}` was added")),
            Some(old_sig) if !public(old_sig) => {
                diff.push(Bump::Minor, format!("{kind} `{name}` became `pub`"))
            }
            Some(_) => {}
        }
    }
}

fn compare_structs(
    diff: &mut ApiDiff,
    old: &BTreeMap<String, &StructFields>,
    new: &BTreeMap<String, &StructFields>,
) {
    let fields = |s: &StructFields| -> BTreeMap<String, String> {
        s.fields
            .iter()
            .map(|(name, ty)| (name.to_string(), ty.to_string()))
            .collect()
    };
    let public = |s: &StructFields| s.level.visibility == Visibility::Public;
    for (name, old_struct) in old.iter().filter(|(_, s)| public(s)) {
        let Some(new_struct) = new.get(name) else {
            diff.push(Bump::Major, format!("struct `{name}` was removed"));
            continue;
        };
        if !public(new_struct) {
            diff.push(Bump::Major, format!("struct `{name}` is no longer `pub`"));
            continue;
        }
        if old_struct.generics != new_struct.generics {
            let list = |s: &StructFields| {
                s.generics
                    .iter()
                    .map(|g| g.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            diff.push(
                Bump::Major,
                format!(
                    "struct `{name}` changed its type parameters from `<{}>` to `<{}>`",
                    list(old_struct),
                    list(new_struct)
                ),
            );
        }
        let (old_fields, new_fields) = (fields(old_struct), fields(new_struct));
        for (field, old_ty) in &old_fields {
            match new_fields.get(field) {
                None => diff.push(
                    Bump::Major,
                    format!("field `{field}` of struct `{name}` was removed"),
                ),
                Some(new_ty) if new_ty != old_ty => diff.push(
                    Bump::Major,
                    format!(
                        "field `{field}` of struct `{name}` changed from `{old_ty}` to `{new_ty}`"
                    ),
                ),
                Some(_) => {}
            }
        }
        // Other packages can read or change a field only when its level to do so is `pub`. A
        // field that no other package can use still sets the layout, so the checks above count
        // every field.
        for (field, _) in old_struct.fields.iter() {
            let (Some(was), Some(is)) =
                (old_struct.field_level(field), new_struct.field_level(field))
            else {
                continue;
            };
            let public = |v| v == Visibility::Public;
            for (what, before, after) in
                [("read", was.read, is.read), ("change", was.write, is.write)]
            {
                match (public(before), public(after)) {
                    (true, false) => diff.push(
                        Bump::Major,
                        format!("other packages can no longer {what} field `{field}` of struct `{name}`"),
                    ),
                    (false, true) => diff.push(
                        Bump::Minor,
                        format!("other packages can now {what} field `{field}` of struct `{name}`"),
                    ),
                    _ => {}
                }
            }
        }
        // A struct literal must give every field, so a new field breaks the code that builds one.
        for field in new_fields.keys().filter(|f| !old_fields.contains_key(*f)) {
            diff.push(
                Bump::Major,
                format!("struct `{name}` has a new field `{field}`, which code that builds a `{name}` must now give"),
            );
        }
    }
    for (name, _) in new.iter().filter(|(_, s)| public(s)) {
        match old.get(name) {
            None => diff.push(Bump::Minor, format!("struct `{name}` was added")),
            Some(old_struct) if !public(old_struct) => {
                diff.push(Bump::Minor, format!("struct `{name}` became `pub`"))
            }
            Some(_) => {}
        }
    }
}

fn compare_enums(
    diff: &mut ApiDiff,
    old: &BTreeMap<String, (&Vec<Symbol>, bool)>,
    new: &BTreeMap<String, (&Vec<Symbol>, bool)>,
) {
    for (name, (old_variants, _)) in old.iter().filter(|(_, (_, public))| *public) {
        let Some((new_variants, new_public)) = new.get(name) else {
            diff.push(Bump::Major, format!("enum `{name}` was removed"));
            continue;
        };
        if !new_public {
            diff.push(Bump::Major, format!("enum `{name}` is no longer `pub`"));
            continue;
        }
        for variant in old_variants.iter().filter(|v| !new_variants.contains(v)) {
            diff.push(
                Bump::Major,
                format!("variant `{name}::{variant}` was removed"),
            );
        }
        // A `match` must cover every variant, so a new variant breaks a match that names each one.
        for variant in new_variants.iter().filter(|v| !old_variants.contains(v)) {
            diff.push(
                Bump::Major,
                format!("enum `{name}` has a new variant `{variant}`, which a `match` on `{name}` must now cover"),
            );
        }
        let kept = |a: &[Symbol], b: &[Symbol]| -> Vec<Symbol> {
            a.iter().filter(|v| b.contains(v)).cloned().collect()
        };
        if kept(old_variants, new_variants) != kept(new_variants, old_variants) {
            diff.push(
                Bump::Major,
                format!("the variants of enum `{name}` changed their order"),
            );
        }
    }
    for (name, _) in new.iter().filter(|(_, (_, public))| *public) {
        match old.get(name) {
            None => diff.push(Bump::Minor, format!("enum `{name}` was added")),
            Some((_, false)) => diff.push(Bump::Minor, format!("enum `{name}` became `pub`")),
            Some(_) => {}
        }
    }
}

fn compare_traits(
    diff: &mut ApiDiff,
    old: &BTreeMap<String, &TraitSig>,
    new: &BTreeMap<String, &TraitSig>,
) {
    let public = |t: &TraitSig| t.level.visibility == Visibility::Public;
    let signature = |m: &crate::registry::TraitMethodSig| {
        let params: Vec<String> = m.params.iter().map(|t| t.to_string()).collect();
        format!("fn({}) -> {}", params.join(", "), m.ret_ty)
    };
    for (name, old_trait) in old.iter().filter(|(_, t)| public(t)) {
        let Some(new_trait) = new.get(name) else {
            diff.push(Bump::Major, format!("trait `{name}` was removed"));
            continue;
        };
        if !public(new_trait) {
            diff.push(Bump::Major, format!("trait `{name}` is no longer `pub`"));
            continue;
        }
        match (old_trait.sealed, new_trait.sealed) {
            (false, true) => diff.push(
                Bump::Major,
                format!(
                    "trait `{name}` became sealed, so other packages can no longer implement it"
                ),
            ),
            (true, false) => diff.push(Bump::Minor, format!("trait `{name}` is no longer sealed")),
            _ => {}
        }
        // Only the package of a sealed trait implements it. So a change that each impl must follow
        // breaks no other package.
        let (for_impls, kind, each) = match old_trait.sealed {
            true => (Bump::Minor, "sealed trait", ""),
            false => (Bump::Major, "trait", ", which each impl must now "),
        };
        if old_trait.generics != new_trait.generics {
            let list = |t: &TraitSig| {
                let names: Vec<&str> = t.generics.iter().map(|g| g.as_ref()).collect();
                names.join(", ")
            };
            diff.push(
                Bump::Major,
                format!(
                    "trait `{name}` changed its type parameters from `<{}>` to `<{}>`",
                    list(old_trait),
                    list(new_trait)
                ),
            );
        }
        for assoc in (old_trait.assoc_types.iter()).filter(|a| !new_trait.assoc_types.contains(a)) {
            diff.push(
                Bump::Major,
                format!("associated type `{name}::{assoc}` was removed"),
            );
        }
        // Each impl in another package must bind a new associated type.
        for assoc in (new_trait.assoc_types.iter()).filter(|a| !old_trait.assoc_types.contains(a)) {
            let bind = if each.is_empty() {
                String::new()
            } else {
                format!("{each}bind")
            };
            diff.push(
                for_impls,
                format!("{kind} `{name}` has a new associated type `{assoc}`{bind}"),
            );
        }
        let methods = |t: &'_ TraitSig| -> BTreeMap<String, crate::registry::TraitMethodSig> {
            (t.methods.iter())
                .map(|m| (m.name.to_string(), m.clone()))
                .collect()
        };
        let (old_methods, new_methods) = (methods(old_trait), methods(new_trait));
        for (method, old_m) in &old_methods {
            let Some(new_m) = new_methods.get(method) else {
                diff.push(
                    Bump::Major,
                    format!("method `{name}::{method}` was removed"),
                );
                continue;
            };
            if signature(old_m) != signature(new_m) {
                diff.push(
                    Bump::Major,
                    format!(
                        "method `{name}::{method}` changed from `{}` to `{}`",
                        signature(old_m),
                        signature(new_m)
                    ),
                );
            }
            match (old_m.has_default, new_m.has_default) {
                (true, false) if !old_trait.sealed => diff.push(
                    Bump::Major,
                    format!("method `{name}::{method}` lost its default body, so each impl must now give it"),
                ),
                (false, true) => diff.push(
                    Bump::Minor,
                    format!("method `{name}::{method}` has a default body now"),
                ),
                _ => {}
            }
        }
        // Each impl in another package must give a new method that has no default body.
        for (method, new_m) in new_methods
            .iter()
            .filter(|(m, _)| !old_methods.contains_key(*m))
        {
            if new_m.has_default {
                diff.push(
                    Bump::Minor,
                    format!("trait `{name}` has a new method `{method}` with a default body"),
                );
            } else {
                let give = if each.is_empty() {
                    String::new()
                } else {
                    format!("{each}give")
                };
                diff.push(
                    for_impls,
                    format!("{kind} `{name}` has a new method `{method}`{give}"),
                );
            }
        }
    }
    for (name, _) in new.iter().filter(|(_, t)| public(t)) {
        match old.get(name) {
            None => diff.push(Bump::Minor, format!("trait `{name}` was added")),
            Some(old_trait) if !public(old_trait) => {
                diff.push(Bump::Minor, format!("trait `{name}` became `pub`"))
            }
            Some(_) => {}
        }
    }
}

fn compare_consts(
    diff: &mut ApiDiff,
    old: &BTreeMap<String, &ConstSig>,
    new: &BTreeMap<String, &ConstSig>,
) {
    let public = |c: &ConstSig| c.level.visibility == Visibility::Public;
    let value = |c: &ConstSig| match &c.value {
        Ok(value) => value.to_string(),
        Err(_) => "unknown".to_string(),
    };
    for (name, old_const) in old.iter().filter(|(_, c)| public(c)) {
        let Some(new_const) = new.get(name) else {
            diff.push(Bump::Major, format!("constant `{name}` was removed"));
            continue;
        };
        if !public(new_const) {
            diff.push(Bump::Major, format!("constant `{name}` is no longer `pub`"));
            continue;
        }
        if old_const.ty != new_const.ty {
            diff.push(
                Bump::Major,
                format!(
                    "constant `{name}` changed its type from `{}` to `{}`",
                    old_const.ty, new_const.ty
                ),
            );
        } else if old_const.value != new_const.value {
            // A program puts the value in its own code, so a program built with the old value
            // keeps it.
            diff.push(
                Bump::Major,
                format!(
                    "constant `{name}` changed its value from `{}` to `{}`, and a program built \
                     with the old value keeps it",
                    value(old_const),
                    value(new_const)
                ),
            );
        }
    }
    for (name, _) in new.iter().filter(|(_, c)| public(c)) {
        match old.get(name) {
            None => diff.push(Bump::Minor, format!("constant `{name}` was added")),
            Some(old_const) if !public(old_const) => {
                diff.push(Bump::Minor, format!("constant `{name}` became `pub`"))
            }
            Some(_) => {}
        }
    }
}
