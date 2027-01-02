//===- projection.rs - Vx Compiler ------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `I::Item`: the associated type of a generic parameter. The parser reads it as a type
// variable named `I::Item`, so the substitution that instantiates a generic already replaces
// it, provided the mapping has an entry for it. This file adds that entry: once `I` is bound,
// the impl that applies to what `I` is says what `Item` is.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use std::collections::HashMap;

/// Every `P::A` written in `ty`.
pub(crate) fn projections_in(ty: &Type, out: &mut Vec<crate::symbol::Symbol>) {
    match ty {
        Type::Generic(name, _) if name.as_ref().contains("::") => out.push(name.clone()),
        Type::Ref(t, _)
        | Type::Borrow { inner: t, .. }
        | Type::Pointer(t, _, _)
        | Type::Verified(t)
        | Type::Distinct(t)
        | Type::DisjointRanges(t)
        | Type::Pinned(t, _) => projections_in(t, out),
        Type::GenericInstance(base, args) => {
            projections_in(base, out);
            args.iter().for_each(|a| projections_in(a, out));
        }
        Type::Function(params, ret, _) | Type::Closure(params, ret) => {
            params.iter().for_each(|p| projections_in(p, out));
            projections_in(ret, out);
        }
        _ => {}
    }
}

/// The type whose impl gives the trait `trait_name` to `ty`. A `&mut` to an iterator is an
/// iterator, as in Rust: `it.sum()` passes a `&mut` to `it` on.
fn type_with_the_impl<'t>(trait_name: &str, ty: &'t Type) -> &'t Type {
    match ty {
        Type::Borrow {
            inner,
            is_mut: true,
            ..
        } if trait_name == "Iterator" => type_with_the_impl(trait_name, inner),
        _ => ty,
    }
}

impl<'a> TypeChecker<'a> {
    /// Bind the projections of an instantiation of `callee`, whose signature is `params` and
    /// `ret`, and report the ones that disagree or that nothing binds. False when one did.
    pub(crate) fn resolve_projections_for(
        &mut self,
        callee: &str,
        params: &[&Type],
        ret: &Type,
        mapping: &mut HashMap<crate::symbol::Symbol, Type>,
        span: Option<crate::diagnostic::SourceSpan>,
    ) -> bool {
        if let Err(msg) = self.bind_projections(mapping) {
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3039,
                    format!("in the call to '{callee}': {msg}"),
                    span,
                );
            }
            return false;
        }
        let mut written = Vec::new();
        params.iter().for_each(|p| projections_in(p, &mut written));
        projections_in(ret, &mut written);
        for name in written {
            if mapping.contains_key(&name) {
                continue;
            }
            let (param, assoc) = name
                .as_ref()
                .split_once("::")
                .expect("a projection is spelled `P::A`");
            // A parameter nothing bound is reported where the binding failed.
            let Some(ty) = mapping.get(param) else {
                continue;
            };
            if !self.speculating {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E3040,
                    format!(
                        "in the call to '{callee}': `{name}` does not resolve, because no impl \
                         for `{ty}` binds an associated type named '{assoc}'"
                    ),
                    span,
                );
            }
            return false;
        }
        true
    }

    /// Does impl block `ib` apply to `ty`? The mapping it binds is left in `mapping`, with the
    /// block's own projections resolved.
    ///
    /// A projection written in the block's header, `impl<I, U> .. for Map<I, Closure1<I::Item, U>>`,
    /// is bound by unification like any other variable. That binding is a claim about `I`, so the
    /// block applies only when it agrees with what `I`'s own impl says.
    pub(crate) fn impl_applies(
        &mut self,
        ib: &decl::ImplBlock,
        ty: &Type,
        mapping: &mut HashMap<crate::symbol::Symbol, Type>,
    ) -> bool {
        self.unify_types(&ib.target_type, ty, mapping)
            && self.bind_projections(mapping).is_ok()
            && self.bind_from_bound_bindings(ib, mapping)
            && self.impl_bounds_hold(ib, mapping)
    }

    /// Bind a parameter that only a bound's binding names, `T` in
    /// `impl<T, I : Iterator<Item = &T>>`, from what `I`'s impl binds that associated type to.
    /// False when the two cannot agree: the block does not apply.
    fn bind_from_bound_bindings(
        &mut self,
        ib: &decl::ImplBlock,
        mapping: &mut HashMap<crate::symbol::Symbol, Type>,
    ) -> bool {
        for param in &ib.generics {
            let decl::GenericParam::Type { name, bounds } = param else {
                continue;
            };
            for bound in bounds {
                for (assoc, want) in &bound.bindings {
                    let key = crate::symbol::Symbol::from(format!("{name}::{assoc}").as_str());
                    if let Some(have) = mapping.get(&key).cloned() {
                        if !self.unify_types(want, &have, mapping) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Whether every bound on the block's parameters, `impl<I : DoubleEndedIterator> ..`, holds
    /// for what the parameter was bound to.
    fn impl_bounds_hold(
        &mut self,
        ib: &decl::ImplBlock,
        mapping: &HashMap<crate::symbol::Symbol, Type>,
    ) -> bool {
        for param in &ib.generics {
            let decl::GenericParam::Type { bounds, .. } = param else {
                continue;
            };
            let Some(bound_to) = mapping.get(param.name()) else {
                continue;
            };
            for bound in bounds {
                // `Float` and the like name no declared trait, so nothing here can decide them.
                if !self.env.traits.contains_key(&bound.trait_name) {
                    continue;
                }
                let bound = self.substitute_bound(bound, mapping);
                if !self.bound_holds(&bound, bound_to) {
                    return false;
                }
            }
        }
        true
    }

    /// Add an entry for `P::A` to `mapping` for every parameter `P` it binds and every associated
    /// type `A` an impl for `P`'s type binds. An entry already there, bound by unification from an
    /// argument, has to agree; the disagreement is the error.
    pub(crate) fn bind_projections(
        &mut self,
        mapping: &mut HashMap<crate::symbol::Symbol, Type>,
    ) -> Result<(), String> {
        let mut params: Vec<(crate::symbol::Symbol, Type)> = mapping
            .iter()
            .filter(|(k, _)| !k.as_ref().contains("::"))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        params.sort_by(|a, b| a.0.cmp(&b.0));
        for (param, ty) in params {
            for (assoc, bound) in self.associated_types_of(&ty)? {
                let key = crate::symbol::Symbol::from(format!("{param}::{assoc}").as_str());
                match mapping.get(&key) {
                    Some(existing) if *existing != bound => {
                        return Err(format!(
                            "`{key}` is {existing} here, but `{ty}` binds `{assoc}` to {bound}"
                        ));
                    }
                    Some(_) => {}
                    None => {
                        mapping.insert(key, bound);
                    }
                }
            }
        }
        Ok(())
    }

    /// What each impl that applies to `ty` binds its associated types to, in terms of `ty`.
    fn associated_types_of(
        &mut self,
        ty: &Type,
    ) -> Result<Vec<(crate::symbol::Symbol, Type)>, String> {
        // By trait name, so a report naming two of them does not change from run to run.
        let env = self.env;
        let mut keyed: Vec<(&crate::symbol::Symbol, &'a decl::ImplBlock)> = env
            .impls
            .iter()
            .flat_map(|(t, blocks)| blocks.iter().map(move |ib| (t, *ib)))
            .filter(|(_, ib)| !ib.assoc_bindings.is_empty())
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(b.0));
        let mut out: Vec<(crate::symbol::Symbol, Type)> = Vec::new();
        for (trait_name, ib) in keyed {
            let mut m = HashMap::new();
            if !self.impl_applies(ib, type_with_the_impl(trait_name, ty), &mut m) {
                continue;
            }
            for (assoc, bound) in &ib.assoc_bindings {
                let bound = bound.substitute(&m);
                if let Some((_, other)) = out.iter().find(|(a, _)| a == assoc) {
                    if *other != bound {
                        return Err(format!(
                            "`{ty}` has two associated types named `{assoc}`, {other} and {bound}, \
                             from two traits"
                        ));
                    }
                    continue;
                }
                out.push((assoc.clone(), bound));
            }
        }
        Ok(out)
    }

    /// `bound` with the generic parameters it names replaced by what `mapping` binds them to,
    /// since a bound can name them: `S : Sum<T>`, `I : Iterator<Item = T>`, or `Sum<I::Item>`.
    pub(crate) fn substitute_bound(
        &mut self,
        bound: &decl::TraitBound,
        mapping: &HashMap<crate::symbol::Symbol, Type>,
    ) -> decl::TraitBound {
        // The projections a bound can name, `I::Item`, are not in the mapping until bound. An
        // error here is reported where the call's own projections are resolved.
        let mut mapping = mapping.clone();
        let _ = self.bind_projections(&mut mapping);
        decl::TraitBound {
            trait_name: bound.trait_name.clone(),
            args: bound.args.iter().map(|a| a.substitute(&mapping)).collect(),
            bindings: bound
                .bindings
                .iter()
                .map(|(n, t)| (n.clone(), t.substitute(&mapping)))
                .collect(),
        }
    }

    /// Does `ty` meet `bound`, already substituted? Some impl of the bound's trait has to apply
    /// to `ty`, and when the bound gives the trait type arguments or associated-type bindings,
    /// that impl's have to be the same.
    pub(crate) fn bound_holds(&mut self, bound: &decl::TraitBound, ty: &Type) -> bool {
        // `Send` and `Sync` come from the fields, not only from impls.
        if let Some(which) = self.env.thread_trait(&bound.trait_name) {
            return self.has_thread_trait(ty, which);
        }
        // A `&T`, a raw pointer and a function value are `Copy` with no impl.
        if bound.trait_name.as_ref() == "Copy" {
            return self.is_copy(ty);
        }
        self.impl_for_bound(bound, ty).is_some()
    }

    /// The impl that makes `ty` meet `bound`, as for [`Self::bound_holds`].
    pub(crate) fn impl_for_bound(
        &mut self,
        bound: &decl::TraitBound,
        ty: &Type,
    ) -> Option<&'a decl::ImplBlock> {
        let wanted_args = &bound.args;
        let wanted_bindings = &bound.bindings;
        let ty = type_with_the_impl(&bound.trait_name, ty);
        let env = self.env;
        let blocks = env.impls.get(bound.trait_name.as_ref())?;
        blocks.iter().copied().find(|ib| {
            let mut impl_mapping = HashMap::new();
            if !self.impl_applies(ib, ty, &mut impl_mapping) {
                return false;
            }
            let args_agree = wanted_args.is_empty()
                || (ib.trait_args.len() == wanted_args.len()
                    && ib
                        .trait_args
                        .iter()
                        .zip(wanted_args)
                        .all(|(have, want)| have.substitute(&impl_mapping) == *want));
            let bindings_agree = wanted_bindings.iter().all(|(name, want)| {
                ib.assoc_bindings
                    .iter()
                    .any(|(n, have)| n == name && have.substitute(&impl_mapping) == *want)
            });
            args_agree && bindings_agree
        })
    }
}
