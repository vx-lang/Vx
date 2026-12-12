//===- decl_check submodule - Vx Compiler -----------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// `elementwise fn`: a method of a number that also applies to each element of a vector or a
// tensor of that number. Each element runs the method on its own, so the checker accepts the
// keyword only on a method that reads its numbers and changes nothing else.
//
//===----------------------------------------------------------------------===//

use super::super::*;

impl TypeChecker<'_> {
    /// Refuse `elementwise` where a method cannot apply to each element (E3076).
    pub fn check_elementwise_methods(&mut self) {
        let mut refusals: Vec<(String, crate::syntax::Span)> = Vec::new();
        let mut free: Vec<&Function> = self
            .env
            .syntax_functions
            .values()
            .copied()
            .filter(|f| f.elementwise)
            .collect();
        free.sort_by(|a, b| a.name.as_ref().cmp(b.name.as_ref()));
        for f in free {
            refusals.push((
                "a function that is not a method of a number has no elements to apply to. \
                 Remove `elementwise`"
                    .to_string(),
                f.span,
            ));
        }
        let mut methods: Vec<(&ImplBlock, &Function)> = self
            .env
            .impls
            .values()
            .flatten()
            .flat_map(|ib| ib.methods.iter().map(move |m| (*ib, m)))
            .filter(|(_, m)| m.elementwise)
            .collect();
        methods.sort_by(|a, b| a.1.name.as_ref().cmp(b.1.name.as_ref()));
        for (ib, m) in methods {
            if let Some(why) = self.elementwise_refusal(ib, m) {
                refusals.push((why, m.span));
            }
        }
        for (why, span) in refusals {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E3076,
                why,
                Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
            );
        }
    }

    /// Why `m`, a method of `ib`, cannot apply to each element, or `None` when it can.
    fn elementwise_refusal(&self, ib: &ImplBlock, m: &Function) -> Option<String> {
        let name = &m.name;
        let Type::Scalar(number) = &ib.target_type else {
            return Some(format!(
                "`{name}` is a method of {}, which is not a number. Only a method of a number can \
                 apply to each element",
                ib.target_type
            ));
        };
        if !m.generics.is_empty() {
            return Some(format!(
                "`{name}` has type parameters. An `elementwise fn` has none"
            ));
        }
        if !matches!(m.params.first(), Some((p, Type::Scalar(t))) if p.as_ref() == "self" && t == number)
        {
            return Some(format!(
                "`{name}` does not take `self : {number}` first. An `elementwise fn` takes the \
                 number itself, not a reference to it"
            ));
        }
        if let Some((p, t)) = m
            .params
            .iter()
            .skip(1)
            .find(|(_, t)| !matches!(t, Type::Scalar(_)))
        {
            return Some(format!(
                "parameter `{p}` of `{name}` is {t}. Each parameter of an `elementwise fn` is a \
                 number"
            ));
        }
        if !matches!(m.return_type, Type::Scalar(_)) {
            return Some(format!(
                "`{name}` returns {}. An `elementwise fn` returns one number",
                m.return_type
            ));
        }
        if m.is_unsafe {
            return Some(format!(
                "`{name}` is `unsafe`. An `elementwise fn` needs no contract from its caller"
            ));
        }
        let key: crate::symbol::Symbol = crate::hir::provenance::method_key(ib, name).into();
        if !self.env.spawn_pure.contains_key(&key) {
            return Some(format!(
                "`{name}` writes more than its own local variables, or calls a function that \
                 does. Each element runs the method on its own, so the method must change \
                 nothing else"
            ));
        }
        None
    }
}
