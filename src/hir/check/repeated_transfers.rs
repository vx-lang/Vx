//===- check submodule - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// W1041: a `transfer` in a loop of host code copies its source on each pass. When the loop does
// not change the source, each copy after the first has the same values, so the `transfer` can go
// before the loop. A loop that uses the variable in another way gets no warning, because the use
// can change it: a function can change a tensor through a `&`, for example with an atomic. The
// check sees one function only.
//
//===----------------------------------------------------------------------===//

use super::super::*;

/// A `transfer` in a loop that copies from a variable declared before the loop.
#[derive(Clone)]
pub(crate) struct TransferInLoop {
    variable: String,
    /// What the `transfer` copies, as the warning names it: `v` or `v.f`.
    source: String,
    /// Where the copy goes, as the warning names it.
    target: String,
    span: Span,
}

impl TypeChecker<'_> {
    /// Records a `transfer` of `source` in the innermost loop. The end of the loop decides W1041.
    pub(crate) fn note_transfer_in_a_loop(&mut self, source: &Expr, target: String, span: &Span) {
        let loops = self.borrow.loop_exits.len();
        // The check is for host code, where a copy from a GPU also waits for the GPU.
        if self.speculating || loops == 0 || !matches!(self.active_topology, Topology::CPU) {
            return;
        }
        let Some((id, text)) = copied_place(source) else {
            return;
        };
        let variable = id.name.as_ref();
        let outer_depth = self.borrow.loop_exits[loops - 1].outer_depth;
        let Some(local) = self.local_of_use(id) else {
            return;
        };
        if !self.is_a_local_of_the_first_scopes(local, outer_depth) {
            return;
        }
        // A reference from before the loop, for example in a closure, can change the variable.
        let borrowers = self.borrow.borrowers_of(&self.borrowed_var_of_use(id));
        if (borrowers.iter()).any(|h| {
            h.local
                .is_some_and(|l| self.is_a_local_of_the_first_scopes(l, outer_depth))
        }) {
            return;
        }
        let transfer = TransferInLoop {
            variable: variable.to_string(),
            source: text,
            target,
            span: *span,
        };
        self.borrow.loop_exits[loops - 1].transfers.push(transfer);
    }

    /// W1041 for each `transfer` in the loop `body` whose variable the loop uses in no other way.
    pub(crate) fn warn_repeated_transfers(
        &mut self,
        transfers: Vec<TransferInLoop>,
        body: &[Statement],
    ) {
        for t in transfers {
            if uses(body, &t.variable) {
                continue;
            }
            self.errors.warn(
                crate::diagnostic::DiagnosticCode::W1041,
                format!(
                    "the loop does not change `{}`, so this `transfer` copies the same values to \
                     {} on each pass. Put the `transfer` before the loop.",
                    t.source, t.target
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&t.span)),
            );
        }
    }
}

/// The variable that a `transfer` of `source` copies, and the place in it: `v` for `v`, `&v` and
/// `v.clone()`, and `v.f` for a field.
fn copied_place(source: &Expr) -> Option<(&IdentifierExpr, String)> {
    match source {
        Expr::Identifier(id) => Some((id, id.name.to_string())),
        Expr::Borrow(b) if !b.is_mut => copied_place(&b.expr),
        Expr::MethodCall(m) if is_clone(m) => copied_place(&m.base),
        Expr::MemberAccess(m) => {
            copied_place(&m.base).map(|(v, base)| (v, format!("{base}.{}", m.member)))
        }
        _ => None,
    }
}

fn is_clone(m: &MethodCallExpr) -> bool {
    m.method_name.as_ref() == "clone" && m.args.is_empty()
}

/// Whether `body` uses `name` other than as the source of a `transfer`. A use can change the
/// variable: an assignment, a write in a region, or a call that gets a `&` to it. A closure that
/// captures the variable uses it too.
fn uses(body: &[Statement], name: &str) -> bool {
    let mut used = false;
    crate::syntax::expr::visit_exprs_pruned(body, &mut |e| match e {
        Expr::Transfer(t)
            if copied_place(&t.expr).is_some_and(|(v, _)| v.name.as_ref() == name) =>
        {
            false
        }
        Expr::Identifier(id) => {
            used |= id.name.as_ref() == name;
            true
        }
        _ => true,
    });
    used
}
