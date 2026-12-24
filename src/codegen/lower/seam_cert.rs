//===- seam_cert.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Seam certificate emission: transport a host-proven relation across a host->device
// `spawn` seam as an `llvm.intr.assume` at the kernel entry.
//
// The companion `crate::hir::seam` engine *verifies* that a boundary contract survives
// a transfer. This is the inverse, generative direction the boundary thesis calls for:
// a relation the host has *proven* (the condition of an `assert`, discharged by the
// host prover) is opaque to the device backend once it crosses the launch boundary as
// runtime kernel arguments. We re-materialize that relation inside the kernel body as
// `llvm.intr.assume(<relation>)`, so the device compiler's `-O3` can fold on it (e.g.
// prove a causal-mask guard constant-false and DCE the masked block) — a fold it
// provably cannot reach without the certificate.
//
// This is sound by construction: we only transport facts the host already proved (an
// `assert`), and only when every variable the relation names is one the kernel body
// itself references — so each operand of the re-lowered condition resolves to an SSA
// value the body can already see (and that dominates the assume). Gated behind
// `vxc --emit-seam-certs`; off by default, ordinary lowering is untouched.
//
//===----------------------------------------------------------------------===//

use super::*;
use crate::syntax::{Expr, IdentifierExpr, Statement};
use melior::ir::operation::OperationBuilder;
use std::collections::HashSet;

/// What an identifier names: a local, by its ID, or a name that is not a local, such as a
/// constant.
#[derive(PartialEq, Eq, Hash)]
enum Named {
    Local(LocalId),
    Other(crate::symbol::Symbol),
}

fn named(gen: &MeliorGenerator<'_>, id: &IdentifierExpr) -> Named {
    match gen.local_of(id) {
        Some(local) => Named::Local(local),
        None => Named::Other(id.name.clone()),
    }
}

/// Emit an `llvm.intr.assume` at the entry of a device kernel body for each host-proven
/// `assert` fact the kernel actually depends on. Returns the block to continue lowering
/// the body into (unchanged for the simple boolean facts we transport). Called at the
/// top of a device `spawn`'s region, before its statements are lowered, so the assume
/// dominates the guard it is meant to fold.
pub(crate) fn emit_seam_certificates<'c>(
    gen: &mut MeliorGenerator<'c>,
    stmts: &[Statement],
    ret: &Option<Box<Expr>>,
    mut body_block: melior::ir::BlockRef<'c, 'c>,
) -> Result<melior::ir::BlockRef<'c, 'c>, LowerError> {
    if gen.assert_facts.is_empty() {
        return Ok(body_block);
    }

    // Variables the kernel body references. A fact is only transportable if all of its
    // variables appear here: that guarantees each operand of the re-lowered relation
    // resolves to a captured, body-usable SSA value (see module note on soundness).
    let mut body_idents = HashSet::new();
    let mut note = |id: &IdentifierExpr| {
        body_idents.insert(named(gen, id));
    };
    for s in stmts {
        each_ident_in_stmt(s, &mut note);
    }
    if let Some(r) = ret {
        each_ident(r, &mut note);
    }

    // Clone out of `gen` so we can borrow `gen` mutably to lower each fact.
    let facts = gen.assert_facts.clone();
    for fact in &facts {
        let mut fact_idents = HashSet::new();
        each_ident(fact, &mut |id| {
            fact_idents.insert(named(gen, id));
        });
        // A fact with no variables carries nothing across the boundary; a fact naming a
        // variable the kernel does not use is not this kernel's obligation to assume.
        if fact_idents.is_empty() || !fact_idents.iter().all(|id| body_idents.contains(id)) {
            continue;
        }

        // Re-lower the proven condition inside the kernel body to an `i1`, then assume it.
        let (cond, cond_ty, new_block) = gen.generate_expr(fact, body_block)?;
        body_block = new_block;
        if cond_ty != gen.i1_ty {
            // Not a boolean relation we can hand to `llvm.intr.assume`; skip it rather
            // than emit an ill-typed op.
            continue;
        }
        // `llvm.intr.assume` carries optional LLVM operand bundles; the verifier requires
        // the (empty, here) `op_bundle_sizes` array even with no bundle operands.
        let empty_bundle_sizes = melior::ir::Attribute::parse(gen.context, "array<i32>")
            .ok_or_else(|| LowerError::from("failed to parse array<i32> for assume".to_string()))?;
        let assume = OperationBuilder::new("llvm.intr.assume", gen.loc())
            .add_operands(&[cond])
            .add_attributes(&[(
                melior::ir::Identifier::new(gen.context, "op_bundle_sizes"),
                empty_bundle_sizes,
            )])
            .build()?;
        body_block.append_operation(assume);
    }
    Ok(body_block)
}

/// Calls `f` on every `Expr::Identifier` reachable from `e`. Best-effort over the
/// structurally-recursive variants that carry value expressions; variants that cannot name
/// a transported host variable (literals, type/topology nodes, nested spawns) contribute
/// nothing. Under-collecting is safe — it only suppresses a certificate, never emits a
/// wrong one.
pub(crate) fn each_ident<'a>(e: &'a Expr, f: &mut dyn FnMut(&'a IdentifierExpr)) {
    match e {
        Expr::Identifier(i) => f(i),
        Expr::RelationalOp(b) => {
            each_ident(&b.lhs, f);
            each_ident(&b.rhs, f);
        }
        Expr::BinaryOp(b) => {
            each_ident(&b.lhs, f);
            each_ident(&b.rhs, f);
        }
        Expr::LogicalOp(b) => {
            each_ident(&b.lhs, f);
            each_ident(&b.rhs, f);
        }
        Expr::UnaryOp(u) => each_ident(&u.expr, f),
        Expr::Dereference(d) => each_ident(&d.expr, f),
        Expr::Borrow(b) => each_ident(&b.expr, f),
        Expr::AsCast(c) => each_ident(&c.expr, f),
        Expr::IndexAccess(a) => {
            each_ident(&a.base, f);
            each_ident(&a.index, f);
        }
        Expr::MemberAccess(m) => each_ident(&m.base, f),
        Expr::FunctionCall(c) => {
            for a in &c.args {
                each_ident(a, f);
            }
        }
        Expr::MethodCall(c) => {
            each_ident(&c.base, f);
            for a in &c.args {
                each_ident(a, f);
            }
        }
        Expr::If(i) => {
            each_ident(&i.cond, f);
            for s in &i.then_block {
                each_ident_in_stmt(s, f);
            }
            if let Some(eb) = &i.else_block {
                for s in eb {
                    each_ident_in_stmt(s, f);
                }
            }
        }
        _ => {}
    }
}

/// Calls `f` on each identifier that a statement uses (recursing into its expressions and
/// nested blocks). Assignment targets are included: a variable written in the body is
/// still a variable the body depends on.
pub(crate) fn each_ident_in_stmt<'a>(s: &'a Statement, f: &mut dyn FnMut(&'a IdentifierExpr)) {
    match s {
        Statement::LetDecl(l) => each_ident(&l.expr, f),
        Statement::ExprStmt(e) => each_ident(&e.expr, f),
        Statement::Return(r) => {
            if let Some(e) = &r.expr {
                each_ident(e, f);
            }
        }
        Statement::Assert(a) => each_ident(&a.expr, f),
        Statement::Assign(a) => {
            each_ident(&a.lhs, f);
            each_ident(&a.rhs, f);
        }
        Statement::CompoundAssign(a) => {
            each_ident(&a.lhs, f);
            each_ident(&a.rhs, f);
        }
        Statement::ForLoop(l) => {
            each_ident(&l.iterable, f);
            for s in &l.body {
                each_ident_in_stmt(s, f);
            }
        }
        Statement::Loop(l) => {
            for s in &l.body {
                each_ident_in_stmt(s, f);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::Symbol;
    use crate::syntax::types::Span;
    use crate::syntax::{IdentifierExpr, RelationalOp, RelationalOpExpr};

    fn sp() -> Span {
        Span {
            line: 1,
            column: 1,
            length: 1,
            expansion: 0,
        }
    }
    fn id(name: &str) -> Expr {
        Expr::Identifier(IdentifierExpr::new(Symbol::from(name), sp()))
    }
    fn gt(l: Expr, r: Expr) -> Expr {
        Expr::RelationalOp(RelationalOpExpr {
            lhs: Box::new(l),
            op: RelationalOp::Gt,
            rhs: Box::new(r),
            span: sp(),
            operand_ty: None,
        })
    }

    fn names_in(e: &Expr) -> HashSet<String> {
        let mut out = HashSet::new();
        each_ident(e, &mut |i| {
            out.insert(i.name.to_string());
        });
        out
    }

    #[test]
    fn collects_both_operands_of_a_relation() {
        // The certificate condition `kblk_start > qblk_end` names exactly its two vars.
        let e = gt(id("kblk_start"), id("qblk_end"));
        let out = names_in(&e);
        assert_eq!(out.len(), 2);
        assert!(out.contains("kblk_start") && out.contains("qblk_end"));
    }

    #[test]
    fn relevance_filter_matches_when_body_uses_the_fact_vars() {
        // A fact is transportable iff every var it names is referenced by the kernel body.
        let fact_ids = names_in(&gt(id("a"), id("b")));

        // Body that uses a and b: transportable.
        let body_ids = names_in(&gt(id("a"), id("b")));
        assert!(fact_ids.iter().all(|v| body_ids.contains(v)));

        // Body that uses only an unrelated var c: not transportable.
        let body_ids2 = names_in(&gt(id("c"), id("c")));
        assert!(!fact_ids.iter().all(|v| body_ids2.contains(v)));
    }
}
