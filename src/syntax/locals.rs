//===- locals.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each local variable of a function gets an ID of its own. A `let` that hides another variable
// declares a new ID, so a pass that keys its facts by ID cannot mix the two variables up.
// `number_locals` gives the IDs once, after macro expansion.
//
//===----------------------------------------------------------------------===//

use super::*;
use crate::symbol::Symbol;
use std::collections::HashMap;

/// A local variable of one function. The number indexes [`Function::locals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LocalId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalKind {
    Param,
    /// `n` in a parameter type `Tensor<f32, [?n]>`.
    Extent,
    Let,
    For,
    /// A name in a `match` pattern.
    Pattern,
    ClosureParam,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalInfo {
    pub name: Symbol,
    pub kind: LocalKind,
}

/// Gives an ID to each local of each function of `module`, and to each use of one.
pub fn number_locals_in(module: &mut Program) {
    let impls = module.impls.iter_mut().flat_map(|i| i.methods.iter_mut());
    let transfers = module
        .transfer_impls
        .iter_mut()
        .flat_map(|t| t.methods.iter_mut());
    for f in module.functions.iter_mut().chain(impls).chain(transfers) {
        number_locals(f);
    }
}

/// Gives an ID to each local of `f`: the parameters first, in order, then the extent names of
/// their types, then the others in the order they are written. A use of a local gets the ID of
/// the binder it refers to.
pub fn number_locals(f: &mut Function) {
    let mut n = Numbering::default();
    n.open();
    for (name, _) in &f.params {
        n.declare(name, LocalKind::Param);
    }
    for name in distinct_extent_names(&f.params) {
        n.declare(&name, LocalKind::Extent);
    }
    f.requires.iter_mut().for_each(|e| n.expr(e));
    f.ensures.iter_mut().for_each(|e| n.expr(e));
    n.stmts(&mut f.body);
    f.locals = n.locals;
}

/// The extent names of `params`, each once, in order. Two parameters can name one extent.
pub fn distinct_extent_names(params: &[(Symbol, Type)]) -> Vec<Symbol> {
    let mut names: Vec<Symbol> = Vec::new();
    for (name, _, _) in super::types::extent_names(params) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

impl Function {
    /// The ID of parameter `i`, or `None` when no pass numbered the locals of this function.
    pub fn param_local(&self, i: usize) -> Option<LocalId> {
        let info = self.locals.get(i)?;
        assert!(
            info.kind == LocalKind::Param && info.name == self.params[i].0,
            "local {i} of `{}` is not its parameter",
            self.name
        );
        Some(LocalId(i as u32))
    }

    /// The ID of extent name `k`, in the order of [`distinct_extent_names`].
    pub fn extent_local(&self, k: usize, name: &Symbol) -> Option<LocalId> {
        let i = self.params.len() + k;
        let info = self.locals.get(i)?;
        assert!(
            info.kind == LocalKind::Extent && info.name == *name,
            "local {i} of `{}` is not the extent name `{name}`",
            self.name
        );
        Some(LocalId(i as u32))
    }
}

#[derive(Default)]
struct Numbering {
    locals: Vec<LocalInfo>,
    scopes: Vec<HashMap<Symbol, LocalId>>,
}

impl Numbering {
    fn open(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn close(&mut self) {
        self.scopes.pop().expect("a scope is open");
    }

    fn declare(&mut self, name: &Symbol, kind: LocalKind) -> LocalId {
        let id = LocalId(u32::try_from(self.locals.len()).expect("fewer than 2^32 locals"));
        self.locals.push(LocalInfo {
            name: name.clone(),
            kind,
        });
        let scope = self.scopes.last_mut().expect("a scope is open");
        scope.insert(name.clone(), id);
        id
    }

    fn find(&self, name: &str) -> Option<LocalId> {
        self.scopes.iter().rev().find_map(|s| s.get(name).copied())
    }

    fn block(&mut self, stmts: &mut [Statement]) {
        self.open();
        self.stmts(stmts);
        self.close();
    }

    fn block_and_value(&mut self, stmts: &mut [Statement], value: Option<&mut Box<Expr>>) {
        self.open();
        self.stmts(stmts);
        if let Some(e) = value {
            self.expr(e);
        }
        self.close();
    }

    fn stmts(&mut self, stmts: &mut [Statement]) {
        for stmt in stmts {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &mut Statement) {
        match stmt {
            Statement::LetDecl(l) => {
                // The value is read before the new name exists: `let x = x + 1`.
                self.expr(&mut l.expr);
                l.local = Some(self.declare(&l.name, LocalKind::Let));
            }
            Statement::Return(r) => {
                if let Some(e) = &mut r.expr {
                    self.expr(e);
                }
            }
            Statement::ExprStmt(e) => self.expr(&mut e.expr),
            Statement::ForLoop(l) => {
                self.expr(&mut l.iterable);
                self.open();
                l.local = Some(self.declare(&l.iter.as_str().into(), LocalKind::For));
                l.invariants.iter_mut().for_each(|e| self.expr(e));
                self.block(&mut l.body);
                self.close();
            }
            Statement::Assign(a) => {
                self.expr(&mut a.lhs);
                self.expr(&mut a.rhs);
            }
            Statement::CompoundAssign(a) => {
                self.expr(&mut a.lhs);
                self.expr(&mut a.rhs);
            }
            Statement::Assert(a) => self.expr(&mut a.expr),
            Statement::Loop(l) => {
                self.open();
                l.invariants.iter_mut().for_each(|e| self.expr(e));
                self.block(&mut l.body);
                self.close();
            }
            // A macro call left after expansion holds tokens, not expressions. A drop is
            // written by the checker, after this pass.
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::MacroCall(_)
            | Statement::Drop(_)
            | Statement::Error(_) => {}
        }
    }

    fn pattern(&mut self, p: &mut Pattern) {
        match p {
            Pattern::Identifier(name, local) => {
                *local = Some(self.declare(name, LocalKind::Pattern));
            }
            Pattern::EnumVariant { payload, .. } => {
                for p in payload.iter_mut().flatten() {
                    self.pattern(p);
                }
            }
            Pattern::Wildcard | Pattern::Literal(_) => {}
        }
    }

    fn expr(&mut self, e: &mut Expr) {
        match e {
            Expr::Identifier(id) => id.local = self.find(&id.name),
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::TransferPredicate(_)
            | Expr::MemorySpace(_)
            | Expr::Topology(_)
            | Expr::MacroCall(_)
            | Expr::SizeOf(_) => {}
            Expr::EnumVariant(v) => {
                for e in v.payload.iter_mut().flatten() {
                    self.expr(e);
                }
            }
            Expr::Transfer(t) => self.expr(&mut t.expr),
            Expr::FunctionCall(c) => c.args.iter_mut().for_each(|e| self.expr(e)),
            Expr::IndirectCall(c) => {
                self.expr(&mut c.callee);
                c.args.iter_mut().for_each(|e| self.expr(e));
            }
            Expr::Array(a) => a.elements.iter_mut().for_each(|e| self.expr(e)),
            Expr::MemberAccess(m) => self.expr(&mut m.base),
            Expr::IndexAccess(i) => {
                self.expr(&mut i.base);
                self.expr(&mut i.index);
            }
            Expr::MethodCall(m) => {
                self.expr(&mut m.base);
                m.args.iter_mut().for_each(|e| self.expr(e));
            }
            Expr::BinaryOp(b) => {
                self.expr(&mut b.lhs);
                self.expr(&mut b.rhs);
            }
            Expr::RelationalOp(r) => {
                self.expr(&mut r.lhs);
                self.expr(&mut r.rhs);
            }
            Expr::LogicalOp(l) => {
                self.expr(&mut l.lhs);
                self.expr(&mut l.rhs);
            }
            Expr::UnaryOp(u) => self.expr(&mut u.expr),
            Expr::Borrow(b) => self.expr(&mut b.expr),
            Expr::Dereference(d) => self.expr(&mut d.expr),
            Expr::UnsafeBlock(b) => self.block_and_value(&mut b.stmts, b.ret.as_mut()),
            Expr::ComptimeBlock(b) => self.block_and_value(&mut b.stmts, b.ret.as_mut()),
            Expr::SpawnOn(b) => self.block_and_value(&mut b.stmts, b.ret.as_mut()),
            Expr::TaskBlock(b) => self.block_and_value(&mut b.stmts, b.ret.as_mut()),
            Expr::StructInit(s) => s.fields.iter_mut().for_each(|(_, e)| self.expr(e)),
            Expr::If(i) => {
                self.expr(&mut i.cond);
                self.block(&mut i.then_block);
                if let Some(b) = &mut i.else_block {
                    self.block(b);
                }
            }
            Expr::Range(r) => {
                self.expr(&mut r.start);
                self.expr(&mut r.end);
            }
            Expr::Match(m) => {
                self.expr(&mut m.expr);
                for arm in &mut m.arms {
                    self.open();
                    self.pattern(&mut arm.pattern);
                    self.stmts(&mut arm.body);
                    self.close();
                }
            }
            Expr::Grad(g) => g.args.iter_mut().for_each(|e| self.expr(e)),
            Expr::Vjp(v) => {
                v.args.iter_mut().for_each(|e| self.expr(e));
                self.expr(&mut v.cotangent);
            }
            Expr::Jvp(j) => {
                j.args.iter_mut().for_each(|e| self.expr(e));
                self.expr(&mut j.tangent);
            }
            Expr::VecMacro(v) => v.elements.iter_mut().for_each(|e| self.expr(e)),
            Expr::Closure(c) => {
                self.open();
                c.param_locals = c
                    .params
                    .iter()
                    .map(|(name, _)| self.declare(name, LocalKind::ClosureParam))
                    .collect();
                self.expr(&mut c.body);
                self.close();
            }
            Expr::AsCast(c) => self.expr(&mut c.expr),
            Expr::Print(p) => p.args.iter_mut().for_each(|e| self.expr(e)),
            Expr::Println(p) => p.args.iter_mut().for_each(|e| self.expr(e)),
            Expr::InlineMlir(m) => {
                m.inputs.iter_mut().for_each(|(_, e, _)| self.expr(e));
                m.clobbers.iter_mut().for_each(|e| self.expr(e));
            }
        }
    }
}

#[cfg(test)]
mod tests;
