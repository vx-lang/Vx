//===- constant_time.rs - Vx Compiler --------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The constant-time check. The time of a branch, a division, a shift by a variable amount or a
// read at an index can depend on a value. When that value comes from a secret, the time can
// show the secret. Only `core::ct` can use the field of a `Secret<T>` or a `Choice`. The check
// follows each value that such a field gives through the local variables of the function.
// Section 5.3 of docs/discussions/post_quantum_cryptography_and_proofs.md has the design.
//
//===----------------------------------------------------------------------===//

use super::super::*;
use crate::syntax::{BinaryOp, Pattern};
use std::collections::HashSet;

/// A use of a secret value whose time can show the secret.
#[derive(Clone, Copy, PartialEq)]
enum Leak {
    Branch,
    Match,
    Logical,
    LoopBound,
    Assert,
    Division,
    Shift,
    Index,
}

impl Leak {
    fn message(self) -> &'static str {
        match self {
            Leak::Branch => {
                "this condition depends on a secret value, so the time of the branch can show the \
                 secret. Compute both values and pick one with `ct_select`"
            }
            Leak::Match => {
                "this `match` tests a value that depends on a secret, so the time of the branch \
                 can show the secret. Compute each value and pick one with `ct_select`"
            }
            Leak::Logical => {
                "this `&&` or `||` depends on a secret value. It runs its right side only for some \
                 values, so its time can show the secret. Use `&` or `|` instead"
            }
            Leak::LoopBound => {
                "the bounds of this loop depend on a secret value, so the number of passes can \
                 show the secret"
            }
            Leak::Assert => {
                "this `assert` tests a value that depends on a secret. It stops the program only \
                 for some values, so it can show the secret"
            }
            Leak::Division => {
                "an operand of this division depends on a secret value. The time of a division \
                 can depend on its operands, so it can show the secret"
            }
            Leak::Shift => {
                "the amount of this shift depends on a secret value. On some CPUs the time of a \
                 shift depends on the amount, so it can show the secret"
            }
            Leak::Index => {
                "this index depends on a secret value. The cache keeps the memory that a read \
                 touched, so the time of a later read can show the secret"
            }
        }
    }
}

impl<'a> TypeChecker<'a> {
    /// The declaration of `Secret` or `Choice` of `core::ct`, when `ty` is one of them, also
    /// through a reference.
    fn secret_type_of(&self, ty: &Type) -> Option<&'a StructDecl> {
        let decl = self.struct_decl_of(ty)?;
        let file = decl.place.file.as_deref()?;
        let in_ct = std::path::Path::new(file).ends_with("core/ct.vx");
        (in_ct && matches!(decl.name.as_ref(), "Secret" | "Choice")).then_some(decl)
    }

    /// A use of the field `member` of a value of type `base`. Code outside `ct.vx` cannot use the
    /// field of a `Secret<T>` or a `Choice` (E8102). In `ct.vx`, a read of the field gives a
    /// secret value, which `check_constant_time` follows.
    pub(crate) fn note_a_field_of_a_secret(&mut self, base: &Type, member: &str, span: Span) {
        let Some(decl) = self.secret_type_of(base) else {
            return;
        };
        if decl.place.file == self.errors.file {
            self.secret_reads.insert(span);
            return;
        }
        if self.speculating {
            return;
        }
        let name = &decl.name;
        self.errors.error_with_code(
            crate::diagnostic::DiagnosticCode::E8102,
            format!(
                "`{member}` is the field of `{name}` that holds the secret value, and only code \
                 in `ct.vx` can use it. Use the methods of `{name}`, or call `declassify` to get \
                 the value"
            ),
            Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
        );
    }

    /// E8101 for each branch, division, variable shift and index that depends on a secret
    /// value. E8103 for each `return` of a secret value as a plain number, except in
    /// `declassify`. The secret values come from the reads of fields that the check of the body
    /// of `func` noted.
    pub(crate) fn check_constant_time(&mut self, func: &Function) {
        let reads = std::mem::take(&mut self.secret_reads);
        if reads.is_empty() || self.speculating {
            return;
        }
        let mut flow = SecretFlow::new(&reads);
        // A variable can get a secret value after an earlier use of it, in a loop. So the walk
        // runs again until it finds no new secret variable.
        while flow.changed {
            flow.changed = false;
            flow.leaks.clear();
            flow.returns.clear();
            flow.block(&func.body);
        }
        let mut seen = HashSet::new();
        for (span, leak) in flow.leaks {
            if seen.insert(span) {
                self.errors.error_with_code(
                    crate::diagnostic::DiagnosticCode::E8101,
                    leak.message().to_string(),
                    Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
                );
            }
        }
        let plain = matches!(func.return_type, Type::Scalar(_) | Type::Simd(..));
        if !plain || names(&func.name, "declassify") {
            return;
        }
        for span in flow.returns {
            self.errors.error_with_code(
                crate::diagnostic::DiagnosticCode::E8103,
                format!(
                    "this function returns a value that depends on a secret as a plain `{}`. \
                     Return a `Secret<T>` or a `Choice`, or call `declassify`, which \
                     `vxc --audit` lists",
                    func.return_type
                ),
                Some(crate::diagnostic::SourceSpan::from_ast_span(&span)),
            );
        }
    }
}

/// A walk of a function body that finds the variables that hold a secret value, and the uses
/// of secret values that leak.
struct SecretFlow<'r> {
    /// The places of the reads of a field of a `Secret<T>` or a `Choice`.
    reads: &'r HashSet<Span>,
    /// The variables that hold a value that depends on a secret.
    secret: HashSet<String>,
    /// A reference and the variable that it borrows. A secret written through one reaches the
    /// other.
    aliases: HashSet<(String, String)>,
    /// Whether this walk found a new secret variable, so that the check walks the body again.
    changed: bool,
    leaks: Vec<(Span, Leak)>,
    /// Each `return` of a secret value from the function, not from a closure in it.
    returns: Vec<Span>,
    /// How many closures the walk is inside.
    closures: usize,
}

impl<'r> SecretFlow<'r> {
    fn new(reads: &'r HashSet<Span>) -> Self {
        SecretFlow {
            reads,
            secret: HashSet::new(),
            aliases: HashSet::new(),
            changed: true,
            leaks: Vec::new(),
            returns: Vec::new(),
            closures: 0,
        }
    }

    fn mark(&mut self, name: &str) {
        if !self.secret.insert(name.to_string()) {
            return;
        }
        self.changed = true;
        let partners: Vec<String> = self
            .aliases
            .iter()
            .filter_map(|(a, b)| match name {
                n if n == a => Some(b.clone()),
                n if n == b => Some(a.clone()),
                _ => None,
            })
            .collect();
        for p in partners {
            self.mark(&p);
        }
    }

    /// Marks the variable that holds the place `e`, which a write changes.
    fn mark_root(&mut self, e: &Expr) {
        if let Some(root) = root_variable(e) {
            self.mark(&root);
        }
    }

    /// A call with a secret argument can write a secret through each `&mut` argument.
    fn mark_mut_args(&mut self, args: &[Expr]) {
        for arg in args {
            if let Expr::Borrow(b) = arg {
                if b.is_mut {
                    self.mark_root(&b.expr);
                }
            }
        }
    }

    fn alias(&mut self, reference: &str, borrowed: &str) {
        self.aliases
            .insert((reference.to_string(), borrowed.to_string()));
        if self.secret.contains(reference) || self.secret.contains(borrowed) {
            self.mark(reference);
            self.mark(borrowed);
        }
    }

    fn leak(&mut self, span: Span, leak: Leak) {
        self.leaks.push((span, leak));
    }

    fn binary(&mut self, op: &BinaryOp, lhs: bool, rhs: bool, span: Span) {
        match op {
            BinaryOp::Div | BinaryOp::Rem if lhs || rhs => self.leak(span, Leak::Division),
            BinaryOp::Shl | BinaryOp::Shr if rhs => self.leak(span, Leak::Shift),
            _ => {}
        }
    }

    /// Whether the value of the block depends on a secret.
    fn block(&mut self, stmts: &[Statement]) -> bool {
        let mut value = false;
        for s in stmts {
            value = self.statement(s);
        }
        value
    }

    /// Whether the value of `s`, the last statement of a block, depends on a secret.
    fn statement(&mut self, s: &Statement) -> bool {
        match s {
            Statement::LetDecl(l) => {
                if let Expr::Borrow(b) = &l.expr {
                    if let Some(root) = root_variable(&b.expr) {
                        self.alias(&l.name, &root);
                    }
                }
                if self.expr(&l.expr) {
                    self.mark(&l.name);
                }
                false
            }
            Statement::Return(r) => {
                let secret = r.expr.as_ref().is_some_and(|e| self.expr(e));
                if secret && self.closures == 0 {
                    self.returns.push(r.span);
                }
                false
            }
            Statement::ExprStmt(e) => self.expr(&e.expr) && !e.has_semi,
            Statement::ForLoop(l) => {
                let secret = match &*l.iterable {
                    Expr::Range(r) => {
                        let start = self.expr(&r.start);
                        let end = self.expr(&r.end);
                        if start || end {
                            self.leak(r.span, Leak::LoopBound);
                        }
                        start || end
                    }
                    other => self.expr(other),
                };
                if secret {
                    self.mark(&l.iter);
                }
                self.block(&l.body);
                false
            }
            Statement::Assign(a) => {
                self.expr(&a.lhs);
                if self.expr(&a.rhs) {
                    self.mark_root(&a.lhs);
                }
                false
            }
            Statement::CompoundAssign(a) => {
                let lhs = self.expr(&a.lhs);
                let rhs = self.expr(&a.rhs);
                self.binary(&a.op, lhs, rhs, a.span);
                if rhs {
                    self.mark_root(&a.lhs);
                }
                false
            }
            Statement::Assert(a) => {
                if self.expr(&a.expr) {
                    self.leak(a.span, Leak::Assert);
                }
                false
            }
            Statement::Loop(l) => {
                self.block(&l.body);
                false
            }
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::MacroCall(_)
            | Statement::Drop(_)
            | Statement::Error(_) => false,
        }
    }

    /// Whether each of `es` depends on a secret. The walk visits each one, for the leaks in it.
    fn each(&mut self, es: &[Expr]) -> Vec<bool> {
        es.iter().map(|e| self.expr(e)).collect()
    }

    fn any(&mut self, es: &[Expr]) -> bool {
        self.each(es).into_iter().any(|s| s)
    }

    /// Whether the value of `e` depends on a secret. Records each leak in `e`.
    fn expr(&mut self, e: &Expr) -> bool {
        match e {
            Expr::Identifier(id) => self.secret.contains(id.name.as_ref()),
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::TransferPredicate(_)
            | Expr::MemorySpace(_)
            | Expr::Topology(_)
            | Expr::MacroCall(_)
            | Expr::SizeOf(_) => false,
            Expr::MemberAccess(m) => self.expr(&m.base) || self.reads.contains(&m.span),
            Expr::IndexAccess(i) => {
                let base = self.expr(&i.base);
                let index = self.expr(&i.index);
                if index {
                    self.leak(i.span, Leak::Index);
                }
                base || index
            }
            Expr::BinaryOp(b) => {
                let lhs = self.expr(&b.lhs);
                let rhs = self.expr(&b.rhs);
                self.binary(&b.op, lhs, rhs, b.span);
                lhs || rhs
            }
            Expr::RelationalOp(r) => {
                let lhs = self.expr(&r.lhs);
                let rhs = self.expr(&r.rhs);
                lhs || rhs
            }
            Expr::LogicalOp(l) => {
                let lhs = self.expr(&l.lhs);
                let rhs = self.expr(&l.rhs);
                if lhs || rhs {
                    self.leak(l.span, Leak::Logical);
                }
                lhs || rhs
            }
            Expr::If(i) => {
                let cond = self.expr(&i.cond);
                if cond && !i.is_comptime {
                    self.leak(i.cond.span(), Leak::Branch);
                }
                let then = self.block(&i.then_block);
                let other = match &i.else_block {
                    Some(b) => self.block(b),
                    None => false,
                };
                cond || then || other
            }
            Expr::Match(m) => {
                let value = self.expr(&m.expr);
                if value && m.arms.len() > 1 {
                    self.leak(m.expr.span(), Leak::Match);
                }
                let mut arms = false;
                for arm in &m.arms {
                    if value {
                        for name in pattern_names(&arm.pattern) {
                            self.mark(&name);
                        }
                    }
                    arms |= self.block(&arm.body);
                }
                value || arms
            }
            Expr::MethodCall(m) => {
                let values: Vec<&Expr> = std::iter::once(&*m.base).chain(&m.args).collect();
                let secret = self.call(&m.method_name, &values, m.span);
                if secret {
                    self.mark_root(&m.base);
                }
                secret
            }
            Expr::FunctionCall(c) => {
                let values: Vec<&Expr> = c.args.iter().collect();
                self.call(&c.name, &values, c.span)
            }
            Expr::IndirectCall(c) => {
                let callee = self.expr(&c.callee);
                let args = self.any(&c.args);
                if args {
                    self.mark_mut_args(&c.args);
                }
                callee || args
            }
            Expr::EnumVariant(v) => v.payload.as_deref().is_some_and(|p| self.any(p)),
            Expr::Array(a) => self.any(&a.elements),
            Expr::VecMacro(v) => self.any(&v.elements),
            Expr::StructInit(s) => {
                let fields = s
                    .fields
                    .iter()
                    .map(|(_, f)| self.expr(f))
                    .collect::<Vec<_>>();
                fields.into_iter().any(|f| f)
            }
            Expr::Range(r) => {
                let start = self.expr(&r.start);
                let end = self.expr(&r.end);
                start || end
            }
            Expr::UnaryOp(u) => self.expr(&u.expr),
            Expr::Borrow(b) => self.expr(&b.expr),
            Expr::Dereference(d) => self.expr(&d.expr),
            Expr::AsCast(c) => self.expr(&c.expr),
            Expr::Transfer(t) => self.expr(&t.expr),
            Expr::UnsafeBlock(b) => self.block_value(&b.stmts, b.ret.as_deref()),
            Expr::ComptimeBlock(b) => self.block_value(&b.stmts, b.ret.as_deref()),
            Expr::SpawnOn(b) => self.block_value(&b.stmts, b.ret.as_deref()),
            Expr::TaskBlock(b) => self.block_value(&b.stmts, b.ret.as_deref()),
            Expr::Closure(c) => {
                self.closures += 1;
                self.expr(&c.body);
                self.closures -= 1;
                false
            }
            Expr::Grad(g) => self.any(&g.args),
            Expr::Vjp(v) => {
                let args = self.any(&v.args);
                self.expr(&v.cotangent) || args
            }
            Expr::Jvp(j) => {
                let args = self.any(&j.args);
                self.expr(&j.tangent) || args
            }
            Expr::Print(p) => {
                self.any(&p.args);
                false
            }
            Expr::Println(p) => {
                self.any(&p.args);
                false
            }
            Expr::InlineMlir(m) => {
                let inputs = m
                    .inputs
                    .iter()
                    .map(|(_, e, _)| self.expr(e))
                    .collect::<Vec<_>>();
                self.any(&m.clobbers);
                inputs.into_iter().any(|i| i)
            }
        }
    }

    /// Whether a call of `name` gives a secret value. `values` are the receiver of a method,
    /// then the arguments. The checker makes most method calls plain calls, with the receiver
    /// as the first argument.
    fn call(&mut self, name: &str, values: &[&Expr], span: Span) -> bool {
        let each: Vec<bool> = values.iter().map(|e| self.expr(e)).collect();
        if names(name, "declassify") {
            return false;
        }
        // In `t.lookup(i)`, the index is the second value.
        if is_lookup(name) && each.get(1) == Some(&true) {
            self.leak(span, Leak::Index);
        }
        let secret = each.contains(&true);
        if secret {
            for value in values {
                if let Expr::Borrow(b) = value {
                    if b.is_mut {
                        self.mark_root(&b.expr);
                    }
                }
            }
        }
        secret
    }

    /// The value of a block with statements and a last value.
    fn block_value(&mut self, stmts: &[Statement], ret: Option<&Expr>) -> bool {
        let value = self.block(stmts);
        match ret {
            Some(r) => self.expr(r),
            None => value,
        }
    }
}

/// Whether the function name `name` names `wanted`. The checker names a method after its type
/// too, as `Secret$u8$declassify` or `Secret<u8>::declassify`.
fn names(name: &str, wanted: &str) -> bool {
    name.split(['$', ':']).any(|part| part == wanted)
}

/// Whether `name` is a lookup in a table of `<16 x u8>`, whose index is a memory index on some
/// targets.
fn is_lookup(name: &str) -> bool {
    names(name, "lookup") || names(name, "lookup_or_zero")
}

/// The variable that holds the place `e`: `a` for `a`, `a.f`, `a[i]` and `*a`.
fn root_variable(e: &Expr) -> Option<String> {
    match e {
        Expr::Identifier(id) => Some(id.name.to_string()),
        Expr::MemberAccess(m) => root_variable(&m.base),
        Expr::IndexAccess(i) => root_variable(&i.base),
        Expr::Dereference(d) => root_variable(&d.expr),
        Expr::Borrow(b) => root_variable(&b.expr),
        _ => None,
    }
}

/// The names that `pattern` binds.
fn pattern_names(pattern: &Pattern) -> Vec<String> {
    match pattern {
        Pattern::Identifier(name) => vec![name.to_string()],
        Pattern::EnumVariant {
            payload: Some(parts),
            ..
        } => parts.iter().flat_map(pattern_names).collect(),
        Pattern::EnumVariant { payload: None, .. } | Pattern::Wildcard | Pattern::Literal(_) => {
            Vec::new()
        }
    }
}
