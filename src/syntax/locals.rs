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
use std::collections::{HashMap, HashSet};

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
    /// A name in the signature of a generic body that is a variable of the caller, as `n` in
    /// `Tensor<f32, [n, m]>`. The checker adds it when it checks the body.
    CallerDimension,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalInfo {
    pub name: Symbol,
    pub kind: LocalKind,
}

/// Adds a local to `locals`, and gives its ID.
pub fn add_local(locals: &mut Vec<LocalInfo>, name: &str, kind: LocalKind) -> LocalId {
    let id = LocalId(u32::try_from(locals.len()).expect("fewer than 2^32 locals"));
    locals.push(LocalInfo {
        name: name.into(),
        kind,
    });
    id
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
    let mut n = Numbering::new(Mode::Give, f);
    for (name, _) in &f.params {
        n.bind(name, LocalKind::Param, &mut None);
    }
    for name in distinct_extent_names(&f.params) {
        n.bind(&name, LocalKind::Extent, &mut None);
    }
    n.function_body(f);
    f.locals = n.locals;
}

/// Gives an ID to each binder of `f` that has none: a variable that the checker added. A use
/// with no ID gets the ID of the variable that its name finds. The other IDs stay. A call with no
/// ID stays a call of a function.
pub fn give_new_ids(f: &mut Function) {
    let mut n = Numbering::new(Mode::GiveNew, f);
    n.parameters(f);
    n.locals = std::mem::take(&mut f.locals);
    n.function_body(f);
    f.locals = n.locals;
}

/// Asserts that each binder of `f` holds an ID, and that no two binders hold one ID. A use that
/// holds an ID must be in the scope of the binder with that ID, and no nearer binder may have
/// its name. Only a drop and the read of an extent (`t.$extent`) can name a local that a nearer
/// binder hides. A use with no ID must name no local in scope, and a drop of a variable must
/// hold an ID.
pub fn check_locals(f: &mut Function) {
    let mut n = Numbering::new(Mode::Check, f);
    n.parameters(f);
    n.function_body(f);
}

/// The locals that the types written in the body of `f` name, as `n` in `Tensor<f32, [n, n]>`.
pub fn locals_that_types_name(f: &mut Function) -> HashSet<LocalId> {
    let mut n = Numbering::new(Mode::TypeUses, f);
    n.function_body(f);
    n.type_uses
}

/// Changes each use of `from` in `stmts` and `value` to a use of `to`.
pub fn move_uses(stmts: &mut [Statement], value: Option<&mut Expr>, from: LocalId, to: LocalId) {
    let mut n = Numbering {
        mode: Mode::Move { from, to },
        function: Symbol::from(""),
        locals: Vec::new(),
        scopes: vec![HashMap::new()],
        hidden: vec![Vec::new()],
        in_drop: false,
        renumbered: HashMap::new(),
        seen: HashSet::new(),
        in_type: false,
        type_uses: HashSet::new(),
    };
    n.stmts(stmts);
    if let Some(e) = value {
        n.expr(e);
    }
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

    /// The local for `name`, a variable of the caller that a dimension in the signature names.
    pub fn caller_dimension_local(&mut self, name: &Symbol) -> LocalId {
        let kind = LocalKind::CallerDimension;
        match self
            .locals
            .iter()
            .position(|l| l.kind == kind && l.name == *name)
        {
            Some(i) => LocalId(i as u32),
            None => add_local(&mut self.locals, name, kind),
        }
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

/// What the walk does with the IDs.
#[derive(PartialEq)]
enum Mode {
    /// Gives each binder a new ID, and each use the ID of its binder.
    Give,
    /// Gives a new ID only to a binder with none, and to each use with none the ID that its name
    /// finds.
    GiveNew,
    /// Checks the IDs.
    Check,
    /// Changes each use of one local to a use of another.
    Move { from: LocalId, to: LocalId },
    /// Lists the locals that the types in a body name. Changes nothing.
    TypeUses,
}

struct Numbering {
    mode: Mode,
    /// The name of the function, for the messages of a failed check.
    function: Symbol,
    locals: Vec<LocalInfo>,
    scopes: Vec<HashMap<Symbol, LocalId>>,
    /// For each scope, the locals that a later binder of the same name in that scope hid.
    hidden: Vec<Vec<LocalId>>,
    /// The walk is in a drop, which can name a hidden local.
    in_drop: bool,
    /// In `Give` mode, the new ID of each binder that held an ID already, by that old ID. A
    /// drop finds its local through this, because a nearer binder can hide the name.
    renumbered: HashMap<LocalId, LocalId>,
    /// The IDs that the binders hold, in check mode.
    seen: HashSet<LocalId>,
    /// The walk is in a type that the body writes.
    in_type: bool,
    /// The locals that a type in the body names, in `TypeUses` mode.
    type_uses: HashSet<LocalId>,
}

impl Numbering {
    fn new(mode: Mode, f: &Function) -> Self {
        Numbering {
            mode,
            function: f.name.clone(),
            locals: Vec::new(),
            scopes: vec![HashMap::new()],
            hidden: vec![Vec::new()],
            in_drop: false,
            renumbered: HashMap::new(),
            seen: HashSet::new(),
            in_type: false,
            type_uses: HashSet::new(),
        }
    }

    /// The parameters of a numbered function and the extent names of their types. A variable
    /// of the caller that the signature names comes first, because a parameter hides it.
    fn parameters(&mut self, f: &Function) {
        for (i, l) in f.locals.iter().enumerate() {
            if l.kind == LocalKind::CallerDimension {
                self.bind(&l.name, l.kind, &mut Some(LocalId(i as u32)));
            }
        }
        for i in 0..f.params.len() {
            self.bind(&f.params[i].0, LocalKind::Param, &mut f.param_local(i));
        }
        for (k, name) in distinct_extent_names(&f.params).into_iter().enumerate() {
            self.bind(&name, LocalKind::Extent, &mut f.extent_local(k, &name));
        }
    }

    fn function_body(&mut self, f: &mut Function) {
        f.requires.iter_mut().for_each(|e| self.expr(e));
        f.ensures.iter_mut().for_each(|e| self.expr(e));
        self.stmts(&mut f.body);
    }

    fn open(&mut self) {
        self.scopes.push(HashMap::new());
        self.hidden.push(Vec::new());
    }

    fn close(&mut self) {
        self.scopes.pop().expect("a scope is open");
        self.hidden.pop().expect("a scope is open");
    }

    /// A binder of `name`, which holds its ID in `slot`.
    fn bind(&mut self, name: &Symbol, kind: LocalKind, slot: &mut Option<LocalId>) {
        let id = match (&self.mode, *slot) {
            (Mode::Give, _) | (Mode::GiveNew, None) => {
                let id = add_local(&mut self.locals, name, kind);
                if let (Mode::Give, Some(old)) = (&self.mode, *slot) {
                    self.renumbered.insert(old, id);
                }
                *slot = Some(id);
                id
            }
            (Mode::GiveNew, Some(id)) => id,
            // A binder only declares a name here.
            (Mode::Move { .. } | Mode::TypeUses, _) => return,
            (Mode::Check, _) => {
                let f = &self.function;
                let id = slot.unwrap_or_else(|| panic!("`{name}` in `{f}` declares no local"));
                assert!(
                    self.seen.insert(id),
                    "two binders in `{f}` declare local {id:?}"
                );
                id
            }
        };
        let scope = self.scopes.last_mut().expect("a scope is open");
        if let Some(old) = scope.insert(name.clone(), id) {
            self.hidden.last_mut().expect("a scope is open").push(old);
        }
    }

    fn find(&self, name: &str) -> Option<LocalId> {
        self.scopes.iter().rev().find_map(|s| s.get(name).copied())
    }

    /// Whether the binder of `id` is in an open scope, also when a nearer binder hides it.
    fn in_scope(&self, id: LocalId) -> bool {
        self.scopes.iter().any(|s| s.values().any(|&l| l == id))
            || self.hidden.iter().flatten().any(|&l| l == id)
    }

    /// A drop of a local: what it frees, and the local in its call and its time limit.
    fn drop_of(&mut self, d: &mut DropStmt) {
        let found = self.find(&d.name);
        match (&self.mode, d.local) {
            (Mode::Give, Some(l)) => d.local = self.renumbered.get(&l).copied().or(found),
            (Mode::Give, None) => d.local = found,
            (Mode::GiveNew, None) => d.local = found,
            (Mode::Move { from, to }, Some(l)) if l == *from => d.local = Some(*to),
            (Mode::Check, Some(l)) => assert!(
                self.in_scope(l),
                "the drop of `{}` in `{}` holds local {l:?}, which is not in scope",
                d.name,
                self.function
            ),
            // A drop with no `expr` frees the variable itself, and a drop that ends a lifetime
            // ends the variable's: both need it. The drop of an old value behind a reference
            // has its place in `expr`, and its name is only a label.
            (Mode::Check, None) => assert!(
                d.expr.is_some() && !d.ends_lifetime,
                "the drop of `{}` in `{}` frees a variable, but holds no local",
                d.name,
                self.function
            ),
            _ => {}
        }
        // The flag is a variable that the checker declared before the drop.
        if let Some(flag) = &d.flag {
            self.name_use(flag, &mut d.flag_local, d.span);
            assert!(
                !matches!(self.mode, Mode::Check) || d.flag_local.is_some(),
                "the drop of `{}` in `{}` has the flag `{flag}` with no local",
                d.name,
                self.function
            );
        }
        self.in_drop = true;
        for e in d.expr.iter_mut().chain(d.limit.iter_mut()) {
            self.expr(e);
        }
        self.in_drop = false;
    }

    fn use_of(&mut self, id: &mut IdentifierExpr) {
        self.name_use(&id.name, &mut id.local, id.span);
        assert!(
            self.mode != Mode::Check || id.local.is_some() || self.find(&id.name).is_none(),
            "`{}` at {:?} in `{}` names a local but holds no ID",
            id.name,
            id.span,
            self.function
        );
    }

    /// A use of `name` at `span`, with its local in `local`. A call of `name` is a use too: a
    /// local of that name hides a function of that name.
    fn name_use(&mut self, name: &Symbol, local: &mut Option<LocalId>, span: Span) {
        let found = self.find(name);
        match (&self.mode, *local) {
            (Mode::Give, Some(l)) if self.in_drop => {
                *local = self.renumbered.get(&l).copied().or(found)
            }
            (Mode::Give, _) => *local = found,
            (Mode::GiveNew, None) => *local = found,
            (Mode::Move { from, to }, Some(l)) if l == *from => *local = Some(*to),
            (Mode::Check, Some(l)) => assert!(
                Some(l) == found || self.in_drop && self.in_scope(l),
                "`{name}` at {span:?} in `{}` holds local {l:?}, but the binder in scope is \
                 {found:?}",
                self.function
            ),
            (Mode::GiveNew | Mode::Check | Mode::Move { .. } | Mode::TypeUses, _) => {}
        }
        if let (Mode::TypeUses, true, Some(l)) = (&self.mode, self.in_type, *local) {
            self.type_uses.insert(l);
        }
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
                if let Some(t) = &mut l.ty_ann {
                    self.ty(t);
                }
                self.expr(&mut l.expr);
                self.bind(&l.name, LocalKind::Let, &mut l.local);
            }
            Statement::Return(r) => {
                if let Some(e) = &mut r.expr {
                    self.expr(e);
                }
            }
            Statement::ExprStmt(e) => self.expr(&mut e.expr),
            Statement::ForLoop(l) => {
                self.expr(&mut l.iterable);
                // The count of `across lanes(n)` is read before the loop starts.
                if let Some(n) = l.across.as_mut().and_then(|a| a.share.as_mut()) {
                    self.expr(n);
                }
                self.open();
                self.bind(&l.iter.as_str().into(), LocalKind::For, &mut l.local);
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
            // The checker writes a drop. Its call and its time limit can read locals.
            Statement::Drop(d) => self.drop_of(d),
            // The checker gives the `break` that leaves a `tasks` block a value.
            Statement::Break(b) => {
                if let Some(e) = &mut b.tasks_value {
                    self.expr(e);
                }
            }
            // A macro call left after expansion holds tokens, not expressions.
            Statement::Continue(_) | Statement::MacroCall(_) | Statement::Error(_) => {}
        }
    }

    fn pattern(&mut self, p: &mut Pattern) {
        match p {
            Pattern::Identifier(name, local) => self.bind(name, LocalKind::Pattern, local),
            Pattern::EnumVariant {
                payload: Some(parts),
                ..
            }
            | Pattern::Tuple(parts) => {
                for part in parts {
                    self.pattern(part);
                }
            }
            Pattern::Wildcard
            | Pattern::Literal(_)
            | Pattern::EnumVariant { payload: None, .. } => {}
        }
    }

    /// The types that the program writes in a body. A dimension can name a variable, as `n` in
    /// `Tensor<f32, [n, n]>::uninit()`.
    fn types<'t>(&mut self, types: impl Iterator<Item = &'t mut Type>) {
        types.for_each(|t| self.ty(t));
    }

    fn ty(&mut self, t: &mut Type) {
        match t {
            Type::Tensor(_, dims, _) => {
                for d in dims {
                    if let Dim::Static(e) = d {
                        let in_type = std::mem::replace(&mut self.in_type, true);
                        self.expr(e);
                        self.in_type = in_type;
                    }
                }
            }
            Type::Ref(inner, _)
            | Type::Borrow { inner, .. }
            | Type::Pointer(inner, _, _)
            | Type::Verified(inner)
            | Type::Distinct(inner)
            | Type::DisjointRanges(inner)
            | Type::Pinned(inner, _) => self.ty(inner),
            Type::GenericInstance(base, args) => {
                self.ty(base);
                self.types(args.iter_mut());
            }
            Type::Function(params, ret, _) | Type::Closure(params, ret) => {
                self.types(params.iter_mut());
                self.ty(ret);
            }
            Type::Scalar(_)
            | Type::Struct(..)
            | Type::Enum(..)
            | Type::Generic(..)
            | Type::Module(..)
            | Type::Simd(..)
            | Type::Const(_)
            | Type::Unknown => {}
        }
    }

    /// The uses in the index of a device, such as `x` in `Topology::NPU[x]`.
    fn topology(&mut self, t: &mut Topology) {
        match t {
            Topology::NPU(e) | Topology::AccCore(e) | Topology::GPU(e) => self.expr(e),
            Topology::Slice(inner, start, end) => {
                self.topology(inner);
                self.expr(start);
                self.expr(end);
            }
            Topology::Custom(_, Some(e)) => self.expr(e),
            Topology::Custom(_, None)
            | Topology::CPU
            | Topology::AMX
            | Topology::ANE
            | Topology::CpuAvx512
            | Topology::CpuNeon
            | Topology::Current => {}
        }
    }

    fn expr(&mut self, e: &mut Expr) {
        match e {
            Expr::Identifier(id) => self.use_of(id),
            Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::MemorySpace(_)
            | Expr::MacroCall(_) => {}
            Expr::Topology(t) => self.topology(&mut t.top),
            Expr::TransferPredicate(p) => {
                self.topology(&mut p.from);
                self.topology(&mut p.to);
            }
            Expr::SizeOf(s) => self.ty(&mut s.target_ty),
            Expr::EnumVariant(v) => {
                self.types(v.type_args.iter_mut().flatten());
                for e in v.payload.iter_mut().flatten() {
                    self.expr(e);
                }
            }
            Expr::Transfer(t) => {
                self.expr(&mut t.expr);
                if let Some(device) = &mut t.device {
                    self.topology(device);
                }
            }
            Expr::FunctionCall(c) => {
                // A call that the compiler wrote with no ID calls a function.
                if !(self.mode == Mode::GiveNew && c.local.is_none()) {
                    self.name_use(&c.name, &mut c.local, c.span);
                }
                self.types(c.owner_type_args.iter_mut().flatten());
                self.types(c.type_args.iter_mut().flatten());
                c.args.iter_mut().for_each(|e| self.expr(e));
            }
            Expr::IndirectCall(c) => {
                self.expr(&mut c.callee);
                c.args.iter_mut().for_each(|e| self.expr(e));
            }
            Expr::Array(a) => a.elements.iter_mut().for_each(|e| self.expr(e)),
            Expr::MemberAccess(m) => {
                // The read of an extent reads its parameter, also when a later `let` hides it.
                let hidden_extent_read = self.mode == Mode::Check
                    && m.member.as_ref() == "$extent"
                    && matches!(&*m.base, Expr::Identifier(id)
                        if id.local.is_some_and(|l| self.in_scope(l)));
                if !hidden_extent_read {
                    self.expr(&mut m.base);
                }
            }
            Expr::IndexAccess(i) => {
                self.expr(&mut i.base);
                self.expr(&mut i.index);
            }
            Expr::MethodCall(m) => {
                self.expr(&mut m.base);
                self.types(m.type_args.iter_mut().flatten());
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
            Expr::UnsafeBlock(b) => {
                // A task takes each variable of `takes` at its `spawn`, before its body runs.
                for taken in &mut b.takes {
                    self.use_of(taken);
                }
                self.block_and_value(&mut b.stmts, b.ret.as_mut());
            }
            Expr::ComptimeBlock(b) => self.block_and_value(&mut b.stmts, b.ret.as_mut()),
            Expr::SpawnOn(b) => {
                self.topology(&mut b.top);
                self.block_and_value(&mut b.stmts, b.ret.as_mut());
            }
            Expr::TaskBlock(b) => self.block_and_value(&mut b.stmts, b.ret.as_mut()),
            Expr::StructInit(s) => {
                self.types(s.type_args.iter_mut());
                s.fields.iter_mut().for_each(|(_, e)| self.expr(e));
            }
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
                self.types(c.params.iter_mut().map(|(_, t)| t).chain(c.ret_ty.as_mut()));
                self.open();
                let renumber = self.mode == Mode::Give;
                let mut ids = Vec::new();
                for (i, (name, _)) in c.params.iter().enumerate() {
                    let mut slot = c.param_locals.get(i).copied().filter(|_| !renumber);
                    self.bind(name, LocalKind::ClosureParam, &mut slot);
                    ids.extend(slot);
                }
                // In check mode, `bind` failed for a parameter with no ID.
                if matches!(self.mode, Mode::Give | Mode::GiveNew) {
                    c.param_locals = ids;
                }
                self.expr(&mut c.body);
                self.close();
            }
            Expr::AsCast(c) => {
                self.expr(&mut c.expr);
                self.ty(&mut c.target_ty);
            }
            Expr::Print(p) => p.args.iter_mut().for_each(|e| self.expr(e)),
            Expr::Println(p) => p.args.iter_mut().for_each(|e| self.expr(e)),
            Expr::InlineMlir(m) => {
                m.inputs.iter_mut().for_each(|(_, e, _)| self.expr(e));
                m.clobbers.iter_mut().for_each(|e| self.expr(e));
                m.ensures.iter_mut().for_each(|e| self.expr(e));
            }
        }
    }
}

#[cfg(test)]
mod tests;
