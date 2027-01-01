//! Checks that a program of the model follows the generator's rules.
//!
//! The generator, the shrinker and the variants each change programs. A bug in any of them can
//! make a program that is not valid, and `vxc` then refuses it for a good reason. Such a refusal
//! would look like a bug in `vxc`. So every program is checked here first:
//!
//! - each expression has the type that its place needs
//! - each variable is in scope where it is used
//! - a struct variable is not used after it moved, and is not moved after `&` borrowed it.
//!   Moving a field that is not copied out of a variable moves the whole variable.
//! - an assignment writes a `let mut` variable of type `i64`
//! - a borrow clause names a reference parameter
//!
//! - a function's result holds no reference into one of its own local variables
//! - a borrow clause `!reaches(return, *p)` is true: the result cannot point into `*p`

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::*;

pub fn validate(p: &Program) -> Result<(), String> {
    for (f, def) in p.funcs.iter().enumerate() {
        let mut c = Checker::new(p);
        for (i, ty) in def.params.iter().enumerate() {
            c.declare(i, *ty, false)
                .map_err(|e| format!("fn{f}: {e}"))?;
            c.points.insert(i, [Point::Param(i)].into());
        }
        // The body and the `return` after it share the function's scope.
        c.stmts(&def.body).map_err(|e| format!("fn{f}: {e}"))?;
        c.value(&def.ret_value, def.ret)
            .map_err(|e| format!("fn{f}, its result: {e}"))?;
        let points = c.points_of(&def.ret_value);
        if let Some(Point::Local(v)) = points.iter().find(|o| matches!(o, Point::Local(_))) {
            return Err(format!(
                "fn{f}: its result can hold a reference into its local v{v}"
            ));
        }
        if let Some(v) = def
            .not_reaches
            .iter()
            .find(|v| points.contains(&Point::Param(**v)))
        {
            return Err(format!(
                "fn{f} says `!reaches(return, *v{v})`, but its result can point into *v{v}"
            ));
        }
        if let Some(s) = def.method_of {
            let receiver = def.params.first();
            if receiver != Some(&Ty::Struct(s)) && receiver != Some(&Ty::Ref(s)) {
                return Err(format!(
                    "fn{f} is a method of S{s}, but its first parameter is not S{s} or &S{s}"
                ));
            }
        }
        for v in &def.not_reaches {
            if !matches!(def.params.get(*v), Some(Ty::Ref(_))) {
                return Err(format!(
                    "fn{f} has a borrow clause on v{v}, which is not a reference parameter"
                ));
            }
        }
    }
    let mut c = Checker::new(p);
    c.in_main = true;
    c.block(&p.main).map_err(|e| format!("main: {e}"))
}

/// Where a reference inside a value may point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Point {
    /// Into the local variable with this index, a parameter's own slot included.
    Local(usize),
    /// Into what the parameter with this index points to.
    Param(usize),
}

/// What owns a struct value whose field is read.
#[derive(Clone, Copy)]
enum Root {
    /// A call, a literal or another value that no variable owns.
    Temporary,
    /// The variable, through fields only.
    Var(usize),
    /// The value is behind a reference.
    ThroughRef,
}

struct VarInfo {
    ty: Ty,
    mutable: bool,
}

struct Checker<'a> {
    p: &'a Program,
    vars: BTreeMap<usize, VarInfo>,
    /// The variables in scope, innermost block last.
    scopes: Vec<Vec<usize>>,
    moved: BTreeSet<usize>,
    borrowed: BTreeSet<usize>,
    /// The variables that `match` arms bind. A reference to one could leave its arm.
    arm_binds: BTreeSet<usize>,
    /// For each variable, where the references inside its value may point.
    points: BTreeMap<usize, BTreeSet<Point>>,
    in_main: bool,
}

impl<'a> Checker<'a> {
    fn new(p: &'a Program) -> Self {
        Checker {
            p,
            vars: BTreeMap::new(),
            scopes: vec![Vec::new()],
            moved: BTreeSet::new(),
            borrowed: BTreeSet::new(),
            arm_binds: BTreeSet::new(),
            points: BTreeMap::new(),
            in_main: false,
        }
    }

    fn declare(&mut self, v: usize, ty: Ty, mutable: bool) -> Result<(), String> {
        if self.vars.insert(v, VarInfo { ty, mutable }).is_some() {
            return Err(format!("v{v} is declared twice"));
        }
        self.scopes.last_mut().expect("a scope").push(v);
        Ok(())
    }

    fn in_scope(&self, v: usize) -> Result<&VarInfo, String> {
        if !self.scopes.iter().any(|s| s.contains(&v)) {
            return Err(format!("v{v} is used where it is not in scope"));
        }
        Ok(&self.vars[&v])
    }

    fn block(&mut self, b: &Block) -> Result<(), String> {
        self.scopes.push(Vec::new());
        self.stmts(b)?;
        self.scopes.pop();
        Ok(())
    }

    /// The statements of `b`, in the current scope.
    fn stmts(&mut self, b: &Block) -> Result<(), String> {
        for s in b {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> Result<(), String> {
        match s {
            Stmt::Let {
                var,
                ty,
                mutable,
                value,
                ..
            } => {
                self.value(value, *ty)?;
                if *mutable && *ty != Ty::I64 && ty.lanes().is_none() {
                    return Err(format!(
                        "v{var} is `let mut` but not i64, a vector or a tensor"
                    ));
                }
                let points = self.points_of(value);
                self.points.insert(*var, points);
                self.declare(*var, *ty, *mutable)
            }
            Stmt::Assign { var, value } => {
                let info = self.in_scope(*var)?;
                if !info.mutable || info.ty != Ty::I64 {
                    return Err(format!("v{var} is assigned, but it is not a `let mut` i64"));
                }
                self.value(value, Ty::I64)
            }
            Stmt::Mix { value, ty } => {
                if !self.in_main {
                    return Err("a mix statement outside main".to_string());
                }
                if *ty != Ty::I64 && *ty != Ty::Bool {
                    return Err("a mix of a value that is not i64 or bool".to_string());
                }
                self.value(value, *ty)
            }
            Stmt::SetLane { var, lane, value } => {
                // The value runs first, and it may move the variable.
                self.value(value, Ty::I64)?;
                let info = self.in_scope(*var)?;
                let lanes = info.ty.lanes();
                if !info.mutable || lanes.is_none_or(|n| *lane >= n) {
                    return Err(format!("v{var}[{lane}] is written, but v{var} is not a `let mut` vector or tensor with that lane"));
                }
                if self.moved.contains(var) {
                    return Err(format!("v{var} is used after it moved"));
                }
                Ok(())
            }
            Stmt::If { cond, then, els } => {
                self.value(cond, Ty::Bool)?;
                let before = self.moved.clone();
                self.block(then)?;
                let after_then = std::mem::replace(&mut self.moved, before);
                self.block(els)?;
                self.moved.extend(after_then);
                Ok(())
            }
        }
    }

    /// Checks `e` where a value of type `want` is needed.
    fn value(&mut self, e: &Expr, want: Ty) -> Result<(), String> {
        let got = self.expr(e)?;
        if got != want {
            return Err(format!(
                "an expression has type {got:?} where {want:?} is needed: {e:?}"
            ));
        }
        Ok(())
    }

    /// The type of `e` used as a value. A struct variable used as a value moves.
    fn expr(&mut self, e: &Expr) -> Result<Ty, String> {
        match e {
            Expr::Int(_) => Ok(Ty::I64),
            Expr::Bool(_) => Ok(Ty::Bool),
            Expr::Var(v) => {
                let ty = self.read(*v)?;
                if !ty.is_copy() {
                    if self.borrowed.contains(v) {
                        return Err(format!("v{v} moves after `&v{v}` borrowed it"));
                    }
                    self.moved.insert(*v);
                }
                Ok(ty)
            }
            Expr::Borrow(v) if self.arm_binds.contains(v) => Err(format!(
                "&v{v} borrows a variable that a match arm binds, and the reference can leave the arm"
            )),
            Expr::Borrow(v) => match self.read(*v)? {
                Ty::Struct(s) => {
                    self.borrowed.insert(*v);
                    Ok(Ty::Ref(s))
                }
                ty => Err(format!("&v{v} borrows a {ty:?}, not a struct")),
            },
            Expr::Field(base, i) => {
                let (s, root) = self.place(base)?;
                let ty = self.p.structs[s]
                    .fields
                    .get(*i)
                    .copied()
                    .ok_or_else(|| format!("S{s} has no field x{i}"))?;
                if !ty.is_copy() {
                    match root {
                        Root::Temporary if self.p.needs_drop(ty) => {
                            return Err(format!(
                                "field x{i} of type {ty:?} needs a drop, and moves out of a value \
                                 with no name"
                            ));
                        }
                        Root::Temporary => {}
                        // Moving a field out of a local moves the whole variable here.
                        Root::Var(v) => {
                            if self.borrowed.contains(&v) {
                                return Err(format!(
                                    "a field moves out of v{v} after `&v{v}` borrowed it"
                                ));
                            }
                            self.moved.insert(v);
                        }
                        Root::ThroughRef => {
                            return Err(format!(
                                "field x{i} of type {ty:?} moves out through a reference"
                            ));
                        }
                    }
                }
                Ok(ty)
            }
            Expr::Call(f, args) => {
                let def = self
                    .p
                    .funcs
                    .get(*f)
                    .ok_or_else(|| format!("a call to fn{f}, which does not exist"))?;
                if args.len() != def.params.len() {
                    return Err(format!(
                        "fn{f} gets {} arguments, not {}",
                        args.len(),
                        def.params.len()
                    ));
                }
                let method = def.method_of.is_some();
                for (n, (a, ty)) in args.iter().zip(&def.params).enumerate() {
                    self.value(a, *ty)?;
                    // Vx uses a method's receiver after the other arguments run, so they must
                    // not move the variable that the receiver is read from.
                    if method && n == 0 {
                        if let Some(v) = crate::gen::place_root(a) {
                            if self.vars.get(&v).is_some_and(|i| !i.ty.is_copy()) {
                                self.borrowed.insert(v);
                            }
                        }
                    }
                }
                Ok(def.ret)
            }
            Expr::StructLit(s, values) => {
                let fields = &self
                    .p
                    .structs
                    .get(*s)
                    .ok_or_else(|| format!("a literal of S{s}, which does not exist"))?
                    .fields;
                if values.len() != fields.len() {
                    return Err(format!("a literal of S{s} has the wrong number of fields"));
                }
                for (v, ty) in values.iter().zip(fields) {
                    self.value(v, *ty)?;
                }
                Ok(Ty::Struct(*s))
            }
            Expr::Arith(_, a, b) => {
                self.value(a, Ty::I64)?;
                self.value(b, Ty::I64)?;
                Ok(Ty::I64)
            }
            Expr::Compare(_, a, b) => {
                self.value(a, Ty::I64)?;
                self.value(b, Ty::I64)?;
                Ok(Ty::Bool)
            }
            Expr::Logic(_, a, b) => {
                self.value(a, Ty::Bool)?;
                self.value(b, Ty::Bool)?;
                Ok(Ty::Bool)
            }
            Expr::Not(a) => {
                self.value(a, Ty::Bool)?;
                Ok(Ty::Bool)
            }
            Expr::Splat(v, n) => {
                self.value(v, Ty::I64)?;
                Ok(Ty::Vector(*n))
            }
            Expr::Fill(v, n) => {
                self.value(v, Ty::I64)?;
                Ok(Ty::Tensor(*n))
            }
            Expr::TensorLit(values) => {
                for v in values {
                    self.value(v, Ty::I64)?;
                }
                Ok(Ty::Tensor(values.len() as u8))
            }
            Expr::Lane(base, lane) => {
                // Reading an element of a tensor variable does not move it.
                let ty = match &**base {
                    Expr::Var(v) => self.read(*v)?,
                    other => self.expr(other)?,
                };
                match ty.lanes() {
                    Some(n) if *lane < n => Ok(Ty::I64),
                    _ => Err(format!("lane {lane} of a {ty:?}")),
                }
            }
            Expr::VArith(_, a, b) => {
                let ta = self.expr(a)?;
                self.value(b, ta)?;
                if ta.lanes().is_none() {
                    return Err(format!("lane-by-lane arithmetic on a {ta:?}"));
                }
                Ok(ta)
            }
            Expr::VDiv(a, k, ty) => {
                if *k == 0 || *k == -1 || ty.lanes().is_none() {
                    return Err(format!("a division of a {ty:?} by {k}"));
                }
                self.value(a, *ty)?;
                Ok(*ty)
            }
            Expr::Some(v, inner) => {
                if inner.inner().is_some() {
                    return Err("an Option of an Option".to_string());
                }
                self.value(v, *inner)?;
                Ok(Ty::option(*inner))
            }
            Expr::None(inner) => {
                if inner.inner().is_some() {
                    return Err("an Option of an Option".to_string());
                }
                Ok(Ty::option(*inner))
            }
            Expr::Match {
                scrutinee,
                inner,
                bind,
                some,
                none,
            } => {
                self.value(scrutinee, Ty::option(*inner))?;
                let before = self.moved.clone();
                self.scopes.push(Vec::new());
                self.declare(*bind, *inner, false)?;
                self.arm_binds.insert(*bind);
                let points = self.points_of(scrutinee);
                self.points.insert(*bind, points);
                let ts = self.expr(some)?;
                self.scopes.pop();
                let after_some = std::mem::replace(&mut self.moved, before);
                let tn = self.expr(none)?;
                self.moved.extend(after_some);
                if ts != tn {
                    return Err(format!(
                        "the two arms of a match have types {ts:?} and {tn:?}"
                    ));
                }
                Ok(ts)
            }
            Expr::If(c, a, b) => {
                self.value(c, Ty::Bool)?;
                let before = self.moved.clone();
                let ta = self.expr(a)?;
                let after_a = std::mem::replace(&mut self.moved, before);
                let tb = self.expr(b)?;
                self.moved.extend(after_a);
                if ta != tb {
                    return Err(format!(
                        "the two values of an if have types {ta:?} and {tb:?}"
                    ));
                }
                Ok(ta)
            }
        }
    }

    /// Where the references inside the value of `e` may point. A call's result points where
    /// the arguments of the parameters in the function's summary point.
    fn points_of(&self, e: &Expr) -> BTreeSet<Point> {
        match e {
            Expr::Int(_) | Expr::Bool(_) | Expr::None(_) => BTreeSet::new(),
            Expr::Splat(..)
            | Expr::Fill(..)
            | Expr::TensorLit(_)
            | Expr::Lane(..)
            | Expr::VArith(..)
            | Expr::VDiv(..) => BTreeSet::new(),
            Expr::Var(v) => self.points.get(v).cloned().unwrap_or_default(),
            Expr::Borrow(v) => {
                let mut out = self.points.get(v).cloned().unwrap_or_default();
                out.insert(Point::Local(*v));
                out
            }
            Expr::Field(b, _) | Expr::Some(b, _) => self.points_of(b),
            Expr::Call(f, args) => self.p.funcs[*f]
                .ret_from
                .iter()
                .filter_map(|i| args.get(*i))
                .flat_map(|a| self.points_of(a))
                .collect(),
            Expr::StructLit(_, args) => args.iter().flat_map(|a| self.points_of(a)).collect(),
            Expr::Arith(..) | Expr::Compare(..) | Expr::Logic(..) | Expr::Not(_) => BTreeSet::new(),
            Expr::If(_, a, b)
            | Expr::Match {
                some: a, none: b, ..
            } => {
                let mut out = self.points_of(a);
                out.extend(self.points_of(b));
                out
            }
        }
    }

    /// The type of variable `v`, which must be in scope and not moved.
    fn read(&self, v: usize) -> Result<Ty, String> {
        let ty = self.in_scope(v)?.ty;
        if self.moved.contains(&v) {
            return Err(format!("v{v} is used after it moved"));
        }
        Ok(ty)
    }

    /// The struct of a value whose field is read, and what owns that value. Reading a field
    /// does not move the value.
    fn place(&mut self, e: &Expr) -> Result<(usize, Root), String> {
        let (ty, root) = match e {
            Expr::Var(v) => (self.read(*v)?, Root::Var(*v)),
            Expr::Field(base, i) => {
                let (s, root) = self.place(base)?;
                let ty = self.p.structs[s]
                    .fields
                    .get(*i)
                    .copied()
                    .ok_or_else(|| format!("S{s} has no field x{i}"))?;
                (ty, root)
            }
            other => (self.expr(other)?, Root::Temporary),
        };
        match ty {
            Ty::Struct(s) => Ok((s, root)),
            // Through a reference, nothing can move out.
            Ty::Ref(s) => Ok((s, Root::ThroughRef)),
            ty => Err(format!("a field of a {ty:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn main_only(structs: Vec<StructDef>, main: Block) -> Program {
        Program {
            structs,
            funcs: vec![],
            main,
            main_var_count: 9,
        }
    }

    fn s0() -> Vec<StructDef> {
        vec![StructDef {
            fields: vec![Ty::I64],
        }]
    }

    fn let_(var: usize, ty: Ty, value: Expr) -> Stmt {
        Stmt::Let {
            var,
            ty,
            mutable: false,
            write_ty: true,
            value,
        }
    }

    #[test]
    fn a_struct_where_a_reference_is_needed_is_refused() {
        let structs = vec![
            StructDef {
                fields: vec![Ty::I64],
            },
            StructDef {
                fields: vec![Ty::Ref(0)],
            },
        ];
        let lit0 = Expr::StructLit(0, vec![Expr::Int(1)]);
        let p = main_only(
            structs,
            vec![let_(0, Ty::Struct(1), Expr::StructLit(1, vec![lit0]))],
        );
        assert!(validate(&p).unwrap_err().contains("where Ref(0) is needed"));
    }

    #[test]
    fn a_use_after_a_move_is_refused() {
        let lit = Expr::StructLit(0, vec![Expr::Int(1)]);
        let p = main_only(
            s0(),
            vec![
                let_(0, Ty::Struct(0), lit),
                let_(1, Ty::Struct(0), Expr::Var(0)),
                let_(2, Ty::Struct(0), Expr::Var(0)),
            ],
        );
        assert!(validate(&p).unwrap_err().contains("used after it moved"));
    }

    #[test]
    fn a_move_after_a_borrow_is_refused() {
        let lit = Expr::StructLit(0, vec![Expr::Int(1)]);
        let p = main_only(
            s0(),
            vec![
                let_(0, Ty::Struct(0), lit),
                let_(1, Ty::Ref(0), Expr::Borrow(0)),
                let_(2, Ty::Struct(0), Expr::Var(0)),
            ],
        );
        assert!(validate(&p).unwrap_err().contains("moves after"));
    }

    #[test]
    fn the_result_of_a_function_sees_the_lets_of_its_body() {
        let p = Program {
            structs: vec![],
            funcs: vec![FnDef {
                params: vec![],
                ret: Ty::I64,
                body: vec![let_(0, Ty::I64, Expr::Int(1))],
                ret_value: Expr::Var(0),
                method_of: None,
                not_reaches: vec![],
                ret_from: vec![],
                var_count: 1,
            }],
            main: vec![],
            main_var_count: 0,
        };
        validate(&p).unwrap();
    }

    #[test]
    fn a_variable_of_an_inner_block_is_not_in_scope_after_it() {
        let p = main_only(
            vec![],
            vec![
                Stmt::If {
                    cond: Expr::Bool(true),
                    then: vec![let_(0, Ty::I64, Expr::Int(1))],
                    els: vec![],
                },
                let_(1, Ty::I64, Expr::Var(0)),
            ],
        );
        assert!(validate(&p).unwrap_err().contains("not in scope"));
    }

    #[test]
    fn borrowing_a_match_binding_is_refused() {
        let s1 = StructDef {
            fields: vec![Ty::Ref(0)],
        };
        let arm = Expr::StructLit(1, vec![Expr::Borrow(1)]);
        let none = Expr::StructLit(1, vec![Expr::Borrow(0)]);
        let m = Expr::Match {
            scrutinee: Box::new(Expr::None(Ty::Struct(0))),
            inner: Ty::Struct(0),
            bind: 1,
            some: Box::new(arm),
            none: Box::new(none),
        };
        let mut structs = s0();
        structs.push(s1);
        let lit = Expr::StructLit(0, vec![Expr::Int(1)]);
        let p = main_only(
            structs,
            vec![let_(0, Ty::Struct(0), lit), let_(2, Ty::Struct(1), m)],
        );
        assert!(validate(&p).unwrap_err().contains("match arm binds"));
    }

    #[test]
    fn a_result_that_points_into_a_local_is_refused() {
        // fn0() -> &S0 { let v0: S0 = S0 { x0: 1 }; return &v0; }
        let lit = Expr::StructLit(0, vec![Expr::Int(1)]);
        let p = Program {
            structs: s0(),
            funcs: vec![FnDef {
                params: vec![],
                ret: Ty::Ref(0),
                body: vec![let_(0, Ty::Struct(0), lit)],
                ret_value: Expr::Borrow(0),
                method_of: None,
                not_reaches: vec![],
                ret_from: vec![],
                var_count: 1,
            }],
            main: vec![],
            main_var_count: 0,
        };
        assert!(validate(&p).unwrap_err().contains("into its local v0"));
    }

    #[test]
    fn an_argument_must_not_move_the_receiver_variable() {
        // S0 { x0: i64 } with the method fn0(self: &S0, v1: S0) -> i64, and in main
        // `v0.fn0(v0)` written as fn0(&v0, v0).
        let method = FnDef {
            params: vec![Ty::Ref(0), Ty::Struct(0)],
            ret: Ty::I64,
            body: vec![],
            ret_value: Expr::Int(0),
            method_of: Some(0),
            not_reaches: vec![],
            ret_from: vec![],
            var_count: 2,
        };
        let lit = Expr::StructLit(0, vec![Expr::Int(1)]);
        let call = Expr::Call(0, vec![Expr::Borrow(0), Expr::Var(0)]);
        let p = Program {
            structs: s0(),
            funcs: vec![method],
            main: vec![let_(0, Ty::Struct(0), lit), let_(1, Ty::I64, call)],
            main_var_count: 2,
        };
        assert!(validate(&p).unwrap_err().contains("moves after"));
    }

    #[test]
    fn reading_a_field_does_not_move() {
        let lit = Expr::StructLit(0, vec![Expr::Int(1)]);
        let field = Expr::Field(Box::new(Expr::Var(0)), 0);
        let p = main_only(
            s0(),
            vec![
                let_(0, Ty::Struct(0), lit),
                let_(1, Ty::I64, field.clone()),
                let_(2, Ty::I64, field),
            ],
        );
        validate(&p).unwrap();
    }
}
