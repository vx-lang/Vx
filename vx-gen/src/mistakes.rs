//! One mistake put into a valid program. vxc must refuse the result. When vxc accepts it, that
//! is a finding: the checker lets an invalid program through.
//!
//! The generator knows the type, the moves and the borrows of every variable, so each mistake
//! is put exactly where it breaks one rule, and the rest of the program stays valid.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mistake {
    /// Right after a statement moves struct variable `v`: `let t = v;`.
    UseAfterMove,
    /// After `let r = ..&v..;`: `let t1 = consume(v);` and then `let t2 = r;`.
    MoveWhileBorrowedByCall,
    /// The same with a method that takes `self` by value: `let t1 = v.consume();`.
    MoveWhileBorrowedByMethod,
    /// `ensures !reaches(return, *p)` on a function whose result is `p`, or holds `p`.
    FalseClause,
    /// `return &v;` for a local struct variable `v` of a function that returns a reference.
    EscapeOfALocal,
}

impl Mistake {
    pub const ALL: [Mistake; 5] = [
        Mistake::UseAfterMove,
        Mistake::MoveWhileBorrowedByCall,
        Mistake::MoveWhileBorrowedByMethod,
        Mistake::FalseClause,
        Mistake::EscapeOfALocal,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Mistake::UseAfterMove => "use_after_move",
            Mistake::MoveWhileBorrowedByCall => "move_while_borrowed_by_call",
            Mistake::MoveWhileBorrowedByMethod => "move_while_borrowed_by_method",
            Mistake::FalseClause => "false_clause",
            Mistake::EscapeOfALocal => "escape_of_a_local",
        }
    }

    /// `p` with this mistake in it, or None when `p` has no place for it. Of the places, the
    /// one picked depends only on `p`, so the same program always gets the same mistake.
    pub fn apply(self, p: &Program) -> Option<Program> {
        let sites = match self {
            Mistake::UseAfterMove => use_after_move_sites(p),
            Mistake::MoveWhileBorrowedByCall | Mistake::MoveWhileBorrowedByMethod => {
                borrow_sites(p)
            }
            Mistake::FalseClause => false_clause_sites(p),
            Mistake::EscapeOfALocal => escape_sites(p),
        };
        if sites.is_empty() {
            return None;
        }
        let site = sites[pick(p, sites.len())];
        let mut out = p.clone();
        match self {
            Mistake::UseAfterMove => {
                let Site::Stmt { f, at, var, ty } = site else {
                    unreachable!("use_after_move_sites gives statement sites")
                };
                let t = new_var(&mut out, f);
                body_mut(&mut out, f).insert(at + 1, let_(t, ty, Expr::Var(var)));
            }
            Mistake::MoveWhileBorrowedByCall | Mistake::MoveWhileBorrowedByMethod => {
                let Site::Borrow {
                    f,
                    at,
                    var,
                    s,
                    holder,
                    holder_ty,
                } = site
                else {
                    unreachable!("borrow_sites gives borrow sites")
                };
                let method = self == Mistake::MoveWhileBorrowedByMethod;
                let consume = add_consume(&mut out, s, method);
                let t1 = new_var(&mut out, f);
                let t2 = new_var(&mut out, f);
                let body = body_mut(&mut out, f);
                body.insert(
                    at + 1,
                    let_(t1, Ty::I64, Expr::Call(consume, vec![Expr::Var(var)])),
                );
                body.insert(at + 2, let_(t2, holder_ty, Expr::Var(holder)));
            }
            Mistake::FalseClause => {
                let Site::Clause { f, param } = site else {
                    unreachable!("false_clause_sites gives clause sites")
                };
                out.funcs[f].not_reaches.push(param);
            }
            Mistake::EscapeOfALocal => {
                let Site::Clause { f, param: local } = site else {
                    unreachable!("escape_sites gives (function, local) sites")
                };
                out.funcs[f].ret_value = Expr::Borrow(local);
            }
        }
        Some(out)
    }
}

#[derive(Clone, Copy)]
enum Site {
    /// After statement `at` of the body of function `f` (None for `main`), which moves `var`.
    Stmt {
        f: Option<usize>,
        at: usize,
        var: usize,
        ty: Ty,
    },
    /// Statement `at` of `f` is `let holder = ..&var..;`, and `var` has struct type `s`.
    Borrow {
        f: Option<usize>,
        at: usize,
        var: usize,
        s: usize,
        holder: usize,
        holder_ty: Ty,
    },
    /// Function `f` and a variable of it.
    Clause { f: usize, param: usize },
}

/// A number in `0..n` that depends only on the printed program.
fn pick(p: &Program, n: usize) -> usize {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in crate::print::print(p).bytes() {
        h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
    }
    (h % n as u64) as usize
}

fn fn_ids(p: &Program) -> Vec<Option<usize>> {
    (0..p.funcs.len()).map(Some).chain([None]).collect()
}

fn body(p: &Program, f: Option<usize>) -> &Block {
    match f {
        Some(f) => &p.funcs[f].body,
        None => &p.main,
    }
}

fn body_mut(p: &mut Program, f: Option<usize>) -> &mut Block {
    match f {
        Some(f) => &mut p.funcs[f].body,
        None => &mut p.main,
    }
}

fn new_var(p: &mut Program, f: Option<usize>) -> usize {
    let count = match f {
        Some(f) => &mut p.funcs[f].var_count,
        None => &mut p.main_var_count,
    };
    *count += 1;
    *count - 1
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

/// The variables that a function's parameters and its top-level `let`s declare, with their
/// types and the statement that declares them (None for a parameter).
fn top_level_vars(p: &Program, f: Option<usize>) -> BTreeMap<usize, (Ty, Option<usize>)> {
    let mut out = BTreeMap::new();
    if let Some(f) = f {
        for (i, ty) in p.funcs[f].params.iter().enumerate() {
            out.insert(i, (*ty, None));
        }
    }
    for (at, s) in body(p, f).iter().enumerate() {
        if let Stmt::Let { var, ty, .. } = s {
            out.insert(*var, (*ty, Some(at)));
        }
    }
    out
}

/// The variables that `e` uses as a value. A field read and `&v` do not use `v` as a value.
fn value_vars(e: &Expr, out: &mut BTreeSet<usize>) {
    match e {
        Expr::Var(v) => {
            out.insert(*v);
        }
        Expr::Int(_)
        | Expr::Bool(_)
        | Expr::Borrow(_)
        | Expr::BorrowMut(_)
        | Expr::PtrOf { .. }
        | Expr::None(_) => {}
        Expr::Field(base, _) => {
            // Only the parts of the base that are not the place itself.
            let mut b = &**base;
            while let Expr::Field(inner, _) = b {
                b = inner;
            }
            if !matches!(b, Expr::Var(_)) {
                value_vars(b, out);
            }
        }
        Expr::Call(_, a) | Expr::StructLit(_, a) => a.iter().for_each(|x| value_vars(x, out)),
        Expr::Arith(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
            value_vars(a, out);
            value_vars(b, out);
        }
        Expr::Not(a)
        | Expr::Some(a, _)
        | Expr::Splat(a, _)
        | Expr::Fill(a, _)
        | Expr::PtrRead(a)
        | Expr::Unsafe(a) => value_vars(a, out),
        Expr::VDiv(a, ..) => value_vars(a, out),
        // Reading an element of a tensor variable does not move it.
        Expr::Lane(base, _) => {
            if !matches!(**base, Expr::Var(_)) {
                value_vars(base, out);
            }
        }
        Expr::TensorLit(values) => values.iter().for_each(|x| value_vars(x, out)),
        Expr::VArith(_, a, b) => {
            value_vars(a, out);
            value_vars(b, out);
        }
        Expr::If(c, a, b)
        | Expr::Match {
            scrutinee: c,
            some: a,
            none: b,
            ..
        } => {
            value_vars(c, out);
            value_vars(a, out);
            value_vars(b, out);
        }
    }
}

fn stmt_value_vars(s: &Stmt, out: &mut BTreeSet<usize>) {
    match s {
        Stmt::Let { value, .. }
        | Stmt::Assign { value, .. }
        | Stmt::Mix { value, .. }
        | Stmt::SetLane { value, .. } => value_vars(value, out),
        Stmt::If { cond, then, els } => {
            value_vars(cond, out);
            then.iter().chain(els).for_each(|x| stmt_value_vars(x, out));
        }
        Stmt::While { body, .. } | Stmt::For { body, .. } => {
            body.iter().for_each(|x| stmt_value_vars(x, out));
        }
        Stmt::Return { value } => value_vars(value, out),
        Stmt::Break => {}
    }
}

/// Top-level statements that move a struct variable declared at the top level before them.
fn use_after_move_sites(p: &Program) -> Vec<Site> {
    let mut out = Vec::new();
    for f in fn_ids(p) {
        let vars = top_level_vars(p, f);
        for (at, s) in body(p, f).iter().enumerate() {
            let mut used = BTreeSet::new();
            stmt_value_vars(s, &mut used);
            for v in used {
                if let Some((ty @ Ty::Struct(_), declared)) = vars.get(&v) {
                    if declared.is_none_or(|d| d < at) {
                        out.push(Site::Stmt {
                            f,
                            at,
                            var: v,
                            ty: *ty,
                        });
                    }
                }
            }
        }
    }
    out
}

/// Top-level `let holder = ..&v..;` where `v` is a struct variable declared at the top level,
/// and the value that `holder` gets holds the reference.
fn borrow_sites(p: &Program) -> Vec<Site> {
    let mut out = Vec::new();
    for f in fn_ids(p) {
        let vars = top_level_vars(p, f);
        for (at, s) in body(p, f).iter().enumerate() {
            let Stmt::Let {
                var: holder,
                ty: holder_ty,
                value,
                ..
            } = s
            else {
                continue;
            };
            // A `&v` that becomes the value itself, or a field of a struct literal value.
            let direct = match value {
                Expr::Borrow(v) => vec![*v],
                Expr::StructLit(_, args) => args
                    .iter()
                    .filter_map(|a| match a {
                        Expr::Borrow(v) => Some(*v),
                        _ => None,
                    })
                    .collect(),
                _ => vec![],
            };
            for v in direct {
                if let Some((Ty::Struct(s), declared)) = vars.get(&v) {
                    if declared.is_none_or(|d| d < at) {
                        out.push(Site::Borrow {
                            f,
                            at,
                            var: v,
                            s: *s,
                            holder: *holder,
                            holder_ty: *holder_ty,
                        });
                    }
                }
            }
        }
    }
    out
}

/// The result of `e` holds parameter `p` on every path: `p`, `Some(p)`, or a struct literal
/// with `p` as a field.
fn surely_holds(e: &Expr, p: usize) -> bool {
    match e {
        Expr::Var(v) => *v == p,
        Expr::Some(v, _) => surely_holds(v, p),
        Expr::StructLit(_, args) => args.iter().any(|a| surely_holds(a, p)),
        _ => false,
    }
}

/// Functions whose result surely holds a reference parameter `p`. A clause that the result
/// cannot reach `*p` is then false.
fn false_clause_sites(p: &Program) -> Vec<Site> {
    let mut out = Vec::new();
    for (f, def) in p.funcs.iter().enumerate() {
        for (param, ty) in def.params.iter().enumerate() {
            if matches!(ty, Ty::Ref(_))
                && !def.not_reaches.contains(&param)
                && surely_holds(&def.ret_value, param)
            {
                out.push(Site::Clause { f, param });
            }
        }
    }
    out
}

/// Functions that return `&S`, with a local struct variable of type `S` in their top level
/// that no statement moves. The mistake then breaks only the rule that a reference must not
/// outlive its variable.
fn escape_sites(p: &Program) -> Vec<Site> {
    fn mut_borrowed(e: &Expr, out: &mut BTreeSet<usize>) {
        match e {
            Expr::BorrowMut(v) | Expr::PtrOf { var: v, .. } => {
                out.insert(*v);
            }
            Expr::Field(b, _) | Expr::Not(b) => mut_borrowed(b, out),
            Expr::Call(_, a) | Expr::StructLit(_, a) => a.iter().for_each(|x| mut_borrowed(x, out)),
            Expr::Arith(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
                mut_borrowed(a, out);
                mut_borrowed(b, out);
            }
            Expr::If(c, a, b)
            | Expr::Match {
                scrutinee: c,
                some: a,
                none: b,
                ..
            } => {
                mut_borrowed(c, out);
                mut_borrowed(a, out);
                mut_borrowed(b, out);
            }
            Expr::Some(v, _)
            | Expr::Splat(v, _)
            | Expr::Fill(v, _)
            | Expr::Lane(v, _)
            | Expr::PtrRead(v)
            | Expr::Unsafe(v)
            | Expr::VDiv(v, ..) => mut_borrowed(v, out),
            Expr::TensorLit(values) => values.iter().for_each(|x| mut_borrowed(x, out)),
            Expr::VArith(_, a, b) => {
                mut_borrowed(a, out);
                mut_borrowed(b, out);
            }
            _ => {}
        }
    }
    fn stmt_mut_borrowed(s: &Stmt, out: &mut BTreeSet<usize>) {
        match s {
            Stmt::Let { value, .. }
            | Stmt::Assign { value, .. }
            | Stmt::Mix { value, .. }
            | Stmt::SetLane { value, .. } => mut_borrowed(value, out),
            Stmt::If { cond, then, els } => {
                mut_borrowed(cond, out);
                then.iter().for_each(|x| stmt_mut_borrowed(x, out));
                els.iter().for_each(|x| stmt_mut_borrowed(x, out));
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => {
                body.iter().for_each(|x| stmt_mut_borrowed(x, out));
            }
            Stmt::Return { value } => mut_borrowed(value, out),
            Stmt::Break => {}
        }
    }
    let mut out = Vec::new();
    for (f, def) in p.funcs.iter().enumerate() {
        let Ty::Ref(s) = def.ret else {
            continue;
        };
        let mut moved = BTreeSet::new();
        def.body
            .iter()
            .for_each(|st| stmt_value_vars(st, &mut moved));
        let mut mut_borrowed_vars = BTreeSet::new();
        def.body
            .iter()
            .for_each(|st| stmt_mut_borrowed(st, &mut mut_borrowed_vars));
        mut_borrowed(&def.ret_value, &mut mut_borrowed_vars);
        for st in def
            .body
            .iter()
            .filter(|st| !matches!(st, Stmt::Let { var, .. } if moved.contains(var)))
        {
            if let Stmt::Let {
                var,
                ty: Ty::Struct(t),
                ..
            } = st
            {
                if *t == s && !mut_borrowed_vars.contains(var) {
                    out.push(Site::Clause { f, param: *var });
                }
            }
        }
    }
    out
}

/// Adds `fn consume(v0: S) -> i64 { return 0; }`, or the same as a method of `S` that takes
/// `self` by value. Returns its index.
fn add_consume(p: &mut Program, s: usize, method: bool) -> usize {
    p.funcs.push(FnDef {
        params: vec![Ty::Struct(s)],
        ret: Ty::I64,
        requires: vec![],
        body: vec![],
        ret_value: Expr::Int(0),
        method_of: method.then_some(s),
        not_reaches: vec![],
        ret_from: vec![],
        var_count: 1,
    });
    p.funcs.len() - 1
}
