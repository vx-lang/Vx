//! The second step of shrinking. It works on the program, not on the list of decisions.
//!
//! The first step (`shrink.rs`) cannot remove a function that a kept call uses, or put a
//! function's body in place of its call. This step can. Each change here keeps the program
//! valid by the generator's rules, because it only removes code, or puts a function's result
//! in place of a call where that cannot change the order of a move:
//!
//! - delete a function that no other function calls, a struct that nothing names, or an unused
//!   parameter
//! - delete a statement, or keep one branch of an `if` statement
//! - delete a borrow clause
//! - put a function's result in place of a call (when the function has no other statements)
//! - keep one part of an `if` expression, `&&`, `||`, `+`, `-`, `*` or `!`

use std::collections::HashSet;

use crate::ir::*;
use crate::print::print;
use crate::validate::validate;

/// Makes `prog` smaller while `still_fails` holds. `budget` is the most calls to `still_fails`.
pub fn reduce(
    prog: Program,
    budget: usize,
    mut still_fails: impl FnMut(&Program) -> bool,
) -> Program {
    let mut best = prog;
    let mut tried: HashSet<String> = HashSet::new();
    let mut calls = 0;
    let mut invalid = 0;
    'round: loop {
        for candidate in candidates(&best) {
            if !tried.insert(print(&candidate)) {
                continue;
            }
            // Each change is meant to keep the program valid. If one does not, that is a bug in
            // this file, and the program must not reach vxc.
            if validate(&candidate).is_err() {
                invalid += 1;
                continue;
            }
            if calls >= budget {
                break 'round;
            }
            calls += 1;
            if still_fails(&candidate) {
                best = candidate;
                continue 'round;
            }
        }
        break;
    }
    if invalid > 0 {
        eprintln!(
            "vx-gen bug: the second step of shrinking made {invalid} programs that are not valid"
        );
    }
    best
}

/// Every one-step change of `p`, the biggest changes first.
pub(crate) fn candidates(p: &Program) -> Vec<Program> {
    let mut out = Vec::new();
    for f in 0..p.funcs.len() {
        out.extend(remove_function(p, f));
    }
    for st in 0..p.structs.len() {
        out.extend(remove_struct(p, st));
    }
    for f in fn_ids(p) {
        let blocks = block_count(p, f);
        for b in 0..blocks {
            let len = with_block(&mut p.clone(), f, b, |blk| blk.len());
            for i in 0..len {
                for kind in [
                    StmtChange::Remove,
                    StmtChange::KeepThen,
                    StmtChange::KeepElse,
                ] {
                    let mut c = p.clone();
                    if change_stmt(&mut c, f, b, i, kind) {
                        out.push(c);
                    }
                }
            }
        }
    }
    for f in 0..p.funcs.len() {
        for param in 0..p.funcs[f].params.len() {
            out.extend(remove_param(p, f, param));
        }
        for k in 0..p.funcs[f].not_reaches.len() {
            let mut c = p.clone();
            c.funcs[f].not_reaches.remove(k);
            out.push(c);
        }
    }
    let funcs = p.funcs.clone();
    let nodes = expr_count(p);
    for n in 0..nodes {
        for kind in [
            ExprChange::Inline,
            ExprChange::First,
            ExprChange::Second,
            ExprChange::Third,
        ] {
            let mut c = p.clone();
            if change_nth_expr(&mut c, n, |e| change_expr(e, kind, &funcs)) {
                out.push(c);
            }
        }
    }
    out
}

/// A function of the program: `Some(f)`, or `None` for `main`.
fn fn_ids(p: &Program) -> Vec<Option<usize>> {
    (0..p.funcs.len()).map(Some).chain([None]).collect()
}

fn body_mut(p: &mut Program, f: Option<usize>) -> &mut Block {
    match f {
        Some(f) => &mut p.funcs[f].body,
        None => &mut p.main,
    }
}

// ---------------------------------------------------------------------------------------------
// Walking the program.

fn walk_expr(e: &mut Expr, f: &mut dyn FnMut(&mut Expr)) {
    f(e);
    match e {
        Expr::Int(_)
        | Expr::Bool(_)
        | Expr::Var(_)
        | Expr::Borrow(_)
        | Expr::BorrowMut(_)
        | Expr::PtrOf { .. } => {}
        Expr::PtrRead(b) | Expr::Unsafe(b) => walk_expr(b, f),
        Expr::Field(b, _) | Expr::Not(b) => walk_expr(b, f),
        Expr::Call(_, args) | Expr::StructLit(_, args) => {
            for a in args {
                walk_expr(a, f);
            }
        }
        Expr::Arith(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
            walk_expr(a, f);
            walk_expr(b, f);
        }
        Expr::If(c, a, b)
        | Expr::Match {
            scrutinee: c,
            some: a,
            none: b,
            ..
        } => {
            walk_expr(c, f);
            walk_expr(a, f);
            walk_expr(b, f);
        }
        Expr::Some(v, _) | Expr::Splat(v, _) | Expr::Fill(v, _) | Expr::Lane(v, _) => {
            walk_expr(v, f)
        }
        Expr::VDiv(v, ..) => walk_expr(v, f),
        Expr::TensorLit(values) => values.iter_mut().for_each(|v| walk_expr(v, f)),
        Expr::VArith(_, a, b) => {
            walk_expr(a, f);
            walk_expr(b, f);
        }
        Expr::None(_) => {}
    }
}

fn walk_block_exprs(b: &mut Block, f: &mut dyn FnMut(&mut Expr)) {
    for s in b {
        match s {
            Stmt::Let { value, .. }
            | Stmt::Assign { value, .. }
            | Stmt::Mix { value, .. }
            | Stmt::SetLane { value, .. } => walk_expr(value, f),
            Stmt::If { cond, then, els } => {
                walk_expr(cond, f);
                walk_block_exprs(then, f);
                walk_block_exprs(els, f);
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => {
                walk_block_exprs(body, f);
            }
            Stmt::Return { value } => walk_expr(value, f),
            Stmt::Break => {}
        }
    }
}

fn walk_fn_exprs(p: &mut Program, fid: Option<usize>, f: &mut dyn FnMut(&mut Expr)) {
    match fid {
        Some(i) => {
            walk_block_exprs(&mut p.funcs[i].body, f);
            walk_expr(&mut p.funcs[i].ret_value, f);
        }
        None => walk_block_exprs(&mut p.main, f),
    }
}

fn walk_program_exprs(p: &mut Program, f: &mut dyn FnMut(&mut Expr)) {
    for fid in fn_ids(p) {
        walk_fn_exprs(p, fid, f);
    }
}

fn expr_count(p: &Program) -> usize {
    let mut n = 0;
    walk_program_exprs(&mut p.clone(), &mut |_| n += 1);
    n
}

/// Applies `change` to expression number `n`, in the order that `walk_program_exprs` visits.
fn change_nth_expr(p: &mut Program, n: usize, mut change: impl FnMut(&mut Expr) -> bool) -> bool {
    let mut k = 0;
    let mut changed = false;
    walk_program_exprs(p, &mut |e| {
        if k == n {
            changed = change(e);
        }
        k += 1;
    });
    changed
}

/// The blocks of a function in a fixed order: the body first, then each nested block.
fn walk_blocks(b: &mut Block, f: &mut dyn FnMut(&mut Block)) {
    f(b);
    for s in b.iter_mut() {
        match s {
            Stmt::If { then, els, .. } => {
                walk_blocks(then, f);
                walk_blocks(els, f);
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => walk_blocks(body, f),
            _ => {}
        }
    }
}

fn block_count(p: &Program, fid: Option<usize>) -> usize {
    let mut c = p.clone();
    let mut n = 0;
    walk_blocks(body_mut(&mut c, fid), &mut |_| n += 1);
    n
}

fn with_block<T>(
    p: &mut Program,
    fid: Option<usize>,
    b: usize,
    f: impl FnOnce(&mut Block) -> T,
) -> T {
    let mut f = Some(f);
    let mut out = None;
    let mut k = 0;
    walk_blocks(body_mut(p, fid), &mut |blk| {
        if k == b {
            out = Some((f.take().expect("block number is unique"))(blk));
        }
        k += 1;
    });
    out.expect("the block exists")
}

/// Whether function `fid` reads or writes variable `v` anywhere.
fn uses_var(p: &Program, fid: Option<usize>, v: usize) -> bool {
    let mut c = p.clone();
    let mut used = false;
    walk_fn_exprs(&mut c, fid, &mut |e| match e {
        Expr::Var(x) | Expr::Borrow(x) | Expr::BorrowMut(x) => {
            if *x == v {
                used = true;
            }
        }
        Expr::PtrOf { var, .. } => {
            if *var == v {
                used = true;
            }
        }
        _ => {}
    });
    let mut assigned = false;
    walk_blocks(body_mut(&mut c, fid), &mut |blk| {
        assigned |= blk.iter().any(
            |s| matches!(s, Stmt::Assign { var, .. } | Stmt::SetLane { var, .. } if *var == v),
        );
    });
    used || assigned
}

// ---------------------------------------------------------------------------------------------
// Statements.

#[derive(Clone, Copy)]
enum StmtChange {
    Remove,
    KeepThen,
    KeepElse,
}

fn change_stmt(p: &mut Program, fid: Option<usize>, b: usize, i: usize, kind: StmtChange) -> bool {
    let stmt = with_block(p, fid, b, |blk| blk[i].clone());
    match (kind, stmt) {
        (StmtChange::Remove, Stmt::Let { var, .. }) => {
            with_block(p, fid, b, |blk| blk.remove(i));
            // The variable must not be used anywhere else.
            !uses_var(p, fid, var)
        }
        (StmtChange::Remove, Stmt::While { counter, .. }) => {
            with_block(p, fid, b, |blk| blk.remove(i));
            // The counter stays in scope after the loop, so it must not be used anywhere else.
            !uses_var(p, fid, counter)
        }
        (StmtChange::Remove, Stmt::For { bind, .. }) => {
            with_block(p, fid, b, |blk| blk.remove(i));
            !uses_var(p, fid, bind)
        }
        (StmtChange::Remove, _) => {
            with_block(p, fid, b, |blk| blk.remove(i));
            true
        }
        (StmtChange::KeepThen, Stmt::If { then, .. }) => {
            with_block(p, fid, b, |blk| {
                blk.splice(i..=i, then);
            });
            true
        }
        (StmtChange::KeepElse, Stmt::If { els, .. }) => {
            with_block(p, fid, b, |blk| {
                blk.splice(i..=i, els);
            });
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------------------------
// Expressions.

#[derive(Clone, Copy)]
enum ExprChange {
    /// A call becomes the function's result.
    Inline,
    /// Keep the first part: the `then` value of an `if`, the left side of `&&`, `+` and so on,
    /// or the operand of `!`.
    First,
    /// Keep the second part.
    Second,
    /// Keep the `else` value of an `if`.
    Third,
}

fn change_expr(e: &mut Expr, kind: ExprChange, funcs: &[FnDef]) -> bool {
    let new = match (kind, &*e) {
        (ExprChange::Inline, Expr::Call(..)) => inline_call(e, funcs),
        (ExprChange::First, Expr::If(_, a, _)) => Some((**a).clone()),
        (ExprChange::Third, Expr::If(_, _, b)) => Some((**b).clone()),
        (ExprChange::First, Expr::Arith(_, a, _) | Expr::Logic(_, a, _)) => Some((**a).clone()),
        (ExprChange::Second, Expr::Arith(_, _, b) | Expr::Logic(_, _, b)) => Some((**b).clone()),
        (ExprChange::First, Expr::Not(a)) => Some((**a).clone()),
        (ExprChange::Third, Expr::Match { none, .. }) => Some((**none).clone()),
        _ => None,
    };
    match new {
        Some(n) => {
            *e = n;
            true
        }
        None => false,
    }
}

/// The function's result in place of the call, with each parameter replaced by its argument.
///
/// Only for a function without other statements. An argument that is not a literal, a
/// reference or `&v` (for example a call, or a struct that moves) may be used at most once, and
/// only one argument may be like that. So no move happens twice, and no two moves change order.
fn inline_call(e: &Expr, funcs: &[FnDef]) -> Option<Expr> {
    let Expr::Call(f, args) = e else {
        return None;
    };
    let def = &funcs[*f];
    if !def.body.is_empty() || !def.requires.is_empty() {
        return None;
    }
    let mut uses = vec![0usize; def.params.len()];
    let mut borrow_uses = vec![0usize; def.params.len()];
    let mut own_vars = false;
    let mut counted = def.ret_value.clone();
    walk_expr(&mut counted, &mut |x| match x {
        Expr::Var(v) | Expr::Borrow(v) | Expr::BorrowMut(v) if *v >= uses.len() => own_vars = true,
        Expr::Var(v) => uses[*v] += 1,
        Expr::Borrow(v) | Expr::BorrowMut(v) => borrow_uses[*v] += 1,
        Expr::PtrOf { .. } | Expr::PtrRead(_) | Expr::Unsafe(_) => own_vars = true,
        Expr::Match { .. } => own_vars = true,
        _ => {}
    });
    // A `match` binds a variable of the function, which would clash in the caller.
    if own_vars {
        return None;
    }
    let mut moves = 0;
    for (i, arg) in args.iter().enumerate() {
        let copied = matches!(arg, Expr::Int(_) | Expr::Bool(_) | Expr::Borrow(_))
            || (matches!(arg, Expr::Var(_)) && !matches!(def.params[i], Ty::Struct(_)));
        let total = uses[i] + borrow_uses[i];
        if borrow_uses[i] > 0 && !matches!(arg, Expr::Var(_)) {
            return None;
        }
        if !copied && total > 0 {
            if total > 1 {
                return None;
            }
            moves += 1;
        }
    }
    if moves > 1 {
        return None;
    }
    Some(substitute(&def.ret_value, args))
}

/// `e` with each parameter `v` replaced by `args[v]`. It does not look inside an inserted
/// argument, whose variables belong to the caller.
fn substitute(e: &Expr, args: &[Expr]) -> Expr {
    let sub = |x: &Expr| Box::new(substitute(x, args));
    match e {
        Expr::Var(v) => args[*v].clone(),
        Expr::Borrow(v) => match args[*v] {
            Expr::Var(a) => Expr::Borrow(a),
            _ => unreachable!("inline_call checks that a borrowed parameter gets a variable"),
        },
        Expr::BorrowMut(v) => match args[*v] {
            Expr::Var(a) => Expr::BorrowMut(a),
            _ => unreachable!("inline_call rejects mutable reference substitution"),
        },
        Expr::PtrOf { var, s } => match args[*var] {
            Expr::Var(a) => Expr::PtrOf { var: a, s: *s },
            _ => unreachable!("inline_call rejects raw pointer substitution"),
        },
        Expr::PtrRead(a) => Expr::PtrRead(sub(a)),
        Expr::Unsafe(a) => Expr::Unsafe(sub(a)),
        Expr::Int(_) | Expr::Bool(_) => e.clone(),
        Expr::Field(b, i) => Expr::Field(sub(b), *i),
        Expr::Not(b) => Expr::Not(sub(b)),
        Expr::Call(f, a) => Expr::Call(*f, a.iter().map(|x| substitute(x, args)).collect()),
        Expr::StructLit(s, a) => {
            Expr::StructLit(*s, a.iter().map(|x| substitute(x, args)).collect())
        }
        Expr::Arith(op, a, b) => Expr::Arith(*op, sub(a), sub(b)),
        Expr::Compare(op, a, b) => Expr::Compare(*op, sub(a), sub(b)),
        Expr::Logic(op, a, b) => Expr::Logic(*op, sub(a), sub(b)),
        Expr::If(c, a, b) => Expr::If(sub(c), sub(a), sub(b)),
        Expr::Some(v, t) => Expr::Some(sub(v), *t),
        Expr::None(_) => e.clone(),
        Expr::Splat(v, n) => Expr::Splat(sub(v), *n),
        Expr::Fill(v, n) => Expr::Fill(sub(v), *n),
        Expr::Lane(v, n) => Expr::Lane(sub(v), *n),
        Expr::TensorLit(v) => Expr::TensorLit(v.iter().map(|x| substitute(x, args)).collect()),
        Expr::VArith(op, a, b) => Expr::VArith(*op, sub(a), sub(b)),
        Expr::VDiv(a, k, t) => Expr::VDiv(sub(a), *k, *t),
        Expr::Match { .. } => unreachable!("inline_call does not inline a match"),
    }
}

// ---------------------------------------------------------------------------------------------
// Functions, parameters and structs.

/// Deletes function `f` when no other function calls it. Every function is checked, so an
/// unused function can still be the one that fails.
fn remove_function(p: &Program, f: usize) -> Option<Program> {
    let mut called = false;
    for fid in fn_ids(p) {
        if fid == Some(f) {
            continue;
        }
        walk_fn_exprs(&mut p.clone(), fid, &mut |e| {
            called |= matches!(e, Expr::Call(g, _) if *g == f);
        });
    }
    if called {
        return None;
    }
    let mut c = p.clone();
    c.funcs.remove(f);
    walk_program_exprs(&mut c, &mut |e| {
        if let Expr::Call(g, _) = e {
            if *g > f {
                *g -= 1;
            }
        }
    });
    Some(c)
}

/// Deletes parameter `param` of function `f` when the function does not use it.
fn remove_param(p: &Program, f: usize, param: usize) -> Option<Program> {
    let def = &p.funcs[f];
    if (def.method_of.is_some() && param == 0) || uses_var(p, Some(f), param) {
        return None;
    }
    let mut c = p.clone();
    let shift = |v: &mut usize| {
        if *v > param {
            *v -= 1;
        }
    };
    c.funcs[f].params.remove(param);
    c.funcs[f].var_count -= 1;
    c.funcs[f].not_reaches.retain(|v| *v != param);
    c.funcs[f].not_reaches.iter_mut().for_each(shift);
    c.funcs[f].ret_from.retain(|v| *v != param);
    c.funcs[f].ret_from.iter_mut().for_each(shift);
    c.funcs[f].requires.retain(|v| *v != param);
    c.funcs[f].requires.iter_mut().for_each(shift);
    walk_fn_exprs(&mut c, Some(f), &mut |e| match e {
        Expr::Var(v) | Expr::Borrow(v) | Expr::BorrowMut(v) | Expr::Match { bind: v, .. } => {
            shift(v)
        }
        Expr::PtrOf { var, .. } => shift(var),
        _ => {}
    });
    walk_blocks(&mut c.funcs[f].body, &mut |blk| {
        for s in blk.iter_mut() {
            match s {
                Stmt::Let { var, .. } | Stmt::Assign { var, .. } | Stmt::SetLane { var, .. } => {
                    shift(var)
                }
                Stmt::While { counter, .. } => shift(counter),
                Stmt::For { bind, .. } => shift(bind),
                _ => {}
            }
        }
    });
    walk_program_exprs(&mut c, &mut |e| {
        if let Expr::Call(g, args) = e {
            if *g == f {
                args.remove(param);
            }
        }
    });
    Some(c)
}

/// Every type in the program, with `f` applied to it.
fn map_types(p: &mut Program, f: &mut dyn FnMut(&mut Ty)) {
    for def in &mut p.structs {
        def.fields.iter_mut().for_each(&mut *f);
    }
    for def in &mut p.funcs {
        def.params.iter_mut().for_each(&mut *f);
        f(&mut def.ret);
    }
    for fid in fn_ids(p) {
        walk_blocks(body_mut(p, fid), &mut |blk| {
            for s in blk.iter_mut() {
                match s {
                    Stmt::Let { ty, .. } | Stmt::Mix { ty, .. } => f(ty),
                    _ => {}
                }
            }
        });
    }
    walk_program_exprs(p, &mut |e| match e {
        Expr::Some(_, ty) | Expr::None(ty) | Expr::Match { inner: ty, .. } => f(ty),
        _ => {}
    });
}

/// Deletes struct `st` when nothing names it: no type, literal or method.
fn remove_struct(p: &Program, st: usize) -> Option<Program> {
    let mut c = p.clone();
    let mut named = c.funcs.iter().any(|d| d.method_of == Some(st));
    map_types(&mut c, &mut |ty| {
        named |= ty.named_struct() == Some(st);
    });
    walk_program_exprs(&mut c, &mut |e| {
        named |= matches!(e, Expr::StructLit(s, _) | Expr::PtrOf { s, .. } if *s == st);
    });
    if named {
        return None;
    }
    c.structs.remove(st);
    let shift = |s: &mut usize| {
        if *s > st {
            *s -= 1;
        }
    };
    map_types(&mut c, &mut |ty| {
        *ty = ty.map_struct(|s| if s > st { s - 1 } else { s });
    });
    for def in &mut c.funcs {
        def.method_of.iter_mut().for_each(shift);
    }
    walk_program_exprs(&mut c, &mut |e| {
        if let Expr::StructLit(s, _) | Expr::PtrOf { s, .. } = e {
            shift(s);
        }
    });
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s0_fn(params: Vec<Ty>, body: Block, ret_value: Expr) -> FnDef {
        FnDef {
            var_count: params.len(),
            params,
            ret: Ty::I64,
            body,
            ret_value,
            method_of: None,
            requires: vec![],
            not_reaches: vec![],
            ret_from: vec![],
        }
    }

    /// `fn0(v0: i64, v1: i64) -> i64 { return v0; }` and `main` with `h = mix(h, fn0(5, 6));`.
    fn one_call() -> Program {
        Program {
            structs: vec![],
            funcs: vec![s0_fn(vec![Ty::I64, Ty::I64], vec![], Expr::Var(0))],
            main: vec![Stmt::Mix {
                value: Expr::Call(0, vec![Expr::Int(5), Expr::Int(6)]),
                ty: Ty::I64,
            }],
            main_var_count: 0,
        }
    }

    #[test]
    fn inlining_a_call_and_deleting_the_function() {
        // The "failure" is that main mixes the number 5.
        let fails =
            |p: &Program| print(p).contains("mix(h, 5i64)") || print(p).contains("fn0(5i64");
        let out = reduce(one_call(), 100, fails);
        let src = print(&out);
        assert!(src.contains("h = mix(h, 5i64);"), "{src}");
        assert!(!src.contains("fn fn0"), "{src}");
    }

    /// Every change that the second step of shrinking tries keeps a generated program valid.
    #[test]
    fn every_change_keeps_the_program_valid() {
        use crate::choices::Choices;
        use crate::features::Features;
        use crate::validate::validate;
        let all = Features::parse(
            "structs,nested_structs,calls,field_of_call,if_expr,if_stmt,arith,compare,logic,\
             untyped_lets,mut_assign,refs,methods,borrow_clauses,options,vectors,tensors",
        )
        .unwrap();
        let mut checked = 0;
        for seed in 0..150u64 {
            let Some((p, _)) = crate::gen::generate(&mut Choices::random(seed), all) else {
                continue;
            };
            for c in candidates(&p) {
                if let Err(e) = validate(&c) {
                    panic!(
                        "seed {seed}: a change made a program that is not valid: {e}\n{}",
                        print(&c)
                    );
                }
                checked += 1;
            }
        }
        assert!(checked > 1000, "only {checked} changes were checked");
    }

    #[test]
    fn deleting_an_unused_parameter() {
        let out = remove_param(&one_call(), 0, 1).unwrap();
        let src = print(&out);
        assert!(src.contains("fn fn0(v0: i64) -> i64"), "{src}");
        assert!(src.contains("fn0(5i64)"), "{src}");
    }

    #[test]
    fn a_used_parameter_is_kept() {
        assert!(remove_param(&one_call(), 0, 0).is_none());
    }

    #[test]
    fn inlining_does_not_replace_the_variables_of_an_argument() {
        // fn0(v0: i64, v1: i64) -> i64 { return v0; }, called as fn0((v1 + 1), 7) from a
        // function that has its own v1. The result must use the caller's v1, not 7.
        let funcs = vec![s0_fn(vec![Ty::I64, Ty::I64], vec![], Expr::Var(0))];
        let arg = Expr::Arith(ArithOp::Add, Box::new(Expr::Var(1)), Box::new(Expr::Int(1)));
        let call = Expr::Call(0, vec![arg, Expr::Int(7)]);
        let out = inline_call(&call, &funcs).unwrap();
        assert!(
            matches!(&out, Expr::Arith(_, a, _) if matches!(**a, Expr::Var(1))),
            "{out:?}"
        );
    }

    #[test]
    fn a_struct_argument_used_twice_is_not_inlined() {
        let funcs = vec![FnDef {
            params: vec![Ty::Struct(0)],
            ..s0_fn(
                vec![],
                vec![],
                Expr::Arith(
                    ArithOp::Add,
                    Box::new(Expr::Field(Box::new(Expr::Var(0)), 0)),
                    Box::new(Expr::Field(Box::new(Expr::Var(0)), 0)),
                ),
            )
        }];
        let call = Expr::Call(0, vec![Expr::StructLit(0, vec![Expr::Int(1)])]);
        assert!(inline_call(&call, &funcs).is_none());
    }
}
