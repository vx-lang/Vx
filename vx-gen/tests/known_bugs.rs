//! vx-gen must find the bugs that it found before. For each bug, two tests:
//!
//! - `makes_*`: the generator writes the bug's shape in target mode. This needs no vxc.
//! - `reports_*`: a program of that shape, built in the generator's model, passes the
//!   generator's own checker, and the oracles report the bug. These run vxc, so they are
//!   ignored by default. Set VX_GEN_VXC to a vxc and pass `--ignored` to run them. While the bug
//!   is open in vxc, the test passes. When the bug is fixed, the test fails and says so: then
//!   remove it, or make it check that the program passes.

use std::path::PathBuf;
use std::time::Duration;

use vx_gen::choices::Choices;
use vx_gen::features::Features;
use vx_gen::gen::generate;
use vx_gen::ir::*;
use vx_gen::oracle::Oracles;
use vx_gen::print::print;
use vx_gen::runner::{case_seed, evaluate};
use vx_gen::validate::validate;

// ---------------------------------------------------------------------------------------------
// Shapes, found by walking the model.

fn walk(e: &Expr, f: &mut dyn FnMut(&Expr)) {
    f(e);
    match e {
        Expr::Field(b, _) | Expr::Not(b) => walk(b, f),
        Expr::Call(_, a) | Expr::StructLit(_, a) => a.iter().for_each(|x| walk(x, f)),
        Expr::Arith(_, a, b) | Expr::Compare(_, a, b) | Expr::Logic(_, a, b) => {
            walk(a, f);
            walk(b, f);
        }
        Expr::If(c, a, b)
        | Expr::Match {
            scrutinee: c,
            some: a,
            none: b,
            ..
        } => {
            walk(c, f);
            walk(a, f);
            walk(b, f);
        }
        Expr::Some(v, _)
        | Expr::Splat(v, _)
        | Expr::Fill(v, _)
        | Expr::Lane(v, _)
        | Expr::PtrRead(v)
        | Expr::Unsafe(v) => walk(v, f),
        Expr::VDiv(v, ..) => walk(v, f),
        Expr::TensorLit(values) => values.iter().for_each(|x| walk(x, f)),
        Expr::VArith(_, a, b) => {
            walk(a, f);
            walk(b, f);
        }
        _ => {}
    }
}

fn block_exprs(b: &Block, f: &mut dyn FnMut(&Expr)) {
    for s in b {
        match s {
            Stmt::Let { value, .. }
            | Stmt::Assign { value, .. }
            | Stmt::Mix { value, .. }
            | Stmt::SetLane { value, .. } => walk(value, f),
            Stmt::If { cond, then, els } => {
                walk(cond, f);
                block_exprs(then, f);
                block_exprs(els, f);
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => block_exprs(body, f),
            Stmt::Return { value } => walk(value, f),
            Stmt::Break => {}
        }
    }
}

fn all_exprs(p: &Program, f: &mut dyn FnMut(&Expr)) {
    for d in &p.funcs {
        block_exprs(&d.body, f);
        walk(&d.ret_value, f);
    }
    block_exprs(&p.main, f);
}

/// `(if c { a } else { b }) > x`: a comparison with an `if` on its left.
fn has_if_left_of_compare(p: &Program) -> bool {
    let mut found = false;
    all_exprs(p, &mut |e| {
        if let Expr::Compare(op, a, _) = e {
            let ordering = !matches!(op, CmpOp::Eq | CmpOp::Ne);
            found |= ordering && matches!(**a, Expr::If(..));
        }
    });
    found
}

/// Inside an `if` statement: `let r = &x;` without a type, then `if c { &x } else { r }`.
fn has_untyped_borrow_then_if(p: &Program) -> bool {
    fn inner(b: &Block, nested: bool) -> bool {
        let mut untyped_refs = Vec::new();
        for s in b {
            match s {
                Stmt::Let {
                    var,
                    write_ty: false,
                    value: Expr::Borrow(_),
                    ..
                } => untyped_refs.push(*var),
                Stmt::Let { value, .. } if nested => {
                    let mut found = false;
                    walk(value, &mut |e| {
                        if let Expr::If(_, a, c) = e {
                            let pair = |x: &Expr, y: &Expr| {
                                matches!(x, Expr::Var(v) if untyped_refs.contains(v))
                                    && matches!(y, Expr::Borrow(_))
                            };
                            found |= pair(a, c) || pair(c, a);
                        }
                    });
                    if found {
                        return true;
                    }
                }
                Stmt::If { then, els, .. } if inner(then, true) || inner(els, true) => {
                    return true;
                }
                _ => {}
            }
        }
        false
    }
    p.funcs.iter().any(|d| inner(&d.body, false)) || inner(&p.main, false)
}

/// A function with a borrow clause whose result is a call to a function whose result is a
/// method call.
fn has_clause_over_a_method_result(p: &Program) -> bool {
    let method_result = |f: usize| matches!(p.funcs[f].ret_value, Expr::Call(m, _) if p.funcs[m].method_of.is_some());
    p.funcs.iter().any(|d| {
        !d.not_reaches.is_empty() && matches!(d.ret_value, Expr::Call(f, _) if method_result(f))
    })
}

/// A function with a borrow clause whose result reads a field of a struct literal.
fn has_clause_over_a_field_of_a_literal(p: &Program) -> bool {
    p.funcs.iter().any(|d| {
        let mut found = false;
        walk(&d.ret_value, &mut |e| {
            found |= matches!(e, Expr::Field(b, _) if matches!(**b, Expr::StructLit(..)));
        });
        !d.not_reaches.is_empty() && found
    })
}

/// A function with a borrow clause returns a field of a method's result, as in
/// `return l.make().proof;`.
fn has_clause_over_a_field_of_a_method_result(p: &Program) -> bool {
    p.funcs.iter().any(|d| {
        !d.not_reaches.is_empty()
            && matches!(&d.ret_value, Expr::Field(base, _)
                if matches!(**base, Expr::Call(m, _) if p.funcs[m].method_of.is_some()))
    })
}

/// The `match` case of the shape above: a function with a borrow clause returns a field of the
/// value that a `match` arm binds.
fn has_clause_over_a_field_of_a_match_binding(p: &Program) -> bool {
    p.funcs.iter().any(|d| {
        let Expr::Match { bind, some, .. } = &d.ret_value else {
            return false;
        };
        let reads_bind =
            matches!(&**some, Expr::Field(b, _) if matches!(**b, Expr::Var(v) if v == *bind));
        !d.not_reaches.is_empty() && reads_bind
    })
}

/// A method call whose argument is a `match` on `Option<S>::Some(v)`, with `v` a struct
/// variable.
fn has_match_on_some_of_a_var_as_method_argument(p: &Program) -> bool {
    let mut found = false;
    all_exprs(p, &mut |e| {
        if let Expr::Call(f, args) = e {
            if p.funcs[*f].method_of.is_some() {
                found |= args[1..].iter().any(|a| {
                    matches!(a, Expr::Match { scrutinee, inner: Ty::Struct(_), .. }
                        if matches!(&**scrutinee, Expr::Some(v, _) if matches!(**v, Expr::Var(_))))
                });
            }
        }
    });
    found
}

/// A call whose vector argument is an `if`, a `match` or an operator with only `splat`s in it.
fn has_splats_in_an_argument(p: &Program) -> bool {
    let mut found = false;
    all_exprs(p, &mut |e| {
        if let Expr::Call(f, args) = e {
            found |= args.iter().zip(&p.funcs[*f].params).any(|(a, ty)| {
                matches!(ty, Ty::Vector(_)) && !matches!(a, Expr::Splat(..)) && !a.has_own_type()
            });
        }
    });
    found
}

/// Whether struct `s` contains a reference field, directly or through a struct field.
fn struct_has_ref(p: &Program, s: usize, seen: &mut Vec<usize>) -> bool {
    if seen.contains(&s) {
        return false;
    }
    seen.push(s);
    p.structs[s].fields.iter().any(|f| match f {
        Ty::Ref(_) | Ty::MutRef(_) => true,
        Ty::Struct(t) => struct_has_ref(p, *t, seen),
        _ => false,
    })
}

/// A function that reads a struct through a raw pointer parameter, a `&mut` function that
/// returns that struct by reading a pointer field, and two calls in `main` that mutably borrow
/// the same owner in order. This is the shape of #5002.
fn has_pointer_call_between_mutable_borrows(p: &Program) -> bool {
    let mut ptr_reads = Vec::new();
    for (f, def) in p.funcs.iter().enumerate() {
        let Some(s) = def.params.iter().find_map(|t| match t {
            Ty::Ptr(s) => Some(*s),
            _ => None,
        }) else {
            continue;
        };
        if def.ret != Ty::Struct(s) || !struct_has_ref(p, s, &mut Vec::new()) {
            continue;
        }
        let mut reads = false;
        walk(&def.ret_value, &mut |e| {
            reads |= matches!(e, Expr::PtrRead(_));
        });
        if reads {
            ptr_reads.push((f, s));
        }
    }
    let mut takes = Vec::new();
    for (f, def) in p.funcs.iter().enumerate() {
        let Some(Ty::MutRef(stack)) = def.params.first() else {
            continue;
        };
        let Some((read, holder)) = ptr_reads
            .iter()
            .find(|(_, holder)| def.ret == Ty::Struct(*holder))
        else {
            continue;
        };
        let Some(field) = p.structs[*stack]
            .fields
            .iter()
            .position(|t| *t == Ty::Ptr(*holder))
        else {
            continue;
        };
        let mut calls = false;
        let mut check = |e: &Expr| {
            walk(e, &mut |x| {
                if let Expr::Call(callee, args) = x {
                    calls |= *callee == *read
                        && matches!(args.first(),
                            Some(Expr::Field(base, i)) if matches!(&**base, Expr::Var(0)) && *i == field);
                }
            });
        };
        check(&def.ret_value);
        block_exprs(&def.body, &mut check);
        if calls {
            takes.push(f);
        }
    }
    if takes.is_empty() {
        return false;
    }
    let mut seen = Vec::new();
    for s in &p.main {
        let mut later = false;
        let mut check = |e: &Expr| {
            walk(e, &mut |x| {
                if let Expr::Call(f, args) = x {
                    if p.funcs[*f]
                        .params
                        .first()
                        .is_some_and(|t| matches!(t, Ty::MutRef(_)))
                    {
                        for v in &seen {
                            later |= matches!(args.first(), Some(Expr::BorrowMut(x)) if x == v);
                        }
                    }
                }
            });
        };
        match s {
            Stmt::Let { value, .. }
            | Stmt::Assign { value, .. }
            | Stmt::Mix { value, .. }
            | Stmt::SetLane { value, .. } => check(value),
            Stmt::If { cond, then, els } => {
                check(cond);
                block_exprs(then, &mut check);
                block_exprs(els, &mut check);
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => block_exprs(body, &mut check),
            Stmt::Return { value } => check(value),
            Stmt::Break => {}
        }
        if later {
            return true;
        }
        if let Stmt::Let {
            value: Expr::Call(f, args),
            ..
        } = s
        {
            if takes.contains(f) {
                if let Some(Expr::BorrowMut(v)) = args.first() {
                    seen.push(*v);
                }
            }
        }
    }
    false
}

/// How many of the first `n` programs of target mode `require` have the shape.
fn count_shape(require: &str, n: usize, shape: fn(&Program) -> bool) -> usize {
    let require = Features::parse(require).unwrap();
    (0..n)
        .filter_map(|i| generate(&mut Choices::random(case_seed(11, i)), require))
        .filter(|(p, _)| shape(p))
        .count()
}

/// Prints how often each shape appears. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn print_shape_rates() {
    let n = 20000;
    for (name, require, shape) in [
        (
            "if left of compare",
            "if_expr,compare",
            has_if_left_of_compare as fn(&Program) -> bool,
        ),
        (
            "untyped borrow then if",
            "refs,if_expr,if_stmt,untyped_lets",
            has_untyped_borrow_then_if,
        ),
        (
            "clause over method result",
            "borrow_clauses,methods",
            has_clause_over_a_method_result,
        ),
        (
            "clause over field of literal",
            "borrow_clauses,nested_structs",
            has_clause_over_a_field_of_a_literal,
        ),
        (
            "clause over field of method result",
            "borrow_clauses,methods,field_of_call",
            has_clause_over_a_field_of_a_method_result,
        ),
        (
            "match on Some(v) as a method argument",
            "methods,options",
            has_match_on_some_of_a_var_as_method_argument,
        ),
        (
            "splats in an if or an operator as an argument",
            "vectors,calls,if_expr",
            has_splats_in_an_argument,
        ),
        (
            "clause over field of match binding",
            "borrow_clauses,options",
            has_clause_over_a_field_of_a_match_binding,
        ),
        (
            "pointer call between mutable borrows",
            "mut_refs,raw_pointers",
            has_pointer_call_between_mutable_borrows,
        ),
    ] {
        println!("{name}: {} of {n}", count_shape(require, n, shape));
    }
}

#[test]
fn makes_an_if_left_of_a_comparison() {
    // About 17% of programs have it.
    let n = count_shape("if_expr,compare", 20000, has_if_left_of_compare);
    // About 1 program in 11 has it.
    assert!(n >= 600, "only {n} of 20000 programs had the shape");
}

#[test]
fn makes_an_untyped_borrow_then_an_if_in_a_block() {
    let n = count_shape(
        "refs,if_expr,if_stmt,untyped_lets",
        20000,
        has_untyped_borrow_then_if,
    );
    // About 1 program in 230 has it.
    assert!(n >= 30, "only {n} of 20000 programs had the shape");
}

#[test]
fn makes_a_clause_over_a_method_result() {
    let n = count_shape(
        "borrow_clauses,methods",
        20000,
        has_clause_over_a_method_result,
    );
    // About 1 program in 1,250 has it.
    assert!(n >= 5, "only {n} of 20000 programs had the shape");
}

#[test]
fn makes_a_clause_over_a_field_of_a_literal() {
    let n = count_shape(
        "borrow_clauses,nested_structs",
        20000,
        has_clause_over_a_field_of_a_literal,
    );
    // About 1 program in 160 has it.
    assert!(n >= 40, "only {n} of 20000 programs had the shape");
}

#[test]
fn makes_a_clause_over_a_field_of_a_method_result() {
    let n = count_shape(
        "borrow_clauses,methods,field_of_call",
        20000,
        has_clause_over_a_field_of_a_method_result,
    );
    // About 1 program in 2,200 has it.
    assert!(n >= 3, "only {n} of 20000 programs had the shape");
}

#[test]
fn makes_a_clause_over_a_field_of_a_match_binding() {
    let n = count_shape(
        "borrow_clauses,options",
        100000,
        has_clause_over_a_field_of_a_match_binding,
    );
    // About 1 program in 15,000 has it: the rarest shape here.
    assert!(n >= 2, "only {n} of 100000 programs had the shape");
}

#[test]
fn makes_a_match_on_some_of_a_var_as_method_argument() {
    let n = count_shape(
        "methods,options",
        20000,
        has_match_on_some_of_a_var_as_method_argument,
    );
    // About 1 program in 130 has it.
    assert!(n >= 50, "only {n} of 20000 programs had the shape");
}

#[test]
fn makes_a_pointer_call_between_mutable_borrows() {
    let n = count_shape(
        "mut_refs,raw_pointers",
        2000,
        has_pointer_call_between_mutable_borrows,
    );
    // Target mode makes the shape in about 1 program in 3.
    assert!(n >= 100, "only {n} of 2000 programs had the shape");
}

#[test]
fn makes_splats_in_an_argument() {
    let n = count_shape("vectors,calls,if_expr", 20000, has_splats_in_an_argument);
    // About 1 program in 5 has it.
    assert!(n >= 1000, "only {n} of 20000 programs had the shape");
}

// ---------------------------------------------------------------------------------------------
// The oracles report each bug.

fn oracles() -> Oracles {
    let vxc = std::env::var_os("VX_GEN_VXC")
        .expect("this test runs vxc: set VX_GEN_VXC to the path of a vxc");
    Oracles {
        vxc: PathBuf::from(vxc),
        codegen: true,
        timeout: Duration::from_secs(60),
    }
}

/// Checks that `p` is valid by the generator's rules, and that the oracles report `expected`.
fn assert_reported(name: &str, p: &Program, expected: &str) {
    if let Err(e) = validate(p) {
        panic!("the program of {name} is not valid: {e}\n{}", print(p));
    }
    let oracles = oracles();
    let work = std::env::temp_dir().join(format!("vx-gen-known-{name}-{}", std::process::id()));
    let finding = evaluate(&oracles, p, &work, None).finding;
    let _ = std::fs::remove_dir_all(&work);
    match finding {
        Some(f) => assert!(
            f.key.starts_with(expected),
            "{name}: expected a finding that starts with `{expected}`, got `{}`\n{}",
            f.key,
            print(p)
        ),
        None => panic!(
            "{name}: vx-gen reports nothing for this program. If the bug in vxc is fixed, \
             remove this test.\n{}",
            print(p)
        ),
    }
}

/// E4004 when the result of a function that read through a raw pointer keeps the owner of that
/// pointer borrowed, so the next call that takes `&mut` of the owner is refused. This is #5002.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_pointer_read_keeps_the_owner_borrowed() {
    let structs = vec![
        StructDef {
            fields: vec![Ty::I64],
        },
        StructDef {
            fields: vec![Ty::Ref(0)],
        },
        StructDef {
            fields: vec![Ty::Ptr(1), Ty::I64],
        },
    ];
    let mut read = function(
        vec![Ty::Ptr(1)],
        Ty::Struct(1),
        vec![],
        Expr::Unsafe(b(Expr::PtrRead(b(Expr::Var(0))))),
    );
    read.requires = vec![0];
    let take = function(
        vec![Ty::MutRef(2)],
        Ty::Struct(1),
        vec![],
        Expr::Unsafe(b(Expr::Call(0, vec![Expr::Field(b(Expr::Var(0)), 0)]))),
    );
    let grow = function(vec![Ty::MutRef(2)], Ty::I64, vec![], Expr::Int(0));
    let mut holder = let_(
        1,
        Ty::Struct(1),
        true,
        Expr::StructLit(1, vec![Expr::Borrow(0)]),
    );
    if let Stmt::Let { mutable, .. } = &mut holder {
        *mutable = true;
    }
    let mut stack = let_(
        2,
        Ty::Struct(2),
        true,
        Expr::StructLit(2, vec![Expr::PtrOf { var: 1, s: 1 }, Expr::Int(1)]),
    );
    if let Stmt::Let { mutable, .. } = &mut stack {
        *mutable = true;
    }
    let p = Program {
        structs,
        funcs: vec![read, take, grow],
        main: vec![
            let_(
                0,
                Ty::Struct(0),
                true,
                Expr::StructLit(0, vec![Expr::Int(7)]),
            ),
            holder,
            stack,
            let_(
                3,
                Ty::Struct(1),
                true,
                Expr::Call(1, vec![Expr::BorrowMut(2)]),
            ),
            let_(4, Ty::Ref(0), true, Expr::Field(b(Expr::Var(3)), 0)),
            Stmt::Mix {
                ty: Ty::I64,
                value: Expr::Call(2, vec![Expr::BorrowMut(2)]),
            },
            let_(5, Ty::Ref(0), true, Expr::Field(b(Expr::Var(3)), 0)),
        ],
        main_var_count: 6,
    };
    assert!(has_pointer_call_between_mutable_borrows(&p));
    assert_reported("pointer_read_keeps_owner_borrowed", &p, "valid E4004");
}

fn function(params: Vec<Ty>, ret: Ty, body: Block, ret_value: Expr) -> FnDef {
    FnDef {
        var_count: params.len() + 4,
        params,
        ret,
        requires: vec![],
        body,
        ret_value,
        method_of: None,
        not_reaches: vec![],
        ret_from: vec![],
    }
}

fn let_(var: usize, ty: Ty, write_ty: bool, value: Expr) -> Stmt {
    Stmt::Let {
        var,
        ty,
        mutable: false,
        write_ty,
        value,
    }
}

fn b(e: Expr) -> Box<Expr> {
    Box::new(e)
}

/// The AST code generator prints `false` for `(if true { 952 } else { 0 }) > 0`.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_an_if_left_of_a_comparison() {
    let left = Expr::If(b(Expr::Bool(true)), b(Expr::Int(952)), b(Expr::Int(0)));
    let p = Program {
        main: vec![Stmt::Mix {
            value: Expr::Compare(CmpOp::Gt, b(left), b(Expr::Int(0))),
            ty: Ty::Bool,
        }],
        ..Program::default()
    };
    assert!(has_if_left_of_compare(&p));
    assert_reported("if_left_of_compare", &p, "codegen outputs differ");
}

/// E3007 "&S0 and &S0" for `if c { &v0 } else { v1 }` after an untyped `let v1 = &v0;`, inside
/// an `if` statement.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_an_untyped_borrow_then_an_if_in_a_block() {
    let s0 = StructDef {
        fields: vec![Ty::I64],
    };
    let pick = Expr::If(b(Expr::Bool(false)), b(Expr::Borrow(0)), b(Expr::Var(1)));
    let body = vec![Stmt::If {
        cond: Expr::Bool(true),
        then: vec![
            let_(1, Ty::Ref(0), false, Expr::Borrow(0)),
            let_(2, Ty::Ref(0), true, pick),
        ],
        els: vec![],
    }];
    let p = Program {
        structs: vec![s0],
        funcs: vec![function(vec![Ty::Struct(0)], Ty::I64, body, Expr::Int(0))],
        ..Program::default()
    };
    assert!(has_untyped_borrow_then_if(&p));
    assert_reported("untyped_borrow_then_if", &p, "valid E3007");
}

/// S0 { x0: bool } and S1 { x0: &S0 }.
fn s0_and_s1() -> Vec<StructDef> {
    vec![
        StructDef {
            fields: vec![Ty::Bool],
        },
        StructDef {
            fields: vec![Ty::Ref(0)],
        },
    ]
}

/// E4016 when a function with `ensures !reaches(return, *v0)` returns `fn1(v1)`, and `fn1`
/// returns the result of a method call.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_clause_over_a_method_result() {
    let method = FnDef {
        method_of: Some(0),
        ..function(
            vec![Ty::Ref(0), Ty::Ref(0)],
            Ty::Struct(1),
            vec![],
            Expr::StructLit(1, vec![Expr::Var(1)]),
        )
    };
    let middle = function(
        vec![Ty::Ref(0)],
        Ty::Struct(1),
        vec![],
        Expr::Call(0, vec![Expr::Var(0), Expr::Var(0)]),
    );
    let outer = FnDef {
        not_reaches: vec![0],
        ..function(
            vec![Ty::Ref(1), Ty::Ref(0)],
            Ty::Struct(1),
            vec![],
            Expr::Call(1, vec![Expr::Var(1)]),
        )
    };
    let p = Program {
        structs: s0_and_s1(),
        funcs: vec![method, middle, outer],
        ..Program::default()
    };
    assert!(has_clause_over_a_method_result(&p));
    assert_reported("clause_over_method_result", &p, "valid E4016");
}

/// E4016 when a function with `ensures !reaches(return, *v0)` reads a field of a struct literal.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_clause_over_a_field_of_a_literal() {
    let s2 = StructDef {
        fields: vec![Ty::Ref(0), Ty::Bool],
    };
    let mut structs = s0_and_s1();
    structs.push(s2);
    let literal = Expr::StructLit(2, vec![Expr::Var(1), Expr::Bool(false)]);
    let outer = FnDef {
        not_reaches: vec![0],
        ..function(
            vec![Ty::Ref(1), Ty::Ref(0)],
            Ty::Struct(2),
            vec![],
            Expr::StructLit(2, vec![Expr::Var(1), Expr::Field(b(literal), 1)]),
        )
    };
    let p = Program {
        structs,
        funcs: vec![outer],
        ..Program::default()
    };
    assert!(has_clause_over_a_field_of_a_literal(&p));
    assert_reported("clause_over_field_of_literal", &p, "valid E4016");
}

/// E4016 when a function with `ensures !reaches(return, *v1)` returns
/// `v0.fn0().x1`, a field of a method's result.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_clause_over_a_field_of_a_method_result() {
    // S0 { x0: bool }, S1 { x0: &S0 }, S2 { x0: i64, x1: S1 }.
    let mut structs = s0_and_s1();
    structs.push(StructDef {
        fields: vec![Ty::I64, Ty::Struct(1)],
    });
    let make = FnDef {
        method_of: Some(0),
        ret_from: vec![0],
        ..function(
            vec![Ty::Ref(0)],
            Ty::Struct(2),
            vec![],
            Expr::StructLit(
                2,
                vec![Expr::Int(1), Expr::StructLit(1, vec![Expr::Var(0)])],
            ),
        )
    };
    let outer = FnDef {
        not_reaches: vec![1],
        ..function(
            vec![Ty::Ref(0), Ty::Ref(0)],
            Ty::Struct(1),
            vec![],
            Expr::Field(b(Expr::Call(0, vec![Expr::Var(0)])), 1),
        )
    };
    let p = Program {
        structs,
        funcs: vec![make, outer],
        ..Program::default()
    };
    assert!(has_clause_over_a_field_of_a_method_result(&p));
    assert_reported("clause_over_field_of_method_result", &p, "valid E4016");
}

/// The `match` case of the test above: E4016 when a function with `ensures !reaches(return, *v1)`
/// returns `v2.x0`, where a `match` arm binds `v2`.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_clause_over_a_field_of_a_match_binding() {
    let some = FnDef {
        ret_from: vec![0],
        ..function(
            vec![Ty::Ref(0)],
            Ty::option(Ty::Struct(1)),
            vec![],
            Expr::Some(b(Expr::StructLit(1, vec![Expr::Var(0)])), Ty::Struct(1)),
        )
    };
    let outer = FnDef {
        not_reaches: vec![1],
        ..function(
            vec![Ty::Ref(0), Ty::Ref(0)],
            Ty::Ref(0),
            vec![],
            Expr::Match {
                scrutinee: b(Expr::Call(0, vec![Expr::Var(0)])),
                inner: Ty::Struct(1),
                bind: 2,
                some: b(Expr::Field(b(Expr::Var(2)), 0)),
                none: b(Expr::Var(0)),
            },
        )
    };
    let p = Program {
        structs: s0_and_s1(),
        funcs: vec![some, outer],
        ..Program::default()
    };
    assert!(has_clause_over_a_field_of_a_match_binding(&p));
    assert_reported("clause_over_field_of_match_binding", &p, "valid E4016");
}

/// E4001 "use of moved v1" and E3008 when a method argument is
/// `match Option<S1>::Some(v1) { .. }`. The same `match` as an argument of a free function
/// passes.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_match_on_some_of_a_var_as_method_argument() {
    // S0 { x0: bool } with the method fn0(self: &S0, v1: i64) -> i64 { return v1; }, and
    // fn1(v0: S0, v1: S0) -> i64 { return v0.fn0(match Some(v1) { Some(v2) => 1, None => 0 }); }
    let s0 = StructDef {
        fields: vec![Ty::Bool],
    };
    let method = FnDef {
        method_of: Some(0),
        ..function(vec![Ty::Ref(0), Ty::I64], Ty::I64, vec![], Expr::Var(1))
    };
    let arg = Expr::Match {
        scrutinee: b(Expr::Some(b(Expr::Var(1)), Ty::Struct(0))),
        inner: Ty::Struct(0),
        bind: 2,
        some: b(Expr::Int(1)),
        none: b(Expr::Int(0)),
    };
    let caller = function(
        vec![Ty::Struct(0), Ty::Struct(0)],
        Ty::I64,
        vec![let_(3, Ty::Ref(0), true, Expr::Borrow(0))],
        Expr::Call(0, vec![Expr::Var(3), arg]),
    );
    let p = Program {
        structs: vec![s0],
        funcs: vec![method, caller],
        ..Program::default()
    };
    assert!(has_match_on_some_of_a_var_as_method_argument(&p));
    assert_reported("match_on_some_as_method_argument", &p, "valid E4001");
}

/// A method that takes `self` by value does not move its receiver. vx-gen puts a move
/// of a borrowed variable after its borrow, once by a free function and once by such a method.
/// vxc refuses the first (E4007) and accepts the second.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_move_while_borrowed_by_a_method() {
    use vx_gen::mistakes::Mistake;
    // main: let v0 = S0 { x0: true }; let v1 = &v0;
    let s0 = StructDef {
        fields: vec![Ty::Bool],
    };
    let p = Program {
        structs: vec![s0],
        main: vec![
            let_(
                0,
                Ty::Struct(0),
                true,
                Expr::StructLit(0, vec![Expr::Bool(true)]),
            ),
            let_(1, Ty::Ref(0), true, Expr::Borrow(0)),
        ],
        main_var_count: 2,
        ..Program::default()
    };
    validate(&p).unwrap();
    let by_call = Mistake::MoveWhileBorrowedByCall.apply(&p).unwrap();
    let by_method = Mistake::MoveWhileBorrowedByMethod.apply(&p).unwrap();
    assert!(validate(&by_call).is_err() && validate(&by_method).is_err());
    let oracles = oracles();
    let work =
        std::env::temp_dir().join(format!("vx-gen-move-while-borrowed-{}", std::process::id()));
    let check = Oracles {
        codegen: false,
        ..oracles
    };
    let call_refused = check.check(&print(&by_call), &work).finding.is_some();
    let method_refused = check.check(&print(&by_method), &work).finding.is_some();
    let finding = evaluate(&check, &p, &work, None).finding;
    let _ = std::fs::remove_dir_all(&work);
    assert!(
        call_refused,
        "vxc accepts the free-function form:\n{}",
        print(&by_call)
    );
    assert!(
        !method_refused,
        "vxc refuses the method form now. If vxc moves the receiver now, remove this test.\n{}",
        print(&by_method)
    );
    let key = finding.map(|f| f.key);
    assert_eq!(
        key.as_deref(),
        Some("mistake accepted: move_while_borrowed_by_method")
    );
}

/// How often the mistake of the test above has a place, in target mode `refs,methods`.
#[test]
fn makes_a_place_for_a_move_while_borrowed() {
    use vx_gen::mistakes::Mistake;
    let require = Features::parse("refs,methods").unwrap();
    let n = (0..2000)
        .filter_map(|i| generate(&mut Choices::random(case_seed(11, i)), require))
        .filter(|(p, _)| Mistake::MoveWhileBorrowedByMethod.apply(p).is_some())
        .count();
    assert!(n >= 100, "only {n} of 2000 programs had a place for it");
}

/// vx-gen puts `let t = v0;` after a statement that moves `v0`, and checks that vxc accepts it.
fn assert_mistake_accepted(name: &str, p: &Program, expected: &str) {
    if let Err(e) = validate(p) {
        panic!("the program of {name} is not valid: {e}\n{}", print(p));
    }
    let oracles = oracles();
    let check = Oracles {
        codegen: false,
        ..oracles
    };
    let work = std::env::temp_dir().join(format!("vx-gen-known-{name}-{}", std::process::id()));
    let finding = evaluate(&check, p, &work, None).finding;
    let _ = std::fs::remove_dir_all(&work);
    match finding {
        Some(f) => assert_eq!(f.key, expected, "{name}\n{}", print(p)),
        None => panic!(
            "{name}: vxc now refuses the mistake. If the bug is fixed, remove this test.\n{}",
            print(p)
        ),
    }
}

/// S0 { x0: i64, x1: bool }, with the method fn0(self: S0, v1: i64) -> i64 { return v1; }.
fn s0_with_a_consuming_method() -> (Vec<StructDef>, FnDef) {
    let s0 = StructDef {
        fields: vec![Ty::I64, Ty::Bool],
    };
    let method = FnDef {
        method_of: Some(0),
        ..function(vec![Ty::Struct(0), Ty::I64], Ty::I64, vec![], Expr::Var(1))
    };
    (vec![s0], method)
}

fn s0_literal() -> Expr {
    Expr::StructLit(0, vec![Expr::Int(1), Expr::Bool(true)])
}

/// The receiver of a method is `if true { v0 } else { .. }`, which moves `v0`. A later use of
/// `v0` is accepted. `v0.fn0(3)` itself is refused correctly.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_move_inside_a_method_receiver() {
    let (structs, method) = s0_with_a_consuming_method();
    let receiver = Expr::If(b(Expr::Bool(true)), b(Expr::Var(0)), b(s0_literal()));
    let p = Program {
        structs,
        funcs: vec![method],
        main: vec![
            let_(0, Ty::Struct(0), true, s0_literal()),
            let_(
                1,
                Ty::I64,
                true,
                Expr::Call(0, vec![receiver, Expr::Int(3)]),
            ),
        ],
        main_var_count: 2,
    };
    assert_mistake_accepted(
        "move_inside_a_method_receiver",
        &p,
        "mistake accepted: use_after_move",
    );
}

/// `let v1 = S2 { x0: &v0, x1: v0.x1 };`: a literal that borrows `v0` and also reads a field
/// of `v0` loses the borrow, so a move of `v0` while `v1` is still used is accepted. Without
/// the field read, vxc refuses it.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_borrow_lost_by_a_field_read_in_the_same_literal() {
    let (mut structs, _) = s0_with_a_consuming_method();
    structs.push(StructDef {
        fields: vec![Ty::Ref(0), Ty::Bool],
    });
    let holder = Expr::StructLit(1, vec![Expr::Borrow(0), Expr::Field(b(Expr::Var(0)), 1)]);
    let p = Program {
        structs,
        main: vec![
            let_(0, Ty::Struct(0), true, s0_literal()),
            let_(1, Ty::Struct(1), false, holder),
        ],
        main_var_count: 2,
        ..Program::default()
    };
    assert_mistake_accepted(
        "borrow_lost_by_a_field_read",
        &p,
        "mistake accepted: move_while_borrowed_by_call",
    );
}

/// E3004 for `id(if true { splat(1) } else { splat(2) })`, where `id` takes `<4 x i64>`. The same
/// `if` compiles in a typed `let`, in a `return` and in a struct field.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_splats_in_an_if_as_an_argument() {
    let id = function(
        vec![Ty::Vector(4)],
        Ty::I64,
        vec![],
        Expr::Lane(b(Expr::Var(0)), 0),
    );
    let arg = Expr::If(
        b(Expr::Bool(true)),
        b(Expr::Splat(b(Expr::Int(1)), 4)),
        b(Expr::Splat(b(Expr::Int(2)), 4)),
    );
    let p = Program {
        funcs: vec![id],
        main: vec![Stmt::Mix {
            value: Expr::Call(0, vec![arg]),
            ty: Ty::I64,
        }],
        ..Program::default()
    };
    assert!(has_splats_in_an_argument(&p));
    assert_reported("splats_in_an_if_as_an_argument", &p, "valid E3004");
}

fn mix(value: Expr) -> Stmt {
    Stmt::Mix { value, ty: Ty::I64 }
}

/// E3003 for `let v0: <4 x i64> = fn0((splat(335) / splat(5)));`, where `fn0` takes
/// `<2 x i64>`. The splats take the type of the `let`, not of the parameter.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_an_argument_typed_by_the_outer_let() {
    let f = function(
        vec![Ty::Vector(2)],
        Ty::Vector(4),
        vec![],
        Expr::Splat(b(Expr::Lane(b(Expr::Var(0)), 0)), 4),
    );
    let arg = Expr::VDiv(b(Expr::Splat(b(Expr::Int(335)), 2)), 5, Ty::Vector(2));
    let p = Program {
        funcs: vec![f],
        main: vec![
            let_(0, Ty::Vector(4), true, Expr::Call(0, vec![arg])),
            mix(Expr::Lane(b(Expr::Var(0)), 0)),
        ],
        main_var_count: 1,
        ..Program::default()
    };
    assert_reported("argument_typed_by_the_outer_let", &p, "valid E3003");
}

/// A `match` whose value is a tensor: the flat code generator declines it, and the AST code
/// generator fails, so the program does not compile.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_match_that_gives_a_tensor() {
    let m = Expr::Match {
        scrutinee: b(Expr::None(Ty::Bool)),
        inner: Ty::Bool,
        bind: 0,
        some: b(Expr::TensorLit(vec![Expr::Int(1), Expr::Int(2)])),
        none: b(Expr::TensorLit(vec![Expr::Int(3), Expr::Int(4)])),
    };
    let p = Program {
        main: vec![
            let_(1, Ty::Tensor(2), true, m),
            mix(Expr::Lane(b(Expr::Var(1)), 0)),
        ],
        main_var_count: 2,
        ..Program::default()
    };
    assert_reported("match_that_gives_a_tensor", &p, "run ");
}

/// `v0[0] = if false { v1 } else { v1 };` on a vector: the AST code generator fails MLIR
/// verification, and the flat one prints the right value.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_lane_write_of_an_if() {
    let pick = Expr::If(b(Expr::Bool(false)), b(Expr::Var(1)), b(Expr::Var(1)));
    let p = Program {
        main: vec![
            Stmt::Let {
                var: 0,
                ty: Ty::Vector(2),
                mutable: true,
                write_ty: true,
                value: Expr::Splat(b(Expr::Int(1)), 2),
            },
            let_(1, Ty::I64, true, Expr::Int(5)),
            Stmt::SetLane {
                var: 0,
                lane: 0,
                value: pick,
            },
            mix(Expr::Lane(b(Expr::Var(0)), 0)),
        ],
        main_var_count: 2,
        ..Program::default()
    };
    assert_reported("lane_write_of_an_if", &p, "codegen exit codes differ");
}

/// `Tensor<i64, [4]>::fill(if false { 0 } else { 5 })`: the AST code generator fails MLIR
/// verification, and the flat one prints the right value.
#[test]
#[ignore = "runs vxc: set VX_GEN_VXC to the path of a vxc, and pass --ignored"]
fn reports_a_fill_of_an_if() {
    let value = Expr::If(b(Expr::Bool(false)), b(Expr::Int(0)), b(Expr::Int(5)));
    let p = Program {
        main: vec![
            let_(0, Ty::Tensor(4), true, Expr::Fill(b(value), 4)),
            mix(Expr::Lane(b(Expr::Var(0)), 1)),
        ],
        main_var_count: 1,
        ..Program::default()
    };
    assert_reported("fill_of_an_if", &p, "codegen exit codes differ");
}
