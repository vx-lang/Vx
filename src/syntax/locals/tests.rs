use super::*;

fn numbered(src: &str) -> Function {
    let mut f = crate::parser::Parser::parse_fn_from_str(src);
    number_locals(&mut f);
    f
}

/// Each use of a name in `f`, in the order written, with the number of its local.
fn uses(f: &Function) -> Vec<(String, Option<u32>)> {
    let mut out = Vec::new();
    let mut add = |e: &Expr| {
        if let Expr::Identifier(id) = e {
            out.push((id.name.to_string(), id.local.map(|l| l.0)));
        }
    };
    f.requires.iter().for_each(|e| visit_expr(e, &mut add));
    f.ensures.iter().for_each(|e| visit_expr(e, &mut add));
    visit_exprs(&f.body, &mut add);
    out
}

fn names(f: &Function) -> Vec<(&str, LocalKind)> {
    f.locals.iter().map(|l| (l.name.as_ref(), l.kind)).collect()
}

fn u(name: &str, local: u32) -> (String, Option<u32>) {
    (name.to_string(), Some(local))
}

#[test]
fn a_let_that_hides_a_parameter_is_a_new_local() {
    let f = numbered(
        "fn f(x : i64) -> i64 {
           let y = x;
           let x = y + 1;
           return x;
         }",
    );
    use LocalKind::*;
    assert_eq!(names(&f), [("x", Param), ("y", Let), ("x", Let)]);
    // The value of the second `let x` reads `y`, before the new `x` exists.
    assert_eq!(uses(&f), [u("x", 0), u("y", 1), u("x", 2)]);
}

#[test]
fn a_let_reads_the_variable_that_it_hides() {
    let f = numbered(
        "fn f() -> i64 {
           let x = 1;
           let x = x + 1;
           return x;
         }",
    );
    assert_eq!(uses(&f), [u("x", 0), u("x", 1)]);
}

#[test]
fn the_outer_variable_comes_back_after_a_block() {
    let f = numbered(
        "fn f(c : bool) -> i64 {
           let x = 1;
           if c {
             let x = 2;
             let y = x;
           } else {
             let y = x;
           }
           return x;
         }",
    );
    assert_eq!(
        uses(&f),
        [u("c", 0), u("x", 2), u("x", 1), u("x", 1)],
        "the `if` branch reads its own `x`, the `else` branch and the `return` the outer one"
    );
}

#[test]
fn a_for_variable_and_a_loop_body_have_their_own_scope() {
    let f = numbered(
        "fn f(n : i64) -> i64 {
           let mut s = 0;
           for i in 0..n {
             let s2 = s + i;
             s = s2;
           }
           let i = s;
           return i;
         }",
    );
    use LocalKind::*;
    assert_eq!(
        names(&f),
        [
            ("n", Param),
            ("s", Let),
            ("i", For),
            ("s2", Let),
            ("i", Let)
        ]
    );
    let want = [
        u("n", 0),
        u("s", 1),
        u("i", 2),
        u("s", 1),
        u("s2", 3),
        u("s", 1),
        u("i", 4),
    ];
    assert_eq!(uses(&f), want);
}

#[test]
fn each_match_arm_declares_its_own_names() {
    let f = numbered(
        "fn f(o : Option<i64>, v : i64) -> i64 {
           let r = match o {
             Option<i64>::Some(v) => { v }
             Option<i64>::None => { v }
           };
           return r;
         }",
    );
    use LocalKind::*;
    assert_eq!(
        names(&f),
        [("o", Param), ("v", Param), ("v", Pattern), ("r", Let)]
    );
    assert_eq!(uses(&f), [u("o", 0), u("v", 2), u("v", 1), u("r", 3)]);
}

#[test]
fn nested_tuple_payload_bindings_get_their_own_ids() {
    let f = numbered(
        "fn f(o : Option<((i64, i64), i64)>, v : i64) -> i64 {
           let r = match o {
             Option::Some(((v, _), w)) => { v + w }
             Option::None => { v }
           };
           return r;
         }",
    );
    use LocalKind::*;
    assert_eq!(
        names(&f),
        [
            ("o", Param),
            ("v", Param),
            ("v", Pattern),
            ("w", Pattern),
            ("r", Let)
        ]
    );
    assert_eq!(
        uses(&f),
        [u("o", 0), u("v", 2), u("w", 3), u("v", 1), u("r", 4)]
    );
}

#[test]
fn a_closure_parameter_hides_and_a_capture_keeps_the_outer_local() {
    let f = numbered(
        "fn f(x : i64, k : i64) -> i64 {
           let add = |x : i64| -> i64 { x + k };
           return add(x);
         }",
    );
    use LocalKind::*;
    assert_eq!(
        names(&f),
        [
            ("x", Param),
            ("k", Param),
            ("x", ClosureParam),
            ("add", Let)
        ]
    );
    let Statement::LetDecl(l) = &f.body[0] else {
        panic!("the first statement is the `let`");
    };
    let Expr::Closure(c) = &l.expr else {
        panic!("the `let` holds the closure");
    };
    assert_eq!(c.param_locals, [LocalId(2)]);
    assert_eq!(uses(&f), [u("x", 2), u("k", 1), u("x", 0)]);
}

#[test]
fn an_extent_name_is_a_local_after_the_parameters() {
    let f = numbered(
        "fn f(a : &Tensor<f32, [?n]>, b : &Tensor<f32, [?n, ?m]>) -> usize {
           return n + m;
         }",
    );
    use LocalKind::*;
    assert_eq!(
        names(&f),
        [("a", Param), ("b", Param), ("n", Extent), ("m", Extent)]
    );
    assert_eq!(f.extent_local(1, &"m".into()), Some(LocalId(3)));
    assert_eq!(uses(&f), [u("n", 2), u("m", 3)]);
}

#[test]
fn a_contract_reads_the_parameters() {
    let f = numbered(
        "fn f(x : i64) -> i64
           requires x > 0
         {
           let x = 5;
           return x;
         }",
    );
    assert_eq!(uses(&f), [u("x", 0), u("x", 1)]);
}

#[test]
fn a_name_that_is_not_a_local_gets_no_id() {
    let f = numbered(
        "fn f() -> i64 {
           let y = LIMIT;
           return y;
         }",
    );
    assert_eq!(uses(&f), [("LIMIT".to_string(), None), u("y", 0)]);
}

#[test]
fn the_clauses_of_an_mlir_block_read_its_variables() {
    // An `mlir!` block is a macro call until the macros expand.
    let src = "fn f(out : &mut Tensor<i32, [?]>) -> void {
                 let b = 1i32;
                 let _w = unsafe { mlir!( inputs : (%o = out : memref<?xi32>), returns : i32,
                     dialects : [\"arith\"], ensures : [writes_only(out[b..b + 1])]) {
                   %c = arith.constant 0 : i32
                   macro.yield %c : i32
                 } };
               }";
    let tokens = crate::lexer::Lexer::new(src).tokenize();
    let mut program = crate::parser::Parser::new(&tokens, src)
        .parse()
        .expect("parses");
    let macros = crate::parser::MacroTable::new(std::iter::once(&program));
    let defaults = crate::resolver::collect_trait_defaults(std::iter::once(&program));
    (crate::parser::MacroExpander::new(&macros, &defaults))
        .expand_module(&mut program)
        .expect("macros expand");
    let mut f = program.functions.remove(0);
    number_locals(&mut f);
    let mut clauses = Vec::new();
    visit_exprs(&f.body, &mut |e| {
        if let Expr::InlineMlir(m) = e {
            m.ensures.iter().for_each(|c| {
                visit_expr(c, &mut |e| {
                    if let Expr::Identifier(id) = e {
                        clauses.push((id.name.to_string(), id.local.map(|l| l.0)));
                    }
                })
            });
        }
    });
    assert_eq!(clauses, [u("out", 0), u("b", 1), u("b", 1)]);
}

#[test]
fn the_topologies_of_a_reachable_predicate_read_their_variables() {
    let f = numbered(
        "fn f() -> i32 {
           let mut p = 0i32;
           let q = 1i32;
           let _r = Reachable<Topology::NPU[q], Topology::NPU[touch(&mut p)]>;
           return 0i32;
         }",
    );
    let mut found = Vec::new();
    visit_exprs(&f.body, &mut |e| {
        if let Expr::TransferPredicate(t) = e {
            for top in [&t.from, &t.to] {
                if let Topology::NPU(index) = top {
                    visit_expr(index, &mut |e| {
                        if let Expr::Identifier(id) = e {
                            found.push((id.name.to_string(), id.local.map(|l| l.0)));
                        }
                    });
                }
            }
        }
    });
    assert_eq!(found, [u("q", 1), u("p", 0)]);
}

/// `f` after the checker added `let t = x;` at its start: a binder and a use with no ID.
fn with_a_new_let(src: &str) -> Function {
    let mut f = numbered(src);
    let value = Expr::Identifier(IdentifierExpr::new("x".into(), Span::default()));
    let t = LetDeclStmt::new("t".to_string(), false, None, value, Span::default());
    f.body.insert(0, Statement::LetDecl(t));
    f
}

#[test]
fn a_variable_that_the_checker_added_gets_the_next_id() {
    let mut f = with_a_new_let(
        "fn f(x : i64) -> i64 {
           return t + x;
         }",
    );
    give_new_ids(&mut f);
    use LocalKind::*;
    assert_eq!(names(&f), [("x", Param), ("t", Let)]);
    // The use of `t` written before the `let` existed finds it now. The checker's use of the
    // parameter finds the parameter.
    assert_eq!(uses(&f), [u("x", 0), u("t", 1), u("x", 0)]);
    check_locals(&mut f);
}

/// The checker adds `let moved = true;` and a drop of `x` that reads the flag `moved`. The flag
/// of the drop gets the local of that `let`, as a use of it does.
#[test]
fn the_flag_of_a_drop_gets_the_local_of_its_let() {
    let mut f = numbered(
        "fn f(x : i64) -> i64 {
           return x;
         }",
    );
    let first_new = f.locals.len();
    let flag = LetDeclStmt::new(
        "moved".to_string(),
        true,
        None,
        Expr::Identifier(IdentifierExpr::new("true".into(), Span::default())),
        Span::default(),
    );
    let drop = DropStmt {
        name: "x".into(),
        local: None,
        path: Vec::new(),
        call: None,
        expr: None,
        flag: Some("moved".into()),
        flag_local: None,
        after_value: true,
        ends_lifetime: false,
        span: Span::default(),
        limit: None,
        placement: None,
    };
    f.body.insert(0, Statement::LetDecl(flag));
    f.body.insert(1, Statement::Drop(drop));
    give_new_ids(&mut f);
    let Statement::Drop(d) = &f.body[1] else {
        panic!("the drop stays second");
    };
    assert_eq!(d.flag_local, Some(LocalId(first_new as u32)));
    check_locals(&mut f);
}

/// The `if !moved { .. }` that a drop with a flag runs reads the flag by its local.
#[test]
fn the_statements_of_a_drop_read_its_flag_by_its_local() {
    let x = || {
        Some(Box::new(Expr::Identifier(IdentifierExpr::new(
            "x".into(),
            Span::default(),
        ))))
    };
    let drop = DropStmt {
        name: "x".into(),
        local: Some(LocalId(0)),
        path: Vec::new(),
        call: Some("Thing::drop".into()),
        expr: x(),
        flag: Some("moved".into()),
        flag_local: Some(LocalId(5)),
        after_value: true,
        ends_lifetime: false,
        span: Span::default(),
        limit: x(),
        placement: None,
    };
    let stmts = drop
        .call_statements()
        .expect("a drop that calls `drop` has statements");
    let mut flags = Vec::new();
    crate::syntax::expr::visit_exprs(&stmts, &mut |e| {
        if let Expr::Identifier(id) = e {
            if id.name.as_ref() == "moved" {
                flags.push(id.local);
            }
        }
    });
    assert_eq!(flags, [Some(LocalId(5))]);
}

/// A drop whose flag has no local after the numbering stops the compiler.
#[test]
#[should_panic(expected = "has the flag `moved` with no local")]
fn a_drop_flag_with_no_local_stops_the_compiler() {
    let mut f = numbered(
        "fn f(x : i64) -> i64 {
           let moved = true;
           return x;
         }",
    );
    let drop = DropStmt {
        name: "x".into(),
        local: Some(LocalId(0)),
        path: Vec::new(),
        call: None,
        expr: None,
        flag: Some("moved".into()),
        flag_local: None,
        after_value: true,
        ends_lifetime: false,
        span: Span::default(),
        limit: None,
        placement: None,
    };
    f.body.insert(1, Statement::Drop(drop));
    check_locals(&mut f);
}

/// A drop of `x` with the given parts, and no local.
fn drop_of_x_with_no_local(expr: Option<Expr>, ends_lifetime: bool) -> DropStmt {
    DropStmt {
        name: "x".into(),
        local: None,
        path: Vec::new(),
        call: None,
        expr: expr.map(Box::new),
        flag: None,
        flag_local: None,
        after_value: false,
        ends_lifetime,
        span: Span::default(),
        limit: None,
        placement: None,
    }
}

/// The use of `x`, local 0 in these tests.
fn x_use() -> Expr {
    Expr::Identifier(IdentifierExpr {
        name: "x".into(),
        local: Some(LocalId(0)),
        span: Span::default(),
    })
}

/// A drop that frees the variable itself (no `expr`) must hold its local.
#[test]
#[should_panic(expected = "the drop of `x` in `f` frees a variable, but holds no local")]
fn a_drop_of_a_variable_with_no_local_stops_the_compiler() {
    let mut f = numbered("fn f(x : i64) -> i64 { return x; }");
    f.body
        .insert(0, Statement::Drop(drop_of_x_with_no_local(None, false)));
    check_locals(&mut f);
}

/// A drop that ends the lifetime of a variable must hold its local, even with an `expr`.
#[test]
#[should_panic(expected = "the drop of `x` in `f` frees a variable, but holds no local")]
fn a_lifetime_end_with_no_local_stops_the_compiler() {
    let mut f = numbered("fn f(x : i64) -> i64 { return x; }");
    f.body.insert(
        0,
        Statement::Drop(drop_of_x_with_no_local(Some(x_use()), true)),
    );
    check_locals(&mut f);
}

/// The drop of an old value behind a reference, as for `*r.index_mut(i) = v`, has its place in
/// `expr`. Its name is a label, so it needs no local.
#[test]
fn the_drop_of_an_old_value_through_a_reference_needs_no_local() {
    let mut f = numbered("fn f(x : i64) -> i64 { return x; }");
    f.body.insert(
        0,
        Statement::Drop(drop_of_x_with_no_local(Some(x_use()), false)),
    );
    check_locals(&mut f);
}

#[test]
fn a_use_of_a_variable_that_the_checker_numbered_gets_its_id() {
    let mut f = with_a_new_let(
        "fn f(x : i64) -> i64 {
           return t;
         }",
    );
    // The checker gave the `let` an ID when it declared the variable.
    let Statement::LetDecl(t) = &mut f.body[0] else {
        panic!("the first statement is the new `let`");
    };
    t.local = Some(add_local(&mut f.locals, "t", LocalKind::Let));
    give_new_ids(&mut f);
    assert_eq!(uses(&f), [u("x", 0), u("t", 1)]);
    check_locals(&mut f);
}

#[test]
#[should_panic(expected = "`t` in `f` declares no local")]
fn the_check_refuses_a_binder_with_no_id() {
    let mut f = with_a_new_let(
        "fn f(x : i64) -> i64 {
           return x;
         }",
    );
    // The use of the parameter holds its ID, so only the binder `t` has none.
    let Statement::LetDecl(t) = &mut f.body[0] else {
        panic!("the first statement is the new `let`");
    };
    let Expr::Identifier(x) = &mut t.expr else {
        panic!("its value is `x`");
    };
    x.local = Some(LocalId(0));
    check_locals(&mut f);
}

/// The checker writes a call `f()` with no ID for a function `f`, also where a `let f` is in
/// scope. The call stays a call of the function.
#[test]
fn a_call_that_the_checker_wrote_stays_a_call_of_a_function() {
    let mut f = numbered(
        "fn f(x : i64) -> i64 {
           let g = x;
           return g;
         }",
    );
    let call = Expr::FunctionCall(FunctionCallExpr::new(
        "g".into(),
        None,
        Vec::new(),
        Span::default(),
    ));
    f.body.insert(
        1,
        Statement::ExprStmt(ExprStmtStmt::new(call, true, Span::default())),
    );
    give_new_ids(&mut f);
    let Statement::ExprStmt(s) = &f.body[1] else {
        panic!("the call stays second");
    };
    let Expr::FunctionCall(c) = &s.expr else {
        panic!("a call");
    };
    assert_eq!(c.local, None);
}

/// After the checker, each use of a variable holds an ID. A use of the parameter `x` with no ID
/// stops the compiler.
#[test]
#[should_panic(expected = "names a local but holds no ID")]
fn the_check_refuses_a_use_of_a_variable_with_no_id() {
    let mut f = numbered(
        "fn f(x : i64) -> i64 {
           return x;
         }",
    );
    let value = Expr::Identifier(IdentifierExpr::new("x".into(), Span::default()));
    let mut t = LetDeclStmt::new("t".to_string(), false, None, value, Span::default());
    t.local = Some(add_local(&mut f.locals, "t", LocalKind::Let));
    f.body.insert(0, Statement::LetDecl(t));
    check_locals(&mut f);
}

#[test]
#[should_panic(expected = "two binders in `f` declare local LocalId(1)")]
fn the_check_refuses_two_binders_with_one_id() {
    let mut f = numbered(
        "fn f(x : i64) -> i64 {
           let a = x;
           let b = a;
           return b;
         }",
    );
    let Statement::LetDecl(b) = &mut f.body[1] else {
        panic!("the second statement is a `let`");
    };
    b.local = Some(LocalId(1));
    check_locals(&mut f);
}

#[test]
#[should_panic(expected = "`x` at")]
fn the_check_refuses_a_use_of_a_hidden_variable() {
    let mut f = numbered(
        "fn f(x : i64) -> i64 {
           let x = 2;
           return x;
         }",
    );
    // The `return` reads the parameter, but the `let` hides it.
    let Statement::Return(r) = &mut f.body[1] else {
        panic!("the second statement is the `return`");
    };
    let Some(Expr::Identifier(id)) = &mut r.expr else {
        panic!("the `return` reads `x`");
    };
    id.local = Some(LocalId(0));
    check_locals(&mut f);
}

#[test]
fn moving_the_uses_changes_only_one_local() {
    let mut f = numbered(
        "fn f(x : i64, y : i64) -> i64 {
           return x + y + x;
         }",
    );
    move_uses(&mut f.body, None, LocalId(0), LocalId(7));
    assert_eq!(uses(&f), [u("x", 7), u("y", 1), u("x", 7)]);
}

#[test]
fn moving_the_uses_reaches_a_drop_and_the_value_of_a_break() {
    let x = || {
        Box::new(Expr::Identifier(IdentifierExpr {
            local: Some(LocalId(0)),
            name: "x".into(),
            span: Span::default(),
        }))
    };
    let drop = DropStmt {
        name: "x".into(),
        local: Some(LocalId(0)),
        path: Vec::new(),
        call: None,
        expr: Some(x()),
        flag: None,
        flag_local: None,
        after_value: false,
        ends_lifetime: false,
        span: Span::default(),
        limit: Some(x()),
        placement: None,
    };
    let mut leave = BreakStmt::new(Span::default());
    leave.tasks_value = Some(x());
    let mut body = vec![Statement::Drop(drop), Statement::Break(leave)];
    move_uses(&mut body, None, LocalId(0), LocalId(7));
    let [Statement::Drop(d), Statement::Break(b)] = &body[..] else {
        panic!("the drop and the break stay");
    };
    let moved = |e: &Option<Box<Expr>>| match e.as_deref() {
        Some(Expr::Identifier(id)) => id.local,
        _ => panic!("a use of `x`"),
    };
    assert_eq!(d.local, Some(LocalId(7)), "the local that the drop frees");
    assert_eq!(moved(&d.expr), Some(LocalId(7)), "the call of the drop");
    assert_eq!(
        moved(&d.limit),
        Some(LocalId(7)),
        "the time limit of the drop"
    );
    assert_eq!(
        moved(&b.tasks_value),
        Some(LocalId(7)),
        "the value of the break"
    );
}

#[test]
fn a_variable_of_the_caller_that_the_signature_names_is_a_local_of_the_body() {
    // The body of a generic function after the checker checked it for a caller that has
    // variables `n` and `m`. The parameter `m` hides the caller's `m`.
    let mut f = numbered(
        "fn wrap(v : Tensor<f32, [n]>, m : i64) -> i64 {
           return n + m;
         }",
    );
    let n = f.caller_dimension_local(&"n".into());
    f.caller_dimension_local(&"m".into());
    assert_eq!(
        f.caller_dimension_local(&"n".into()),
        n,
        "one local for each name"
    );
    give_new_ids(&mut f);
    assert_eq!(uses(&f), [u("n", 2), u("m", 1)]);
    check_locals(&mut f);
}

/// The variables that the tensor types of `f`'s calls name as dimensions, in the order written.
fn call_type_dims(f: &Function) -> Vec<(String, Option<u32>)> {
    let mut out = Vec::new();
    visit_exprs(&f.body, &mut |e| {
        if let Expr::FunctionCall(c) = e {
            for t in c.type_args.iter().flatten() {
                if let Type::Tensor(_, dims, _) = t {
                    for d in dims {
                        if let Dim::Static(Expr::Identifier(id)) = d {
                            out.push((id.name.to_string(), id.local.map(|l| l.0)));
                        }
                    }
                }
            }
        }
    });
    out
}

#[test]
fn a_tensor_type_names_the_variable_in_scope_as_a_dimension() {
    let f = numbered(
        "fn f(c : bool) -> f32 {
           let n = 3;
           let a : Tensor<f32, [n, 2]> = Tensor<f32, [n, 2]>::new();
           if c {
             let n = 4;
             let b = Tensor<f32, [n]>::new();
           }
           return a[0][0];
         }",
    );
    use LocalKind::*;
    assert_eq!(
        names(&f),
        [("c", Param), ("n", Let), ("a", Let), ("n", Let), ("b", Let)]
    );
    assert_eq!(
        call_type_dims(&f),
        [u("n", 1), u("n", 3)],
        "the call in the `if` block names the `n` of that block"
    );
    let Statement::LetDecl(a) = &f.body[1] else {
        panic!("the second statement is `let a`");
    };
    let Some(Type::Tensor(_, dims, _)) = &a.ty_ann else {
        panic!("`let a` has a tensor type");
    };
    let Dim::Static(Expr::Identifier(n)) = &dims[0] else {
        panic!("the first dimension of the type of `a` is `n`");
    };
    assert_eq!(
        n.local,
        Some(LocalId(1)),
        "the type of `let a` names the first `n`"
    );
}

#[test]
fn a_use_in_the_index_of_a_device_gets_its_id() {
    let f = numbered(
        "fn f(i : i64) -> i64 {
           let k = 2;
           let _s = spawn on(Topology::NPU[i + k]) {
             let _x = 1;
           };
           return 0;
         }",
    );
    let Statement::LetDecl(s) = &f.body[1] else {
        panic!("the second statement is `let _s`");
    };
    let Expr::SpawnOn(spawn) = &s.expr else {
        panic!("the value of `let _s` is a `spawn on`");
    };
    let Topology::NPU(index) = &spawn.top else {
        panic!("the region runs on `Topology::NPU[i + k]`");
    };
    let mut found = Vec::new();
    visit_expr(index, &mut |e| {
        if let Expr::Identifier(id) = e {
            found.push((id.name.to_string(), id.local.map(|l| l.0)));
        }
    });
    assert_eq!(found, [u("i", 0), u("k", 1)]);
}

#[test]
fn the_device_of_a_transfer_and_the_lane_count_of_a_loop_read_their_variables() {
    let f = numbered(
        "fn f(i : i32, n : i32) -> void {
           let a = 1;
           let _b = transfer(a, Topology::Gpu[i]);
           for _t in 0..4 across lanes(n) {
           }
         }",
    );
    let mut found = Vec::new();
    let mut add = |e: &Expr| {
        visit_expr(e, &mut |e| {
            if let Expr::Identifier(id) = e {
                found.push((id.name.to_string(), id.local.map(|l| l.0)));
            }
        })
    };
    let Statement::LetDecl(b) = &f.body[1] else {
        panic!("the second statement is a `let`");
    };
    let Expr::Transfer(t) = &b.expr else {
        panic!("the value of `_b` is a transfer");
    };
    match t.device.as_ref().expect("the transfer names a device") {
        Topology::GPU(index) | Topology::Custom(_, Some(index)) => add(index),
        other => panic!("the device has an index: {other:?}"),
    }
    let Statement::ForLoop(l) = &f.body[2] else {
        panic!("the third statement is a `for` loop");
    };
    add(l
        .across
        .as_ref()
        .and_then(|a| a.share.as_ref())
        .expect("the loop names a count"));
    assert_eq!(found, [u("i", 0), u("n", 1)]);
}
