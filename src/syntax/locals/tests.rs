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
