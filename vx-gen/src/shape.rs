//! The shape of a finding, so that two causes behind one error message get two keys.
//!
//! E4016 says only "it cannot follow where the result of `fnN` points", and it points at the
//! `ensures` line. Three different shapes of a function's result gave that same message. So for
//! an error that names a function, the key also gets the kinds of step on the path by which
//! references reach that function's result.

use std::collections::BTreeSet;

use crate::ir::*;

/// The function that the first error line in `output` names, as in "`fn3` says ...".
pub fn named_function(output: &str, p: &Program) -> Option<usize> {
    let line = output.lines().find(|l| l.starts_with("Error"))?;
    // The first name in backticks: `fn3`, or `S0::fn3` for a method.
    let name = line.split('`').nth(1)?;
    let digits = name.rsplit("fn").next()?;
    let f: usize = digits.parse().ok()?;
    (f < p.funcs.len()).then_some(f)
}

/// The kinds of step on the paths from the result of `f` back to where its references come from.
/// Steps that only pass a value along (an `if`, a `let`, `Some`) are left out, so they do not
/// split one cause into many keys.
pub fn result_path(p: &Program, f: usize) -> BTreeSet<&'static str> {
    let mut out = BTreeSet::new();
    let def = &p.funcs[f];
    Walker {
        p,
        body: &def.body,
        out: &mut out,
    }
    .expr(&def.ret_value, 3);
    out
}

struct Walker<'a, 'b> {
    p: &'a Program,
    /// The body of the function, to follow a variable to the `let` that made it.
    body: &'a Block,
    out: &'b mut BTreeSet<&'static str>,
}

impl Walker<'_, '_> {
    fn expr(&mut self, e: &Expr, calls_left: u32) {
        match e {
            Expr::Int(_)
            | Expr::Bool(_)
            | Expr::None(_)
            | Expr::Borrow(_)
            | Expr::BorrowMut(_)
            | Expr::PtrOf { .. } => {}
            Expr::Var(v) => {
                if let Some(value) = let_value(self.body, *v) {
                    self.expr(value, calls_left);
                }
            }
            Expr::Field(base, _) => {
                let kind = match field_root(base) {
                    Expr::Call(..) => "field-of-call",
                    Expr::StructLit(..) => "field-of-literal",
                    Expr::Var(_) => "field-of-var",
                    _ => "field-of-other",
                };
                self.out.insert(kind);
                self.expr(base, calls_left);
            }
            Expr::Call(f, args) => {
                let def = &self.p.funcs[*f];
                self.out.insert(if def.method_of.is_some() {
                    "method"
                } else {
                    "call"
                });
                for i in &def.ret_from {
                    if let Some(a) = args.get(*i) {
                        self.expr(a, calls_left);
                    }
                }
                // Follow into the function, whose own result is what the call gives back.
                if calls_left > 0 {
                    let mut inner = BTreeSet::new();
                    Walker {
                        p: self.p,
                        body: &def.body,
                        out: &mut inner,
                    }
                    .expr(&def.ret_value, calls_left - 1);
                    self.out.extend(inner.into_iter().map(|k| match k {
                        "method" => "callee-method",
                        "call" => "callee-call",
                        other => other,
                    }));
                }
            }
            Expr::StructLit(_, args) => {
                self.out.insert("struct-literal");
                for a in args {
                    self.expr(a, calls_left);
                }
            }
            Expr::Match {
                scrutinee,
                some,
                none,
                ..
            } => {
                self.out.insert("match");
                self.expr(scrutinee, calls_left);
                self.expr(some, calls_left);
                self.expr(none, calls_left);
            }
            Expr::If(_, a, b) => {
                self.expr(a, calls_left);
                self.expr(b, calls_left);
            }
            Expr::Some(v, _) => self.expr(v, calls_left),
            Expr::PtrRead(_) => {}
            Expr::Unsafe(inner) => self.expr(inner, calls_left),
            Expr::Arith(..) | Expr::Compare(..) | Expr::Logic(..) | Expr::Not(_) => {}
            // Vectors and tensors hold no references.
            Expr::Splat(..)
            | Expr::Fill(..)
            | Expr::TensorLit(_)
            | Expr::Lane(..)
            | Expr::VArith(..)
            | Expr::VDiv(..) => {}
        }
    }
}

/// The value at the bottom of a chain of fields.
fn field_root(e: &Expr) -> &Expr {
    match e {
        Expr::Field(b, _) => field_root(b),
        other => other,
    }
}

/// The value that `let v = ...` gives `v`, anywhere in `body`.
fn let_value(body: &Block, v: usize) -> Option<&Expr> {
    for s in body {
        match s {
            Stmt::Let { var, value, .. } if *var == v => return Some(value),
            Stmt::If { then, els, .. } => {
                if let Some(e) = let_value(then, v).or_else(|| let_value(els, v)) {
                    return Some(e);
                }
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => {
                if let Some(e) = let_value(body, v) {
                    return Some(e);
                }
            }
            _ => {}
        }
    }
    None
}

/// The kinds of step that most likely cause a failure, most specific first. A key names only
/// the first one that the path has, so a program with extra steps on its path does not get a
/// key of its own.
const CAUSES: [&str; 8] = [
    "field-of-literal",
    "field-of-call",
    "callee-method",
    "method",
    "match",
    "field-of-var",
    "call",
    "struct-literal",
];

/// The most specific kind of step on the result path of `f`.
pub fn likely_cause(p: &Program, f: usize) -> &'static str {
    let path = result_path(p, f);
    CAUSES
        .into_iter()
        .find(|c| path.contains(c))
        .unwrap_or("plain")
}

/// `key`, with the likely cause in the function that the error names, when it names one.
pub fn refine_key(key: &str, output: &str, p: &Program) -> String {
    match named_function(output, p) {
        Some(f) => format!("{key} [{}]", likely_cause(p, f)),
        None => key.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn func(ret_value: Expr, method_of: Option<usize>, ret_from: Vec<usize>) -> FnDef {
        FnDef {
            params: vec![Ty::Ref(0), Ty::Ref(0)],
            ret: Ty::Struct(1),
            body: vec![],
            ret_value,
            method_of,
            requires: vec![],
            not_reaches: vec![],
            ret_from,
            var_count: 2,
        }
    }

    fn b(e: Expr) -> Box<Expr> {
        Box::new(e)
    }

    #[test]
    fn three_e4016_shapes_get_three_paths() {
        // fn0 is a method. fn1 returns fn0(..). fn2 returns fn1(..), the method chain.
        let method = func(Expr::StructLit(1, vec![Expr::Var(1)]), Some(0), vec![1]);
        let middle = func(
            Expr::Call(0, vec![Expr::Var(0), Expr::Var(0)]),
            None,
            vec![0],
        );
        let chain = func(
            Expr::Call(1, vec![Expr::Var(1), Expr::Var(1)]),
            None,
            vec![],
        );
        // fn3 returns a field of the method's result.
        let field_of_method = func(
            Expr::Field(b(Expr::Call(0, vec![Expr::Var(0), Expr::Var(0)])), 0),
            None,
            vec![],
        );
        // fn4 returns a struct literal with a field of another literal.
        let literal = func(
            Expr::StructLit(
                1,
                vec![Expr::Field(b(Expr::StructLit(1, vec![Expr::Var(1)])), 0)],
            ),
            None,
            vec![],
        );
        let p = Program {
            funcs: vec![method, middle, chain, field_of_method, literal],
            ..Program::default()
        };
        let paths: Vec<BTreeSet<&str>> = (2..5).map(|f| result_path(&p, f)).collect();
        assert!(paths[0].contains("callee-method"), "{:?}", paths[0]);
        assert!(paths[1].contains("field-of-call") && paths[1].contains("method"));
        assert!(paths[2].contains("field-of-literal"));
        assert!(paths[0] != paths[1] && paths[1] != paths[2] && paths[0] != paths[2]);
        let causes: Vec<&str> = (2..5).map(|f| likely_cause(&p, f)).collect();
        assert_eq!(
            causes,
            ["callee-method", "field-of-call", "field-of-literal"]
        );
    }

    #[test]
    fn the_named_function_comes_from_the_first_error() {
        let p = Program {
            funcs: vec![
                func(Expr::Var(0), None, vec![]),
                func(Expr::Var(0), None, vec![]),
            ],
            ..Program::default()
        };
        let out = "Warning[W1] at p.vx:1:1: x\nError[E4016] at p.vx:9:9: `fn1` says `!reaches(return, *v1)`\n";
        assert_eq!(named_function(out, &p), Some(1));
        let method = "Error[E4016] at p.vx:9:9: `S0::fn0` says `!reaches(return, *self)`";
        assert_eq!(named_function(method, &p), Some(0));
        assert_eq!(named_function("Error[E3007] at p.vx:1:1: types", &p), None);
    }
}
