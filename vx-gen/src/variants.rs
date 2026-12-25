//! Changes to a program that keep its meaning. `vxc` must accept each variant of a valid program.
//! The oracles check only that `vxc` accepts a variant. They do not compare its output.
//!
//! The generator knows the type of every expression, so each change is valid by construction.
//! A text-based change cannot know that.

use crate::ir::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Every `let` without its written type.
    UntypedLets,
    /// `let a = f(..).x;` becomes `let t = f(..); let a = t.x;`, and the same for a `return`.
    /// The new `let` has no written type.
    Hoist,
    /// Every method becomes a free function, and every method call a function call.
    MethodToFunction,
}

impl Variant {
    pub const ALL: [Variant; 3] = [
        Variant::UntypedLets,
        Variant::Hoist,
        Variant::MethodToFunction,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Variant::UntypedLets => "untyped_lets",
            Variant::Hoist => "hoist",
            Variant::MethodToFunction => "method_to_function",
        }
    }

    /// The variant of `p`, or None when the change does not apply to `p`.
    pub fn apply(self, p: &Program) -> Option<Program> {
        let mut out = p.clone();
        let changed = match self {
            Variant::UntypedLets => untyped_lets(&mut out),
            Variant::Hoist => hoist(&mut out),
            Variant::MethodToFunction => method_to_function(&mut out),
        };
        changed.then_some(out)
    }
}

fn all_blocks(p: &mut Program) -> Vec<&mut Block> {
    let mut out: Vec<&mut Block> = p.funcs.iter_mut().map(|f| &mut f.body).collect();
    out.push(&mut p.main);
    out
}

fn untyped_lets(p: &mut Program) -> bool {
    fn walk(block: &mut Block) -> bool {
        let mut changed = false;
        for s in block {
            match s {
                // `splat(x)` needs a written type to know its lanes.
                Stmt::Let {
                    write_ty, value, ..
                } if *write_ty && value.has_own_type() => {
                    *write_ty = false;
                    changed = true;
                }
                Stmt::If { then, els, .. } => {
                    changed |= walk(then);
                    changed |= walk(els);
                }
                _ => {}
            }
        }
        changed
    }
    let mut changed = false;
    for b in all_blocks(p) {
        changed |= walk(b);
    }
    changed
}

fn method_to_function(p: &mut Program) -> bool {
    let mut changed = false;
    for f in &mut p.funcs {
        changed |= f.method_of.take().is_some();
    }
    changed
}

/// The call at the bottom of a chain of fields, such as `f(..)` in `f(..).x0.x1`.
fn call_under_fields(e: &mut Expr) -> Option<&mut Expr> {
    let Expr::Field(base, _) = e else {
        return None;
    };
    if matches!(base.as_ref(), Expr::Call(..)) {
        return Some(base.as_mut());
    }
    call_under_fields(base.as_mut())
}

/// Moves the call at the bottom of `value` into a new untyped `let`. Returns that `let`.
fn hoist_value(value: &mut Expr, funcs: &[FnDef], next_var: &mut usize) -> Option<Stmt> {
    let call = call_under_fields(value)?;
    let Expr::Call(f, _) = call else {
        unreachable!("call_under_fields returns a call")
    };
    let ty = funcs[*f].ret;
    let var = *next_var;
    *next_var += 1;
    let call = std::mem::replace(call, Expr::Var(var));
    Some(Stmt::Let {
        var,
        ty,
        mutable: false,
        write_ty: false,
        value: call,
    })
}

/// Hoists the value of each `let`, assignment and `mix` that is a field of a call. Only a whole
/// value is hoisted: then the call runs at the same point as before, so no move changes order.
fn hoist_block(block: &mut Block, funcs: &[FnDef], next_var: &mut usize) -> bool {
    let mut changed = false;
    let mut out = Vec::new();
    for mut s in std::mem::take(block) {
        let value = match &mut s {
            Stmt::Let { value, .. }
            | Stmt::Assign { value, .. }
            | Stmt::Mix { value, .. }
            | Stmt::SetLane { value, .. } => Some(value),
            Stmt::If { then, els, .. } => {
                changed |= hoist_block(then, funcs, next_var);
                changed |= hoist_block(els, funcs, next_var);
                None
            }
            Stmt::While { body, .. } | Stmt::For { body, .. } => {
                changed |= hoist_block(body, funcs, next_var);
                None
            }
            Stmt::Return { value } => Some(value),
            Stmt::Break => None,
        };
        if let Some(new_let) = value.and_then(|v| hoist_value(v, funcs, next_var)) {
            out.push(new_let);
            changed = true;
        }
        out.push(s);
    }
    *block = out;
    changed
}

fn hoist(p: &mut Program) -> bool {
    let funcs = p.funcs.clone();
    let mut changed = false;
    for f in &mut p.funcs {
        let mut next = f.var_count;
        changed |= hoist_block(&mut f.body, &funcs, &mut next);
        if let Some(new_let) = hoist_value(&mut f.ret_value, &funcs, &mut next) {
            f.body.push(new_let);
            changed = true;
        }
        f.var_count = next;
    }
    let mut next = p.main_var_count;
    changed |= hoist_block(&mut p.main, &funcs, &mut next);
    p.main_var_count = next;
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::print::print;

    /// `fn0() -> S0` and `main` with `let v0: i64 = fn0().x0;`.
    fn field_of_call() -> Program {
        Program {
            structs: vec![StructDef {
                fields: vec![Ty::I64],
            }],
            funcs: vec![FnDef {
                params: vec![],
                ret: Ty::Struct(0),
                requires: vec![],
                body: vec![],
                ret_value: Expr::StructLit(0, vec![Expr::Int(1)]),
                method_of: None,
                not_reaches: vec![],
                ret_from: vec![],
                var_count: 0,
            }],
            main: vec![Stmt::Let {
                var: 0,
                ty: Ty::I64,
                mutable: false,
                write_ty: true,
                value: Expr::Field(Box::new(Expr::Call(0, vec![])), 0),
            }],
            main_var_count: 1,
        }
    }

    #[test]
    fn hoist_moves_the_call_into_an_untyped_let() {
        let v = Variant::Hoist.apply(&field_of_call()).unwrap();
        let src = print(&v);
        assert!(
            src.contains("    let v1 = fn0();\n    let v0: i64 = v1.x0;\n"),
            "{src}"
        );
    }

    #[test]
    fn untyped_lets_removes_the_written_type() {
        let v = Variant::UntypedLets.apply(&field_of_call()).unwrap();
        assert!(print(&v).contains("let v0 = fn0().x0;"));
    }

    #[test]
    fn a_variant_that_does_not_apply_gives_none() {
        assert!(Variant::MethodToFunction.apply(&field_of_call()).is_none());
    }
}
