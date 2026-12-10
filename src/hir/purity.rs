//===- purity.rs - Vx Compiler --------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Whether a function writes only plain variables in its own frame, and so can run in every
// pass of a `spawn` loop at once. Stricter than "writes nothing that a caller sees": a callee
// that only *reads* another pass's row still races that pass's write, and a call shows only its
// arguments, not its body. A function counts only when
//
//   - no parameter can reach memory at all,
//   - the body writes only plain names in its own frame, and
//   - every call in it is to another function that counts.
//
// So `fn exp_helper(x : f32) -> f32` that wraps `math.exp` in an `mlir!` block counts, and one
// that takes `&mut Tensor` does not.
//
// This is a fact about a body, so like the return provenance in `provenance.rs` it is read from
// the syntax of every body before the checker checks any body, and then frozen. The checker
// only reads it, so bodies are still checked in parallel.
//
//===----------------------------------------------------------------------===//

use crate::hir::provenance::Decls;
use crate::symbol::Symbol;
use crate::syntax::expr::InlineMlirExpr;
use crate::syntax::{ElementType, Expr, Function, Statement};
use crate::syntax::{LetDeclStmt, Type};
use std::collections::{HashMap, HashSet};

/// Whether `ty` has a `Drop` impl. Dropping such a value runs code that neither walk can see,
/// so neither a body proof nor a `writes_only()` contract may build one.
pub(crate) fn has_a_drop_impl(ty: &Type, decls: &Decls) -> bool {
    decls.has_drop(ty, 0)
}

/// Whether `e` builds a value whose type has a `Drop` impl: a struct or enum literal, or the
/// value an `unsafe` or `comptime` block yields. The value is a temporary until something binds
/// it, and dropping the temporary runs that impl.
pub(crate) fn builds_a_dropped_value(e: &Expr, decls: &Decls) -> bool {
    let ty = match e {
        Expr::StructInit(s) => Type::Struct(s.name.clone(), s.type_id),
        Expr::EnumVariant(v) => Type::Enum(v.enum_name.clone(), None),
        Expr::UnsafeBlock(b) => {
            return b
                .ret
                .as_ref()
                .is_some_and(|value| builds_a_dropped_value(value, decls));
        }
        Expr::ComptimeBlock(b) => {
            return b
                .ret
                .as_ref()
                .is_some_and(|value| builds_a_dropped_value(value, decls));
        }
        _ => return false,
    };
    has_a_drop_impl(&ty, decls)
}

/// Whether an `mlir!` block says it returns a type with a `Drop` impl.
pub(crate) fn mlir_returns_a_dropped_value(m: &InlineMlirExpr, decls: &Decls) -> bool {
    m.returns
        .as_ref()
        .is_some_and(|ty| has_a_drop_impl(ty, decls))
}

/// Whether every parameter of `f` is a value that cannot reach memory, and its result is one
/// too. A type parameter counts as reaching memory: at this point nothing says what it becomes.
/// A parameter or a result whose type has a `Drop` impl does not count either: dropping it runs
/// that impl, which is code this walk cannot see.
fn signature_is_pure(f: &Function, decls: &Decls) -> bool {
    f.params
        .iter()
        .all(|(_, ty)| !decls.reaches_memory(ty, 0) && !has_a_drop_impl(ty, decls))
        && !decls.reaches_memory(&f.return_type, 0)
        && !has_a_drop_impl(&f.return_type, decls)
}

/// Whether `f` writes only plain variables in its own frame, reads nothing it could share, and
/// calls only functions that `callee_pure` accepts.
///
/// `f` may be an unchecked body (at the freeze point) or a checked instance (whose method calls
/// are already calls by name). An empty body is an `extern` or a signature-stripped copy, and
/// nothing can be shown about it.
pub fn writes_only_its_frame(
    f: &Function,
    decls: &Decls,
    callee_pure: &dyn Fn(&str) -> bool,
) -> bool {
    if f.body.is_empty() || !signature_is_pure(f, decls) {
        return false;
    }
    // A method call on a parameter of scalar type, such as `x.exp()`, is a call that the
    // compiler already trusts. A `let` of the same name anywhere in the body may hide the
    // parameter, so the whole body is scanned first: `let_names`.
    let mut scalar_params: HashMap<&str, &str> = HashMap::new();
    for (name, ty) in &f.params {
        let Type::Scalar(element) = ty else {
            continue;
        };
        let ty_name = match element {
            ElementType::F32 => "f32",
            ElementType::F64 => "f64",
            ElementType::F16 => "f16",
            ElementType::BF16 => "bf16",
            _ => continue,
        };
        scalar_params.insert(name.as_ref(), ty_name);
    }
    let mut let_names = HashSet::new();
    collect_let_names(&f.body, &mut let_names);
    let walk = Walk {
        decls,
        callee_pure,
        inside_unsafe: false,
        scalar_params: &scalar_params,
        let_names: &let_names,
    };
    walk.stmts(&f.body)
}

/// The names that `stmts` declares with `let`, at any depth. A `let` inside a loop body or a
/// block inside an expression hides a parameter of the same name, and then `x.exp()` may be a
/// call to a user method.
///
/// Every block is walked exactly once. The first version let the expression visitor descend into
/// the blocks of an `if` and then descended into them again itself, which doubled the work at
/// every link of a chain of `else if`: forty links is a million visits, and a program with forty
/// links is a fixture (`a_long_else_if_chain_compiles_quickly.vx`).
fn collect_let_names(stmts: &[Statement], names: &mut HashSet<String>) {
    let mut work: Vec<&[Statement]> = vec![stmts];
    while let Some(block) = work.pop() {
        for s in block {
            match s {
                Statement::LetDecl(l) => {
                    names.insert(l.name.to_string());
                }
                // A loop's body is one of the blocks `work` walks, so only what surrounds it is
                // visited here: the expression visitor would otherwise descend into the body too.
                Statement::ForLoop(f) => {
                    crate::syntax::visit_expr_pruned(&f.iterable, &mut |e| {
                        cut_blocks(e, &mut work)
                    });
                    for e in &f.invariants {
                        crate::syntax::visit_expr_pruned(e, &mut |e| cut_blocks(e, &mut work));
                    }
                    work.push(&f.body);
                    continue;
                }
                Statement::Loop(l) => {
                    for e in &l.invariants {
                        crate::syntax::visit_expr_pruned(e, &mut |e| cut_blocks(e, &mut work));
                    }
                    work.push(&l.body);
                    continue;
                }
                _ => {}
            }
            crate::syntax::visit_exprs_pruned(std::slice::from_ref(s), &mut |e| {
                cut_blocks(e, &mut work)
            });
        }
    }
}

/// The blocks held by an expression: the two arms of an `if`, a `match` arm, and the blocks of
/// `unsafe`, `comptime`, `spawn on`, and a task. Each is pushed for the caller to walk once, and
/// the visitor is told not to descend into it.
fn cut_blocks<'a>(e: &'a Expr, work: &mut Vec<&'a [Statement]>) -> bool {
    match e {
        Expr::If(i) => {
            work.push(&i.then_block);
            if let Some(b) = &i.else_block {
                work.push(b);
            }
            false
        }
        Expr::Match(m) => {
            for arm in &m.arms {
                work.push(&arm.body);
            }
            false
        }
        Expr::UnsafeBlock(b) => {
            work.push(&b.stmts);
            false
        }
        Expr::ComptimeBlock(b) => {
            work.push(&b.stmts);
            false
        }
        Expr::SpawnOn(b) => {
            work.push(&b.stmts);
            false
        }
        Expr::TaskBlock(b) => {
            work.push(&b.stmts);
            false
        }
        _ => true,
    }
}

/// The declarations that an `mlir!` block names as its input types, checked as text: a block
/// that takes a memory value can write what the caller sees.
fn mlir_input_reaches_memory(ty: &str) -> bool {
    ty.contains("memref") || ty.contains("tensor<") || ty.contains("ptr") || ty.starts_with('!')
}

/// The `mlir!` blocks in `body` that sit inside `unsafe { }`, where the compiler does not check
/// the operations a block names. The pointers identify the parsed expressions, so a later walk of
/// the same body can ask whether the block it is looking at is one of these.
pub(crate) fn mlir_blocks_inside_unsafe(body: &[Statement]) -> HashSet<*const InlineMlirExpr> {
    let mut inside = HashSet::new();
    crate::syntax::visit_exprs(body, &mut |e| {
        let Expr::UnsafeBlock(b) = e else { return };
        let mut collect = |e: &Expr| {
            if let Expr::InlineMlir(m) = e {
                inside.insert(m as *const InlineMlirExpr);
            }
        };
        crate::syntax::visit_exprs(&b.stmts, &mut collect);
        if let Some(ret) = &b.ret {
            crate::syntax::visit_expr(ret, &mut collect);
        }
    });
    inside
}

/// Why an `mlir!` block in a `writes_only()` body needs a clause of its own, in the words the
/// error message uses. `None` when the block cannot write memory that a caller sees and the
/// compiler checks the operations it names. The body-purity walk asks only whether this is
/// `None`; the contract also needs the reason, so one list decides both.
pub(crate) fn mlir_reason_for_the_clause(
    m: &InlineMlirExpr,
    decls: &Decls,
    inside_unsafe: bool,
) -> Option<String> {
    if let Some((name, _, ty)) = m
        .inputs
        .iter()
        .find(|(_, _, ty)| mlir_input_reaches_memory(ty))
    {
        return Some(format!("takes `{name}`, whose type `{ty}` reaches memory"));
    }
    if !m.clobbers.is_empty() {
        return Some("names a clobber".to_string());
    }
    if let Some(ty) = m.returns.as_ref().filter(|ty| decls.reaches_memory(ty, 0)) {
        return Some(format!("returns `{ty}`, which reaches memory"));
    }
    if inside_unsafe {
        return Some(
            "is inside `unsafe { }`, where the compiler does not check the operations it names"
                .to_string(),
        );
    }
    None
}

/// Whether an `mlir!` block cannot write memory that a caller sees, outside `unsafe { }`: it
/// names no clobber, takes no value that reaches memory and yields none. The program has no
/// globals, so such a block can only compute values.
pub(crate) fn mlir_cannot_write_memory(m: &InlineMlirExpr, decls: &Decls) -> bool {
    mlir_reason_for_the_clause(m, decls, false).is_none()
}

#[derive(Clone, Copy)]
struct Walk<'a> {
    decls: &'a Decls<'a>,
    callee_pure: &'a dyn Fn(&str) -> bool,
    /// Inside an `unsafe { }` block, where an `mlir!` block may do anything the program says.
    inside_unsafe: bool,
    /// The parameters of the walked function whose declared type is `f32`, `f64`, `f16` or
    /// `bf16`, by name, with the type written as the compiler names it in an intrinsic.
    scalar_params: &'a HashMap<&'a str, &'a str>,
    /// Every name that the walked function's body declares with `let`, at any depth. One of
    /// these hides a parameter of the same name.
    let_names: &'a HashSet<String>,
}

impl Walk<'_> {
    fn stmts(&self, stmts: &[Statement]) -> bool {
        stmts.iter().all(|s| self.stmt(s))
    }

    fn stmt(&self, s: &Statement) -> bool {
        match s {
            Statement::LetDecl(l) => !self.binds_a_dropped_value(l) && self.expr(&l.expr),
            Statement::Return(r) => r.expr.as_ref().is_none_or(|e| self.expr(e)),
            Statement::ExprStmt(e) => self.expr(&e.expr),
            Statement::ForLoop(f) => self.expr(&f.iterable) && self.stmts(&f.body),
            Statement::Assign(a) => self.plain_target(&a.lhs) && self.expr(&a.rhs),
            Statement::CompoundAssign(a) => self.plain_target(&a.lhs) && self.expr(&a.rhs),
            Statement::Assert(a) => self.expr(&a.expr),
            Statement::Loop(l) => self.stmts(&l.body),
            Statement::Break(_) | Statement::Continue(_) => true,
            // A macro has not expanded here, so its body is unknown. A drop frees memory that
            // the function owns, which is a write the caller can see.
            Statement::MacroCall(_) | Statement::Drop(_) | Statement::Error(_) => false,
        }
    }

    /// Whether this `let` writes a type that has a `Drop` impl. Dropping the value at the end of
    /// the block runs that impl, which is code this walk cannot see. A `let` with no written type
    /// is judged by its expression instead: `expr` refuses to build a value of such a type at all.
    fn binds_a_dropped_value(&self, l: &LetDeclStmt) -> bool {
        l.ty_ann
            .as_ref()
            .is_some_and(|ty| has_a_drop_impl(ty, self.decls))
    }

    /// Whether `e` builds a value whose type has a `Drop` impl. The value is a temporary until
    /// something binds it, and dropping the temporary runs that impl.
    fn builds_a_dropped_value(&self, e: &Expr) -> bool {
        builds_a_dropped_value(e, self.decls)
    }

    /// Whether an assignment writes a name of the function's own frame. An element, a field or
    /// a place behind a pointer is memory that another pass may reach.
    fn plain_target(&self, lhs: &Expr) -> bool {
        matches!(lhs, Expr::Identifier(_))
    }

    fn exprs(&self, es: &[Expr]) -> bool {
        es.iter().all(|e| self.expr(e))
    }

    /// Whether `m` is a call to a scalar method that the compiler already trusts, such as
    /// `x.exp()`. The receiver must be a scalar parameter of the walked function, and no `let`
    /// of the body may declare that name: a `let x = ..` makes `x` a different value, whose
    /// `exp` may be a method the program wrote.
    fn method_call_is_pure(&self, m: &crate::syntax::MethodCallExpr) -> bool {
        let Expr::Identifier(id) = &*m.base else {
            return false;
        };
        let Some(ty) = self.scalar_params.get(id.name.as_ref()) else {
            return false;
        };
        if self.let_names.contains(id.name.as_ref()) {
            return false;
        }
        crate::hir::check::parallel::parallel_pure_call(&format!("{ty}${}", m.method_name))
            && self.expr(&m.base)
            && self.exprs(&m.args)
    }

    fn expr(&self, e: &Expr) -> bool {
        match e {
            Expr::Identifier(_)
            | Expr::Number(_)
            | Expr::StringLiteral(_)
            | Expr::MemorySpace(_)
            | Expr::Topology(_)
            | Expr::SizeOf(_) => true,
            Expr::EnumVariant(v) => {
                !self.builds_a_dropped_value(e) && v.payload.as_ref().is_none_or(|p| self.exprs(p))
            }
            Expr::Array(a) => self.exprs(&a.elements),
            Expr::StructInit(s) => {
                !self.builds_a_dropped_value(e) && s.fields.iter().all(|(_, e)| self.expr(e))
            }
            Expr::MemberAccess(m) => self.expr(&m.base),
            Expr::IndexAccess(i) => self.expr(&i.base) && self.expr(&i.index),
            Expr::BinaryOp(b) => self.expr(&b.lhs) && self.expr(&b.rhs),
            Expr::RelationalOp(r) => self.expr(&r.lhs) && self.expr(&r.rhs),
            Expr::LogicalOp(l) => self.expr(&l.lhs) && self.expr(&l.rhs),
            Expr::UnaryOp(u) => self.expr(&u.expr),
            Expr::AsCast(c) => self.expr(&c.expr),
            Expr::Range(r) => self.expr(&r.start) && self.expr(&r.end),
            Expr::If(i) => {
                self.expr(&i.cond)
                    && self.stmts(&i.then_block)
                    && i.else_block.as_ref().is_none_or(|b| self.stmts(b))
            }
            Expr::Match(m) => self.expr(&m.expr) && m.arms.iter().all(|arm| self.stmts(&arm.body)),
            // A block is no more than its statements, and inside `unsafe { }` the walk knows that
            // an `mlir!` block there is not one the compiler verified (see `InlineMlir`).
            // The value a block yields can be a temporary too, so its last expression is part of
            // the walk and not only the statements before it.
            Expr::UnsafeBlock(b) => {
                let inside = Walk {
                    inside_unsafe: true,
                    ..*self
                };
                inside.stmts(&b.stmts) && b.ret.as_ref().is_none_or(|e| inside.expr(e))
            }
            Expr::ComptimeBlock(b) => {
                self.stmts(&b.stmts) && b.ret.as_ref().is_none_or(|e| self.expr(e))
            }
            Expr::FunctionCall(fc) => (self.callee_pure)(fc.name.as_ref()) && self.exprs(&fc.args),
            // An `mlir!` block is opaque, but a block that takes no memory value and names no
            // clobber cannot write memory that a caller sees: the program has no globals. Inside
            // `unsafe { }` the compiler does not verify the block, so it counts only when it says
            // `ensures : [writes_only()]`, which is the same rule the contract check applies.
            Expr::InlineMlir(m) => {
                (!self.inside_unsafe
                    || m.ensures
                        .iter()
                        .any(crate::hir::check::atomic_contracts::is_writes_nothing))
                    && mlir_cannot_write_memory(m, self.decls)
                    && m.inputs.iter().all(|(_, e, _)| self.expr(e))
                    && !mlir_returns_a_dropped_value(m, self.decls)
            }
            // A method call has not been rewritten into a call by name at the freeze point. When
            // the receiver is a parameter of scalar type and no `let` of the body hides that
            // name, the method is one the compiler already trusts (`x.exp()` is `f32$exp`), and
            // its arguments are pure, the call is pure. Anything else is left to a later pass.
            Expr::MethodCall(m) => self.method_call_is_pure(m),
            Expr::Borrow(_)
            | Expr::Dereference(_)
            | Expr::Transfer(_)
            | Expr::TransferPredicate(_)
            | Expr::IndirectCall(_)
            | Expr::Grad(_)
            | Expr::Vjp(_)
            | Expr::Jvp(_)
            | Expr::SpawnOn(_)
            | Expr::TaskBlock(_)
            | Expr::VecMacro(_)
            | Expr::Closure(_)
            | Expr::MacroCall(_)
            | Expr::Print(_)
            | Expr::Println(_) => false,
        }
    }
}

/// Every function that writes only its own frame, by the name a call site uses, with the
/// package its body is written in. A body proof is trusted only inside that package: a change
/// to a helper in one package must not decide a split or an error in another. `None` is a file
/// that declares no package; two such files are in the same (nameless) package.
///
/// `pure` starts empty and grows: a function joins only once every call in it already has, so a
/// recursive function never does. That is conservative and always sound.
///
/// A callee counts when it is `builtin` (a scalar intrinsic the compiler already trusts), when
/// it declares `ensures writes_only()` (`declared`), or when it is frozen pure in the caller's
/// own package. A function may be passed under several names, which must all count.
pub fn functions_writing_only_their_frame<'a>(
    funcs: impl Iterator<Item = (Symbol, &'a Function)>,
    decls: &Decls,
    builtin: &dyn Fn(&str) -> bool,
    declared: &HashSet<Symbol>,
) -> HashMap<Symbol, Option<Symbol>> {
    // Two functions may share a name. A name counts only when every function under it counts, so
    // a name that any of them fails never joins. The key is the name a call site uses, which is
    // the mangled one for a method.
    let mut by_name: HashMap<Symbol, Vec<&Function>> = HashMap::new();
    for (key, f) in funcs {
        if !f.body.is_empty() {
            by_name.entry(key).or_default().push(f);
        }
    }
    let mut pure: HashMap<Symbol, Option<Symbol>> = HashMap::new();
    loop {
        let mut changed = false;
        for (name, group) in &by_name {
            if pure.contains_key(name) {
                continue;
            }
            let ok = group.iter().all(|f| {
                let callee = |callee: &str| {
                    pure.get(callee)
                        .is_some_and(|package| package.as_ref() == f.package.as_ref())
                        || declared.contains(callee)
                        || builtin(callee)
                };
                writes_only_its_frame(f, decls, &callee)
            });
            if ok {
                pure.insert(name.clone(), group[0].package.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    pure
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse, then expand macros, as the compiler does before it builds the environment: an
    /// `mlir!` block is a `MacroCall` in the parse tree and an `InlineMlir` expression after.
    fn parse(src: &str) -> crate::syntax::Program {
        let mut lexer = crate::lexer::Lexer::new(src);
        let tokens = lexer.tokenize();
        let mut parser = crate::parser::Parser::new(&tokens, src);
        let mut program = parser.parse().expect("parses");
        let macros = crate::parser::MacroTable::new(std::iter::once(&program));
        let defaults = crate::resolver::collect_trait_defaults(std::iter::once(&program));
        crate::parser::MacroExpander::new(&macros, &defaults)
            .expand_module(&mut program)
            .expect("macros expand");
        program
    }

    fn pure_names(src: &str) -> HashSet<Symbol> {
        let program = parse(src);
        let decls = Decls::new(&program.structs, &program.enums);
        let funcs: Vec<_> = program
            .functions
            .iter()
            .map(|f| (f.name.clone(), f))
            .collect();
        functions_writing_only_their_frame(funcs.into_iter(), &decls, &|_| false, &HashSet::new())
            .into_keys()
            .collect()
    }

    #[test]
    fn a_scalar_function_that_writes_its_own_variables_counts() {
        let pure = pure_names("fn bump(x : f32) -> f32 { let mut y = x; y = y + 1.0; return y; }");
        assert!(pure.contains("bump"));
    }

    #[test]
    fn a_parameter_that_reaches_memory_does_not_count() {
        // The body only reads the tensor, so what refuses this function is the parameter
        // alone: a pass could still read another pass's row through it.
        let pure =
            pure_names("fn peek(t : &Tensor<f32, [4], Memory::CPU_DRAM>) -> f32 { return t[0]; }");
        assert!(!pure.contains("peek"));
    }

    #[test]
    fn a_call_follows_its_callee() {
        let pure = pure_names(
            "fn inner(x : f32) -> f32 { return x + 1.0; }
             fn outer(x : f32) -> f32 { return inner(x); }
             fn writer(x : f32) -> f32 { let mut s = x; s = inner(s); return s; }",
        );
        assert!(pure.contains("inner"));
        assert!(pure.contains("outer"));
        assert!(pure.contains("writer"));
    }

    #[test]
    fn a_function_that_calls_one_that_writes_memory_does_not_count() {
        let pure = pure_names(
            "fn writer(t : &mut Tensor<f32, [4], Memory::CPU_DRAM>) -> void { t[0] = 1.0; }
             fn through(t : &mut Tensor<f32, [4], Memory::CPU_DRAM>) -> void { writer(t); }
             fn caller() -> f32 { return 1.0; }",
        );
        // `caller` calls nothing, so it counts; a function that reaches the tensor or calls one
        // that does, does not.
        assert!(!pure.contains("writer"));
        assert!(!pure.contains("through"));
        assert!(pure.contains("caller"));
    }

    #[test]
    fn a_write_through_an_element_stops_a_function() {
        let pure = pure_names(
            "fn via_local() -> f32 {
                 let mut a = [1.0, 2.0];
                 a[0] = 3.0;
                 return a[0];
             }",
        );
        // Writing an element of a local array is memory, not a plain name.
        assert!(!pure.contains("via_local"));
    }

    #[test]
    fn a_scalar_method_call_on_a_parameter_counts() {
        // The compiler already trusts `f32::exp`, and the walk needs no body of it: a helper
        // that only applies it to its own `f32` parameter writes nothing a caller can see.
        let pure = pure_names("fn exp_helper(x : f32) -> f32 { return x.exp(); }");
        assert!(pure.contains("exp_helper"));
    }

    #[test]
    fn a_scalar_method_call_on_a_derived_value_does_not_count() {
        // The receiver is not the parameter itself, so a later pass has to say what it is.
        let pure = pure_names("fn shift_helper(x : f32) -> f32 { return (0.0 - x).exp(); }");
        assert!(!pure.contains("shift_helper"));
    }

    #[test]
    fn a_let_that_hides_the_parameter_makes_the_method_unknown() {
        // `x` here is `Other`, not the `f32` parameter, and its `exp` may be a user method.
        let pure = pure_names(
            "struct Other { n : f32 }
             fn shadowing(x : f32) -> f32 { let x = Other { n : x }; return x.exp(); }",
        );
        assert!(!pure.contains("shadowing"));
    }

    #[test]
    fn a_recursive_function_is_not_proven() {
        let pure =
            pure_names("fn down(n : i32) -> i32 { if n == 0 { return 0; } return down(n - 1); }");
        assert!(!pure.contains("down"));
    }

    #[test]
    fn an_mlir_block_inside_unsafe_counts_only_with_the_clause() {
        // The compiler does not verify a block inside `unsafe { }`, so one that stores through a
        // pointer it makes up can write anywhere, and the loop must not split.
        let without = pure_names(
            "fn poke(x : f32) -> f32 {
                 unsafe { mlir!( inputs : (), dialects : [\"llvm\"]) {
                   %p = arith.constant 0 : i64
                   %q = llvm.inttoptr %p : i64 to !llvm.ptr
                   %one = arith.constant 1.0 : f32
                   llvm.store %one, %q : f32, !llvm.ptr
                   macro.yield
                 } };
                 return x;
             }",
        );
        assert!(!without.contains("poke"));
        let with = pure_names(
            "fn fence(x : f32) -> f32 {
                 unsafe { mlir!( inputs : (), dialects : [\"llvm\"], ensures : [writes_only()]) {
                   llvm.fence release
                   macro.yield
                 } };
                 return x;
             }",
        );
        // The clause says the block writes no memory, which is what the contract check trusts.
        assert!(with.contains("fence"));
    }

    #[test]
    fn a_local_whose_type_has_a_drop_does_not_count() {
        let program = parse(
            "struct Noisy { n : i32 }
             impl Noisy { fn drop(self : &mut Noisy) -> void { println!(\"{}\", self.n); } }
             fn noisy(x : i32) -> i32 { let s = Noisy { n : x }; return x; }",
        );
        let decls = Decls::new(&program.structs, &program.enums).with_drop_impls(&program.impls);
        let funcs: Vec<_> = program
            .functions
            .iter()
            .map(|f| (f.name.clone(), f))
            .collect();
        let pure = functions_writing_only_their_frame(
            funcs.into_iter(),
            &decls,
            &|_| false,
            &HashSet::new(),
        )
        .into_keys()
        .collect::<HashSet<_>>();
        // Dropping `s` runs `drop`, which prints.
        assert!(!pure.contains("noisy"));
    }

    #[test]
    fn a_result_whose_type_has_a_drop_does_not_count() {
        let program = parse(
            "struct Noisy { n : i32 }
             impl Drop for Noisy { fn drop(self : &mut Noisy) -> void { println!(\"{}\", self.n); } }
             fn pass_through(x : i32) -> Noisy { return Noisy { n : x }; }
             fn double(x : i32) -> i32 { return x + x; }",
        );
        let decls = Decls::new(&program.structs, &program.enums).with_drop_impls(&program.impls);
        let function = |name: &str| {
            program
                .functions
                .iter()
                .find(|f| f.name.as_ref() == name)
                .expect("the function is in the program")
        };
        // Dropping the result runs `drop`, which prints.
        assert!(!signature_is_pure(function("pass_through"), &decls));
        assert!(signature_is_pure(function("double"), &decls));
    }

    #[test]
    fn a_temporary_whose_type_has_a_drop_does_not_count() {
        let program = parse(
            "struct Noisy { n : i32 }
             impl Drop for Noisy { fn drop(self : &mut Noisy) -> void { println!(\"{}\", self.n); } }
             fn field(x : i32) -> i32 { let v = Noisy { n : x }.n; return v; }",
        );
        let decls = Decls::new(&program.structs, &program.enums).with_drop_impls(&program.impls);
        let funcs: Vec<_> = program
            .functions
            .iter()
            .map(|f| (f.name.clone(), f))
            .collect();
        let pure = functions_writing_only_their_frame(
            funcs.into_iter(),
            &decls,
            &|_| false,
            &HashSet::new(),
        )
        .into_keys()
        .collect::<HashSet<_>>();
        // Nothing binds the `Noisy`, and the drop at the end of the statement prints.
        assert!(!pure.contains("field"));
    }

    #[test]
    fn two_functions_under_one_name_count_only_when_both_do() {
        let program = parse(
            "fn f(x : f32) -> f32 { return x; }
             fn g(t : &mut Tensor<f32, [4], Memory::CPU_DRAM>) -> void { t[0] = 1.0; }",
        );
        let decls = Decls::new(&program.structs, &program.enums);
        let mut second = program.functions[1].clone();
        second.name = "f".into();
        // The second function is the impure body, under the same name as the first.
        let key: Symbol = "f".into();
        let pure = functions_writing_only_their_frame(
            [(key.clone(), &program.functions[0]), (key, &second)].into_iter(),
            &decls,
            &|_| false,
            &HashSet::new(),
        );
        assert!(!pure.contains_key("f"));
    }

    #[test]
    fn a_body_proof_does_not_cross_a_package_boundary() {
        let mut program = parse(
            "fn helper(x : f32) -> f32 { return x + 1.0; }
             fn caller(x : f32) -> f32 { return helper(x); }",
        );
        program.functions[0].package = Some("helpers".into());
        program.functions[1].package = Some("the_program".into());
        let decls = Decls::new(&program.structs, &program.enums);
        let funcs: Vec<_> = program
            .functions
            .iter()
            .map(|f| (f.name.clone(), f))
            .collect();
        let pure = functions_writing_only_their_frame(
            funcs.into_iter(),
            &decls,
            &|_| false,
            &HashSet::new(),
        );
        // The helper is pure where it is written; the caller may not read that body.
        assert!(pure.contains_key("helper"));
        assert!(!pure.contains_key("caller"));
    }

    #[test]
    fn a_declared_writes_only_helper_counts_across_a_package_boundary() {
        let mut program = parse(
            "fn helper(x : f32) -> f32 ensures writes_only() { return x + 1.0; }
             fn caller(x : f32) -> f32 { return helper(x); }",
        );
        program.functions[0].package = Some("helpers".into());
        program.functions[1].package = Some("the_program".into());
        let decls = Decls::new(&program.structs, &program.enums);
        let declared: HashSet<Symbol> = ["helper".into()].into_iter().collect();
        let funcs: Vec<_> = program
            .functions
            .iter()
            .map(|f| (f.name.clone(), f))
            .collect();
        let pure =
            functions_writing_only_their_frame(funcs.into_iter(), &decls, &|_| false, &declared);
        // `writes_only()` is in the signature, so the caller may trust it.
        assert!(pure.contains_key("caller"));
    }
}
