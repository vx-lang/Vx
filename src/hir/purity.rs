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
//   - the body writes only plain names in its own frame, or fields of its own `let`s, and
//   - every call in it is to another function that counts. A method call on a name of a number
//     type is a call of that type's method: `x.exp()` on an `f64` is `f64$exp`.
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
    // A method call on a parameter of a number type, such as `x.exp()`, is a call of the method
    // of that type, which the walk can follow by its name.
    let keys: Vec<VarKey> = (f.params.iter().enumerate())
        .map(|(i, (name, _))| (name.clone(), f.param_local(i)))
        .collect();
    let numbers: HashMap<VarKey, String> = (keys.iter().zip(&f.params))
        .filter_map(|(key, (_, ty))| Some((key.clone(), number_type_name(ty)?)))
        .collect();
    let visible = keys
        .iter()
        .map(|key| (key.0.clone(), key.clone()))
        .collect();
    let mut walk = Walk {
        decls,
        callee_pure,
        inside_unsafe: false,
        numbers,
        lets: HashSet::new(),
        visible,
        bound: keys.into_iter().collect(),
    };
    walk.stmts(&f.body)
}

/// The name of the type `ty` in a mangled method name, such as `f64` in `f64$exp`, when `ty` is
/// a number or a `bool`. `None` for any other type.
fn number_type_name(ty: &Type) -> Option<String> {
    use crate::syntax::types::Mangle;
    match ty {
        Type::Scalar(ElementType::Generic(_)) => None,
        Type::Scalar(_) => Some(ty.mangle()),
        _ => None,
    }
}

/// The names that a `match` pattern binds.
fn pattern_names(p: &crate::syntax::Pattern, names: &mut Vec<VarKey>) {
    match p {
        crate::syntax::Pattern::Identifier(name, local) => names.push((name.clone(), *local)),
        crate::syntax::Pattern::EnumVariant {
            payload: Some(ps), ..
        }
        | crate::syntax::Pattern::Tuple(ps) => {
            for p in ps {
                pattern_names(p, names);
            }
        }
        _ => {}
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

struct Walk<'a> {
    decls: &'a Decls<'a>,
    callee_pure: &'a dyn Fn(&str) -> bool,
    /// Inside an `unsafe { }` block, where an `mlir!` block may do anything the program says.
    inside_unsafe: bool,
    /// The variables in scope whose type is a number or a `bool`: a parameter, or a `let` that
    /// writes the type. Each maps to the type's name in a mangled method name, such as `f64`.
    numbers: HashMap<VarKey, String>,
    /// The variables in scope that a `let` of the walked body bound. A field of one is in the
    /// function's own frame.
    lets: HashSet<VarKey>,
    /// The variable that each name finds now, the innermost one. A use with no local finds it.
    visible: HashMap<Symbol, VarKey>,
    /// Each variable that a binder in scope declared. A use whose local is not one of them, such
    /// as a parameter of a function with no IDs, finds the variable of its name.
    bound: HashSet<VarKey>,
}

/// A variable of the walk: its name, and its local when the body has IDs.
type VarKey = (Symbol, Option<crate::syntax::LocalId>);

/// What a block changed when it bound a variable. The end of the block puts it back.
struct Rebound {
    key: VarKey,
    /// The number type of the variable before.
    number: Option<String>,
    /// Whether a `let` bound the variable before.
    was_let: bool,
    /// The variable that its name found before.
    visible: Option<VarKey>,
    /// Whether the variable was bound before.
    was_bound: bool,
}

impl Walk<'_> {
    /// A block is a scope: a `let` changes what a name means for the statements after it.
    fn stmts(&mut self, stmts: &[Statement]) -> bool {
        self.stmts_hiding(&[], stmts)
    }

    /// Walk `stmts` with `names` bound to values the walk knows nothing about: a loop variable
    /// or the bindings of a `match` arm.
    fn stmts_hiding(&mut self, names: &[VarKey], stmts: &[Statement]) -> bool {
        let mut rebound = Vec::new();
        for key in names {
            self.bind(&mut rebound, key.clone(), None, false);
        }
        let pure = self.stmts_in_scope(stmts, &mut rebound);
        for before in rebound.into_iter().rev() {
            let key = before.key;
            match before.number {
                Some(ty) => self.numbers.insert(key.clone(), ty),
                None => self.numbers.remove(&key),
            };
            match before.visible {
                Some(visible) => self.visible.insert(key.0.clone(), visible),
                None => self.visible.remove(&key.0),
            };
            if !before.was_bound {
                self.bound.remove(&key);
            }
            if before.was_let {
                self.lets.insert(key);
            } else {
                self.lets.remove(&key);
            }
        }
        pure
    }

    fn stmts_in_scope(&mut self, stmts: &[Statement], rebound: &mut Vec<Rebound>) -> bool {
        for s in stmts {
            if !self.stmt(s) {
                return false;
            }
            if let Statement::LetDecl(l) = s {
                let number = l.ty_ann.as_ref().and_then(number_type_name);
                self.bind(rebound, (l.name.clone(), l.local), number, true);
            }
        }
        true
    }

    /// Binds `key` in the block that the walk is in, and keeps in `rebound` what it changed.
    fn bind(
        &mut self,
        rebound: &mut Vec<Rebound>,
        key: VarKey,
        number: Option<String>,
        is_let: bool,
    ) {
        let number_before = match number {
            Some(ty) => self.numbers.insert(key.clone(), ty),
            None => self.numbers.remove(&key),
        };
        let let_before = if is_let {
            !self.lets.insert(key.clone())
        } else {
            self.lets.remove(&key)
        };
        let visible_before = self.visible.insert(key.0.clone(), key.clone());
        let was_bound = !self.bound.insert(key.clone());
        rebound.push(Rebound {
            key,
            number: number_before,
            was_let: let_before,
            visible: visible_before,
            was_bound,
        });
    }

    /// The variable that `id` names: its local when a binder in scope declared it, or else the
    /// variable that its name finds now.
    fn resolve(&self, id: &crate::syntax::IdentifierExpr) -> VarKey {
        if let Some(local) = id.local {
            let key = (id.name.clone(), Some(local));
            if self.bound.contains(&key) {
                return key;
            }
        }
        (self.visible.get(&id.name).cloned()).unwrap_or((id.name.clone(), None))
    }

    fn stmt(&mut self, s: &Statement) -> bool {
        match s {
            Statement::LetDecl(l) => !self.binds_a_dropped_value(l) && self.expr(&l.expr),
            Statement::Return(r) => r.expr.as_ref().is_none_or(|e| self.expr(e)),
            Statement::ExprStmt(e) => self.expr(&e.expr),
            Statement::ForLoop(f) => {
                let key = (f.iter.as_str().into(), f.local);
                self.expr(&f.iterable) && self.stmts_hiding(std::slice::from_ref(&key), &f.body)
            }
            Statement::Assign(a) => self.plain_target(&a.lhs) && self.expr(&a.rhs),
            Statement::CompoundAssign(a) => self.plain_target(&a.lhs) && self.expr(&a.rhs),
            Statement::Assert(a) => self.expr(&a.expr),
            Statement::Loop(l) => self.stmts(&l.body),
            Statement::Break(_) | Statement::Continue(_) => true,
            // The end of a stack slot's lifetime frees nothing.
            Statement::Drop(d) => d.ends_lifetime && d.call.is_none() && d.expr.is_none(),
            // A macro has not expanded here, so its body is unknown. Any other drop frees memory
            // that the function owns, which is a write the caller can see.
            Statement::MacroCall(_) | Statement::Error(_) => false,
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

    /// Whether an assignment writes a name or a field of a `let` of the function's own frame. An
    /// element, a field of anything else, or a place behind a pointer is memory that another pass
    /// may reach. A `let` holds no pointer, because the walk refuses every expression that makes
    /// one: `&x`, a cast to a pointer, and a call or `mlir!` block whose result reaches memory.
    fn plain_target(&self, lhs: &Expr) -> bool {
        match lhs {
            Expr::Identifier(_) => true,
            Expr::MemberAccess(m) => self.field_of_a_let(&m.base),
            _ => false,
        }
    }

    fn field_of_a_let(&self, e: &Expr) -> bool {
        match e {
            Expr::Identifier(id) => self.lets.contains(&self.resolve(id)),
            Expr::MemberAccess(m) => self.field_of_a_let(&m.base),
            _ => false,
        }
    }

    fn exprs(&mut self, es: &[Expr]) -> bool {
        es.iter().all(|e| self.expr(e))
    }

    /// Whether `m` calls a method of a number that writes only its own frame, such as `x.exp()`
    /// or `self.bits()`. The receiver must be a name in scope whose type the walk knows: a
    /// parameter or a `let` of a number type. The method is then the one of that type, by its
    /// mangled name, as a checked call names it: `f64$exp`.
    fn method_call_is_pure(&mut self, m: &crate::syntax::MethodCallExpr) -> bool {
        let Expr::Identifier(id) = &*m.base else {
            return false;
        };
        let Some(ty) = self.numbers.get(&self.resolve(id)) else {
            return false;
        };
        let callee = format!("{ty}${}", m.method_name);
        (crate::hir::check::parallel::parallel_pure_call(&callee) || (self.callee_pure)(&callee))
            && self.exprs(&m.args)
    }

    fn expr(&mut self, e: &Expr) -> bool {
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
            // A cast to a pointer would let a `let` hold one, and a field write through it.
            Expr::AsCast(c) => !self.decls.reaches_memory(&c.target_ty, 0) && self.expr(&c.expr),
            Expr::Range(r) => self.expr(&r.start) && self.expr(&r.end),
            Expr::If(i) => {
                self.expr(&i.cond)
                    && self.stmts(&i.then_block)
                    && i.else_block.as_ref().is_none_or(|b| self.stmts(b))
            }
            Expr::Match(m) => {
                self.expr(&m.expr)
                    && m.arms.iter().all(|arm| {
                        let mut names = Vec::new();
                        pattern_names(&arm.pattern, &mut names);
                        self.stmts_hiding(&names, &arm.body)
                    })
            }
            // A block is no more than its statements, and inside `unsafe { }` the walk knows that
            // an `mlir!` block there is not one the compiler verified (see `InlineMlir`).
            // The value a block yields can be a temporary too, so its last expression is part of
            // the walk and not only the statements before it.
            Expr::UnsafeBlock(b) => {
                let outside = std::mem::replace(&mut self.inside_unsafe, true);
                let pure = self.stmts(&b.stmts) && b.ret.as_ref().is_none_or(|e| self.expr(e));
                self.inside_unsafe = outside;
                pure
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
            // A method call has not been rewritten into a call by name at the freeze point.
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

    /// The functions that write only their frame, with each method of an impl under its mangled
    /// name, as the compiler keys them.
    fn pure_keys(src: &str) -> HashSet<Symbol> {
        let program = parse(src);
        let decls = Decls::new(&program.structs, &program.enums);
        let mut funcs: Vec<(Symbol, &Function)> = program
            .functions
            .iter()
            .map(|f| (f.name.clone(), f))
            .collect();
        for ib in &program.impls {
            for m in &ib.methods {
                let key = crate::hir::provenance::method_key(ib, m.name.as_ref());
                funcs.push((key.into(), m));
            }
        }
        functions_writing_only_their_frame(funcs.into_iter(), &decls, &|_| false, &HashSet::new())
            .into_keys()
            .collect()
    }

    #[test]
    fn a_method_call_on_a_number_follows_the_method() {
        let pure = pure_keys(
            "impl f32 { fn twice(self : f32) -> f32 { return self + self; } }
             impl f32 { fn loud(self : f32) -> f32 { println!(\"{}\", self); return self; } }
             impl i32 { fn width(self : i32) -> i32 { return 32; } }
             fn quiet_caller(x : f32) -> f32 { return x.twice(); }
             fn loud_caller(x : f32) -> f32 { return x.loud(); }
             fn integer_caller(n : i32) -> i32 { return n.width(); }",
        );
        assert!(pure.contains("quiet_caller"));
        assert!(pure.contains("integer_caller"));
        // `loud` prints, so a call of it does not count.
        assert!(!pure.contains("loud_caller"));
    }

    #[test]
    fn a_let_with_a_number_type_gives_its_type_to_a_method_call() {
        let pure = pure_keys(
            "impl f64 { fn twice(self : f64) -> f64 { return self + self; } }
             fn typed(x : f64) -> f64 { let one : f64 = 1.0; return one.twice(); }
             fn untyped(x : f64) -> f64 { let one = 1.0; return one.twice(); }",
        );
        assert!(pure.contains("typed"));
        // The walk does not infer the type of `one`, so it cannot name the method.
        assert!(!pure.contains("untyped"));
    }

    #[test]
    fn a_loop_variable_or_a_match_binding_hides_a_parameter() {
        // Inside the loop and the arm, `x` is not the `f32` parameter, so `x.exp()` is not
        // `f32$exp`. After the loop, `x` is the parameter again.
        let pure = pure_names(
            "enum Wrap { A(i32) }
             fn looped(x : f32) -> f32 {
                 let mut s : f32 = 0.0;
                 for x in 0..3 { s = x.exp(); }
                 return s;
             }
             fn matched(x : f32, w : Wrap) -> f32 {
                 match w { Wrap::A(x) => { return x.exp(); } }
                 return x;
             }
             fn after_the_loop(x : f32) -> f32 {
                 for x in 0..3 { }
                 return x.exp();
             }",
        );
        assert!(!pure.contains("looped"));
        assert!(!pure.contains("matched"));
        assert!(pure.contains("after_the_loop"));
    }

    #[test]
    fn a_write_to_a_field_of_a_let_counts() {
        let pure = pure_names(
            "struct Pair { a : f32, b : f32 }
             fn local_field(x : f32) -> f32 {
                 let mut p = Pair { a : x, b : x };
                 p.a = p.a + 1.0;
                 return p.a;
             }
             fn parameter_field(p : Pair) -> f32 { p.a = 1.0; return p.a; }",
        );
        assert!(pure.contains("local_field"));
        // Only a `let` is known to be a value of this frame.
        assert!(!pure.contains("parameter_field"));
    }

    #[test]
    fn a_cast_to_a_pointer_stops_a_function() {
        // The field write through `p` would write memory that another pass may read.
        let pure = pure_names(
            "struct Pair { a : f32, b : f32 }
             fn through_a_cast(address : i64) -> f32 {
                 let p = address as *mut Pair;
                 p.a = 1.0;
                 return 0.0;
             }
             fn number_cast(x : i64) -> f32 { let y = x as f32; return y; }",
        );
        assert!(!pure.contains("through_a_cast"));
        assert!(pure.contains("number_cast"));
    }

    #[test]
    fn the_end_of_a_lifetime_frees_nothing() {
        let program = parse("fn f(x : f32) -> f32 { let y = x; return y; }");
        let decls = Decls::new(&program.structs, &program.enums);
        let with_drop = |ends_lifetime: bool| {
            let mut f = program.functions[0].clone();
            let drop = Statement::Drop(crate::syntax::DropStmt {
                name: "y".into(),
                local: None,
                path: Vec::new(),
                call: None,
                limit: None,
                expr: None,
                flag: None,
                flag_local: None,
                after_value: true,
                ends_lifetime,
                span: crate::syntax::Span::default(),
                placement: None,
            });
            f.body.insert(1, drop);
            writes_only_its_frame(&f, &decls, &|_| false)
        };
        assert!(with_drop(true));
        // Any other drop frees memory.
        assert!(!with_drop(false));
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

    /// A `let` in a branch hides a parameter only inside the branch. After the `if`, `x` is the
    /// `f32` parameter again, so `x.exp()` is a call of `f32$exp`.
    #[test]
    fn a_number_parameter_is_a_number_again_after_a_branch_that_hides_it() {
        let pure = pure_names(
            "fn hide_in_branch(x : f32, c : bool) -> f32 { if c { let x = 2; } return x.exp(); }",
        );
        assert!(pure.contains("hide_in_branch"));
    }

    /// The variable of a `for` loop and the name a `match` arm binds hide the `let` of `p` only
    /// inside the loop or the arm. After them, `p.v = ..` writes a field of the `let` again.
    #[test]
    fn a_let_is_a_let_again_after_a_loop_or_an_arm_that_hides_it() {
        let pure = pure_names(
            "struct P { v : f32 }
             enum Choice { Some(i32), Nothing }
             fn hide_in_loop(x : f32) -> f32 {
               let mut p = P { v : x };
               for p in 0..3 { }
               p.v = 1.0;
               return p.v;
             }
             fn hide_in_arm(x : f32, c : Choice) -> f32 {
               let mut p = P { v : x };
               match c {
                 Choice::Some(p) => { }
                 Choice::Nothing => { }
               }
               p.v = 1.0;
               return p.v;
             }",
        );
        assert!(pure.contains("hide_in_loop"));
        assert!(pure.contains("hide_in_arm"));
    }

    /// The end of an `unsafe { }` block ends it for the walk too. The `mlir!` block after it is
    /// outside, where the compiler checks the operations it names, so it needs no clause.
    #[test]
    fn an_mlir_block_after_an_unsafe_block_is_outside_it() {
        let pure = pure_names(
            "fn fence_after_unsafe(x : f32) -> f32 {
                 unsafe { let y = 1; };
                 mlir!( inputs : (), dialects : [\"llvm\"]) {
                   llvm.fence release
                   macro.yield
                 };
                 return x;
             }",
        );
        assert!(pure.contains("fence_after_unsafe"));
    }

    /// Leaving an inner `unsafe { }` block keeps the walk inside the outer `unsafe { }` block, so
    /// an `mlir!` block without `writes_only()` there is still refused.
    #[test]
    fn an_mlir_block_after_a_nested_unsafe_block_is_still_inside_unsafe() {
        let pure = pure_names(
            "fn fence_inside_outer_unsafe(x : f32) -> f32 {
                 unsafe {
                   unsafe { let y = 1; };
                   mlir!( inputs : (), dialects : [\"llvm\"]) {
                     llvm.fence release
                     macro.yield
                   };
                 };
                 return x;
             }",
        );
        assert!(!pure.contains("fence_inside_outer_unsafe"));
    }

    /// Walks the body of the only function of `src`, which has the parameter `x : f32`, and
    /// gives the answer and the names the walk knows after it.
    fn walk_body(src: &str) -> (bool, HashMap<VarKey, String>, HashSet<VarKey>, VarKey) {
        let program = parse(src);
        let decls = Decls::new(&program.structs, &program.enums);
        let f = &program.functions[0];
        let x: VarKey = ("x".into(), f.param_local(0));
        let mut walk = Walk {
            decls: &decls,
            callee_pure: &|_| false,
            inside_unsafe: false,
            numbers: [(x.clone(), "f32".to_string())].into_iter().collect(),
            lets: HashSet::new(),
            visible: [("x".into(), x.clone())].into_iter().collect(),
            bound: [x.clone()].into_iter().collect(),
        };
        let pure = walk.stmts(&f.body);
        (pure, walk.numbers, walk.lets, x)
    }

    /// A walk that stops at a borrow inside a branch still puts back what the names of the
    /// branch hid.
    #[test]
    fn a_walk_that_stops_inside_a_branch_puts_the_names_back() {
        let (pure, numbers, lets, x) = walk_body(
            "fn stop_in_branch(x : f32, c : bool) -> f32 {
               if c { let x = 3; let r = &x; }
               return x;
             }",
        );
        assert!(!pure, "a borrow stops the walk");
        assert_eq!(numbers.get(&x).map(String::as_str), Some("f32"));
        assert!(lets.is_empty(), "the `let` of the branch ended with it");
    }

    /// A use that holds the ID of a `let` finds that `let`, also where a name in a `match` arm
    /// hides it, as a use that the compiler writes can. A write to a field of that `let` is in
    /// the function's own frame. By name, the use finds the arm's `s`, which no `let` bound.
    #[test]
    fn a_use_with_the_id_of_a_hidden_let_finds_that_let() {
        let mut program = parse(
            "struct P { a : f32 }
             fn hidden(x : f32) -> f32 {
               let s = P { a: 1.0 };
               match x { s => { s.a = 2.0; } }
               return x;
             }",
        );
        let decls = Decls::new(&program.structs, &program.enums);
        let pure = |f: &Function| writes_only_its_frame(f, &decls, &|_| false);
        assert!(!pure(&program.functions[0]), "the arm's `s` is no `let`");

        let f = &mut program.functions[0];
        let Statement::LetDecl(outer) = &f.body[0] else {
            panic!("the body starts with the `let`")
        };
        let outer = outer.local;
        let Statement::ExprStmt(m) = &mut f.body[1] else {
            panic!("the `match` is second")
        };
        let Expr::Match(m) = &mut m.expr else {
            panic!("the statement is the `match`")
        };
        let Statement::Assign(write) = &mut m.arms[0].body[0] else {
            panic!("the arm writes `s.a`")
        };
        let Expr::MemberAccess(field) = &mut write.lhs else {
            panic!("the place is `s.a`")
        };
        let Expr::Identifier(s) = &mut *field.base else {
            panic!("the base is `s`")
        };
        s.local = outer;
        assert!(pure(&program.functions[0]), "the use finds the `let s`");
    }

    /// Two `let`s of one name in a block are undone in the opposite order, so the name gets
    /// the meaning it had before the first one.
    #[test]
    fn two_lets_of_one_name_put_the_first_meaning_back() {
        let (pure, numbers, lets, x) = walk_body(
            "fn two_lets(x : f32, c : bool) -> f32 {
               if c { let x = 1; let x : f64 = 2.0; }
               return x;
             }",
        );
        assert!(pure);
        assert_eq!(numbers.get(&x).map(String::as_str), Some("f32"));
        assert!(lets.is_empty(), "the `let`s of the branch ended with it");
    }
}
