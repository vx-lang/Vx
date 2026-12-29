//===- else_if_uses.rs - Vx Compiler ---------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The names that each link of an `else if` chain uses, kept while the chain is checked.
//
// An `else if` is an `if` alone in the `else` block of the `if` before it. So a walk that collects
// the names in a block of one link also walks the rest of the chain. The checker makes several
// such walks at each link, and a chain of n links took time that grew with n * n. Now the first
// `if` of a chain finds the names of each later link once, from the last link back, and a walk
// that reaches a later link reads them. The checker changes a link only while it checks that
// link, so each link forgets its names when its check starts, and the first `if` forgets the
// names that are left when its check ends. In a debug build, each read compares the kept names
// with a new walk of the link.
//
//===----------------------------------------------------------------------===//

use crate::syntax::expr::{Expr, IfExpr};
use crate::syntax::stmt::Statement;
use crate::syntax::Span;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// The names that a link uses, each with the variable that it names.
type Names = HashSet<crate::hir::env::Use>;

/// One link of a chain: the address of its condition, which stays in place when the link moves,
/// and the place of the link in the source.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Link {
    cond: usize,
    span: Span,
}

fn link(i: &IfExpr) -> Link {
    Link {
        cond: &*i.cond as *const Expr as usize,
        span: i.span,
    }
}

/// Counts a walk of the parts of an `if`, for the test of the number of walks.
pub(crate) fn count_a_walk() {
    #[cfg(test)]
    WALKS.with(|walks| walks.set(walks.get() + 1));
}

#[cfg(test)]
thread_local! {
    static WALKS: Cell<usize> = const { Cell::new(0) };
}

thread_local! {
    static KEPT: RefCell<HashMap<Link, Rc<Names>>> = RefCell::new(HashMap::new());
    /// A debug build compares the kept names with a new walk. That walk reads the names of the
    /// later links without a comparison of its own.
    static COMPARING: Cell<bool> = const { Cell::new(false) };
}

/// The `if` of an `else if`: `stmts` is an `else` block that holds one `if` and nothing else.
fn else_if(stmts: &[Statement]) -> Option<(&Expr, &IfExpr)> {
    match stmts {
        [Statement::ExprStmt(s)] => match &s.expr {
            e @ Expr::If(i) => Some((e, i)),
            _ => None,
        },
        _ => None,
    }
}

/// The links after `first` in its chain, in order.
fn later_links(first: &IfExpr) -> Vec<(&Expr, &IfExpr)> {
    let mut links = Vec::new();
    let mut at = first;
    while let Some((e, i)) = at.else_block.as_deref().and_then(else_if) {
        links.push((e, i));
        at = i;
    }
    links
}

/// Keeps the names of each link after `first`, and gives the links back for [`forget`]. `walk`
/// collects the names of an `if`.
pub(crate) fn keep_the_names_of_later_links(
    first: &IfExpr,
    walk: impl Fn(&Expr, &mut Names),
) -> Vec<Link> {
    let links = later_links(first);
    // From the last link back, so that the walk of each link reads the names of the next one.
    for (e, i) in links.iter().rev() {
        let mut names = Names::new();
        walk(e, &mut names);
        KEPT.with(|kept| kept.borrow_mut().insert(link(i), Rc::new(names)));
    }
    links.into_iter().map(|(_, i)| link(i)).collect()
}

/// Forgets the names of `i`. Whether `i` is a later link of a chain that is checked now.
pub(crate) fn forget_link(i: &IfExpr) -> bool {
    KEPT.with(|kept| kept.borrow_mut().remove(&link(i)).is_some())
}

/// Forgets the names of `links`.
pub(crate) fn forget(links: &[Link]) {
    KEPT.with(|kept| {
        let mut kept = kept.borrow_mut();
        for l in links {
            kept.remove(l);
        }
    });
}

/// Forgets the names of the links after `i`, before the checker removes them.
pub(crate) fn forget_the_links_after(i: &IfExpr) {
    let links: Vec<Link> = later_links(i).into_iter().map(|(_, l)| link(l)).collect();
    forget(&links);
}

/// Adds the kept names of `i` to `names`, and says whether it found them. `walk` collects the
/// names of `i` without the kept ones, for the comparison of a debug build.
pub(crate) fn add_kept_names(i: &IfExpr, names: &mut Names, walk: impl FnOnce(&mut Names)) -> bool {
    let Some(known) = KEPT.with(|kept| kept.borrow().get(&link(i)).cloned()) else {
        return false;
    };
    if cfg!(debug_assertions) && !COMPARING.get() {
        COMPARING.set(true);
        let mut now = Names::new();
        walk(&mut now);
        COMPARING.set(false);
        assert_eq!(
            *known, now,
            "the kept names of an `else if` at {:?} are the names in it",
            i.span
        );
    }
    names.extend(known.iter().cloned());
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::env::{GlobalAstEnv, TypeChecker};
    use crate::lexer::Lexer;
    use crate::parser::Parser;

    /// Checks `src`, and gives the number of walks of the parts of an `if`.
    fn walks_to_check(src: &str) -> usize {
        let tokens = Lexer::new(src).tokenize();
        let mut program = Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        let program_arr = [program.clone()];
        let env = GlobalAstEnv::build(&program_arr);
        let mut worker = crate::session::LocalWorkerState::new(std::sync::Arc::new(
            crate::session::GlobalSession::new(1),
        ));
        let mut checker = TypeChecker::new(&env, &mut worker);
        WALKS.with(|walks| walks.set(0));
        for f in &mut program.functions {
            checker.check_function(f);
        }
        assert_eq!(checker.errors.error_count(), 0, "the program type checks");
        WALKS.with(|walks| walks.get())
    }

    /// A link that changes after its names were kept makes a debug build stop at the next walk.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "the kept names of an `else if`")]
    fn a_debug_build_finds_a_link_that_changed_after_its_names_were_kept() {
        let src = "fn f(x : i32) -> i32 { if x == 0 { return 0; } \
                   else if x == 1 { return 1; } else { return 2; } }";
        let tokens = Lexer::new(src).tokenize();
        let mut program = Parser::new(&tokens, src)
            .parse()
            .expect("the program parses");
        let Statement::ExprStmt(s) = &mut program.functions[0].body[0] else {
            panic!("the function starts with an `if`");
        };
        let Expr::If(first) = &mut s.expr else {
            panic!("the statement is an `if`");
        };
        keep_the_names_of_later_links(first, TypeChecker::extract_uses_expr);
        let Some([Statement::ExprStmt(second)]) = first.else_block.as_deref_mut() else {
            panic!("the `else` block holds the second link");
        };
        let Expr::If(second) = &mut second.expr else {
            panic!("the second link is an `if`");
        };
        let changed = Expr::Identifier(crate::syntax::IdentifierExpr::new(
            "changed".into(),
            Span::default(),
        ));
        second
            .then_block
            .push(Statement::ExprStmt(crate::syntax::ExprStmtStmt {
                expr: changed,
                has_semi: true,
                span: Span::default(),
            }));
        let mut names = Names::new();
        let else_block = first.else_block.as_deref().expect("an `else` block");
        TypeChecker::extract_uses_block(else_block, None, &mut names);
    }

    /// The checker collects the names that the branches of each link use. Before, each of these
    /// walks also walked the rest of the chain: 6820 walks for 30 links, and 45140 for 60. Now
    /// it is about 12 walks for each link, with the comparisons of a debug build.
    #[test]
    fn the_check_of_an_else_if_chain_walks_each_link_a_few_times() {
        const LINKS: usize = 30;
        let mut chain = String::new();
        for k in 0..LINKS {
            let keyword = if k == 0 { "if" } else { "else if" };
            chain.push_str(&format!("{keyword} x == {k} {{ t = {k}; }} "));
        }
        let src = format!(
            "fn step(x : i32) -> i32 {{\n let mut t : i32 = 0;\n {chain} else {{ t = -1; }}\n \
             return t;\n}}\n"
        );
        // A thread of its own, with room for the recursion of the check of 30 nested `if`s.
        let walks = std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || walks_to_check(&src))
            .expect("a thread for the check")
            .join()
            .expect("the check ends");
        assert!(walks < 20 * LINKS, "{walks} walks for {LINKS} links");
    }
}
