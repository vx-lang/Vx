//===- ast_printer.rs - Vx Compiler ----------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file provides utility functions for pretty-printing the Abstract Syntax Tree.
// It translates parsed Vx AST nodes back into human-readable string representations,
// which is primarily used for debugging, diagnostic messages, and testing the parser's
// fidelity.
//
//===----------------------------------------------------------------------===//
use crate::bit_vec::BitVec;
use crate::syntax::*;
use std::io::Write;

pub struct AstPrinter;

/// The line prefix of a tree level. Bit `i` of `is_last` is true when the node at level `i` is
/// the last child of its parent, so that level needs no `│` line below it.
#[derive(Clone, Default)]
pub struct Indent {
    is_last: BitVec,
}

impl Indent {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn child(&self, is_last: bool) -> Self {
        let mut child = self.clone();
        child.is_last.push(is_last);
        child
    }

    pub fn print(&self, w: &mut impl Write) -> std::io::Result<()> {
        for is_last in &self.is_last {
            if is_last {
                write!(w, "   ")?;
            } else {
                write!(w, "│  ")?;
            }
        }
        Ok(())
    }
}

impl AstPrinter {
    fn print_list<T, F>(items: &[T], mut print_fn: F) -> std::io::Result<()>
    where
        F: FnMut(&T, &str, bool) -> std::io::Result<()>,
    {
        for (i, item) in items.iter().enumerate() {
            let is_last = i == items.len() - 1;
            let prefix = if is_last { "└─ " } else { "├─ " };
            print_fn(item, prefix, is_last)?;
        }
        Ok(())
    }

    pub fn print_program(program: &Program, w: &mut impl Write) -> std::io::Result<()> {
        writeln!(w, "Program")?;

        for (i, imp) in program.imports.iter().enumerate() {
            let is_last = i == program.imports.len() - 1
                && program.structs.is_empty()
                && program.functions.is_empty()
                && program.externs.is_empty();
            let prefix = if is_last { "└─ " } else { "├─ " };
            writeln!(w, "{}Import: {}", prefix, imp.path.join("::"))?;
        }

        for (i, struc) in program.structs.iter().enumerate() {
            let is_last = i == program.structs.len() - 1
                && program.functions.is_empty()
                && program.externs.is_empty();
            let prefix = if is_last { "└─ " } else { "├─ " };
            writeln!(w, "{}Struct: {}", prefix, struc.name)?;
            Self::print_fields(w, &struc.fields, &Indent::new().child(is_last))?;
        }

        for (i, func) in program.functions.iter().enumerate() {
            let is_last = i == program.functions.len() - 1 && program.externs.is_empty();
            let prefix = if is_last { "└─ " } else { "├─ " };
            writeln!(w, "{}Function: {}", prefix, func.name)?;
            Self::print_statements(w, &func.body, &Indent::new().child(is_last))?;
        }
        Ok(())
    }

    fn print_fields(
        w: &mut impl Write,
        fields: &[(crate::symbol::Symbol, Type)],
        indent: &Indent,
    ) -> std::io::Result<()> {
        for (i, (name, ty)) in fields.iter().enumerate() {
            let is_last = i == fields.len() - 1;
            let prefix = if is_last { "└─ " } else { "├─ " };
            indent.print(w)?;
            writeln!(w, "{}{}: {}", prefix, name, ty)?;
        }
        Ok(())
    }

    fn print_statements(
        w: &mut impl Write,
        stmts: &[Statement],
        indent: &Indent,
    ) -> std::io::Result<()> {
        Self::print_list(stmts, |stmt, prefix, is_last| {
            match stmt {
                Statement::LetDecl(LetDeclStmt {
                    local: _,
                    name,
                    is_mut,
                    ty_ann: ty,
                    expr,
                    span: _,
                }) => {
                    indent.print(w)?;
                    writeln!(
                        w,
                        "{}Let {}{}{} = ",
                        prefix,
                        if *is_mut { "mut " } else { "" },
                        name,
                        if ty.is_some() { " (typed)" } else { "" }
                    )?;
                    Self::print_expr(w, expr, &indent.child(is_last), true)?;
                }
                Statement::Assign(AssignStmt { lhs, rhs, .. }) => {
                    indent.print(w)?;
                    writeln!(w, "{}Assign", prefix)?;
                    Self::print_expr(w, lhs, &indent.child(is_last), false)?;
                    Self::print_expr(w, rhs, &indent.child(is_last), true)?;
                }
                Statement::Drop(DropStmt {
                    name,
                    local: _,
                    path,
                    call,
                    limit: _,
                    placement: _,
                    expr,
                    flag,
                    flag_local: _,
                    after_value,
                    ends_lifetime,
                    span: _,
                }) => {
                    indent.print(w)?;
                    write!(w, "{}Drop {}", prefix, name)?;
                    for field in path {
                        write!(w, ".{}", field)?;
                    }
                    if *ends_lifetime {
                        write!(w, " by ending its lifetime")?;
                    }
                    if let Some(f) = call {
                        write!(w, " by calling {}", f)?;
                    }
                    if matches!(expr.as_deref(), Some(Expr::Match(_))) {
                        write!(w, " by dropping its payload")?;
                    }
                    if let Some(f) = flag {
                        write!(w, " if {} is false", f)?;
                    }
                    if *after_value {
                        write!(w, ", after the value")?;
                    }
                    writeln!(w)?;
                }
                Statement::Return(ReturnStmt { expr, span: _ }) => {
                    indent.print(w)?;
                    writeln!(w, "{}Return", prefix)?;
                    if let Some(e) = expr {
                        Self::print_expr(w, e, &indent.child(is_last), true)?;
                    }
                }
                Statement::ExprStmt(ExprStmtStmt {
                    expr,
                    has_semi: _,
                    span: _,
                }) => {
                    indent.print(w)?;
                    writeln!(w, "{}ExprStmt", prefix)?;
                    Self::print_expr(w, expr, &indent.child(is_last), true)?;
                }
                _ => {
                    indent.print(w)?;
                    writeln!(w, "{}{:?}", prefix, stmt)?; // Fallback for other statements
                }
            }
            Ok(())
        })
    }

    fn print_expr(
        w: &mut impl Write,
        expr: &Expr,
        indent: &Indent,
        is_last: bool,
    ) -> std::io::Result<()> {
        let prefix = if is_last { "└─ " } else { "├─ " };
        match expr {
            Expr::Identifier(IdentifierExpr {
                local: _,
                name,
                span: _,
            }) => {
                indent.print(w)?;
                writeln!(w, "{}Identifier({})", prefix, name)?;
            }
            Expr::Number(NumberExpr {
                written: _,
                value: val,
                ty: el_ty,
                span: _,
            }) => {
                indent.print(w)?;
                match el_ty {
                    Some(el_ty) => writeln!(w, "{}Number({} : {})", prefix, val, el_ty)?,
                    None => writeln!(w, "{}Number({})", prefix, val)?,
                }
            }
            Expr::StringLiteral(StringLiteralExpr { value: s, span: _ }) => {
                indent.print(w)?;
                writeln!(w, "{}String(\"{}\")", prefix, s)?;
            }
            Expr::BinaryOp(BinaryOpExpr {
                lhs,
                op,
                rhs,
                span: _,
                operand_ty: _,
            }) => {
                indent.print(w)?;
                writeln!(w, "{}BinaryOp({:?})", prefix, op)?;
                let new_indent = indent.child(is_last);
                Self::print_expr(w, lhs, &new_indent, false)?;
                Self::print_expr(w, rhs, &new_indent, true)?;
            }
            Expr::FunctionCall(FunctionCallExpr {
                owner_type_args: _,
                name,
                type_args: _,
                args,
                ..
            }) => {
                indent.print(w)?;
                writeln!(w, "{}Call({})", prefix, name)?;
                let new_indent = indent.child(is_last);
                for (i, arg) in args.iter().enumerate() {
                    Self::print_expr(w, arg, &new_indent, i == args.len() - 1)?;
                }
            }
            Expr::MethodCall(MethodCallExpr {
                base: expr,
                method_name: method,
                type_args: _,
                args,
                span: _,
            }) => {
                indent.print(w)?;
                writeln!(w, "{}MethodCall(.'{}')", prefix, method)?;
                let new_indent = indent.child(is_last);
                Self::print_expr(w, expr, &new_indent, args.is_empty())?;
                for (i, arg) in args.iter().enumerate() {
                    Self::print_expr(w, arg, &new_indent, i == args.len() - 1)?;
                }
            }
            Expr::Array(ArrayExpr {
                elements: items,
                span: _,
            }) => {
                indent.print(w)?;
                writeln!(w, "{}Array", prefix)?;
                let new_indent = indent.child(is_last);
                for (i, item) in items.iter().enumerate() {
                    Self::print_expr(w, item, &new_indent, i == items.len() - 1)?;
                }
            }
            Expr::EnumVariant(ev) => {
                indent.print(w)?;
                writeln!(w, "{}Enum({}::{})", prefix, ev.ty(), ev.variant_name)?;
            }

            Expr::ComptimeBlock(ComptimeBlockExpr {
                stmts,
                ret,
                span: _,
            }) => {
                indent.print(w)?;
                writeln!(w, "{}ComptimeBlock", prefix)?;
                let new_indent = indent.child(is_last);
                Self::print_statements(w, stmts, &new_indent)?;
                if let Some(r) = ret {
                    Self::print_expr(w, r, &new_indent, true)?;
                }
            }
            _ => {
                indent.print(w)?;
                writeln!(w, "{}{:?}", prefix, expr)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The printer once kept one bit for each level in a u64, so a tree more than 64 levels deep
    /// made a debug vxc panic and a release vxc print wrong lines. Levels 0 to 63 here are last
    /// children and print blanks. Levels 64 to 69 are not, and print a `│`.
    #[test]
    fn indent_prints_a_tree_more_than_64_levels_deep() {
        let mut indent = Indent::new();
        for level in 0..70 {
            indent = indent.child(level < 64);
        }
        let mut printed = Vec::new();
        indent.print(&mut printed).unwrap();
        let expected = format!("{}{}", "   ".repeat(64), "│  ".repeat(6));
        assert_eq!(String::from_utf8(printed).unwrap(), expected);
    }
}
