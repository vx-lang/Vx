//===- stmt.rs - Vx Compiler -------------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Parser for Vx statements, including let bindings, loops, and return statements.
//
//===----------------------------------------------------------------------===//

use super::*;

impl<'a> Parser<'a> {
    /// The compound assignment at the cursor, consumed, or `None`. Each one means the
    /// binary operator of the same name applied to the two sides, so the statement they
    /// build is checked and lowered by the same rules as `a = a OP b` -- there is no
    /// second implementation of what `%` or `>>` does.
    fn compound_assign_op(&mut self) -> Option<BinaryOp> {
        // Two tokens, so it has to be tried before the single-token spellings: `>>=`
        // begins with a `>` that nothing else here would claim, but `>=` would.
        if let Some(op) = self.shift_assign_at() {
            self.advance();
            self.advance();
            return Some(op);
        }
        let op = match self.peek().kind {
            TokenType::PlusEquals => BinaryOp::Add,
            TokenType::MinusEquals => BinaryOp::Sub,
            TokenType::StarEquals => BinaryOp::Mul,
            TokenType::SlashEquals => BinaryOp::Div,
            TokenType::PercentEquals => BinaryOp::Rem,
            TokenType::AmpersandEquals => BinaryOp::BitAnd,
            TokenType::PipeEquals => BinaryOp::BitOr,
            TokenType::CaretEquals => BinaryOp::BitXor,
            _ => return None,
        };
        self.advance();
        Some(op)
    }

    /// `span` is the statement's first token.
    fn parse_expr_or_assign_stmt(&mut self, expr: Expr, span: Span) -> ParseResult<'a, Statement> {
        if self.match_token(&TokenType::Equals) {
            let start = self.peek().clone();
            let rhs = self.parse_expr()?;
            self.consume(&TokenType::Semicolon, "Expected ';'")?;
            // `(a, b) = e` assigns each element, as in Rust. Parsed as a tuple literal, the
            // left side was a new value that the assignment wrote into and threw away.
            if Self::is_tuple_literal(&expr) {
                let mut out = Vec::new();
                self.lower_tuple_assign(expr, rhs, span, &start, &mut out)?;
                let first = out.remove(0);
                self.pending_stmts.extend(out);
                return Ok(first);
            }
            Ok(Statement::Assign(AssignStmt::new(expr, rhs, span)))
        } else if let Some(op) = self.compound_assign_op() {
            let rhs = self.parse_expr()?;
            self.consume(&TokenType::Semicolon, "Expected ';'")?;
            Ok(Statement::CompoundAssign(CompoundAssignStmt {
                lhs: expr,
                op,
                rhs,
                span,
                operand_ty: None,
                in_place: false,
            }))
        } else {
            let mut has_semicolon = true;
            match &expr {
                Expr::UnsafeBlock(UnsafeBlockExpr { .. })
                | Expr::ComptimeBlock(ComptimeBlockExpr { .. })
                | Expr::SpawnOn(SpawnOnExpr { .. })
                | Expr::TaskBlock(TaskBlockExpr { .. })
                | Expr::If(IfExpr { .. })
                | Expr::Match(MatchExpr { .. }) => {
                    has_semicolon = self.match_token(&TokenType::Semicolon);
                }
                _ => {
                    if self.check(&TokenType::RightBrace) {
                        has_semicolon = false; // Optional at end of block
                    } else {
                        self.consume(&TokenType::Semicolon, "Expected ';'")?;
                    }
                }
            }
            Ok(Statement::ExprStmt(ExprStmtStmt {
                expr,
                has_semi: has_semicolon,
                span,
            }))
        }
    }

    pub(crate) fn parse_statement(&mut self) -> ParseResult<'a, Statement> {
        let token = self.peek();
        let token_line = token.line;
        let token_col = token.column;
        let token_len = token.length;
        let token_span = Span {
            line: token_line,
            column: token_col,
            length: token_len,
            expansion: self.expansion(),
        };

        match &token.kind {
            TokenType::Let => {
                self.advance();
                let mut is_mut = false;
                if self.match_token(&TokenType::Mut) {
                    is_mut = true;
                }
                if !is_mut && self.check(&TokenType::LeftParen) {
                    return self.parse_tuple_let(Span {
                        line: token_line,
                        column: token_col,
                        length: token_len,
                        expansion: self.expansion(),
                    });
                }
                let name = self.expect_identifier("Expected identifier after let")?;
                let mut type_annotation = None;
                if self.match_token(&TokenType::Colon) {
                    type_annotation = Some(self.parse_type()?);
                }
                self.consume(&TokenType::Equals, "Expected '='")?;
                let mut expr = self.parse_expr()?;
                self.consume(&TokenType::Semicolon, "Expected ';'")?;
                // The new variable is in scope after the `;`, not in its own value.
                self.note_local(&name, self.pos, 0);
                // `let r = (v + w)[1]`: `r` is a row of the sum, so the sum must live as long as
                // `r`, as Rust keeps a temporary that a `let` borrows. A `let` before this one
                // holds the sum.
                if let Some(value) = temporary_under_index(&mut expr) {
                    let temp = format!(
                        "{}{}",
                        crate::syntax::expr::INDEXED_TEMPORARY,
                        self.tuple_lets
                    );
                    self.tuple_lets += 1;
                    let value = std::mem::replace(
                        value,
                        Expr::Identifier(IdentifierExpr {
                            local: None,
                            name: temp.clone().into(),
                            span: value.span(),
                        }),
                    );
                    self.prefix_stmts.push(Statement::LetDecl(LetDeclStmt {
                        local: None,
                        name: temp.into(),
                        is_mut: false,
                        ty_ann: None,
                        expr: value,
                        span: Span::default(),
                    }));
                }
                if !is_mut && matches!(expr, Expr::StringLiteral(_)) {
                    self.string_literal_names.insert(name.clone().into());
                }
                Ok(Statement::LetDecl(LetDeclStmt {
                    local: None,
                    // The `let` keyword's own token: a diagnostic about the binding (a type
                    // mismatch, an unused variable) points at the declaration, not at 0:0.
                    name: name.into(),
                    is_mut,
                    ty_ann: type_annotation,
                    expr,
                    span: Span {
                        line: token_line,
                        column: token_col,
                        length: token_len,
                        expansion: self.expansion(),
                    },
                }))
            }
            TokenType::Comptime => {
                let keyword = self.advance().clone();
                self.consume(&TokenType::LeftBrace, "Expected '{' after 'comptime'")?;
                let mut stmts = Vec::new();
                while self.peek().kind != TokenType::RightBrace
                    && self.peek().kind != TokenType::Eof
                {
                    self.parse_statement_into(&mut stmts)?;
                }
                let mut ret = None;
                if let Some(Statement::ExprStmt(stmt)) = stmts.last() {
                    if !stmt.has_semi {
                        let last = stmts.pop().unwrap();
                        if let Statement::ExprStmt(expr_stmt) = last {
                            ret = Some(Box::new(expr_stmt.expr));
                        }
                    }
                }
                self.consume(&TokenType::RightBrace, "Expected '}' after comptime block")?;
                Ok(Statement::ExprStmt(ExprStmtStmt {
                    expr: Expr::ComptimeBlock(ComptimeBlockExpr {
                        stmts,
                        ret,
                        span: Span {
                            line: keyword.line,
                            column: keyword.column,
                            length: keyword.length,
                            expansion: self.expansion(),
                        },
                    }),
                    has_semi: true,
                    span: Span::default(),
                }))
            }
            TokenType::Assert => {
                self.advance();
                self.consume(&TokenType::LeftParen, "Expected '(' after 'assert'")?;
                let expr = self.parse_expr()?;
                let mut msg = None;
                if self.match_token(&TokenType::Comma) {
                    if let TokenType::StringLiteral(s) = &self.peek().kind {
                        msg = Some(s.to_string());
                        self.advance();
                    } else {
                        return Err(
                            self.error("Expected string literal message after comma in assert")
                        );
                    }
                }
                self.consume(
                    &TokenType::RightParen,
                    "Expected ')' after assert condition",
                )?;
                self.consume(&TokenType::Semicolon, "Expected ';' after assert statement")?;
                Ok(Statement::Assert(AssertStmt::new(
                    Box::new(expr),
                    msg,
                    token_span,
                )))
            }
            TokenType::Return => {
                self.advance();
                // `return;` -- an early exit from a `void` function. Without this the parser
                // demanded an expression and reported `Expected expression, found Semicolon`,
                // so a void function had no way to return before its last statement.
                let expr = if self.check(&TokenType::Semicolon) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.consume(&TokenType::Semicolon, "Expected ';'")?;
                Ok(Statement::Return(ReturnStmt {
                    expr,
                    span: Span {
                        line: token_line,
                        column: token_col,
                        length: token_len,
                        expansion: self.expansion(),
                    },
                }))
            }
            TokenType::Loop => {
                self.advance();
                let mut invariants = Vec::new();
                while self.match_token(&TokenType::Invariant) {
                    invariants.push(self.parse_expr_before_block()?);
                }
                self.consume(&TokenType::LeftBrace, "Expected '{' after loop")?;
                let mut body = Vec::new();
                while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                    self.parse_statement_into(&mut body)?;
                }
                self.consume(&TokenType::RightBrace, "Expected '}'")?;
                Ok(Statement::Loop(LoopStmt {
                    invariants,
                    body,
                    span: token_span,
                }))
            }
            TokenType::While => {
                let while_span = Span {
                    line: token_line,
                    column: token_col,
                    length: token_len,
                    expansion: self.expansion(),
                };
                self.advance();
                self.reject_let_condition("while")?;
                let cond = self.parse_expr_before_block()?;
                let mut invariants = Vec::new();
                while self.match_token(&TokenType::Invariant) {
                    invariants.push(self.parse_expr_before_block()?);
                }
                self.consume(&TokenType::LeftBrace, "Expected '{' after while condition")?;
                let mut while_body = Vec::new();
                while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                    self.parse_statement_into(&mut while_body)?;
                }
                self.consume(&TokenType::RightBrace, "Expected '}'")?;

                let else_block = Some(vec![Statement::Break(BreakStmt::new(while_span))]);

                let if_expr = Expr::If(IfExpr {
                    is_comptime: false,
                    cond: Box::new(cond),
                    then_block: while_body,
                    else_block,
                    span: while_span,
                });

                let body = vec![Statement::ExprStmt(ExprStmtStmt {
                    expr: if_expr,
                    has_semi: false,
                    span: while_span,
                })];

                Ok(Statement::Loop(LoopStmt {
                    invariants,
                    body,
                    span: while_span,
                }))
            }
            TokenType::Break => {
                self.advance();
                self.consume(&TokenType::Semicolon, "Expected ';'")?;
                Ok(Statement::Break(BreakStmt::new(token_span)))
            }
            TokenType::Continue => {
                self.advance();
                self.consume(&TokenType::Semicolon, "Expected ';'")?;
                Ok(Statement::Continue(ContinueStmt { span: token_span }))
            }
            TokenType::For => {
                let for_span = Span {
                    line: token_line,
                    column: token_col,
                    length: token_len,
                    expansion: self.expansion(),
                };
                self.advance();
                let at = self.pos;
                let iter = self.expect_identifier("Expected identifier after 'for'")?;
                // The loop variable is in scope in the body, one level of braces down.
                self.note_local(&iter, at, 1);
                self.consume(&TokenType::In, "Expected 'in' after for iterator")?;
                let iterable = self.parse_expr_before_block()?;
                let across = self.parse_across_clause()?;
                let mut invariants = Vec::new();
                while self.match_token(&TokenType::Invariant) {
                    invariants.push(self.parse_expr_before_block()?);
                }
                self.consume(&TokenType::LeftBrace, "Expected '{'")?;
                let mut stmts = Vec::new();
                while !self.check(&TokenType::RightBrace) && !self.check(&TokenType::Eof) {
                    self.parse_statement_into(&mut stmts)?;
                }
                self.consume(&TokenType::RightBrace, "Expected '}'")?;
                Ok(Statement::ForLoop(ForLoopStmt {
                    local: None,
                    iter,
                    iterable: Box::new(iterable),
                    invariants,
                    body: stmts,
                    span: for_span,
                    next_fn: None,
                    unroll: None,
                    across,
                }))
            }
            TokenType::Identifier(s) => {
                let ident_line = token_line;
                let ident_end_col = token_col + token_len;
                let next_token = self.peek_n(1);
                // `assume e;`. `assume` is a word of its own only before a name or a `!` with a
                // space, so a function named `assume` can still be called.
                let spaced_bang = next_token.kind == TokenType::Bang
                    && !(next_token.line == ident_line && next_token.column == ident_end_col);
                if *s == "assume"
                    && (matches!(next_token.kind, TokenType::Identifier(_)) || spaced_bang)
                {
                    self.advance();
                    let fact = self.parse_expr()?;
                    self.consume(
                        &TokenType::Semicolon,
                        "Expected ';' after the fact of `assume`",
                    )?;
                    // The expansion id of `assume`, so `--audit` finds the file that wrote it.
                    let at = Span {
                        expansion: token.expansion,
                        ..token_span
                    };
                    let call = Expr::FunctionCall(FunctionCallExpr::new(
                        crate::syntax::stmt::ASSUME.into(),
                        None,
                        vec![fact],
                        at,
                    ));
                    return Ok(Statement::ExprStmt(ExprStmtStmt::new(
                        call, true, token_span,
                    )));
                }

                let mut is_macro = false;
                if next_token.kind == TokenType::Bang {
                    if next_token.line == ident_line && next_token.column == ident_end_col {
                        is_macro = true;
                    } else {
                        return Err(self.error(&format!("Macro invocations must not have spaces between the macro name and '!'. Did you mean `{}!`?", s)));
                    }
                }

                if is_macro {
                    let name = s.to_string();
                    self.advance(); // consume identifier
                    self.advance(); // consume '!'
                    let token_tree = self.parse_token_tree()?;
                    let mut block_tree = None;
                    if self.check(&TokenType::LeftBrace) {
                        block_tree = Some(self.parse_token_tree()?);
                    }
                    let has_semi = self.match_token(&TokenType::Semicolon); // optional semicolon for statement macros
                    return Ok(Statement::MacroCall(MacroCallStmt {
                        name: name.into(),
                        token_tree,
                        block_tree,
                        has_semi,
                        span: token_span,
                        locals: self.locals_in_scope(),
                    }));
                }
                // fallback to expression parsing
                let expr = self.parse_expr()?;
                self.parse_expr_or_assign_stmt(expr, token_span)
            }
            // An `if`, `match`, `unsafe`, `spawn` or `tasks` block that starts a statement ends at its
            // closing brace, as in Rust. Read as one expression, `if c { .. }` followed by
            // `*x = 1;` would be `(if c { .. }) * x = 1`.
            TokenType::If
            | TokenType::Match
            | TokenType::Unsafe
            | TokenType::Spawn
            | TokenType::Tasks => {
                let expr = self.parse_as_expr()?;
                self.parse_expr_or_assign_stmt(expr, token_span)
            }
            _ => {
                let expr = self.parse_expr()?;
                self.parse_expr_or_assign_stmt(expr, token_span)
            }
        }
    }

    /// `let (a, mut b, _) = e;`: a `let` of `e` under a name no source can spell, then one `let`
    /// per name, of the element in its place. Nested tuples recurse the same way.
    ///
    /// The first `let` is returned and the rest wait in `pending_stmts` for
    /// `parse_statement_into`, since a statement parses to one statement.
    /// `across <level>` or `across <level>(n)` after the range of a `for`.
    fn parse_across_clause(&mut self) -> ParseResult<'a, Option<AcrossClause>> {
        if !self.check(&TokenType::Across) {
            return Ok(None);
        }
        let at = self.advance().clone();
        let span = Span {
            line: at.line,
            column: at.column,
            length: at.length,
            expansion: self.expansion(),
        };
        let level = match &self.advance().kind {
            TokenType::Identifier(s) => crate::symbol::Symbol::from(*s),
            other => {
                return Err(self.error(&format!(
                    "Expected a level such as `blocks` or `lanes` after 'across', got {:?}",
                    other
                )))
            }
        };
        let share = if self.match_token(&TokenType::LeftParen) {
            let n = self.parse_expr()?;
            self.consume(
                &TokenType::RightParen,
                "Expected ')' after the count of passes",
            )?;
            Some(Box::new(n))
        } else {
            None
        };
        Ok(Some(AcrossClause {
            level,
            share,
            span,
            kind: None,
            subgroup_lanes: None,
            auto_schedule: false,
        }))
    }

    fn parse_tuple_let(&mut self, span: Span) -> ParseResult<'a, Statement> {
        let start = self.peek().clone();
        let pattern = self.parse_tuple_pattern()?;
        let mut type_annotation = None;
        if self.match_token(&TokenType::Colon) {
            type_annotation = Some(self.parse_type()?);
        }
        self.consume(&TokenType::Equals, "Expected '='")?;
        let expr = self.parse_expr()?;
        self.consume(&TokenType::Semicolon, "Expected ';'")?;
        for name in pattern.names() {
            self.note_local(name, self.pos, 0);
        }
        let mut out = Vec::new();
        self.lower_tuple_pattern(pattern, type_annotation, expr, span, &start, &mut out)?;
        let first = out.remove(0);
        self.pending_stmts.extend(out);
        Ok(first)
    }

    fn parse_tuple_pattern(&mut self) -> ParseResult<'a, TuplePattern> {
        self.consume(&TokenType::LeftParen, "Expected '('")?;
        let mut elems = Vec::new();
        while !self.check(&TokenType::RightParen) {
            if self.check(&TokenType::LeftParen) {
                elems.push(self.parse_tuple_pattern()?);
            } else {
                let is_mut = self.match_token(&TokenType::Mut);
                let name = self.expect_identifier("Expected a name in a tuple pattern")?;
                elems.push(if name == "_" && !is_mut {
                    TuplePattern::Ignore
                } else {
                    TuplePattern::Bind(name, is_mut)
                });
            }
            if !self.match_token(&TokenType::Comma) {
                break;
            }
        }
        self.consume(&TokenType::RightParen, "Expected ')' after a tuple pattern")?;
        self.tuple_struct(elems.len())?;
        Ok(TuplePattern::Tuple(elems))
    }

    fn lower_tuple_pattern(
        &mut self,
        pattern: TuplePattern,
        ty_ann: Option<crate::syntax::Type>,
        expr: Expr,
        span: Span,
        start: &Token<'a>,
        out: &mut Vec<Statement>,
    ) -> ParseResult<'a, ()> {
        match pattern {
            TuplePattern::Ignore => {}
            TuplePattern::Bind(name, is_mut) => out.push(Statement::LetDecl(LetDeclStmt {
                local: None,
                name: name.into(),
                is_mut,
                ty_ann,
                expr,
                span,
            })),
            TuplePattern::Tuple(elems) => {
                // The number of elements must match: counted here for a tuple literal, and
                // otherwise checked by `core::tuple`'s `has_N_elements`.
                let literal_size = match &expr {
                    Expr::StructInit(lit) if lit.name.as_ref().starts_with("Tuple") => {
                        Some(lit.fields.len())
                    }
                    _ => None,
                };
                if literal_size.is_some_and(|n| n != elems.len()) {
                    return Err(self.error_at(
                        start,
                        &format!(
                            "the pattern has {} elements, but the tuple has {}",
                            elems.len(),
                            literal_size.unwrap_or_default()
                        ),
                    ));
                }
                let temp = format!("$tuple{}", self.tuple_lets);
                self.tuple_lets += 1;
                out.push(Statement::LetDecl(LetDeclStmt {
                    local: None,
                    name: temp.clone().into(),
                    is_mut: false,
                    ty_ann,
                    expr,
                    span,
                }));
                let temp_expr = Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: temp.clone().into(),
                    span,
                });
                if literal_size.is_none() {
                    out.push(Statement::LetDecl(LetDeclStmt {
                        local: None,
                        name: format!("_{temp}_size").into(),
                        is_mut: false,
                        ty_ann: None,
                        expr: super::tuple_match::has_elements(elems.len(), &temp_expr, span),
                        span,
                    }));
                }
                for (i, elem) in elems.into_iter().enumerate() {
                    let element = Expr::MemberAccess(MemberAccessExpr {
                        base: Box::new(Expr::Identifier(IdentifierExpr {
                            local: None,
                            name: temp.clone().into(),
                            span,
                        })),
                        member: format!("_{i}").into(),
                        struct_ty: None,
                        span,
                    });
                    self.lower_tuple_pattern(elem, None, element, span, start, out)?;
                }
            }
        }
        Ok(())
    }
}

impl<'a> Parser<'a> {
    fn is_tuple_literal(e: &Expr) -> bool {
        matches!(e, Expr::StructInit(lit) if lit.name.as_ref().starts_with("Tuple"))
    }

    /// `(a, b) = rhs`: `rhs` is held in a `$tuple` local first, so `(a, b) = (b, a)` swaps,
    /// then each place is assigned its element. `_` assigns nothing, and a nested tuple
    /// recurses.
    fn lower_tuple_assign(
        &mut self,
        lhs: Expr,
        rhs: Expr,
        span: Span,
        start: &Token<'a>,
        out: &mut Vec<Statement>,
    ) -> ParseResult<'a, ()> {
        let Expr::StructInit(lit) = lhs else {
            out.push(Statement::Assign(AssignStmt::new(lhs, rhs, span)));
            return Ok(());
        };
        if let Expr::StructInit(r) = &rhs {
            if r.name.as_ref().starts_with("Tuple") && r.fields.len() != lit.fields.len() {
                return Err(self.error_at(
                    start,
                    &format!(
                        "the left side has {} elements, but the tuple has {}",
                        lit.fields.len(),
                        r.fields.len()
                    ),
                ));
            }
        }
        let temp = format!("$tuple{}", self.tuple_lets);
        self.tuple_lets += 1;
        out.push(Statement::LetDecl(LetDeclStmt {
            local: None,
            name: temp.clone().into(),
            is_mut: false,
            ty_ann: None,
            expr: rhs,
            span,
        }));
        for (i, (_, place)) in lit.fields.into_iter().enumerate() {
            if matches!(&place, Expr::Identifier(id) if id.name.as_ref() == "_") {
                continue;
            }
            let element = Expr::MemberAccess(MemberAccessExpr {
                base: Box::new(Expr::Identifier(IdentifierExpr {
                    local: None,
                    name: temp.clone().into(),
                    span,
                })),
                member: format!("_{i}").into(),
                struct_ty: None,
                span,
            });
            if Self::is_tuple_literal(&place) {
                self.lower_tuple_assign(place, element, span, start, out)?;
            } else {
                out.push(Statement::Assign(AssignStmt::new(place, element, span)));
            }
        }
        Ok(())
    }
}

/// The left of a tuple `let`.
enum TuplePattern {
    /// `_`: the element is not bound.
    Ignore,
    /// A name, and whether it was written `mut`.
    Bind(String, bool),
    Tuple(Vec<TuplePattern>),
}

impl TuplePattern {
    /// The names that the pattern binds, at any depth.
    fn names(&self) -> Vec<&str> {
        match self {
            TuplePattern::Ignore => Vec::new(),
            TuplePattern::Bind(name, _) => vec![name.as_str()],
            TuplePattern::Tuple(elems) => elems.iter().flat_map(TuplePattern::names).collect(),
        }
    }
}

/// The value that `e` indexes, when `e` indexes a value that no variable holds: the sum in
/// `(v + w)[1]` or `(v + w)[1][0]`, or the result of `f()` in `f()[1]`.
fn temporary_under_index(e: &mut Expr) -> Option<&mut Expr> {
    let Expr::IndexAccess(ix) = e else {
        return None;
    };
    let mut root: &mut Expr = &mut ix.base;
    while let Expr::IndexAccess(inner) = root {
        root = &mut inner.base;
    }
    if matches!(
        root,
        Expr::Identifier(_) | Expr::MemberAccess(_) | Expr::Dereference(_)
    ) {
        return None;
    }
    Some(root)
}
